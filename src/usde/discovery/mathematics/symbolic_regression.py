"""Module 9: Symbolic Regression Engine.

Algorithms
----------
``template_search``  Fits a library of interpretable parametric forms (linear, polynomial,
                     power, exponential, sinusoid, logistic, rational, ...) by nonlinear least
                     squares with multiple starts. One input variable.
``sparse_library``   Sparse regression over a library of candidate terms (polynomials, optionally
                     trig/exp/log/inverse) with sequentially thresholded least squares; the
                     sparsity path is scored by BIC and held-out error. Several inputs.
``pysr``             Evolutionary symbolic regression via PySR (optional; needs Julia).

Every candidate is evaluated on held-out data (random split) and on an extrapolation split
(largest 20% of the first input). Candidates form an accuracy/complexity Pareto front. The
selected equation is the simplest Pareto member whose held-out error is within the noise-aware
tolerance of the best. A shuffled-target null fit guards against finding "equations" in noise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sympy as sp

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    Evidence,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
    RunStatus,
    ScientificClaim,
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, has_package, numeric_matrix
from usde.expressions.dimensions import check_dimensions
from usde.expressions.safe import complexity, round_constants, snap_constants, to_python_source
from usde.validation.metrics import bic, gaussian_loglik, pareto_front, r2, rmse
from usde.validation.splits import extrapolation_indices, holdout_indices

from .fitting import TEMPLATES_1D, Candidate, build_library, fit_template, sparse_path


def _select(cands: list[Candidate], tol: float, abs_slack: float = 0.0) -> tuple[Candidate, list[int]]:
    pts = [(c.complexity, c.test_rmse) for c in cands]
    front = sorted(pareto_front(pts), key=lambda i: cands[i].complexity)
    best_err = min(cands[i].test_rmse for i in front)
    for i in front:
        if cands[i].test_rmse <= max(best_err * (1 + tol), best_err + abs_slack) + 1e-12:
            return cands[i], front
    return cands[front[-1]], front


class SymbolicRegression(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="symbolic_regression",
        number=9,
        name="Symbolic Regression Engine",
        category="mathematical_and_physical_law",
        description="Discovers interpretable closed-form expressions y = f(x) and ranks them on held-out accuracy, complexity, extrapolation and dimensional consistency.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("template_search", "Parametric template search", "Multi-start nonlinear least squares over a library of interpretable forms.",
                 parameters={"templates": {"type": "list[str]", "default": "all"}, "n_starts": {"type": "int", "default": 8},
                             "test_fraction": {"type": "float", "default": 0.25}, "tolerance": {"type": "float", "default": 0.05}},
                 limitations=["single input variable", "only forms in the template library can be found"]),
            algo("sparse_library", "Sparse library regression", "STLSQ over polynomial/trig/exp/log terms of several inputs, BIC + held-out selection.",
                 references=["Brunton, Proctor & Kutz (2016) PNAS 113:3932"],
                 parameters={"degree": {"type": "int", "default": 3}, "include": {"type": "list[str]", "default": ["poly"]},
                             "operators": {"type": "list[str]", "description": "alias of include: poly, trig, exp, log, inverse"}},
                 limitations=["expressions must be linear in the library terms", "nested functions are not found"]),
            algo("pysr", "PySR evolutionary search", "Multi-population evolutionary search over expression trees (PySR / SymbolicRegression.jl).",
                 ModuleStatus.EXPERIMENTAL, requires=["pysr"], references=["Cranmer (2023) arXiv:2305.01582"],
                 limitations=["requires Julia; first run compiles for minutes"]),
        ],
        input_schema={"target_variables": "exactly one numeric column", "feature_variables": "numeric columns (default: all other numeric)"},
        output_claim_types=[ClaimType.EQUATION, ClaimType.NULL_RESULT],
        validation_methodology="random held-out split, extrapolation split on the largest inputs, shuffled-target null model, Pareto front over complexity and held-out RMSE, dimensional analysis when units are declared",
        limitations=[
            "a good fit establishes a candidate descriptive equation, not a mechanism or law",
            "equivalent expressions may appear in different algebraic forms",
            "noise-free data can make many forms look perfect; check extrapolation",
        ],
        references=["Schmidt & Lipson (2009) Science 324:81", "Udrescu & Tegmark (2020) Sci. Adv. 6:eaay2631"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["pareto_front", "predicted_vs_observed", "residuals"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if len(request.target_variables) != 1:
            raise InputValidationError("symbolic regression needs exactly one target variable")

    def _xy(self, request: DiscoveryRequest, frame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        target = request.target_variables[0]
        feats = request.feature_variables or [c for c in frame.select_dtypes("number").columns if c != target]
        if not feats:
            raise InputValidationError("no numeric feature columns")
        M, cols = numeric_matrix(frame, [*feats, target], min_rows=10)
        return M[:, :-1], M[:, -1], cols[:-1]

    # ------------------------------------------------------------------ finishing (shared)
    def _finish(self, request, ctx, result: DiscoveryResult, cands: list[Candidate], X, y, feats, tol) -> None:
        cands = [c for c in cands if np.isfinite(c.test_rmse)]
        if not cands:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No candidate expression could be fitted."
            return
        # absolute slack (0.1% of the target spread) stops noise-free data from rewarding near-zero extra terms
        best, front = _select(cands, tol, abs_slack=1e-3 * float(np.std(y)))
        target = request.target_variables[0]
        units = {}
        target_unit = None
        desc = ctx.descriptor(request.dataset_id)
        if desc is not None:
            units = {f.name: f.unit for f in desc.features if f.unit and f.name in feats}
            target_unit = desc.unit_of(target)
        # shuffled-target null: does the same search find comparable structure in permuted data?
        rng = np.random.default_rng(request.random_seed + 1)
        y_null = rng.permutation(y)
        null_r2 = self._null_r2(X, y_null, feats, request)
        result.metrics.update(
            n_candidates=len(cands),
            pareto_size=len(front),
            selected=best.name,
            selected_test_r2=best.test_r2,
            selected_test_rmse=best.test_rmse,
            null_model_test_r2=null_r2,
        )
        ranking = sorted(cands, key=lambda c: (c.test_rmse, c.complexity))
        result.metrics["ranking"] = [c.as_dict() for c in ranking[:25]]
        result.metrics["pareto_front"] = [cands[i].as_dict() for i in front]
        result.visualizations.append({
            "type": "scatter", "title": "Accuracy vs complexity (Pareto front highlighted)",
            "x": [c.complexity for c in cands], "y": [c.test_rmse for c in cands],
            "labels": [c.name for c in cands], "highlight": front, "x_label": "complexity", "y_label": "held-out RMSE",
        })
        f = None
        try:
            from usde.expressions.safe import to_callable

            f = to_callable(best.expr, feats)
            pred = f(*[X[:, i] for i in range(X.shape[1])])
            result.visualizations.append({
                "type": "scatter", "title": "Predicted vs observed", "x": y.tolist()[:5000], "y": pred.tolist()[:5000],
                "x_label": f"observed {target}", "y_label": "predicted",
            })
            result.visualizations.append({
                "type": "scatter", "title": "Residuals", "x": X[:, 0].tolist()[:5000], "y": (y - pred).tolist()[:5000],
                "x_label": feats[0], "y_label": "residual",
            })
        except Exception:  # noqa: BLE001
            pass
        if best.test_r2 < 0.5 or (np.isfinite(null_r2) and best.test_r2 - null_r2 < 0.2):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (
                f"No expression explains held-out data convincingly (best held-out R²={best.test_r2:.3f}, "
                f"shuffled-null R²={null_r2:.3f})."
            )
            result.claims.append(ScientificClaim(
                statement=f"No candidate closed-form relationship between {target} and {', '.join(feats)} was supported.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                assumptions=["the relationship, if any, lies in the searched expression space"],
                limitations=["absence of evidence within the search space is not evidence of absence"],
            ))
            return
        result.summary = f"Selected {target} = {sp.sstr(round_constants(best.expr, 4))} (held-out R²={best.test_r2:.4f})."
        for rank, i in enumerate(front):
            c = cands[i]
            selected = c is best
            dim = check_dimensions(c.expr, units, target_unit)
            snapped = snap_constants(c.expr)
            ev = [
                Evidence(kind="held_out_validation", description=f"held-out RMSE {c.test_rmse:.4g}, R² {c.test_r2:.4f}",
                         statistic={"rmse": c.test_rmse, "r2": c.test_r2}),
                Evidence(kind="null_model", description=f"shuffled-target null held-out R² = {null_r2:.3f}", statistic={"null_r2": null_r2}),
            ]
            contra = []
            if c.extrapolation_rmse is not None:
                ok = c.extrapolation_rmse <= 3 * max(c.test_rmse, 1e-12)
                (ev if ok else contra).append(Evidence(
                    kind="extrapolation", supports=ok,
                    description=f"refit on smallest 80% of {feats[0]}, RMSE on largest 20% = {c.extrapolation_rmse:.4g}",
                    statistic={"extrapolation_rmse": c.extrapolation_rmse}))
            if dim["consistent"] is False:
                contra.append(Evidence(kind="dimensional_analysis", supports=False, description=str(dim["reason"])))
            status = EpistemicStatus.MODEL_SUPPORTED if (not contra and c.test_r2 > 0.9) else EpistemicStatus.PROPOSED
            result.claims.append(ScientificClaim(
                statement=f"{target} ≈ {sp.sstr(round_constants(c.expr, 4))}" + (" (selected)" if selected else ""),
                claim_type=ClaimType.EQUATION,
                epistemic_status=status,
                variables=[target, *feats],
                expression=sp.sstr(c.expr),
                latex=f"{sp.latex(sp.Symbol(target))} = {sp.latex(round_constants(c.expr, 4))}",
                assumptions=["observations are independent with additive noise", "the functional form lies in the search space",
                             "held-out rows come from the same conditions as training rows"],
                supporting_evidence=ev,
                contradictory_evidence=contra,
                limitations=["descriptive relationship; no causal or mechanistic interpretation implied",
                             f"validated only for {feats[0]} in [{X[:, 0].min():.4g}, {X[:, 0].max():.4g}]"],
                alternatives=[sp.sstr(round_constants(cands[j].expr, 4)) for j in front if j != i][:4],
                falsification_criteria=[f"held-out error on new data substantially above {c.test_rmse:.3g}",
                                        "systematic structure in residuals"],
                validity_domain={f: [float(X[:, k].min()), float(X[:, k].max())] for k, f in enumerate(feats)},
                uncertainty=[UncertaintyEstimate(
                    quantity=f"parameter {p}", kind=UncertaintyKind.PARAMETER, value=c.params[p], lower=c.params[p] - 1.96 * se,
                    upper=c.params[p] + 1.96 * se, level=0.95,
                    method="asymptotic standard error from the least-squares covariance (Gaussian errors, local linearisation)",
                    interpretation="approximate 95% interval for the fitted constant within this functional form")
                    for p, se in c.param_se.items() if np.isfinite(se)],
                data={**c.as_dict(), "pareto_rank": rank, "selected": selected, "dimensional_analysis": dim,
                      "snapped_expression": sp.sstr(snapped), "python": to_python_source(c.expr, feats)},
            ))
        result.claims.sort(key=lambda c: not c.data.get("selected"))

    def _null_r2(self, X, y_null, feats, request) -> float:
        n = len(y_null)
        tr, te = holdout_indices(n, 0.25, seed=request.random_seed)
        theta, _ = build_library(X, feats, degree=min(3, int(request.configuration.get("degree", 3))))
        best = -np.inf
        for c in sparse_path(theta[tr], y_null[tr])[:15]:
            best = max(best, r2(y_null[te], theta[te] @ c))
        return float(best)

    # ------------------------------------------------------------------ algorithms
    def _algo_template_search(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats = self._xy(request, frame)
        if X.shape[1] != 1:
            if not request.feature_variables:
                raise InputValidationError("template_search takes one input; set feature_variables to one column")
            raise InputValidationError("template_search takes exactly one feature variable; use sparse_library for several")
        x = X[:, 0]
        rng = np.random.default_rng(request.random_seed)
        test_fraction = config_get(request, "test_fraction", 0.25, lo=0.05, hi=0.5)
        tr, te = holdout_indices(len(x), test_fraction, seed=request.random_seed)
        extrap = extrapolation_indices(x, 0.2)
        names = request.configuration.get("templates") or list(TEMPLATES_1D)
        unknown = [n for n in names if n not in TEMPLATES_1D]
        if unknown:
            raise InputValidationError(f"unknown templates {unknown}; available: {list(TEMPLATES_1D)}")
        cands = []
        for i, name in enumerate(names):
            ctx.report(i / len(names), f"fitting {name}")
            c = fit_template(name, TEMPLATES_1D[name], x, y, tr, te, feats[0], rng,
                             n_starts=config_get(request, "n_starts", 8, lo=1, hi=64), extrap=extrap)
            if c is not None:
                cands.append(c)
        self._finish(request, ctx, result, cands, X, y, feats, config_get(request, "tolerance", 0.05, lo=0.0, hi=1.0))

    def _algo_sparse_library(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats = self._xy(request, frame)
        degree = config_get(request, "degree", 3, lo=1, hi=5)
        include = tuple(request.configuration.get("include") or request.configuration.get("operators") or ["poly"])
        excluded = set(request.configuration.get("exclude_operators") or [])
        include = tuple(o for o in include if o not in excluded)
        bad = set(include) - {"poly", "trig", "exp", "log", "inverse"}
        if bad:
            raise InputValidationError(f"unknown operator families {sorted(bad)}")
        tr, te = holdout_indices(len(y), config_get(request, "test_fraction", 0.25, lo=0.05, hi=0.5), seed=request.random_seed)
        theta, terms = build_library(X, feats, degree=degree, include=include)
        if theta.shape[1] > 400:
            raise InputValidationError(f"library has {theta.shape[1]} terms; reduce degree or variables")
        cands = []
        ex_tr, ex_te = extrapolation_indices(X[:, 0], 0.2)
        for j, c in enumerate(sparse_path(theta[tr], y[tr])):
            ctx.report(j / 40, "sparsity path")
            sup = np.flatnonzero(c)
            # refit unbiased least squares on the support
            coef = np.zeros_like(c)
            coef[sup] = np.linalg.lstsq(theta[tr][:, sup], y[tr], rcond=None)[0]
            expr = sp.Add(*[sp.Float(coef[k]) * terms[k] for k in sup])
            pred_tr, pred_te = theta[tr] @ coef, theta[te] @ coef
            ce = np.zeros_like(c)
            ce[sup] = np.linalg.lstsq(theta[ex_tr][:, sup], y[ex_tr], rcond=None)[0]
            cands.append(Candidate(
                name=f"sparse_{len(sup)}_terms", expr=expr, n_params=len(sup), train_rmse=rmse(y[tr], pred_tr),
                test_rmse=rmse(y[te], pred_te), test_r2=r2(y[te], pred_te), extrapolation_rmse=rmse(y[ex_te], theta[ex_te] @ ce),
                bic=bic(gaussian_loglik(y[tr], pred_tr), len(sup) + 1, len(tr)), complexity=complexity(round_constants(expr, 4)),
                params={str(terms[k]): float(coef[k]) for k in sup},
            ))
        result.metrics["library_terms"] = [str(t) for t in terms]
        self._finish(request, ctx, result, cands, X, y, feats, config_get(request, "tolerance", 0.05, lo=0.0, hi=1.0))

    def _algo_pysr(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:  # pragma: no cover - optional
        if not has_package("pysr"):
            raise InputValidationError("PySR is not installed")
        from pysr import PySRRegressor

        X, y, feats = self._xy(request, frame)
        tr, te = holdout_indices(len(y), 0.25, seed=request.random_seed)
        model = PySRRegressor(
            niterations=config_get(request, "niterations", 40, lo=1, hi=1000),
            binary_operators=["+", "-", "*", "/"],
            unary_operators=request.configuration.get("unary_operators", ["exp", "sin", "cos", "log"]),
            random_state=request.random_seed, deterministic=True, parallelism="serial", verbosity=0,
        )
        model.fit(X[tr], y[tr], variable_names=feats)
        cands = []
        for _, row in model.equations_.iterrows():
            expr = row["sympy_format"]
            from usde.expressions.safe import to_callable

            f = to_callable(expr, feats)
            pt, pr = f(*X[te].T), f(*X[tr].T)
            cands.append(Candidate(name=f"pysr_c{row['complexity']}", expr=expr, n_params=0, train_rmse=rmse(y[tr], pr),
                                   test_rmse=rmse(y[te], pt), test_r2=r2(y[te], pt), extrapolation_rmse=None,
                                   bic=bic(gaussian_loglik(y[tr], pr), 1, len(tr)), complexity=int(row["complexity"])))
        self._finish(request, ctx, result, cands, X, y, feats, 0.05)


def describe_candidates(result: DiscoveryResult) -> list[dict[str, Any]]:
    return [c.data for c in result.claims if c.claim_type == ClaimType.EQUATION]
