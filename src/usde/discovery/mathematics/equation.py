"""Module 10: Equation Discovery Engine (implicit relationships and functional dependencies).

Algorithms
----------
``implicit_nullspace``  Builds a candidate library Θ(x) of the selected variables (polynomials up to
                        ``degree``, optionally trig/log/exp/inverse terms), scales every column to unit
                        RMS and looks for (near) null vectors c with Θc ≈ 0, i.e. implicit equations
                        f(x) = Σ c_k θ_k(x) = 0 (no variable has to be singled out as the target). A
                        sparse null vector is found by backward elimination: repeatedly drop the term whose
                        removal increases the smallest singular value least, while it stays below
                        ``tol_factor`` × the full-library value. Significance comes from a null model in
                        which every variable is permuted independently (destroying joint structure but
                        keeping marginals and within-variable collinearity of the library; the selected terms are
                        re-fitted on every permuted data set); held-out rows
                        check that the relation generalises. When measurement noise is declared
                        (``configuration['noise']`` or descriptor ``measurement_uncertainty``) the residual
                        is compared with the noise propagated through f (delta method), so that "holds
                        within measurement noise" and "approximate regularity" are distinguished.
``functional_dependency``  Does A determine B? For each ordered pair the conditional variance of B given A
                        is estimated from nearest neighbours in A (Var(B|A) ≈ ½·mean((B_i − B_nn(i))²)),
                        giving a non-parametric determination coefficient η = 1 − Var(B|A)/Var(B).
                        Significance by permutation, Benjamini–Hochberg across pairs. When ≥3 variables
                        are given, "all other variables → B" is also tested with a kNN search.

Assumptions and limitations
---------------------------
* An implicit relation is defined only up to a non-zero scale factor; the reported form is normalised
  so the leading non-constant term has coefficient 1.
* Only relations linear in the library terms are found; relations needing other functions are missed.
* A library with many terms and few rows has trivial null vectors; at least 3× as many rows as terms are
  required.
* Functional dependency is not causation, and nearest-neighbour estimates need dense sampling.
"""

from __future__ import annotations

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
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.expressions.safe import to_python_source
from usde.validation.metrics import benjamini_hochberg
from usde.validation.splits import holdout_indices

from ._nullspace import propagated_noise_sd, resolve_noise, smallest_singular, sparse_null_vector
from .fitting import build_library

_FAMILIES = {"poly", "trig", "exp", "log", "inverse"}


def _scaled(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(theta**2, axis=0))
    rms[rms == 0] = 1.0
    return theta / rms, rms


def _snap_int(v: float, rtol: float = 0.003) -> sp.Expr:
    """Round to an integer only when within ``rtol`` (relative); otherwise 4 significant digits."""
    r = round(v)
    if r != 0 and abs(v - r) <= rtol * abs(r):
        return sp.Integer(r)
    return sp.Float(float(f"{v:.4g}"))


def _term_degree(t: sp.Expr) -> int:
    if t.is_Number:
        return 0
    try:
        return int(sp.Poly(t).total_degree())
    except (sp.PolynomialError, sp.GeneratorsNeeded):
        return 1


class EquationDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="equation_discovery",
        number=10,
        name="Equation Discovery Engine",
        category="mathematical_and_physical_law",
        description=(
            "Discovers implicit equations f(x1, ..., xp) = 0 among variables via sparse null spaces of "
            "candidate-term libraries, and tests functional dependencies (does A determine B?)."
        ),
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo(
                "implicit_nullspace", "Sparse null-space implicit equations",
                "SVD null vectors of a scaled polynomial/trig/log library, sparsified by backward elimination, "
                "tested against an independent-permutation null model and on held-out rows.",
                references=["Schmidt & Lipson (2009) Science 324:81",
                            "Kaheman, Kutz & Brunton (2020) Proc. R. Soc. A 476:20200279 (SINDy-PI)"],
                parameters={
                    "degree": {"type": "int", "default": 2, "description": "maximum polynomial degree"},
                    "include": {"type": "list[str]", "default": ["poly"], "description": "poly, trig, exp, log, inverse"},
                    "tol_factor": {"type": "float", "default": 3.0, "description": "elimination tolerance relative to full-library residual"},
                    "n_null": {"type": "int", "default": 19, "description": "permutation null replicates"},
                    "max_ratio": {"type": "float", "default": 0.25, "description": "max residual / null-median ratio for a claim"},
                    "noise": {"type": "dict[str,float]", "description": "measurement SD per variable (optional)"},
                },
                limitations=["relations must be linear in the library terms", "reports the sparsest relation only (plus the count of near-null directions)"],
            ),
            algo(
                "functional_dependency", "Nearest-neighbour functional dependency test",
                "Determination coefficient η = 1 − Var(B|A)/Var(B) from nearest neighbours, permutation p-values, BH correction.",
                references=["Devroye et al. (2018) 'Nearest neighbor variance estimation', IEEE Trans. Inf. Theory 64:7"],
                parameters={
                    "eta_threshold": {"type": "float", "default": 0.9},
                    "n_permutations": {"type": "int", "default": 199},
                    "alpha": {"type": "float", "default": 0.05},
                },
                limitations=["needs dense sampling of A", "noise in B lowers η; noise in A is not modelled"],
            ),
        ],
        input_schema={
            "feature_variables": "numeric variables to relate (default: all numeric columns)",
            "target_variables": "optional; merged with feature_variables (no variable is privileged)",
        },
        output_claim_types=[ClaimType.EQUATION, ClaimType.DEPENDENCY, ClaimType.NULL_RESULT],
        validation_methodology=(
            "independent-permutation null model for the smallest singular value, held-out rows, residual vs "
            "propagated measurement noise, permutation tests with Benjamini–Hochberg for dependencies"
        ),
        limitations=[
            "implicit equations are descriptive constraints, not mechanisms",
            "equivalent relations can appear with different scale or algebraic form",
            "a near-null direction can also be produced by a narrow sampling design (e.g. variables measured on a curve by construction)",
        ],
        references=["Schmidt & Lipson (2009) Science 324:81"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["singular_value_spectrum", "residual_vs_index", "dependency_heatmap"],
    )

    # ------------------------------------------------------------------ inputs
    def _variables(self, request: DiscoveryRequest, frame) -> tuple[np.ndarray, list[str]]:
        cols = list(dict.fromkeys([*request.feature_variables, *request.target_variables]))
        if not cols:
            cols = [str(c) for c in frame.select_dtypes("number").columns if c != request.time_variable]
        if len(cols) < 2:
            raise InputValidationError("equation discovery needs at least two numeric variables")
        X, names = numeric_matrix(frame, cols, min_rows=10)
        for j, n in enumerate(names):
            if np.nanstd(X[:, j]) == 0:
                raise InputValidationError(f"variable {n!r} is constant; remove it")
        return X, names

    # ------------------------------------------------------------------ implicit equations
    def _algo_implicit_nullspace(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = self._variables(request, frame)
        n, p = X.shape
        degree = config_get(request, "degree", 2, lo=1, hi=4)
        include = tuple(request.configuration.get("include") or ["poly"])
        if set(include) - _FAMILIES:
            raise InputValidationError(f"unknown term families {sorted(set(include) - _FAMILIES)}; allowed {sorted(_FAMILIES)}")
        tol_factor = config_get(request, "tol_factor", 3.0, lo=1.0, hi=100.0)
        n_null = config_get(request, "n_null", 19, lo=5, hi=500)
        max_ratio = config_get(request, "max_ratio", 0.25, lo=0.0, hi=1.0)
        theta, terms = build_library(X, names, degree=degree, include=include)
        k = theta.shape[1]
        if k > 60:
            raise InputValidationError(f"library has {k} terms; reduce degree, families or variables (max 60)")
        if n < 3 * k:
            raise InputValidationError(f"need at least {3 * k} complete rows for a {k}-term library, have {n}")
        for j, nm in enumerate(names):
            if len(np.unique(X[:, j])) <= degree:
                raise InputValidationError(f"variable {nm!r} has too few distinct values for degree {degree}")
        A, rms = _scaled(theta)
        ctx.report(0.1, "sparse null vector")
        sol = sparse_null_vector(A, tol_factor=tol_factor)
        support = sol["support"]
        v = np.zeros(k)
        v[support] = sol["vector"]
        coef = v / rms
        vars_in = sorted({str(s) for j in support for s in terms[j].free_symbols})
        # normalise: leading non-constant term (highest degree, then largest scaled weight) gets coefficient 1
        nonconst = [j for j in support if not terms[j].is_Number] or support
        lead = max(nonconst, key=lambda j: (_term_degree(terms[j]), abs(v[j])))
        coef = coef / coef[lead]
        expr = sp.Add(*[sp.Float(coef[j]) * terms[j] for j in support])
        # permutation null: every variable shuffled independently (keeps marginals and the within-variable
        # collinearity of library terms). The selected support is re-fitted on each permuted data set, so the
        # question is whether *this* relation holds far better than it would among independent variables.
        rng = np.random.default_rng(request.random_seed)
        null_sig, null_full = [], []
        for b in range(n_null):
            ctx.report(0.2 + 0.6 * b / n_null, "permutation null")
            Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
            th_p, _ = build_library(Xp, names, degree=degree, include=include)
            if th_p.shape[1] != k:
                continue
            Ap = _scaled(th_p)[0]
            null_sig.append(smallest_singular(Ap[:, support])[0])
            null_full.append(smallest_singular(Ap)[0])
        null_sig_arr = np.asarray(null_sig)
        null_med = float(np.median(null_sig_arr)) if null_sig_arr.size else float("nan")
        p_null = float((1 + np.sum(null_sig_arr <= sol["sigma"])) / (1 + null_sig_arr.size))
        ratio = sol["sigma"] / null_med if null_med > 0 else float("inf")
        # held-out check: null vector on the support fitted on training rows only
        tr, te = holdout_indices(n, 0.25, seed=request.random_seed)
        As = A[:, support]
        s_tr, v_tr, _ = smallest_singular(As[tr])
        test_sigma = float(np.sqrt(np.mean((As[te] @ v_tr) ** 2)))
        # residual vs measurement noise
        resid = theta @ (v / rms) / abs((v / rms)[lead])  # residual of the normalised relation
        noise, noise_src = resolve_noise(request, ctx, names)
        noise_sd = propagated_noise_sd(expr, names, X, noise)
        chi2 = None
        if noise_sd is not None and np.all(noise_sd > 0):
            chi2 = float(np.mean((resid / noise_sd) ** 2))
        full_null_min = float(np.min(null_full)) if null_full else float("nan")
        n_near_null = int(np.sum(np.asarray(sol["singular_values"]) <= max(sol["threshold"], 0.5 * full_null_min)))
        result.metrics.update(
            n_rows=n, library_terms=[str(t) for t in terms], relative_residual=sol["sigma"],
            relative_residual_full_library=sol["sigma_full"], heldout_relative_residual=test_sigma,
            null_median_relative_residual=null_med, null_p_value=p_null, null_full_library_min=full_null_min, residual_to_null_ratio=ratio,
            n_near_null_directions=n_near_null, elimination_path=sol["path"], noise_source=noise_src,
            chi2_per_point=chi2, residual_rms=float(np.sqrt(np.mean(resid**2))),
        )
        result.visualizations.append({
            "type": "bar", "title": "Singular values of the scaled library (relative residuals)",
            "x": list(range(1, len(sol["singular_values"]) + 1)), "y": sol["singular_values"],
            "x_label": "index", "y_label": "σ / √n",
        })
        result.visualizations.append({
            "type": "scatter", "title": "Residual of the discovered relation", "x": list(range(min(n, 5000))),
            "y": resid[:5000].tolist(), "x_label": "row", "y_label": "f(x)",
        })
        if len(vars_in) < 2 or p_null > 0.05 or ratio > max_ratio:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (
                f"No implicit relation stands out: relative residual {sol['sigma']:.3g} vs permutation-null median "
                f"{null_med:.3g} (ratio {ratio:.2f}, p={p_null:.3f})."
            )
            result.claims.append(ScientificClaim(
                statement=f"No implicit polynomial relation (degree ≤ {degree}, families {list(include)}) among {', '.join(names)} was supported.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=["any relation would be linear in the library terms"],
                limitations=["absence within this library is not evidence of absence"],
                data={"relative_residual": sol["sigma"], "null_median": null_med, "p_value": p_null},
            ))
            return
        heldout_ok = test_sigma <= max(2.0 * s_tr, 2.0 * sol["sigma"], 1e-6)
        if chi2 is not None:
            exact = chi2 <= 2.0
            regime = (f"holds within measurement noise (mean squared residual/propagated noise = {chi2:.2f})" if exact
                      else f"is an approximate regularity: residuals exceed propagated measurement noise (χ²/n = {chi2:.2f})")
        else:
            exact = None
            regime = (f"holds with relative residual {sol['sigma']:.2g} of the typical term magnitude; "
                      "measurement noise unknown, so exactness cannot be assessed")
        pretty = sp.Add(*[_snap_int(coef[j]) * terms[j] for j in support])
        support_ev = [
            Evidence(kind="null_model", description=(
                f"relative residual {sol['sigma']:.3g} vs median {null_med:.3g} for the same terms over {null_sig_arr.size} "
                f"independent-permutation replicates (p = {p_null:.3f})"), statistic={"sigma": sol["sigma"], "null_median": null_med, "p_value": p_null}),
        ]
        contra = []
        (support_ev if heldout_ok else contra).append(Evidence(
            kind="held_out_validation", supports=heldout_ok,
            description=f"relation refitted on 75% of rows; held-out relative residual {test_sigma:.3g} (train {s_tr:.3g})",
            statistic={"train_sigma": s_tr, "test_sigma": test_sigma}))
        if chi2 is not None:
            (support_ev if exact else contra).append(Evidence(
                kind="noise_comparison", supports=bool(exact),
                description=f"mean (residual / propagated noise SD)² = {chi2:.3g} (≈1 expected if exact)", statistic={"chi2_per_point": chi2}))
        if n_near_null > 1:
            result.warnings.append(
                f"{n_near_null} near-null directions in the full library: multiples of the relation (e.g. x·f) or further relations may exist")
        status = EpistemicStatus.STATISTICALLY_SUPPORTED if heldout_ok and exact is not False else EpistemicStatus.PROPOSED
        result.summary = f"Implicit relation {sp.sstr(pretty)} = 0 {regime}."
        result.claims.append(ScientificClaim(
            statement=f"{sp.sstr(pretty)} = 0 {regime}",
            claim_type=ClaimType.EQUATION, epistemic_status=status, variables=vars_in,
            expression=sp.sstr(expr), latex=f"{sp.latex(pretty)} = 0",
            assumptions=["the relation is linear in the library terms", "rows are representative of one regime",
                         "noise is independent across variables (for the noise comparison)"],
            supporting_evidence=support_ev, contradictory_evidence=contra,
            limitations=["defined up to a non-zero scale factor", "a constraint among variables, not a causal mechanism",
                         "validated only inside the sampled range"],
            alternatives=[f"multiples g(x)·({sp.sstr(pretty)}) = 0 are equally valid when they are in the library"],
            falsification_criteria=["new data with residuals well above the noise level",
                                    "the relative residual is not below the permutation null on independent data"],
            validity_domain={nm: [float(X[:, j].min()), float(X[:, j].max())] for j, nm in enumerate(names)},
            uncertainty=[UncertaintyEstimate(
                quantity="relative residual of the relation", kind=UncertaintyKind.MODEL_STRUCTURE, value=sol["sigma"],
                method="RMS of Θc with unit-RMS library columns and ‖c‖=1 (smallest singular value / √n)",
                interpretation="0 = exact relation; ≈ permutation-null median = no relation")],
            data={"coefficients": {str(terms[j]): float(coef[j]) for j in support}, "relative_residual": sol["sigma"],
                  "null_median": null_med, "p_value": p_null, "heldout_relative_residual": test_sigma,
                  "exact_within_noise": exact, "chi2_per_point": chi2, "python": to_python_source(expr, names)},
        ))

    # ------------------------------------------------------------------ functional dependency
    def _algo_functional_dependency(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = self._variables(request, frame)
        n, p = X.shape
        if p > 12:
            raise InputValidationError("functional_dependency tests all ordered pairs; give at most 12 variables")
        eta_thr = config_get(request, "eta_threshold", 0.9, lo=0.0, hi=1.0)
        n_perm = config_get(request, "n_permutations", 199, lo=19, hi=5000)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        rng = np.random.default_rng(request.random_seed)
        Z = (X - X.mean(0)) / X.std(0)

        def eta_sorted(b_sorted: np.ndarray) -> float:
            return 1.0 - 0.5 * float(np.mean(np.diff(b_sorted) ** 2)) / float(np.var(b_sorted))

        tests = []
        for a in range(p):
            order = np.argsort(Z[:, a], kind="stable")
            for b in range(p):
                if a == b:
                    continue
                bs = Z[order, b]
                eta = eta_sorted(bs)
                null = np.array([eta_sorted(rng.permutation(bs)) for _ in range(n_perm)])
                tests.append({"from": [names[a]], "to": names[b], "eta": eta, "p_value": float((1 + np.sum(null >= eta)) / (1 + n_perm))})
            ctx.report(0.8 * (a + 1) / p, "pairwise tests")
        if p >= 3:
            from sklearn.neighbors import NearestNeighbors

            for b in range(p):
                others = [j for j in range(p) if j != b]
                nn = NearestNeighbors(n_neighbors=2).fit(Z[:, others])
                idx = nn.kneighbors(Z[:, others], return_distance=False)[:, 1]
                d = Z[:, b] - Z[idx, b]
                eta = 1.0 - 0.5 * float(np.mean(d**2)) / float(np.var(Z[:, b]))
                null = []
                for _ in range(min(n_perm, 99)):
                    zb = rng.permutation(Z[:, b])
                    null.append(1.0 - 0.5 * float(np.mean((zb - zb[idx]) ** 2)) / float(np.var(zb)))
                tests.append({"from": [names[j] for j in others], "to": names[b], "eta": eta,
                              "p_value": float((1 + np.sum(np.asarray(null) >= eta)) / (1 + len(null)))})
        rej, adj = benjamini_hochberg([t["p_value"] for t in tests], alpha)
        for t, r_, q in zip(tests, rej, adj, strict=True):
            t["p_adjusted"] = float(q)
            t["determines"] = bool(r_ and t["eta"] >= eta_thr)
        result.metrics.update(tests=tests, n_tests=len(tests), eta_threshold=eta_thr, multiple_testing="Benjamini-Hochberg")
        pair = {(t["from"][0], t["to"]): t["eta"] for t in tests if len(t["from"]) == 1}
        result.visualizations.append({
            "type": "heatmap", "title": "Determination coefficient η (row determines column)",
            "z": [[pair.get((a, b), 1.0) for b in names] for a in names], "x": names, "y": names,
        })
        found = [t for t in tests if t["determines"]]
        # a set-to-variable dependency is only interesting if no single variable already explains it
        single_targets = {t["to"] for t in found if len(t["from"]) == 1}
        found = [t for t in found if len(t["from"]) == 1 or t["to"] not in single_targets]
        if not found:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No functional dependency with η ≥ {eta_thr} survived BH correction."
            result.claims.append(ScientificClaim(
                statement=f"No variable among {', '.join(names)} is (nearly) determined by another at η ≥ {eta_thr}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=["dependencies are smooth enough for nearest-neighbour estimation"],
                limitations=["weak or noisy dependencies may be missed"],
            ))
            return
        for t in found:
            reverse = pair.get((t["to"], t["from"][0])) if len(t["from"]) == 1 else None
            mutual = reverse is not None and reverse >= eta_thr
            src = " and ".join(t["from"])
            note = " (mutual: one-to-one relationship)" if mutual else ""
            result.claims.append(ScientificClaim(
                statement=f"{t['to']} is functionally determined by {src}: η = {t['eta']:.3f}{note}",
                claim_type=ClaimType.DEPENDENCY, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED,
                variables=[*t["from"], t["to"]],
                assumptions=["observations are independent draws", "the dependency is smooth on the sampling scale",
                             "noise in the determining variable is small"],
                supporting_evidence=[Evidence(kind="statistical_test", description=(
                    f"permutation test ({n_perm} permutations), BH-adjusted p = {t['p_adjusted']:.3g}"),
                    statistic={"eta": t["eta"], "p_value": t["p_value"], "p_adjusted": t["p_adjusted"]})],
                limitations=["functional dependency is not causation", "η is reduced by noise in the determined variable",
                             "the function itself is not identified; use symbolic regression for its form"],
                falsification_criteria=["two observations with (nearly) equal determining values but very different "
                                        f"{t['to']} beyond the noise level"],
                uncertainty=[UncertaintyEstimate(
                    quantity="eta", kind=UncertaintyKind.SAMPLING, value=t["eta"],
                    method="nearest-neighbour conditional variance; permutation null",
                    interpretation="fraction of the variance of the determined variable explained by the determining one(s); 1 = exact function")],
                data=t,
            ))
        result.summary = f"{len(found)} functional dependenc{'y' if len(found) == 1 else 'ies'} found."
