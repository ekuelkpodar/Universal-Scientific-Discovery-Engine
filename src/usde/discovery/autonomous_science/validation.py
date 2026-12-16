"""Module 37: Scientific Validation Engine.

Algorithms
----------
``holdout_validation``  Validates a candidate relationship y = f(x; θ) (safe expression) or a generic
                        regressor: refits on training rows, evaluates on random held-out rows and on an
                        out-of-distribution block (largest values of the first feature); compares with a
                        mean-only baseline.
``permutation_test``    Is the predictive performance better than chance? Refits on permuted targets
                        (null distribution of held-out R²) → exact permutation p-value.
``robustness``          Stability of the fitted relationship under subsampling and added measurement noise
                        (parameter coefficient of variation, sign changes).
``claim_audit``         Audits claims from earlier runs for scientific safeguards: missing assumptions,
                        unsupported causal language, multiple comparisons, small samples, absent held-out
                        evidence, circular validation (validation data identical to discovery data),
                        extrapolation outside the validity domain.
``reproducibility``     Re-executes earlier runs with the recorded request and seed and compares outcomes
                        (needs the platform).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares
from sklearn.ensemble import GradientBoostingRegressor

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
    RunStatus,
    ScientificClaim,
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.expressions.safe import parse_expression
from usde.validation.metrics import r2, rmse
from usde.validation.splits import extrapolation_indices, holdout_indices

from ._common import platform_of, source_claims, source_runs

CAUSAL_WORDS = re.compile(r"\b(causes?|caused|drives?|leads? to|results? in|effect of)\b", re.I)


class _Model:
    """Either a parametric safe expression or a gradient-boosting regressor."""

    def __init__(self, expression: str | None, feats: list[str], initial: dict[str, float] | None = None) -> None:
        self.expression = expression
        self.feats = feats
        self.params: list[str] = []
        self.theta: np.ndarray | None = None
        if expression:
            expr = parse_expression(expression.split("=", 1)[-1] if "=" in expression and "==" not in expression else expression,
                                    feats)
            self.params = sorted(str(s) for s in expr.free_symbols if str(s) not in feats)
            missing = [f for f in feats if sp.Symbol(f, real=True) not in expr.free_symbols]
            self.expr = expr
            syms = [sp.Symbol(f, real=True) for f in feats] + [sp.Symbol(p, real=True) for p in self.params]
            self.f = sp.lambdify(syms, expr, "numpy")
            self.unused = missing
            self.init = np.array([float((initial or {}).get(p, 1.0)) for p in self.params])
        else:
            self.gb = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> _Model:
        if self.expression:
            if not self.params:
                self.theta = np.zeros(0)
                return self

            def res(th):
                with np.errstate(all="ignore"):
                    out = self.f(*X.T, *th) * np.ones(len(y)) - y
                return np.nan_to_num(out, nan=1e6, posinf=1e6, neginf=-1e6)

            rng = np.random.default_rng(seed)
            best = None
            for k in range(6):
                x0 = self.init if k == 0 else self.init * rng.lognormal(0, 1, len(self.init)) * rng.choice([-1, 1], len(self.init))
                sol = least_squares(res, x0, max_nfev=3000)
                if best is None or sol.cost < best.cost:
                    best = sol
            self.theta = best.x
        else:
            self.gb = GradientBoostingRegressor(random_state=seed, n_estimators=200, max_depth=3).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.expression:
            with np.errstate(all="ignore"):
                return np.asarray(self.f(*X.T, *self.theta), float) * np.ones(len(X))
        return self.gb.predict(X)


class ScientificValidation(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="scientific_validation",
        number=37,
        name="Scientific Validation Engine",
        category="autonomous_scientific_intelligence",
        description="Challenges candidate discoveries: held-out and out-of-distribution validation, permutation nulls, robustness, claim audits and reproducibility checks.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("holdout_validation", "Held-out + OOD validation", "Refit on training rows; evaluate on random and extrapolation hold-outs vs a mean baseline.",
                 parameters={"expression": {"type": "str", "description": "candidate y = f(x; params) (safe syntax); omit for a flexible regressor"},
                             "test_fraction": {"type": "float", "default": 0.25}}),
            algo("permutation_test", "Permutation test", "Null distribution of held-out R² under permuted targets.",
                 parameters={"n_permutations": {"type": "int", "default": 99}}),
            algo("robustness", "Robustness analysis", "Parameter stability under subsampling and injected noise.",
                 parameters={"n_resamples": {"type": "int", "default": 50}, "noise_fraction": {"type": "float", "default": 0.1}}),
            algo("claim_audit", "Claim audit", "Rule-based safeguards over claims of earlier runs.",
                 parameters={"source_run_ids": {"type": "list[str]"}, "claims": {"type": "list[ScientificClaim]"}}),
            algo("reproducibility", "Reproducibility re-execution", "Re-runs earlier runs with identical requests and seeds and compares outcomes.",
                 parameters={"source_run_ids": {"type": "list[str]"}}),
        ],
        input_schema={"target_variables": "one target for holdout/permutation/robustness", "feature_variables": "inputs"},
        output_claim_types=[ClaimType.VALIDATION, ClaimType.NULL_RESULT],
        validation_methodology="this module is the validation methodology; its own tests use synthetic ground truth and known-false candidates",
        limitations=["validation on data from the same source is not external validation; record external datasets separately",
                     "claim audit rules are heuristics and cannot detect every scientific error"],
        references=["Stone (1974) J. R. Stat. Soc. B 36:111 (cross-validation)", "Good (2005) Permutation, Parametric and Bootstrap Tests of Hypotheses"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if (request.algorithm or "holdout_validation") in ("holdout_validation", "permutation_test", "robustness") and len(request.target_variables) != 1:
            raise InputValidationError("this validation needs exactly one target variable")

    def _xy(self, request, frame):
        target = request.target_variables[0]
        feats = request.feature_variables or [c for c in frame.select_dtypes("number").columns if c != target]
        M, cols = numeric_matrix(frame, [*feats, target], min_rows=12)
        return M[:, :-1], M[:, -1], cols[:-1], target

    # ------------------------------------------------------------------ holdout
    def _algo_holdout_validation(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats, target = self._xy(request, frame)
        expr = request.configuration.get("expression")
        tr, te = holdout_indices(len(y), config_get(request, "test_fraction", 0.25, lo=0.05, hi=0.5), seed=request.random_seed)
        m = _Model(expr, feats, request.configuration.get("initial")).fit(X[tr], y[tr], request.random_seed)
        pred = m.predict(X[te])
        base = np.full(len(te), y[tr].mean())
        r2_te, rm_te, rm_base = r2(y[te], pred), rmse(y[te], pred), rmse(y[te], base)
        e_tr, e_te = extrapolation_indices(X[:, 0], 0.2)
        m2 = _Model(expr, feats, request.configuration.get("initial")).fit(X[e_tr], y[e_tr], request.random_seed)
        p2 = m2.predict(X[e_te])
        r2_ood, rm_ood = r2(y[e_te], p2), rmse(y[e_te], p2)
        result.metrics.update(heldout_r2=r2_te, heldout_rmse=rm_te, baseline_rmse=rm_base, ood_r2=r2_ood, ood_rmse=rm_ood,
                              n_train=len(tr), n_test=len(te), model="expression" if expr else "gradient_boosting")
        if expr and m.unused:
            result.warnings.append(f"expression does not use features {m.unused}")
        result.visualizations.append({"type": "scatter", "title": "Held-out: predicted vs observed", "x": y[te].tolist(), "y": pred.tolist(),
                                      "x_label": f"observed {target}", "y_label": "predicted"})
        passed_iid = r2_te > 0.5 and rm_te < 0.8 * rm_base
        passed_ood = np.isfinite(rm_ood) and rm_ood <= 3 * max(rm_te, 1e-12)
        what = f"{target} = {expr}" if expr else f"a flexible regressor of {target} on {', '.join(feats)}"
        ev = [Evidence(kind="held_out_validation", supports=passed_iid,
                       description=f"held-out R²={r2_te:.3f}, RMSE={rm_te:.4g} vs mean-baseline RMSE={rm_base:.4g}",
                       statistic={"r2": r2_te, "rmse": rm_te, "baseline_rmse": rm_base}),
              Evidence(kind="out_of_distribution", supports=bool(passed_ood),
                       description=f"refit on lowest 80% of {feats[0]}; RMSE on top 20% = {rm_ood:.4g} (R²={r2_ood:.3f})",
                       statistic={"r2": r2_ood, "rmse": rm_ood})]
        status = (EpistemicStatus.MODEL_SUPPORTED if passed_iid and passed_ood else
                  EpistemicStatus.CONTRADICTED if not passed_iid else EpistemicStatus.UNRESOLVED)
        unc = []
        if expr and m.params:
            unc = [UncertaintyEstimate(quantity=f"fitted {p}", kind=UncertaintyKind.PARAMETER, value=float(v), method="least squares point estimate",
                                       interpretation="no interval: use the robustness algorithm or parameter_discovery for uncertainty")
                   for p, v in zip(m.params, m.theta, strict=True)]
        result.claims.append(ScientificClaim(
            statement=f"Validation of {what}: in-distribution {'passed' if passed_iid else 'failed'}, out-of-distribution {'passed' if passed_ood else 'failed'}.",
            claim_type=ClaimType.VALIDATION, epistemic_status=status, variables=[target, *feats], expression=expr,
            assumptions=["held-out rows are exchangeable with training rows (random split)", "OOD block tests extrapolation along the first feature only"],
            supporting_evidence=[e for e in ev if e.supports], contradictory_evidence=[e for e in ev if not e.supports],
            limitations=["internal validation on one dataset; external replication is stronger evidence"],
            uncertainty=unc, data={"passed_in_distribution": bool(passed_iid), "passed_out_of_distribution": bool(passed_ood)},
        ))
        result.summary = result.claims[0].statement

    # ------------------------------------------------------------------ permutation
    def _algo_permutation_test(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats, target = self._xy(request, frame)
        expr = request.configuration.get("expression")
        n_perm = config_get(request, "n_permutations", 99, lo=19, hi=2000)
        tr, te = holdout_indices(len(y), 0.3, seed=request.random_seed)
        obs = r2(y[te], _Model(expr, feats).fit(X[tr], y[tr], request.random_seed).predict(X[te]))
        rng = np.random.default_rng(request.random_seed)
        null = []
        for i in range(n_perm):
            ctx.report(i / n_perm, "permutations")
            yp = rng.permutation(y)
            null.append(r2(yp[te], _Model(expr, feats).fit(X[tr], yp[tr], request.random_seed).predict(X[te])))
        null = np.asarray(null)
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
        result.metrics.update(observed_heldout_r2=obs, null_mean=float(null.mean()), null_q95=float(np.quantile(null, 0.95)), p_value=float(p))
        result.visualizations.append({"type": "histogram", "title": "Permutation null of held-out R²", "values": null.tolist(), "marker": obs})
        sig = p <= 0.05
        result.claims.append(ScientificClaim(
            statement=(f"Predictive relationship between {', '.join(feats)} and {target} beats permuted-target null "
                       f"(held-out R²={obs:.3f}, permutation p={p:.3g})") if sig else
                      f"No evidence that {', '.join(feats)} predict {target} better than chance (p={p:.3g}).",
            claim_type=ClaimType.VALIDATION if sig else ClaimType.NULL_RESULT,
            epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED if sig else EpistemicStatus.UNRESOLVED,
            variables=[target, *feats],
            assumptions=["rows are exchangeable under the null (no temporal or group dependence)"],
            supporting_evidence=[Evidence(kind="permutation_test", description=f"{n_perm} permutations, p={p:.3g}", statistic={"p": p})],
            limitations=["prediction is not explanation or causation", "exchangeability fails for time series: use block permutations"],
        ))
        if not sig:
            result.status = RunStatus.INCONCLUSIVE
        result.summary = result.claims[0].statement

    # ------------------------------------------------------------------ robustness
    def _algo_robustness(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats, target = self._xy(request, frame)
        expr = request.configuration.get("expression")
        if not expr:
            raise InputValidationError("robustness analysis needs a parametric expression in configuration.expression")
        n_res = config_get(request, "n_resamples", 50, lo=10, hi=1000)
        noise = config_get(request, "noise_fraction", 0.1, lo=0.0, hi=2.0)
        rng = np.random.default_rng(request.random_seed)
        base = _Model(expr, feats, request.configuration.get("initial")).fit(X, y, request.random_seed)
        if not base.params:
            raise InputValidationError("expression has no free parameters to assess")
        sub, noisy = [], []
        sd = np.std(y)
        for i in range(n_res):
            ctx.report(i / n_res, "resampling")
            idx = rng.choice(len(y), size=int(0.7 * len(y)), replace=False)
            sub.append(_Model(expr, feats, dict(zip(base.params, base.theta, strict=True))).fit(X[idx], y[idx], i).theta)
            yn = y + rng.normal(0, noise * sd, len(y))
            noisy.append(_Model(expr, feats, dict(zip(base.params, base.theta, strict=True))).fit(X, yn, i).theta)
        sub, noisy = np.array(sub), np.array(noisy)
        cv_sub = np.std(sub, 0) / (np.abs(np.mean(sub, 0)) + 1e-12)
        sign_flip = np.mean(np.sign(sub) != np.sign(base.theta), 0)
        cv_noise = np.std(noisy, 0) / (np.abs(np.mean(noisy, 0)) + 1e-12)
        stable = bool(np.all(cv_sub < 0.25) and np.all(sign_flip < 0.05))
        result.metrics.update(parameters=dict(zip(base.params, base.theta.tolist(), strict=True)),
                              subsample_cv=dict(zip(base.params, cv_sub.tolist(), strict=True)),
                              noise_cv=dict(zip(base.params, cv_noise.tolist(), strict=True)),
                              sign_flip_rate=dict(zip(base.params, sign_flip.tolist(), strict=True)))
        result.claims.append(ScientificClaim(
            statement=f"Parameters of {target} = {expr} are {'stable' if stable else 'NOT stable'} under 70% subsampling and {noise:.0%} added noise.",
            claim_type=ClaimType.VALIDATION, epistemic_status=EpistemicStatus.MODEL_SUPPORTED if stable else EpistemicStatus.UNRESOLVED,
            variables=[target, *feats], expression=expr,
            assumptions=["subsamples are representative", "added Gaussian noise mimics measurement error"],
            supporting_evidence=[Evidence(kind="robustness", supports=stable, description=f"subsample CV={dict(zip(base.params, np.round(cv_sub, 3).tolist(), strict=True))}")],
            uncertainty=[UncertaintyEstimate(quantity=f"parameter {p}", kind=UncertaintyKind.PARAMETER, value=float(base.theta[k]),
                                             lower=float(np.quantile(sub[:, k], 0.025)), upper=float(np.quantile(sub[:, k], 0.975)), level=0.95,
                                             method=f"{n_res} subsamples (70%, without replacement), percentile interval",
                                             interpretation="sensitivity to which observations were included; not a confidence interval")
                         for k, p in enumerate(base.params)],
            limitations=["subsampling intervals are wider than bootstrap CIs by design (smaller n)"],
        ))
        result.summary = result.claims[0].statement

    # ------------------------------------------------------------------ claim audit
    def _algo_claim_audit(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        pairs = source_claims(request, ctx)
        if not pairs:
            raise InputValidationError("claim_audit needs configuration.claims or configuration.source_run_ids")
        runs = {r["id"]: r for r in source_runs(request, ctx)}
        findings: list[dict[str, Any]] = []
        n_claims_per_run: dict[str | None, int] = {}
        for rid, _ in pairs:
            n_claims_per_run[rid] = n_claims_per_run.get(rid, 0) + 1
        for rid, c in pairs:
            issues = []
            if not c.assumptions and c.claim_type != ClaimType.NULL_RESULT:
                issues.append(("missing_assumptions", "claim lists no assumptions"))
            if c.claim_type != ClaimType.CAUSAL and CAUSAL_WORDS.search(c.statement):
                issues.append(("unjustified_causal_language", "causal wording in a non-causal claim"))
            if c.claim_type == ClaimType.CAUSAL and c.epistemic_status.value not in ("causally_supported_under_assumptions", "proposed", "unresolved"):
                issues.append(("causal_overclaim", f"causal claim with status {c.epistemic_status.value}"))
            if c.claim_type not in (ClaimType.NULL_RESULT, ClaimType.HYPOTHESIS) and not c.supporting_evidence:
                issues.append(("no_evidence", "no supporting evidence attached"))
            kinds = {e.kind for e in c.supporting_evidence}
            if c.claim_type in (ClaimType.EQUATION, ClaimType.DIFFERENTIAL_EQUATION, ClaimType.PREDICTIVE) and not kinds & {
                    "held_out_validation", "held_out_integration", "out_of_distribution", "extrapolation"}:
                issues.append(("no_held_out_evidence", "equation/prediction without held-out evidence"))
            if c.claim_type == ClaimType.STATISTICAL_ASSOCIATION and n_claims_per_run.get(rid, 0) > 5 and not any(
                    "fdr" in (e.description.lower()) or "benjamini" in e.description.lower() or "corrected" in e.description.lower()
                    for e in c.supporting_evidence):
                issues.append(("multiple_comparisons", f"{n_claims_per_run[rid]} claims from one run without visible FDR correction"))
            if c.epistemic_status in (EpistemicStatus.INDEPENDENTLY_VALIDATED, EpistemicStatus.REPRODUCED) and rid and runs.get(rid):
                issues.append(("self_validation", "validated/reproduced status assigned within the discovery run (circular validation)"))
            if rid and runs.get(rid):
                shape = ((runs[rid].get("result") or {}).get("provenance") or {}).get("dataset_shape") or [0]
                if shape and shape[0] and shape[0] < 30:
                    issues.append(("small_sample", f"only {shape[0]} rows"))
            if c.contradictory_evidence and c.epistemic_status in (EpistemicStatus.MODEL_SUPPORTED, EpistemicStatus.STATISTICALLY_SUPPORTED):
                issues.append(("unaddressed_contradiction", f"{len(c.contradictory_evidence)} contradictory evidence items"))
            findings.append({"claim_id": c.id, "run_id": rid, "statement": c.statement[:200], "issues": [{"code": a, "detail": b} for a, b in issues]})
        n_issues = sum(len(f["issues"]) for f in findings)
        result.metrics.update(n_claims=len(findings), n_issues=n_issues, findings=findings)
        result.safeguards = [{"claim_id": f["claim_id"], **i} for f in findings for i in f["issues"]]
        for f in findings:
            ok = not f["issues"]
            result.claims.append(ScientificClaim(
                statement=f"Audit of claim {f['claim_id']}: " + ("no safeguard triggered." if ok else "; ".join(i["code"] for i in f["issues"])),
                claim_type=ClaimType.VALIDATION, epistemic_status=EpistemicStatus.OBSERVED,
                assumptions=["rule-based audit; absence of findings is not proof of correctness"],
                data=f,
            ))
        result.summary = f"Audited {len(findings)} claims; {n_issues} safeguard findings."

    # ------------------------------------------------------------------ reproducibility
    def _algo_reproducibility(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        p = platform_of(ctx)
        runs = source_runs(request, ctx)
        if p is None or not runs:
            raise InputValidationError("reproducibility needs the platform and configuration.source_run_ids")
        from usde.core.contracts import DiscoveryRequest as Req

        rows = []
        for i, r in enumerate(runs):
            ctx.report(i / len(runs), f"re-running {r['id']}")
            req = Req.model_validate(r["request"])
            module = p.registry.get(r["module_id"])
            new = module.run(req, p.make_context(f"{ctx.run_id}_rep{i}", ctx.cancel))
            old = r.get("result") or {}
            same_status = new.status.value == old.get("status")
            old_st = sorted(c["statement"] for c in old.get("claims", []))
            new_st = sorted(c.statement for c in new.claims)
            same_claims = old_st == new_st
            same_data = (old.get("provenance") or {}).get("dataset_content_sha256") == new.provenance.get("dataset_content_sha256")
            rows.append({"run_id": r["id"], "module": r["module_id"], "same_status": same_status, "same_claims": same_claims,
                         "same_dataset_hash": same_data, "old_source_version": (old.get("provenance") or {}).get("source_version"),
                         "new_source_version": new.provenance.get("source_version")})
        result.metrics["reproductions"] = rows
        for row in rows:
            ok = row["same_status"] and row["same_claims"] and row["same_dataset_hash"]
            result.claims.append(ScientificClaim(
                statement=f"Run {row['run_id']} ({row['module']}) {'reproduced exactly' if ok else 'did NOT reproduce'} on re-execution.",
                claim_type=ClaimType.VALIDATION, epistemic_status=EpistemicStatus.REPRODUCED if ok else EpistemicStatus.CONTRADICTED,
                assumptions=["same code version and dependency versions (recorded in provenance)", "deterministic seeds"],
                supporting_evidence=[Evidence(kind="re_execution", supports=ok, description=str(row), source_run_id=row["run_id"])],
                limitations=["computational reproducibility only, not independent scientific replication"],
                data=row,
            ))
        result.summary = f"{sum(r['same_claims'] and r['same_status'] for r in rows)}/{len(rows)} runs reproduced exactly."
