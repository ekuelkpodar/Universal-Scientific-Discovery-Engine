"""Module 22: Counterfactual Inference Engine.

Algorithms
----------
``scm_counterfactual``  Fits an additive-noise structural causal model (linear by default, polynomial
                        degree 2-3 optional) to a user-declared DAG and answers
                        * interventional queries E[Y | do(X = x)] (noise distribution taken as the
                          empirical residuals), and
                        * unit-level counterfactuals by abduction-action-prediction (Pearl 2009, ch. 7):
                          recover each unit's noise, set X := x, recompute descendants.
                        Uncertainty by nonparametric bootstrap of the whole fit. Residual-independence checks
                        between non-adjacent nodes flag a misspecified graph or latent confounding.
``backdoor_ate``        Average treatment effect of a treatment on an outcome by regression adjustment
                        (g-computation) over a back-door admissible set derived from the DAG (the treatment's
                        parents by default, or a user set verified with the back-door criterion by
                        d-separation). Bootstrap CI, comparison with the unadjusted estimate, and sensitivity to
                        unobserved confounding: the Cinelli-Hazlett robustness value, an E-value for the
                        standardised effect (VanderWeele & Ding 2017 approximation) and a bias-strength sweep.

Identifiability
---------------
Queries are refused (INCONCLUSIVE with an explanation) when the declared graph contains undirected or
bidirected edges or declared latent confounders: the simple adjustment and abduction used here are
then not justified (front-door or instrumental designs are not implemented).

Assumptions and limitations
---------------------------
The DAG is assumed correct and causally sufficient; structural equations are additive-noise with the
chosen functional form; units are i.i.d. Unit-level counterfactuals additionally depend on the
additive-noise assumption (cross-world assumptions are untestable).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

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
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.validation.metrics import benjamini_hochberg

from ._scm import DeclaredGraph, fit_scm, parse_graph, residual_independence_checks
from ._stats import ols


def backdoor_valid(g: nx.DiGraph, treatment: str, outcome: str, Z: list[str]) -> tuple[bool, str]:
    """Pearl's back-door criterion: Z has no descendant of T and blocks every back-door path T <- ... Y."""
    desc = nx.descendants(g, treatment)
    bad = [z for z in Z if z in desc]
    if bad:
        return False, f"{bad} are descendants of {treatment}"
    h = g.copy()
    h.remove_edges_from(list(g.out_edges(treatment)))
    if nx.is_d_separator(h, {treatment}, {outcome}, set(Z)):
        return True, "back-door criterion satisfied"
    return False, f"{Z} does not block all back-door paths from {treatment} to {outcome}"


def refuse(result: DiscoveryResult, graph: DeclaredGraph, what: str) -> bool:
    probs = graph.identifiability_problems()
    if not probs:
        return False
    result.status = RunStatus.INCONCLUSIVE
    result.summary = f"{what} not identifiable from the declared graph with the methods implemented here."
    result.metrics["identifiability_problems"] = probs
    result.warnings.extend(probs)
    result.claims.append(ScientificClaim(
        statement=f"The requested {what} is not identified: " + "; ".join(probs) + ".",
        claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=graph.nodes,
        assumptions=["identification requires a fully oriented DAG without latent confounding for the adjustment used here"],
        limitations=["front-door, instrumental-variable and do-calculus identification are not implemented",
                     "partial identification (bounds) could still be informative"],
        data={"identifiability_problems": probs}))
    return True


def _to_float_dict(d: Any, name: str) -> dict[str, float]:
    if not isinstance(d, dict) or not d:
        raise InputValidationError(f"configuration {name!r} must be a non-empty mapping variable -> value")
    try:
        return {str(k): float(v) for k, v in d.items()}
    except (TypeError, ValueError):
        raise InputValidationError(f"values in {name!r} must be numbers") from None


SCM_ASSUMPTIONS = ["the declared DAG is correct and causally sufficient (no unmeasured confounders)",
                   "additive-noise structural equations with the chosen functional form",
                   "independent noise terms and i.i.d. units", "the intervention is a hard do() on the variable (no side effects)"]


class CounterfactualInference(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="counterfactual_inference",
        number=22,
        name="Counterfactual Inference Engine",
        category="causal_and_mechanistic",
        description="Interventional and unit-level counterfactual queries in a fitted structural causal model of a declared DAG, "
                    "and back-door adjusted average treatment effects with sensitivity analysis to unobserved confounding.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular"],
        algorithms=[
            algo("scm_counterfactual", "SCM interventions and counterfactuals", "Additive-noise SCM fit, do-queries and "
                 "abduction-action-prediction counterfactuals with bootstrap uncertainty.",
                 references=["Pearl (2009) Causality, 2nd ed., ch. 7", "Peters, Janzing & Schölkopf (2017) Elements of Causal Inference"],
                 parameters={"dag": {"type": "dict", "description": "{child: [parents]}"}, "edges": {"type": "list"},
                             "do": {"type": "dict", "description": "{variable: value}"},
                             "units": {"type": "list[int]", "description": "row positions for unit-level counterfactuals (default first 5)"},
                             "degree": {"type": "int", "default": 1}, "n_bootstrap": {"type": "int", "default": 200}},
                 limitations=["requires a fully specified DAG", "unit-level counterfactuals rely on additive noise"]),
            algo("backdoor_ate", "Back-door adjusted ATE", "Regression adjustment over a back-door admissible set with bootstrap "
                 "CI, robustness value, E-value and a confounding bias sweep.",
                 references=["Pearl (1993) Statistical Science 8:266", "Cinelli & Hazlett (2020) JRSS-B 82:39",
                             "VanderWeele & Ding (2017) Ann. Intern. Med. 167:268"],
                 parameters={"treatment": {"type": "str"}, "adjustment_set": {"type": "list[str]", "default": "parents of treatment"},
                             "n_bootstrap": {"type": "int", "default": 300}},
                 limitations=["linear outcome model (with treatment-covariate interactions for binary treatments)"]),
        ],
        input_schema={"target_variables": "outcome column(s)", "configuration": "dag/edges, do, units, treatment"},
        output_claim_types=[ClaimType.CAUSAL, ClaimType.COUNTERFACTUAL, ClaimType.NULL_RESULT],
        validation_methodology="recovery of known interventional means, counterfactuals and ATEs from simulated linear SCMs; "
                               "refusal on non-identified graphs; confounded naive estimates differ from adjusted ones",
        limitations=["results are only as valid as the declared DAG", "no latent-variable identification strategies"],
        references=["Pearl, Glymour & Jewell (2016) Causal Inference in Statistics: A Primer, Wiley"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["counterfactual_vs_factual", "sensitivity_contour"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        parse_graph(request.configuration)

    # ------------------------------------------------------------------ SCM queries
    def _algo_scm_counterfactual(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        graph = parse_graph(request.configuration)
        do = _to_float_dict(request.configuration.get("do"), "do")
        for v in do:
            if v not in graph.nodes:
                raise InputValidationError(f"intervention variable {v!r} is not in the graph")
        targets = request.target_variables or [v for v in graph.nodes if v not in do]
        for t in targets:
            if t not in graph.nodes:
                raise InputValidationError(f"target {t!r} is not in the graph")
        if refuse(result, graph, "interventional/counterfactual query"):
            return
        degree = config_get(request, "degree", 1, lo=1, hi=3)
        scm = fit_scm(frame, graph, degree)
        n = len(scm.data)
        units_cfg = request.configuration.get("units", list(range(min(5, n))))
        if not isinstance(units_cfg, list) or not all(isinstance(u, int) and 0 <= u < n for u in units_cfg):
            raise InputValidationError(f"'units' must be a list of row positions in [0, {n})")
        dg = graph.digraph()
        affected = set().union(*[nx.descendants(dg, v) for v in do])
        obs_mean = {v: float(scm.data[v].mean()) for v in graph.nodes}
        int_mean = scm.interventional_mean(do)
        rows = scm.data.iloc[units_cfg]
        cf = scm.counterfactual(rows, do)
        # bootstrap
        n_boot = config_get(request, "n_bootstrap", 200, lo=0, hi=5000)
        rng = np.random.default_rng(request.random_seed)
        boot_int, boot_cf = [], []
        for b in range(n_boot):
            if b % 20 == 0:
                ctx.report(0.2 + 0.7 * b / max(n_boot, 1), "bootstrap")
            idx = rng.integers(0, n, n)
            try:
                s = fit_scm(scm.data.iloc[idx].reset_index(drop=True), graph, degree)
            except InputValidationError:
                continue
            boot_int.append([s.interventional_mean(do)[t] for t in targets])
            c = s.counterfactual(rows, do)
            boot_cf.append([[c[t][k] for t in targets] for k in range(len(units_cfg))])
        bi = np.asarray(boot_int) if boot_int else None
        bc = np.asarray(boot_cf) if boot_cf else None
        # model checks
        checks = residual_independence_checks(scm, graph)
        if checks:
            rej, q = benjamini_hochberg([c["p_value"] for c in checks], 0.05)
            for c, s_, qq in zip(checks, rej, q, strict=True):
                c["q_value"], c["violation"] = float(qq), bool(s_ and abs(c["residual_r"]) > 0.1)
        violations = [c for c in checks if c.get("violation")]
        eq_summary = {v: {"parents": e.parents, "r2": e.r2, "coefficients": e.linear_coefs() or e.coef.tolist(),
                          "residual_sd": float(np.std(e.resid))} for v, e in scm.equations.items()}
        result.metrics.update(n_samples=n, do=do, targets=targets, structural_equations=eq_summary, observational_means=obs_mean,
                              interventional_means={t: int_mean[t] for t in targets}, residual_checks=checks,
                              topological_order=scm.order, n_bootstrap_successful=0 if bi is None else len(bi))
        if violations:
            result.warnings.append(f"residuals of non-adjacent nodes are correlated ({[(c['a'], c['b']) for c in violations]}): "
                                   "the DAG may miss an edge or a latent confounder")
        result.warnings.append("results assume the declared DAG is correct; unmeasured confounding would bias all estimates")
        dvals = list(do.values())
        if any(v < scm.data[k].min() or v > scm.data[k].max() for k, v in zip(do, dvals, strict=True)):
            result.warnings.append("an intervention value lies outside the observed range of the variable: extrapolation")
        contra = [Evidence(kind="model_check", supports=False, description=f"residual correlation {c['residual_r']:.3f} between "
                           f"{c['a']} and {c['b']} (q={c['q_value']:.2e})", statistic=c) for c in violations]
        status = EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS if not violations else EpistemicStatus.PROPOSED
        do_txt = ", ".join(f"{k}={v:g}" for k, v in do.items())
        for k, t in enumerate(targets):
            unc = []
            if bi is not None and len(bi) >= 10:
                lo, hi = np.quantile(bi[:, k], [0.025, 0.975])
                unc.append(UncertaintyEstimate(quantity=f"E[{t} | do({do_txt})]", kind=UncertaintyKind.PARAMETER, value=int_mean[t],
                                               lower=float(lo), upper=float(hi), level=0.95,
                                               method=f"nonparametric bootstrap of the SCM fit ({len(bi)} resamples)",
                                               interpretation="sampling uncertainty given the DAG and functional form; excludes graph uncertainty"))
            effect = int_mean[t] - obs_mean[t]
            if t not in affected:
                note = f"{t} is not a descendant of the intervened variables; the intervention cannot change it"
            else:
                note = f"change vs observational mean: {effect:+.4g}"
            result.claims.append(ScientificClaim(
                statement=f"E[{t} | do({do_txt})] = {int_mean[t]:.4g} (observational mean {obs_mean[t]:.4g}; {note}).",
                claim_type=ClaimType.CAUSAL, epistemic_status=status, variables=[t, *do], assumptions=SCM_ASSUMPTIONS,
                supporting_evidence=[Evidence(kind="model_fit", description="structural equation R²: " + ", ".join(
                    f"{v}={e.r2:.3f}" for v, e in scm.equations.items() if e.parents), statistic={"r2": {v: e.r2 for v, e in scm.equations.items()}})],
                contradictory_evidence=contra,
                limitations=["valid only if the DAG is correct", "extrapolation beyond observed ranges is unverified"],
                falsification_criteria=[f"a randomized experiment setting {do_txt} yields a mean of {t} outside the interval"],
                uncertainty=unc, data={"target": t, "do": do, "interventional_mean": int_mean[t], "observational_mean": obs_mean[t],
                                       "effect_vs_observational": effect}))
        unit_rows = []
        for u_i, u in enumerate(units_cfg):
            for k, t in enumerate(targets):
                fact = float(rows[t].iloc[u_i])
                cfv = float(cf[t][u_i])
                rec = {"unit": u, "target": t, "factual": fact, "counterfactual": cfv, "difference": cfv - fact}
                if bc is not None and len(bc) >= 10:
                    rec["ci95"] = [float(np.quantile(bc[:, u_i, k], 0.025)), float(np.quantile(bc[:, u_i, k], 0.975))]
                unit_rows.append(rec)
        result.metrics["unit_counterfactuals"] = unit_rows
        for rec in unit_rows[:50]:
            unc = []
            if "ci95" in rec:
                unc.append(UncertaintyEstimate(quantity=f"{rec['target']} of unit {rec['unit']} under do({do_txt})",
                                               kind=UncertaintyKind.PARAMETER, value=rec["counterfactual"], lower=rec["ci95"][0],
                                               upper=rec["ci95"][1], level=0.95,
                                               method="bootstrap over the SCM fit with abduction repeated per resample",
                                               interpretation="parameter uncertainty only; cross-world assumptions are untestable"))
            result.claims.append(ScientificClaim(
                statement=f"Unit {rec['unit']}: had {do_txt}, {rec['target']} would have been {rec['counterfactual']:.4g} "
                          f"instead of {rec['factual']:.4g} (difference {rec['difference']:+.4g}).",
                claim_type=ClaimType.COUNTERFACTUAL,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if not violations else EpistemicStatus.PROPOSED,
                variables=[rec["target"], *do], assumptions=[*SCM_ASSUMPTIONS, "unit noise recovered exactly by abduction (additive noise)"],
                contradictory_evidence=contra,
                limitations=["unit-level counterfactuals cannot be verified experimentally", "depend on the structural functional form"],
                falsification_criteria=["structural equations fail out-of-sample prediction for this unit's covariate profile"],
                uncertainty=unc, data=rec))
        result.visualizations.append({"type": "scatter", "title": f"Factual vs counterfactual ({targets[0]})",
                                      "x": [r["factual"] for r in unit_rows if r["target"] == targets[0]],
                                      "y": [r["counterfactual"] for r in unit_rows if r["target"] == targets[0]],
                                      "x_label": "factual", "y_label": f"counterfactual under do({do_txt})"})
        result.visualizations.append({"type": "network", "title": "Declared DAG", "nodes": [{"id": v} for v in graph.nodes],
                                      "edges": [{"source": p, "target": c, "directed": True} for c, ps in graph.parents.items() for p in ps]})
        result.summary = "; ".join(f"E[{t}|do({do_txt})]={int_mean[t]:.4g}" for t in targets) + f"; {len(unit_rows)} unit counterfactuals."

    # ------------------------------------------------------------------ back-door ATE
    def _algo_backdoor_ate(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        graph = parse_graph(request.configuration)
        treat = request.configuration.get("treatment") or (request.feature_variables[0] if request.feature_variables else None)
        if not treat or len(request.target_variables) != 1:
            raise InputValidationError("backdoor_ate needs configuration 'treatment' and exactly one target (outcome) variable")
        outcome = request.target_variables[0]
        for v in (treat, outcome):
            if v not in graph.nodes:
                raise InputValidationError(f"{v!r} is not in the declared graph")
        if refuse(result, graph, "average treatment effect"):
            return
        dg = graph.digraph()
        if outcome not in nx.descendants(dg, treat):
            result.warnings.append(f"{outcome} is not a descendant of {treat} in the declared DAG: the causal effect is zero by assumption")
        Z = request.configuration.get("adjustment_set")
        if Z is None:
            Z = list(graph.parents.get(treat, []))
            Z_source = "parents of the treatment"
        else:
            Z = [str(z) for z in Z]
            Z_source = "user-supplied"
        valid, why = backdoor_valid(dg, treat, outcome, Z)
        if not valid:
            raise InputValidationError(f"adjustment set invalid: {why}")
        cols = list(dict.fromkeys([treat, outcome, *Z]))
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise InputValidationError(f"columns {missing} not in dataset")
        data = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(data)
        if n < 20:
            raise InputValidationError(f"need at least 20 complete rows, have {n}")
        t = data[treat].to_numpy(float)
        y = data[outcome].to_numpy(float)
        Zm = data[Z].to_numpy(float) if Z else np.zeros((n, 0))
        binary = set(np.unique(t)) <= {0.0, 1.0}

        def estimate(idx: np.ndarray) -> float:
            tt, yy, zz = t[idx], y[idx], Zm[idx]
            if binary:
                zc = zz - zz.mean(axis=0)
                D = np.column_stack([np.ones(len(idx)), tt, zc, tt[:, None] * zc])
                coef = np.linalg.lstsq(D, yy, rcond=None)[0]
                return float(coef[1])  # with centred covariates and interactions = g-computation ATE
            D = np.column_stack([np.ones(len(idx)), tt, zz])
            return float(np.linalg.lstsq(D, yy, rcond=None)[0][1])

        all_idx = np.arange(n)
        ate = estimate(all_idx)
        naive = float(np.linalg.lstsq(np.column_stack([np.ones(n), t]), y, rcond=None)[0][1])
        n_boot = config_get(request, "n_bootstrap", 300, lo=0, hi=5000)
        rng = np.random.default_rng(request.random_seed)
        draws = []
        for b in range(n_boot):
            if b % 50 == 0:
                ctx.report(0.1 + 0.8 * b / max(n_boot, 1), "bootstrap")
            draws.append(estimate(rng.integers(0, n, n)))
        lo, hi = (np.quantile(draws, [0.025, 0.975]) if draws else (np.nan, np.nan))
        # sensitivity: Cinelli & Hazlett robustness value from the outcome regression t-statistic
        fit = ols(np.column_stack([np.ones(n), t, Zm]), y)
        t_stat = float(fit.coef[1] / fit.se[1]) if fit.se[1] > 0 else float("inf")
        f2 = t_stat ** 2 / fit.dof
        f = np.sqrt(f2)
        rv = float(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2))
        partial_r2_t = float(t_stat ** 2 / (t_stat ** 2 + fit.dof))
        # E-value for a standardised mean difference d (VanderWeele & Ding 2017): RR ≈ exp(0.91 d)
        sd_y = float(np.std(y, ddof=1))
        unit = 1.0 if binary else float(np.std(t, ddof=1))
        d_std = abs(ate) * unit / sd_y if sd_y > 0 else 0.0
        rr = float(np.exp(0.91 * d_std))
        e_value = float(rr + np.sqrt(rr * (rr - 1)))
        # bias sweep: omitted-variable bias = gamma (U -> Y per sd of U) * delta (difference in U per unit of T)
        grid = np.linspace(0, 1, 11)
        sweep = [{"gamma_sd_y": float(gm), "delta_sd_u": float(dl), "adjusted_ate": float(ate - np.sign(ate) * gm * sd_y * dl / unit)}
                 for gm in grid for dl in grid]
        explain_away = [s for s in sweep if np.sign(s["adjusted_ate"]) != np.sign(ate) or s["adjusted_ate"] == 0]
        min_strength = min((s["gamma_sd_y"] * s["delta_sd_u"] for s in explain_away), default=None)
        result.metrics.update(n_samples=n, treatment=treat, outcome=outcome, adjustment_set=Z, adjustment_set_source=Z_source,
                              backdoor_check=why, binary_treatment=binary, ate=ate, ate_ci95=[float(lo), float(hi)],
                              naive_unadjusted_estimate=naive, confounding_bias_estimate=naive - ate, t_statistic=t_stat,
                              partial_r2_treatment=partial_r2_t, robustness_value=rv, e_value=e_value,
                              standardized_effect=d_std, bias_sweep=sweep,
                              min_confounding_product_to_explain_away=min_strength)
        result.visualizations.append({"type": "heatmap", "title": "Adjusted ATE under hypothetical unobserved confounding",
                                      "x": [float(g) for g in grid], "y": [float(g) for g in grid],
                                      "z": [[s["adjusted_ate"] for s in sweep if s["gamma_sd_y"] == gm] for gm in grid],
                                      "x_label": "imbalance of U per unit treatment (sd of U)", "y_label": "effect of U on outcome (sd of Y)"})
        result.visualizations.append({"type": "bar", "title": "Adjusted vs unadjusted effect", "x": ["adjusted (back-door)", "unadjusted"],
                                      "y": [ate, naive], "x_label": "estimator", "y_label": f"effect of {treat} on {outcome}"})
        result.warnings.append("the estimate is unbiased only if the declared DAG is correct and the adjustment set has no unmeasured gaps")
        if abs(naive - ate) > 0.1 * max(abs(ate), 1e-12):
            result.warnings.append(f"unadjusted estimate ({naive:.4g}) differs from the adjusted one ({ate:.4g}): confounding by {Z}")
        excludes_zero = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
        sens_ev = Evidence(kind="sensitivity_analysis", supports=rv > 0.1,
                           description=f"robustness value RV = {rv:.3f}: an unobserved confounder explaining ≥{rv:.1%} of the residual "
                                       f"variance of both treatment and outcome would reduce the estimate to zero; E-value = {e_value:.2f}",
                           statistic={"robustness_value": rv, "e_value": e_value, "partial_r2_treatment": partial_r2_t})
        unit_txt = "switching treatment from 0 to 1" if binary else f"a one-unit increase in {treat}"
        claim = ScientificClaim(
            statement=f"Average causal effect of {unit_txt} on {outcome}: {ate:.4g} (95% CI [{lo:.4g}, {hi:.4g}]), adjusting for "
                      f"{Z or 'nothing (no back-door paths)'}; unadjusted estimate {naive:.4g}.",
            claim_type=ClaimType.CAUSAL,
            epistemic_status=EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS if excludes_zero else EpistemicStatus.UNRESOLVED,
            variables=[treat, outcome, *Z],
            assumptions=["the declared DAG is correct; no unmeasured confounding beyond what the sensitivity analysis explores",
                         f"conditional exchangeability given {Z} (back-door criterion, verified by d-separation on the DAG)",
                         "positivity / overlap of treatment across covariate values", "consistency and no interference (SUTVA)",
                         "linear outcome model" + (" with treatment-covariate interactions" if binary else "")],
            supporting_evidence=[Evidence(kind="statistical_test", supports=excludes_zero,
                                          description=f"bootstrap 95% CI [{lo:.4g}, {hi:.4g}], t = {t_stat:.2f}",
                                          statistic={"ate": ate, "t": t_stat}), sens_ev] if excludes_zero else [sens_ev],
            contradictory_evidence=[] if excludes_zero else [Evidence(kind="statistical_test", supports=False,
                                                                      description="95% CI includes zero", statistic={"ci95": [float(lo), float(hi)]})],
            limitations=["identification rests on the declared graph", "effect assumed homogeneous (non-binary treatment) and linear"],
            alternatives=[f"confounding by an unmeasured variable of strength ≥ RV = {rv:.2f}"],
            falsification_criteria=[f"a randomized experiment on {treat} gives an effect outside [{lo:.3g}, {hi:.3g}]"],
            uncertainty=[UncertaintyEstimate(quantity=f"ATE of {treat} on {outcome}", kind=UncertaintyKind.SAMPLING, value=ate,
                                             lower=float(lo), upper=float(hi), level=0.95,
                                             method=f"nonparametric bootstrap of the adjusted regression ({len(draws)} resamples)",
                                             interpretation="sampling uncertainty only; excludes bias from unmeasured confounding"),
                         UncertaintyEstimate(quantity="robustness to unobserved confounding", kind=UncertaintyKind.CAUSAL, value=rv,
                                             method="Cinelli & Hazlett (2020) robustness value RV_q=1 from the outcome-regression t-statistic",
                                             interpretation="minimum partial R² of a confounder with treatment and outcome needed to explain the effect away")],
            data={k: result.metrics[k] for k in ("ate", "ate_ci95", "naive_unadjusted_estimate", "adjustment_set", "robustness_value",
                                                 "e_value", "min_confounding_product_to_explain_away")})
        result.claims.append(claim)
        if not excludes_zero:
            result.status = RunStatus.INCONCLUSIVE
        result.summary = f"ATE({treat}→{outcome}) = {ate:.4g} [{lo:.4g}, {hi:.4g}] adjusted for {Z}; unadjusted {naive:.4g}; RV = {rv:.3f}."
