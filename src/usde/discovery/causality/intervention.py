"""Module 23: Intervention Discovery Engine.

Algorithms
----------
``scm_intervention_search``  Fits an additive-noise SCM (as in module 22) to a declared DAG and searches
                             hard interventions do(X = x) on candidate variables (ancestors of the target by
                             default) within bounds and costs to move the target's interventional mean toward a
                             goal (a value, or increase/decrease). Single-variable optima by bounded scalar
                             optimisation; a joint multi-variable optimum under a budget by SLSQP. Candidates are
                             ranked by effect per unit cost and by robustness: the fraction of bootstrap refits of
                             the SCM under which the recommendation still meets the goal. With several
                             ``objectives`` it returns the Pareto front over objectives and cost.
``ode_intervention_search``  For an ODE model given in the configuration (safe expressions for each state's
                             derivative, parameter values and uncertainties), optimises control parameters within
                             bounds (L-BFGS-B) so a target state reaches a goal at the final time or on average,
                             with robustness under parameter perturbations. EXPERIMENTAL.

Safety
------
Every recommendation is a computational suggestion derived from a model. ``requires_human_approval`` is
set, and every claim states that human expert review is required before any real-world action. Claims
are at most ``MODEL_SUPPORTED``.

Assumptions and limitations
---------------------------
The DAG / ODE model is assumed correct, interventions are assumed to act exactly as hard do() operations or
parameter changes without side effects, and predictions outside the observed range are extrapolations.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from scipy import optimize
from scipy.integrate import solve_ivp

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
from usde.expressions.safe import parse_expression, to_callable
from usde.validation.metrics import pareto_front

from ._scm import FittedSCM, fit_scm, parse_graph

HUMAN_REVIEW = ("This is a computational recommendation from a model; it requires review by qualified humans "
                "before any real-world action.")


def _goal(cfg: dict[str, Any], key_value: str = "target_value") -> tuple[str, float | None]:
    if cfg.get(key_value) is not None:
        try:
            return "value", float(cfg[key_value])
        except (TypeError, ValueError):
            raise InputValidationError(f"{key_value} must be a number") from None
    d = str(cfg.get("direction", cfg.get("goal", "increase"))).lower()
    if d not in ("increase", "decrease", "maximize", "minimize"):
        raise InputValidationError("goal must be 'increase'/'decrease' or a numeric target_value")
    return ("increase" if d in ("increase", "maximize") else "decrease"), None


def _loss(mode: str, goal: float | None, value: float) -> float:
    """Smaller is better."""
    if mode == "value":
        return abs(value - float(goal))
    return -value if mode == "increase" else value


class InterventionDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="intervention_discovery",
        number=23,
        name="Intervention Discovery Engine",
        category="causal_and_mechanistic",
        description="Searches for interventions (which variable, what magnitude, at what cost) that move a target toward a goal "
                    "in a fitted structural causal model or an ODE model, ranked by effect, cost and robustness. Outputs are "
                    "computational recommendations that require human review.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "model"],
        algorithms=[
            algo("scm_intervention_search", "SCM intervention search", "Bounded/cost-aware optimisation of do()-interventions in a "
                 "fitted additive-noise SCM with bootstrap robustness and multi-objective Pareto ranking.",
                 references=["Pearl (2009) Causality, 2nd ed.", "Nocedal & Wright (2006) Numerical Optimization, 2nd ed."],
                 parameters={"dag": {"type": "dict"}, "edges": {"type": "list"},
                             "target_value": {"type": "float", "description": "goal value of the target mean"},
                             "direction": {"type": "str", "default": "increase"},
                             "interventions": {"type": "dict", "description": "{var: {min, max, cost_per_unit, fixed_cost}}"},
                             "budget": {"type": "float", "default": None},
                             "objectives": {"type": "list", "description": "[{variable, direction|target_value}] for Pareto search"},
                             "n_bootstrap": {"type": "int", "default": 100}, "tolerance": {"type": "float", "default": None}},
                 limitations=["model-based; validity depends on the declared DAG", "hard interventions only"]),
            algo("ode_intervention_search", "ODE control-parameter search", "Bounded optimisation of control parameters of a "
                 "configured ODE model with parameter-uncertainty robustness.", ModuleStatus.EXPERIMENTAL,
                 references=["Hairer, Nørsett & Wanner (1993) Solving Ordinary Differential Equations I"],
                 parameters={"ode": {"type": "dict", "description": "{state: rhs expression}"}, "parameters": {"type": "dict"},
                             "parameter_sd": {"type": "dict"}, "initial_state": {"type": "dict"}, "t_end": {"type": "float"},
                             "controls": {"type": "dict", "description": "{param: {min, max, cost_per_unit}}"},
                             "target": {"type": "str"}, "target_value": {"type": "float"}, "aggregate": {"type": "str", "default": "final"}},
                 limitations=["local optimisation", "model supplied by the user is assumed correct"]),
        ],
        input_schema={"target_variables": "variable to move", "configuration": "graph or ODE model, goal, candidate interventions"},
        output_claim_types=[ClaimType.INTERVENTION, ClaimType.NULL_RESULT],
        validation_methodology="recovery of the analytically optimal intervention in known linear SCMs and ODEs; robustness by "
                               "bootstrap refits / parameter perturbation",
        limitations=["recommendations are model outputs, not validated actions", "no modelling of side effects, ethics or feasibility"],
        references=["Pearl, Glymour & Jewell (2016) Causal Inference in Statistics: A Primer"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["effect_vs_cost", "pareto_front"],
        requires_human_approval=True,
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if request.algorithm in (None, "scm_intervention_search"):
            parse_graph(request.configuration)

    # ------------------------------------------------------------------ SCM
    def _candidates(self, request, scm: FittedSCM, graph, target: str) -> dict[str, dict[str, float]]:
        cfg = request.configuration.get("interventions")
        dg = graph.digraph()
        anc = nx.ancestors(dg, target)
        out = {}
        if cfg is None:
            cfg = {v: {} for v in scm.order if v in anc}
        if not isinstance(cfg, dict) or not cfg:
            raise InputValidationError("'interventions' must map candidate variables to {min, max, cost_per_unit, fixed_cost}")
        for v, spec in cfg.items():
            if v not in scm.order:
                raise InputValidationError(f"intervention variable {v!r} is not in the graph")
            if v == target:
                raise InputValidationError("the target itself cannot be an intervention variable")
            spec = spec or {}
            col = scm.data[v]
            try:
                lo = float(spec.get("min", col.min()))
                hi = float(spec.get("max", col.max()))
                cost = float(spec.get("cost_per_unit", 1.0))
                fixed = float(spec.get("fixed_cost", 0.0))
            except (TypeError, ValueError):
                raise InputValidationError(f"bad specification for intervention {v!r}") from None
            if hi <= lo or cost < 0 or fixed < 0:
                raise InputValidationError(f"intervention {v!r}: need max > min and non-negative costs")
            out[v] = {"min": lo, "max": hi, "cost_per_unit": cost, "fixed_cost": fixed, "baseline": float(col.mean()),
                      "is_ancestor": v in anc}
        return out

    @staticmethod
    def _cost(spec: dict[str, float], x: float) -> float:
        return spec["fixed_cost"] + spec["cost_per_unit"] * abs(x - spec["baseline"])

    def _algo_scm_intervention_search(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cfg = request.configuration
        graph = parse_graph(cfg)
        if len(request.target_variables) != 1:
            raise InputValidationError("intervention search needs exactly one target variable")
        target = request.target_variables[0]
        if target not in graph.nodes:
            raise InputValidationError(f"target {target!r} is not in the declared graph")
        probs = graph.identifiability_problems()
        if probs:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "Intervention effects are not identifiable from the declared graph."
            result.warnings.extend(probs)
            result.claims.append(ScientificClaim(statement="Interventional effects not identified: " + "; ".join(probs),
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 variables=graph.nodes, limitations=["no identification strategy for latent confounding"]))
            return
        degree = config_get(request, "degree", 1, lo=1, hi=3)
        scm = fit_scm(frame, graph, degree)
        cands = self._candidates(request, scm, graph, target)
        mode, goal = _goal(cfg)
        baseline_target = scm.interventional_mean({})[target]
        tol = cfg.get("tolerance")
        tol = float(tol) if tol is not None else 0.05 * float(scm.data[target].std() or 1.0)
        budget = cfg.get("budget")
        budget = float(budget) if budget is not None else None
        n_boot = config_get(request, "n_bootstrap", 100, lo=0, hi=2000)
        rng = np.random.default_rng(request.random_seed)
        boots: list[FittedSCM] = []
        for b in range(n_boot):
            if b % 20 == 0:
                ctx.report(0.05 + 0.35 * b / max(n_boot, 1), "bootstrap refits")
            idx = rng.integers(0, len(scm.data), len(scm.data))
            try:
                boots.append(fit_scm(scm.data.iloc[idx].reset_index(drop=True), graph, degree))
            except InputValidationError:
                continue

        def predict(model: FittedSCM, do: dict[str, float], var: str = target) -> float:
            return model.interventional_mean(do)[var]

        objectives = cfg.get("objectives")
        if objectives:
            self._pareto(request, result, scm, cands, objectives, boots)
            return
        recs = []
        for k, (v, spec) in enumerate(cands.items()):
            ctx.report(0.4 + 0.4 * k / len(cands), f"optimising {v}")
            if not spec["is_ancestor"]:
                recs.append({"variables": {v: spec["baseline"]}, "predicted_target": baseline_target, "effect": 0.0, "cost": 0.0,
                             "note": f"{v} is not an ancestor of {target}; intervening cannot change it"})
                continue

            def obj(x, v=v, spec=spec):
                val = predict(scm, {v: float(x)})
                pen = 0.0
                if budget is not None:
                    pen = 1e6 * max(0.0, self._cost(spec, float(x)) - budget)
                return _loss(mode, goal, val) + pen + 1e-9 * self._cost(spec, float(x))

            sol = optimize.minimize_scalar(obj, bounds=(spec["min"], spec["max"]), method="bounded", options={"xatol": 1e-8})
            # guard against a local optimum by also checking the bounds
            xs = [float(sol.x), spec["min"], spec["max"]]
            x_best = min(xs, key=obj)
            val = predict(scm, {v: x_best})
            recs.append({"variables": {v: x_best}, "predicted_target": val, "effect": val - baseline_target,
                         "cost": self._cost(spec, x_best)})
        # joint intervention over all ancestor candidates under the budget
        anc_c = {v: s for v, s in cands.items() if s["is_ancestor"]}
        if len(anc_c) >= 2:
            names = list(anc_c)
            x0 = np.array([anc_c[v]["baseline"] for v in names])
            bounds = [(anc_c[v]["min"], anc_c[v]["max"]) for v in names]
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

            def jcost(x):
                return float(sum(anc_c[v]["cost_per_unit"] * abs(xi - anc_c[v]["baseline"]) for v, xi in zip(names, x, strict=True))
                             + sum(anc_c[v]["fixed_cost"] for v in names))

            cons = [{"type": "ineq", "fun": lambda x: budget - jcost(x)}] if budget is not None else []
            sol = optimize.minimize(lambda x: _loss(mode, goal, predict(scm, dict(zip(names, map(float, x), strict=True)))) + 1e-9 * jcost(x),
                                    x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200})
            xj = {v: float(xi) for v, xi in zip(names, sol.x, strict=True)}
            if budget is None or jcost(sol.x) <= budget * (1 + 1e-6):
                val = predict(scm, xj)
                recs.append({"variables": xj, "predicted_target": val, "effect": val - baseline_target, "cost": jcost(sol.x), "joint": True})
        # robustness and ranking
        for r in recs:
            if boots:
                preds = np.array([predict(b, r["variables"]) for b in boots])
                r["predicted_ci95"] = [float(np.quantile(preds, 0.025)), float(np.quantile(preds, 0.975))]
                if mode == "value":
                    r["robustness"] = float(np.mean(np.abs(preds - goal) <= max(tol, abs(r["predicted_target"] - goal) + tol)))
                else:
                    r["robustness"] = float(np.mean(np.sign(preds - baseline_target) == (1 if mode == "increase" else -1)))
            else:
                r["predicted_ci95"], r["robustness"] = None, float("nan")
            r["goal_loss"] = _loss(mode, goal, r["predicted_target"])
            r["effect_per_cost"] = abs(r["effect"]) / r["cost"] if r["cost"] > 0 else (float("inf") if r["effect"] else 0.0)
            r["goal_met"] = bool(abs(r["predicted_target"] - goal) <= tol) if mode == "value" else \
                bool(r["effect"] * (1 if mode == "increase" else -1) > tol)
        def rank_key(r):
            robust = bool(np.isfinite(r["robustness"]) and r["robustness"] >= 0.8)
            # value goals: cheapest robust way to reach the goal; directional goals: largest effect per unit cost
            third = (r["cost"], r["goal_loss"]) if mode == "value" else (-r["effect_per_cost"], r["goal_loss"])
            return (not r["goal_met"], not robust, *third)

        recs.sort(key=rank_key)
        result.metrics.update(target=target, goal_mode=mode, goal_value=goal, tolerance=tol, baseline_target_mean=baseline_target,
                              budget=budget, candidates=cands, recommendations=recs, n_bootstrap_successful=len(boots),
                              structural_equations={v: {"parents": e.parents, "r2": e.r2, "coefficients": e.linear_coefs() or e.coef.tolist()}
                                                    for v, e in scm.equations.items()})
        result.visualizations.append({"type": "scatter", "title": "Predicted effect vs cost", "x": [r["cost"] for r in recs],
                                      "y": [r["effect"] for r in recs], "labels": [", ".join(r["variables"]) for r in recs],
                                      "x_label": "cost", "y_label": f"change in mean {target}"})
        result.warnings.append(HUMAN_REVIEW)
        result.warnings.append("predictions assume the declared DAG and hard interventions without side effects")
        useful = [r for r in recs if r["goal_met"] or (mode != "value" and abs(r["effect"]) > tol)]
        if not useful:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No candidate intervention within bounds/budget moves {target} toward the goal by more than {tol:.3g}."
            result.claims.append(ScientificClaim(
                statement=f"No admissible intervention meets the goal for {target}. {HUMAN_REVIEW}",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[target, *cands],
                assumptions=["declared DAG correct"], limitations=["bounds and costs as configured"], data={"recommendations": recs}))
            return
        for rank, r in enumerate(useful[:10]):
            var_txt = ", ".join(f"{k} := {v:.4g}" for k, v in r["variables"].items())
            out_of_range = [k for k, v in r["variables"].items() if v < scm.data[k].min() or v > scm.data[k].max()]
            robust = np.isfinite(r["robustness"]) and r["robustness"] >= 0.8
            unc = []
            if r["predicted_ci95"]:
                unc.append(UncertaintyEstimate(quantity=f"E[{target} | do({var_txt})]", kind=UncertaintyKind.PARAMETER,
                                               value=r["predicted_target"], lower=r["predicted_ci95"][0], upper=r["predicted_ci95"][1],
                                               level=0.95, method=f"bootstrap refits of the SCM ({len(boots)} resamples)",
                                               interpretation="parameter uncertainty given the DAG; excludes graph misspecification"))
            result.claims.append(ScientificClaim(
                statement=f"Candidate intervention #{rank + 1}: do({var_txt}) is predicted to move mean {target} from "
                          f"{baseline_target:.4g} to {r['predicted_target']:.4g} at cost {r['cost']:.4g} "
                          f"(robustness {r['robustness']:.2f}). {HUMAN_REVIEW}",
                claim_type=ClaimType.INTERVENTION,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if (robust and not out_of_range) else EpistemicStatus.PROPOSED,
                variables=[target, *r["variables"]],
                assumptions=["the declared DAG is correct and causally sufficient", "the intervention acts as a hard do() without side effects",
                             "structural equations remain valid at the intervened values"],
                supporting_evidence=[Evidence(kind="model_prediction", description=f"SCM-predicted change {r['effect']:+.4g}; robust in "
                                              f"{r['robustness']:.0%} of bootstrap refits", statistic={"effect": r["effect"], "robustness": r["robustness"]})],
                contradictory_evidence=[Evidence(kind="extrapolation", supports=False, description=f"{out_of_range} set outside observed range")]
                if out_of_range else [],
                limitations=[HUMAN_REVIEW, "costs are those configured; feasibility, side effects and ethics are not modelled"],
                alternatives=[", ".join(f"{k}:={v:.3g}" for k, v in o["variables"].items()) for o in useful if o is not r][:3],
                falsification_criteria=[f"a pilot experiment applying do({var_txt}) does not change {target} as predicted"],
                uncertainty=unc, data={**r, "rank": rank + 1, "requires_human_review": True}))
        best = useful[0]
        result.summary = (f"Best candidate: do({', '.join(f'{k}={v:.4g}' for k, v in best['variables'].items())}) → mean {target} "
                          f"{best['predicted_target']:.4g} (baseline {baseline_target:.4g}). Requires human review.")

    def _pareto(self, request, result, scm: FittedSCM, cands, objectives, boots) -> None:
        if not isinstance(objectives, list) or not objectives:
            raise InputValidationError("'objectives' must be a non-empty list of {variable, direction|target_value}")
        objs = []
        for o in objectives:
            if not isinstance(o, dict) or o.get("variable") not in scm.order:
                raise InputValidationError(f"objective {o!r} must name a graph variable")
            m, g = _goal(o)
            objs.append((o["variable"], m, g))
        grid_n = config_get(request, "grid_points", 21, lo=3, hi=201)
        points = []
        for v, spec in cands.items():
            for x in np.linspace(spec["min"], spec["max"], grid_n):
                means = scm.interventional_mean({v: float(x)})
                points.append({"variable": v, "value": float(x), "cost": self._cost(spec, float(x)),
                               "objectives": {var: means[var] for var, _, _ in objs},
                               "losses": [_loss(m, g, means[var]) for var, m, g in objs]})
        vecs = [(*p["losses"], p["cost"]) for p in points]
        front = [i for i, a in enumerate(vecs) if not any(all(bj <= aj for aj, bj in zip(a, b, strict=True)) and b != a for b in vecs)]
        result.metrics.update(objectives=[{"variable": v, "mode": m, "goal": g} for v, m, g in objs],
                              pareto_front=[points[i] for i in front], n_evaluated=len(points))
        if len(objs) == 1:
            two = [(points[i]["cost"], points[i]["losses"][0]) for i in range(len(points))]
            result.metrics["pareto_front_2d"] = pareto_front(two)
        result.visualizations.append({"type": "scatter", "title": f"Objective trade-off: {objs[0][0]} vs {objs[-1][0]}",
                                      "x": [p["objectives"][objs[0][0]] for p in points], "y": [p["objectives"][objs[-1][0]] for p in points],
                                      "highlight": front, "x_label": objs[0][0], "y_label": objs[-1][0]})
        result.warnings.append(HUMAN_REVIEW)
        for i in front[:15]:
            p = points[i]
            robust = None
            if boots:
                preds = np.array([[b.interventional_mean({p["variable"]: p["value"]})[var] for var, _, _ in objs] for b in boots])
                robust = {var: [float(np.quantile(preds[:, k], 0.025)), float(np.quantile(preds[:, k], 0.975))] for k, (var, _, _) in enumerate(objs)}
            result.claims.append(ScientificClaim(
                statement=f"Pareto-optimal candidate: do({p['variable']} := {p['value']:.4g}) gives "
                          + ", ".join(f"mean {k} = {v:.4g}" for k, v in p["objectives"].items()) + f" at cost {p['cost']:.4g}. {HUMAN_REVIEW}",
                claim_type=ClaimType.INTERVENTION, epistemic_status=EpistemicStatus.PROPOSED, variables=[p["variable"], *p["objectives"]],
                assumptions=["declared DAG correct", "hard intervention without side effects"],
                supporting_evidence=[Evidence(kind="model_prediction", description="non-dominated in objectives and cost on the evaluated grid",
                                              statistic={"objectives": p["objectives"], "cost": p["cost"]})],
                limitations=[HUMAN_REVIEW, "grid search over single-variable interventions"],
                uncertainty=[UncertaintyEstimate(quantity=f"mean {k}", kind=UncertaintyKind.PARAMETER, value=p["objectives"][k], lower=lohi[0],
                                                 upper=lohi[1], level=0.95, method="bootstrap refits of the SCM",
                                                 interpretation="parameter uncertainty given the DAG") for k, lohi in (robust or {}).items()],
                data={**p, "requires_human_review": True}))
        result.summary = f"{len(front)} Pareto-optimal single-variable interventions over {len(objs)} objectives and cost. Requires human review."

    # ------------------------------------------------------------------ ODE
    def _algo_ode_intervention_search(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cfg = request.configuration
        ode = cfg.get("ode")
        params = cfg.get("parameters", {})
        controls = cfg.get("controls")
        if not isinstance(ode, dict) or not ode or not isinstance(controls, dict) or not controls or not isinstance(params, dict):
            raise InputValidationError("ode_intervention_search needs 'ode' {state: rhs}, 'parameters' {name: value} and 'controls'")
        states = [str(s) for s in ode]
        target = str(cfg.get("target") or (request.target_variables[0] if request.target_variables else states[0]))
        if target not in states:
            raise InputValidationError(f"target {target!r} is not a state of the ODE")
        pnames = list(dict.fromkeys([*map(str, params), *map(str, controls)]))
        syms = [*states, *pnames]
        rhs = []
        for s in states:
            e = parse_expression(str(ode[s]), variables=syms, allow_new_symbols=False)
            rhs.append(to_callable(e, syms))
        try:
            pvals = {k: float(v) for k, v in params.items()}
            x0 = {s: float((cfg.get("initial_state") or {}).get(s, frame[s].iloc[0] if s in frame.columns else np.nan)) for s in states}
            t_end = float(cfg.get("t_end", 10.0))
        except (TypeError, ValueError):
            raise InputValidationError("parameters, initial_state and t_end must be numbers") from None
        if any(not np.isfinite(v) for v in x0.values()):
            raise InputValidationError("initial_state must give every state (or the dataset must have matching columns)")
        cspec = {}
        for c, sp_ in controls.items():
            sp_ = sp_ or {}
            try:
                lo, hi = float(sp_["min"]), float(sp_["max"])
            except (KeyError, TypeError, ValueError):
                raise InputValidationError(f"control {c!r} needs numeric min and max") from None
            base = float(pvals.get(c, sp_.get("baseline", lo)))
            cspec[c] = {"min": lo, "max": hi, "cost_per_unit": float(sp_.get("cost_per_unit", 1.0)), "baseline": base, "fixed_cost": 0.0}
        sd = {k: float(v) for k, v in (cfg.get("parameter_sd") or {}).items()}
        mode, goal = _goal(cfg)
        agg = str(cfg.get("aggregate", "final"))
        if agg not in ("final", "mean"):
            raise InputValidationError("aggregate must be 'final' or 'mean'")
        ti = states.index(target)

        def simulate(pv: dict[str, float]) -> float:
            def f(_t, x):
                args = [*x, *[pv[p] for p in pnames]]
                return [float(r(*args)) for r in rhs]
            sol = solve_ivp(f, (0, t_end), [x0[s] for s in states], method="LSODA", rtol=1e-6, atol=1e-9,
                            t_eval=np.linspace(0, t_end, 101))
            if not sol.success:
                return float("nan")
            return float(sol.y[ti, -1] if agg == "final" else sol.y[ti].mean())

        for p in pnames:
            if p not in pvals and p not in cspec:
                raise InputValidationError(f"parameter {p!r} has no value")
        base_p = {**pvals, **{c: s["baseline"] for c, s in cspec.items()}}
        base_val = simulate(base_p)
        names = list(cspec)

        def obj(x):
            v = simulate({**base_p, **dict(zip(names, map(float, x), strict=True))})
            return 1e12 if not np.isfinite(v) else _loss(mode, goal, v) + 1e-9 * sum(
                cspec[c]["cost_per_unit"] * abs(xi - cspec[c]["baseline"]) for c, xi in zip(names, x, strict=True))

        ctx.report(0.2, "optimising controls")
        x0v = np.array([np.clip(cspec[c]["baseline"], cspec[c]["min"], cspec[c]["max"]) for c in names])
        sol = optimize.minimize(obj, x0v, method="L-BFGS-B", bounds=[(cspec[c]["min"], cspec[c]["max"]) for c in names])
        xbest = {c: float(v) for c, v in zip(names, sol.x, strict=True)}
        val = simulate({**base_p, **xbest})
        cost = float(sum(cspec[c]["cost_per_unit"] * abs(xbest[c] - cspec[c]["baseline"]) for c in names))
        rng = np.random.default_rng(request.random_seed)
        n_rob = config_get(request, "n_robustness", 50, lo=0, hi=1000)
        draws = []
        for k in range(n_rob):
            if k % 10 == 0:
                ctx.report(0.6 + 0.35 * k / max(n_rob, 1), "robustness")
            pv = {**base_p, **xbest}
            for p, s in sd.items():
                if p in pv and p not in xbest:
                    pv[p] = pv[p] + s * rng.standard_normal()
            draws.append(simulate(pv))
        draws_a = np.asarray([d for d in draws if np.isfinite(d)])
        tol = float(cfg.get("tolerance", 0.05 * max(abs(goal) if goal is not None else abs(base_val), 1e-9)))
        if mode == "value":
            met = abs(val - goal) <= tol
            robustness = float(np.mean(np.abs(draws_a - goal) <= max(tol, abs(val - goal) + tol))) if len(draws_a) else float("nan")
        else:
            met = (val - base_val) * (1 if mode == "increase" else -1) > tol
            robustness = float(np.mean((draws_a - base_val) * (1 if mode == "increase" else -1) > 0)) if len(draws_a) else float("nan")
        result.metrics.update(target=target, goal_mode=mode, goal_value=goal, baseline_value=base_val, recommended_controls=xbest,
                              predicted_value=val, cost=cost, robustness=robustness, optimizer_success=bool(sol.success),
                              perturbed_predictions=draws_a.tolist())
        if len(draws_a):
            result.visualizations.append({"type": "bar", "title": "Predicted target under parameter perturbations",
                                          "x": list(range(len(draws_a))), "y": draws_a.tolist(), "x_label": "draw", "y_label": target})
        result.warnings.append(HUMAN_REVIEW)
        if not sd:
            result.warnings.append("no parameter_sd given: robustness reflects no parameter uncertainty")
        if not met:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No control setting within bounds achieves the goal for {target} (best {val:.4g})."
            result.claims.append(ScientificClaim(statement=f"No admissible control setting meets the goal for {target}. {HUMAN_REVIEW}",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 variables=[target, *names], assumptions=["ODE model as configured"],
                                                 limitations=["local optimiser; bounds as configured"], data=result.metrics.copy()))
            return
        ctl_txt = ", ".join(f"{c} := {v:.4g}" for c, v in xbest.items())
        result.claims.append(ScientificClaim(
            statement=f"Setting {ctl_txt} is predicted to bring {target} ({agg}) from {base_val:.4g} to {val:.4g} at cost {cost:.4g} "
                      f"(robustness {robustness:.2f}). {HUMAN_REVIEW}",
            claim_type=ClaimType.INTERVENTION,
            epistemic_status=EpistemicStatus.MODEL_SUPPORTED if (sd and robustness >= 0.8) else EpistemicStatus.PROPOSED,
            variables=[target, *names], assumptions=["the configured ODE model and parameter values are correct",
                                                     "controls act only through the named parameters"],
            supporting_evidence=[Evidence(kind="simulation", description=f"ODE simulation to t={t_end}; goal met in {robustness:.0%} of "
                                          f"{len(draws_a)} parameter perturbations", statistic={"robustness": robustness})],
            limitations=[HUMAN_REVIEW, "local optimum of a possibly multimodal objective"],
            falsification_criteria=[f"observed {target} after applying the controls deviates from {val:.3g} beyond the model uncertainty"],
            uncertainty=[UncertaintyEstimate(quantity=f"{target} ({agg})", kind=UncertaintyKind.PARAMETER, value=val,
                                             lower=float(np.quantile(draws_a, 0.025)), upper=float(np.quantile(draws_a, 0.975)), level=0.95,
                                             method=f"Monte-Carlo over Gaussian parameter perturbations ({len(draws_a)} draws)",
                                             interpretation="spread due to the configured parameter uncertainty only")] if len(draws_a) >= 10 else [],
            data={"controls": xbest, "predicted": val, "cost": cost, "robustness": robustness, "requires_human_review": True}))
        result.summary = f"Recommended {ctl_txt}: {target} → {val:.4g}. Requires human review."
