"""Module 30: Feedback Loop Discovery Engine.

Algorithms
----------
``var_granger_loops``  Builds a signed, delayed interaction graph from time series: a VAR(p) (lag order by
                       AIC/BIC) is fitted to all selected series; for each ordered pair a conditional Granger
                       F-test gives the evidence, the summed lag coefficients give the sign (with its standard
                       error) and the lag with the largest |coefficient| gives the delay. P-values are
                       Benjamini-Hochberg corrected. Simple cycles (networkx.simple_cycles with a length cap)
                       are enumerated on the graph of nominally significant edges (raw p < alpha) and
                       classified as reinforcing (positive sign product) or balancing (negative). A loop is
                       reported as an *empirically supported feedback loop* only if every edge survives FDR and
                       has a sign significantly different from zero; otherwise it is only a *graph cycle*. Loop
                       gain (product of summed coefficients) and VAR stability (companion spectral radius) are
                       reported.
``edge_list_loops``    Enumerates and classifies cycles of a signed graph supplied in the configuration. When the
                       dataset contains time series for the variables, each declared edge is tested as above and
                       loops are marked supported only when all edges are confirmed with the declared sign.

Assumptions and limitations
---------------------------
Granger-based edges are predictive, linear and assume stationarity and no hidden common drivers; a
supported loop is therefore a statistical feedback structure, not a demonstrated mechanism. Self-loops
(own-lag persistence) are excluded by default because almost every persistent series has one.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from scipy import stats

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
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.discovery.causality._stats import (
    ADF_CRIT_5PCT,
    adf_statistic,
    fit_var,
    granger_test,
    ordered_time,
    select_var_lag,
)
from usde.validation.metrics import benjamini_hochberg

LOOP_ASSUMPTIONS = [
    "edges are Granger (predictive) influences in a linear VAR, not demonstrated mechanisms",
    "covariance-stationary series sampled finely enough to resolve the delays",
    "no unobserved common driver creating spurious edges",
]


def _sign(v: float) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _parse_sign(v: Any) -> int:
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("+", "positive", "pos"):
            return 1
        if s in ("-", "negative", "neg"):
            return -1
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise InputValidationError(f"cannot parse edge sign {v!r}") from None
    if f == 0:
        raise InputValidationError("edge sign must be non-zero")
    return 1 if f > 0 else -1


class FeedbackLoopDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="feedback_loop_discovery",
        number=30,
        name="Feedback Loop Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Finds reinforcing and balancing feedback loops in signed interaction graphs built from time series (VAR / "
                    "Granger) or supplied as edge lists, separating mere graph cycles from empirically supported loops.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "graph"],
        algorithms=[
            algo("var_granger_loops", "VAR/Granger signed loops", "Signed delayed edges from a VAR with Granger F-tests and BH; cycle "
                 "enumeration and polarity classification; loop gain and VAR stability.",
                 references=["Granger (1969) Econometrica 37:424", "Sterman (2000) Business Dynamics, McGraw-Hill",
                             "Johnson (1975) SIAM J. Comput. 4:77"],
                 parameters={"max_lag": {"type": "int", "default": 5}, "criterion": {"type": "str", "default": "bic"},
                             "alpha": {"type": "float", "default": 0.05}, "max_cycle_length": {"type": "int", "default": 6},
                             "include_self_loops": {"type": "bool", "default": False}},
                 limitations=["linear, stationary dynamics", "pairwise-conditional tests in one VAR; many variables reduce power"]),
            algo("edge_list_loops", "Signed edge-list loops", "Cycle enumeration/classification for a configured signed graph, with "
                 "optional empirical testing of each edge against time series in the dataset.",
                 references=["Sterman (2000) Business Dynamics", "Thomas & D'Ari (1990) Biological Feedback, CRC Press"],
                 parameters={"edges": {"type": "list", "description": "[{source, target, sign, delay}] or [source, target, sign]"},
                             "max_cycle_length": {"type": "int", "default": 8}, "test_edges": {"type": "bool", "default": True}},
                 limitations=["without data, loops are structural hypotheses only"]),
        ],
        input_schema={"feature_variables": "time-series columns", "time_variable": "orders rows",
                      "configuration.edges": "signed edge list for edge_list_loops"},
        output_claim_types=[ClaimType.FEEDBACK, ClaimType.NULL_RESULT],
        validation_methodology="recovery of a balancing loop in a simulated two-variable negative-feedback VAR; no supported loop in "
                               "uncoupled series; polarity classification on known signed graphs",
        limitations=["loop polarity from linear coefficients may not reflect nonlinear regimes",
                     "cycle enumeration is exponential in graph density (length capped)"],
        references=["Richardson (1991) Feedback Thought in Social Science and Systems Theory"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["signed_graph", "loop_table"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)

    # ------------------------------------------------------------------ shared
    def _test_edges(self, request, frame, result: DiscoveryResult, names_req: list[str] | None, alpha: float):
        frame = ordered_time(frame, request.time_variable)
        cols = names_req or request.feature_variables or [c for c in frame.select_dtypes("number").columns if c != request.time_variable]
        if len(cols) < 2:
            raise InputValidationError("need at least two time-series columns")
        if len(cols) > 20:
            raise InputValidationError("at most 20 series; select feature_variables")
        X, names = numeric_matrix(frame, list(cols), min_rows=30)
        T, d = X.shape
        max_lag = config_get(request, "max_lag", 5, lo=1, hi=50)
        max_lag = min(max_lag, max(1, (T - 10) // (d + 2)))
        crit = str(request.configuration.get("criterion", "bic")).lower()
        if crit not in ("aic", "bic"):
            raise InputValidationError("criterion must be 'aic' or 'bic'")
        p, table = select_var_lag(X, max_lag, crit)
        var = fit_var(X, p)
        rho = var.spectral_radius()
        adf = [adf_statistic(X[:, k], min(p, 4)) for k in range(d)]
        nonstat = [nm for nm, s in zip(names, adf, strict=True) if np.isfinite(s) and s > ADF_CRIT_5PCT]
        include_self = config_get(request, "include_self_loops", False)
        pairs = [(i, j) for i in range(d) for j in range(d) if i != j or include_self]
        tests = []
        for i, j in pairs:
            g = granger_test(X, i, j, p)
            z = g.coef_sum / g.coef_sum_se if g.coef_sum_se > 0 else 0.0
            tests.append({"source": names[i], "target": names[j], "F": g.f_stat, "p_value": g.p_value, "coef_sum": g.coef_sum,
                          "coef_sum_se": g.coef_sum_se, "sign": _sign(g.coef_sum), "sign_p_value": float(2 * stats.norm.sf(abs(z))),
                          "delay": g.dominant_lag, "lag_coefs": g.lag_coefs, "delta_r2": g.delta_r2})
        rej, q = benjamini_hochberg([t["p_value"] for t in tests], alpha)
        for t, s, qq in zip(tests, rej, q, strict=True):
            t["q_value"], t["fdr_significant"] = float(qq), bool(s)
            t["sign_significant"] = t["sign_p_value"] < alpha
        result.metrics.update(n_samples=T, lag=p, criterion=crit, lag_selection=table, var_spectral_radius=rho,
                              var_stable=bool(rho < 1), nonstationary_series=nonstat, edge_tests=tests)
        if nonstat:
            result.warnings.append(f"ADF does not reject a unit root for {nonstat}; Granger edges may be spurious (consider differencing)")
        if rho >= 1:
            result.warnings.append(f"fitted VAR is not stable (spectral radius {rho:.3f} ≥ 1)")
        result.warnings.append("edges are Granger (predictive) influences; unobserved common drivers can create spurious loops")
        result.warnings.append(f"{len(tests)} edge tests; Benjamini-Hochberg FDR at {alpha}")
        return {(t["source"], t["target"]): t for t in tests}, names

    def _emit_loops(self, request, result: DiscoveryResult, G: nx.DiGraph, max_len: int, edge_ev: dict | None,
                    declared: bool) -> None:
        cycles = []
        for k, cyc in enumerate(nx.simple_cycles(G, length_bound=max_len)):
            cycles.append(cyc)
            if k >= 5000:
                result.warnings.append("more than 5000 cycles; enumeration truncated")
                break
        loops = []
        for cyc in cycles:
            edges = list(zip(cyc, [*cyc[1:], cyc[0]], strict=True))
            signs = [G.edges[e]["sign"] for e in edges]
            polarity = "reinforcing" if np.prod(signs) > 0 else "balancing"
            delay = sum(G.edges[e].get("delay", 0) or 0 for e in edges)
            gain = float(np.prod([G.edges[e].get("weight", np.nan) for e in edges]))
            ev = [edge_ev.get(e) for e in edges] if edge_ev is not None else [None] * len(edges)
            supported = edge_ev is not None and all(
                t is not None and t["fdr_significant"] and t["sign_significant"] and (not declared or t["sign"] == G.edges[e]["sign"])
                for t, e in zip(ev, edges, strict=True))
            loops.append({"nodes": cyc, "edges": [list(e) for e in edges], "length": len(cyc), "signs": signs, "polarity": polarity,
                          "total_delay": delay, "loop_gain": gain if np.isfinite(gain) else None, "empirically_supported": bool(supported),
                          "edge_evidence": [t for t in ev]})
        result.metrics["loops"] = loops
        result.metrics["n_graph_cycles"] = len(loops)
        result.metrics["n_supported_loops"] = sum(lp["empirically_supported"] for lp in loops)
        result.visualizations.append({"type": "network", "title": "Signed interaction graph",
                                      "nodes": [{"id": n_} for n_ in G.nodes],
                                      "edges": [{"source": a, "target": b, "sign": d_["sign"], "delay": d_.get("delay"), "directed": True}
                                                for a, b, d_ in G.edges(data=True)]})
        if loops:
            result.visualizations.append({"type": "bar", "title": "Loops by length (1 = supported)",
                                          "x": [" → ".join(lp["nodes"]) for lp in loops][:200],
                                          "y": [int(lp["empirically_supported"]) for lp in loops][:200],
                                          "x_label": "loop", "y_label": "empirically supported"})
        supported = [lp for lp in loops if lp["empirically_supported"]]
        report = supported if edge_ev is not None else loops
        if edge_ev is not None and not supported:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"{len(loops)} graph cycle(s) on nominal edges but no empirically supported feedback loop "
                              "(not every edge significant after FDR with a definite sign).")
            result.claims.append(ScientificClaim(
                statement="No empirically supported feedback loop: " + (f"{len(loops)} candidate graph cycle(s) lack FDR-significant "
                                                                        "evidence on every edge." if loops else "no cycles among significant edges."),
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=list(G.nodes),
                assumptions=LOOP_ASSUMPTIONS, limitations=["weak or nonlinear couplings may be missed"],
                data={"graph_cycles": [lp["nodes"] for lp in loops][:100]}))
            return
        if not report:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "The signed graph contains no cycles: no feedback loops."
            result.claims.append(ScientificClaim(statement="The supplied signed graph is acyclic; it contains no feedback loops.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.OBSERVED,
                                                 variables=list(G.nodes), assumptions=["the supplied edge list is complete"]))
            return
        for lp in report[:50]:
            chain = " → ".join([*lp["nodes"], lp["nodes"][0]])
            sign_txt = " ".join("+" if s > 0 else "−" for s in lp["signs"])
            if lp["empirically_supported"]:
                ev = [Evidence(kind="statistical_test", description=f"{t['source']}→{t['target']}: Granger F={t['F']:.2f}, q={t['q_value']:.2e}, "
                               f"summed coefficient {t['coef_sum']:+.3f} ± {t['coef_sum_se']:.3f}, delay {t['delay']}",
                               statistic={k2: t[k2] for k2 in ("F", "p_value", "q_value", "coef_sum", "coef_sum_se", "delay")})
                      for t in lp["edge_evidence"]]
                status = EpistemicStatus.STATISTICALLY_SUPPORTED
                kind = "empirically supported feedback loop"
                contra = []
            else:
                ev = []
                status = EpistemicStatus.PROPOSED
                kind = "graph cycle (structure supplied, not empirically confirmed)"
                contra = [Evidence(kind="statistical_test", supports=False, description=f"edge {t['source']}→{t['target']} not confirmed "
                                   f"(q={t['q_value']:.2e}, sign {t['sign']:+d})", statistic={"q_value": t["q_value"]})
                          for t in lp["edge_evidence"] if t is not None and not (t["fdr_significant"] and t["sign_significant"])]
            result.claims.append(ScientificClaim(
                statement=f"{lp['polarity'].capitalize()} loop {chain} (signs {sign_txt}; total delay {lp['total_delay']}): {kind}.",
                claim_type=ClaimType.FEEDBACK, epistemic_status=status, variables=lp["nodes"],
                assumptions=LOOP_ASSUMPTIONS if edge_ev is not None else ["the supplied signed edges are correct"],
                supporting_evidence=ev, contradictory_evidence=contra,
                limitations=["polarity from linear coefficients; may change in nonlinear regimes",
                             "a loop in a predictive graph is not proof of a physical feedback mechanism"],
                alternatives=["common driver producing apparent mutual influence"] if edge_ev is not None else [],
                falsification_criteria=["intervening on one loop variable does not propagate around the loop with the predicted sign",
                                        "edges lose significance in an independent record"],
                data=lp))
        n_sup = sum(lp["empirically_supported"] for lp in report)
        n_bal = sum(lp["polarity"] == "balancing" for lp in report)
        result.summary = (f"{len(report)} loop(s) reported ({n_sup} empirically supported; {n_bal} balancing, "
                          f"{len(report) - n_bal} reinforcing) out of {len(loops)} graph cycle(s).")

    # ------------------------------------------------------------------ algorithms
    def _algo_var_granger_loops(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        max_len = config_get(request, "max_cycle_length", 6, lo=1, hi=12)
        ctx.report(0.1, "fitting VAR")
        tests, names = self._test_edges(request, frame, result, None, alpha)
        G = nx.DiGraph()
        G.add_nodes_from(names)
        for (a, b), t in tests.items():
            if t["p_value"] < alpha and t["sign"] != 0:
                G.add_edge(a, b, sign=t["sign"], delay=t["delay"], weight=t["coef_sum"])
        ctx.report(0.7, "enumerating cycles")
        self._emit_loops(request, result, G, max_len, tests, declared=False)

    def _algo_edge_list_loops(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        edges = request.configuration.get("edges")
        if not isinstance(edges, list) or not edges:
            raise InputValidationError("edge_list_loops needs configuration 'edges': [{source, target, sign, delay}]")
        G = nx.DiGraph()
        for e in edges:
            if isinstance(e, dict):
                if "source" not in e or "target" not in e or "sign" not in e:
                    raise InputValidationError(f"edge {e!r} needs source, target and sign")
                a, b, s, dl = str(e["source"]), str(e["target"]), _parse_sign(e["sign"]), e.get("delay")
            elif isinstance(e, list | tuple) and len(e) in (3, 4):
                a, b, s, dl = str(e[0]), str(e[1]), _parse_sign(e[2]), (e[3] if len(e) == 4 else None)
            else:
                raise InputValidationError(f"cannot parse edge {e!r}")
            G.add_edge(a, b, sign=s, delay=float(dl) if dl is not None else None)
        max_len = config_get(request, "max_cycle_length", 8, lo=1, hi=20)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        nodes = list(G.nodes)
        edge_ev = None
        if config_get(request, "test_edges", True) and all(n_ in frame.columns for n_ in nodes):
            ctx.report(0.2, "testing declared edges")
            tests, _ = self._test_edges(request, frame, result, nodes, alpha)
            edge_ev = {e: tests.get(e) for e in G.edges}
            for e in G.edges:
                t = tests.get(e)
                if t is not None:
                    G.edges[e]["weight"] = t["coef_sum"]
                    G.edges[e]["delay"] = G.edges[e]["delay"] if G.edges[e]["delay"] is not None else t["delay"]
            mism = [f"{a}→{b}" for (a, b), t in edge_ev.items() if t and t["fdr_significant"] and t["sign"] != G.edges[a, b]["sign"]]
            if mism:
                result.warnings.append(f"data contradict the declared sign of edges {mism}")
            # all declared + undeclared significant edges for transparency
            result.metrics["undeclared_significant_edges"] = [f"{a}→{b}" for (a, b), t in tests.items()
                                                              if t["fdr_significant"] and not G.has_edge(a, b)]
        elif config_get(request, "test_edges", True):
            result.warnings.append("dataset does not contain series for every graph variable; loops are structural only")
        self._emit_loops(request, result, G, max_len, edge_ev, declared=True)


def loop_polarities(result: DiscoveryResult) -> list[tuple[list[str], str, bool]]:
    """Convenience accessor: (nodes, polarity, empirically_supported) for each loop."""
    return [(lp["nodes"], lp["polarity"], lp["empirically_supported"]) for lp in result.metrics.get("loops", [])]

