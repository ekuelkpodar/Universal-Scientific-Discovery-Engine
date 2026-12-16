"""Module 38: Cross-Domain Discovery Engine.

Finds *structural* correspondences between results from different datasets or domains.
An analogy is a hypothesis-generating observation, never evidence of a shared mechanism.

``equation_analogy``   Canonicalises discovered equations (constants → C, variables renamed up to
                       permutation) and groups claims with identical functional skeletons, e.g.
                       logistic growth in ecology and in technology adoption.
``signature_matching`` Computes dimensionless statistical signatures of numeric columns (tail index,
                       skewness, kurtosis, lag-1 autocorrelation, spectral slope) for this dataset and
                       ``configuration.other_dataset_ids`` and pairs columns with similar signatures
                       across datasets (e.g. both show 1/f spectra or heavy tails).
``graph_comparison``   Compares network signatures (degree heterogeneity, clustering, assortativity,
                       modularity, path length) between graph datasets.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import sympy as sp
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
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.expressions.safe import parse_expression

from ._common import platform_of, source_claims

ANALOGY_CAVEAT = ("Structural similarity of mathematical form does not imply a shared mechanism, "
                  "shared units, or transferable parameter values.")

C = sp.Symbol("C")


def skeleton(expr: sp.Expr) -> str:
    """Canonical functional form: numeric constants -> C, variables renamed x0.. (minimal over permutations)."""
    e = expr.xreplace({f: C for f in expr.atoms(sp.Float)})
    e = e.xreplace({r: C for r in e.atoms(sp.Rational) if not r.is_Integer})
    syms = sorted((s for s in e.free_symbols if s != C), key=str)
    if not syms:
        return sp.srepr(e)
    if len(syms) > 5:
        perms = [tuple(syms)]
    else:
        perms = itertools.permutations(syms)
    best = None
    for p in perms:
        sub = {s: sp.Symbol(f"x{i}") for i, s in enumerate(p)}
        k = sp.sstr(sp.expand(e.xreplace(sub)).xreplace({C * C: C}))
        if best is None or k < best:
            best = k
    return best


def _hill(x: np.ndarray) -> float | None:
    x = np.sort(np.abs(x[np.isfinite(x)]))[::-1]
    k = max(10, len(x) // 10)
    if len(x) < 50 or x[k] <= 0:
        return None
    return float(1.0 / np.mean(np.log(x[:k] / x[k])))


def _spectral_slope(x: np.ndarray) -> float | None:
    if len(x) < 64:
        return None
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x))[1:]
    p = np.abs(np.fft.rfft(x))[1:] ** 2
    ok = p > 0
    if ok.sum() < 10:
        return None
    return float(np.polyfit(np.log(f[ok]), np.log(p[ok]), 1)[0])


def signature(x: np.ndarray) -> dict[str, float | None]:
    x = x[np.isfinite(x)]
    if len(x) < 20 or np.std(x) == 0:
        return {}
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return {"skewness": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x)), "lag1_autocorrelation": ac1,
            "tail_index": _hill(x), "spectral_slope": _spectral_slope(x)}


SIG_SCALE = {"skewness": 1.0, "excess_kurtosis": 3.0, "lag1_autocorrelation": 0.2, "tail_index": 1.0, "spectral_slope": 0.5}


def sig_distance(a: dict, b: dict) -> tuple[float, int]:
    keys = [k for k in SIG_SCALE if a.get(k) is not None and b.get(k) is not None]
    if not keys:
        return float("inf"), 0
    d = np.sqrt(np.mean([((a[k] - b[k]) / SIG_SCALE[k]) ** 2 for k in keys]))
    return float(d), len(keys)


def graph_signature(frame, g: dict | None) -> dict[str, float]:
    import networkx as nx

    src = (g or {}).get("source", "source")
    dst = (g or {}).get("target", "target")
    if src not in frame.columns or dst not in frame.columns:
        raise InputValidationError(f"graph dataset needs '{src}' and '{dst}' columns")
    G = nx.Graph()
    G.add_edges_from(zip(frame[src], frame[dst], strict=True))
    G.remove_edges_from(nx.selfloop_edges(G))
    if G.number_of_nodes() < 10:
        raise InputValidationError("graph too small (<10 nodes)")
    deg = np.array([d for _, d in G.degree()], dtype=float)
    comms = nx.community.greedy_modularity_communities(G)
    giant = G.subgraph(max(nx.connected_components(G), key=len))
    n = G.number_of_nodes()
    apl = None
    if giant.number_of_nodes() <= 3000:
        apl = nx.average_shortest_path_length(giant) / max(np.log(giant.number_of_nodes()), 1.0)
    return {"nodes": float(n), "degree_cv": float(deg.std() / deg.mean()) if deg.mean() else 0.0,
            "clustering": float(nx.average_clustering(G)), "assortativity": float(nx.degree_assortativity_coefficient(G)),
            "modularity": float(nx.community.modularity(G, comms)), "path_length_over_log_n": apl,
            "giant_fraction": giant.number_of_nodes() / n}


GRAPH_KEYS = {"degree_cv": 0.5, "clustering": 0.1, "assortativity": 0.15, "modularity": 0.1, "path_length_over_log_n": 0.3}


class CrossDomainDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="cross_domain_discovery",
        number=38,
        name="Cross-Domain Discovery Engine",
        category="autonomous_scientific_intelligence",
        description="Finds structural analogies across datasets/domains: shared equation forms, statistical and network signatures.",
        status=ModuleStatus.EXPERIMENTAL,
        modalities=["tabular", "time_series", "graph"],
        algorithms=[
            algo("equation_analogy", "Equation-skeleton analogy", "Groups discovered equations by canonical functional form.",
                 parameters={"source_run_ids": {"type": "list[str]"}, "claims": {"type": "list[ScientificClaim]"}}),
            algo("signature_matching", "Statistical signature matching",
                 "Pairs columns across datasets by dimensionless signatures (tail index, spectral slope, ...).",
                 parameters={"other_dataset_ids": {"type": "list[str]"}, "max_distance": {"type": "float", "default": 0.5}},
                 references=["Hill (1975) Ann. Stat. 3:1163"]),
            algo("graph_comparison", "Network signature comparison", "Compares degree heterogeneity, clustering, assortativity, modularity.",
                 parameters={"other_dataset_ids": {"type": "list[str]"}, "max_distance": {"type": "float", "default": 1.0}},
                 references=["Newman (2010) Networks: An Introduction"]),
        ],
        input_schema={"configuration": "source_run_ids/claims (equation_analogy) or other_dataset_ids (signature/graph)"},
        output_claim_types=[ClaimType.ANALOGY, ClaimType.NULL_RESULT],
        validation_methodology="Analogies are PROPOSED hypotheses; equation skeletons are exact symbolic matches; signature distances are reported",
        limitations=["analogy ≠ shared mechanism", "skeleton matching ignores constant values and units",
                     "signature thresholds are heuristic"],
        references=["Gentner (1983) Cognitive Science 7:155 (structure-mapping)"],
    )

    def _algo_equation_analogy(self, request: DiscoveryRequest, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        pairs = [(rid, c) for rid, c in source_claims(request, ctx) if c.expression]
        if len(pairs) < 2:
            raise InputValidationError("equation_analogy needs ≥2 claims with expressions (configuration.claims or source_run_ids)")
        p = platform_of(ctx)
        groups: dict[str, list[dict[str, Any]]] = {}
        for rid, c in pairs:
            try:
                e = parse_expression(c.expression)
            except Exception as ex:  # noqa: BLE001
                result.warnings.append(f"claim {c.id}: expression not parseable ({ex})")
                continue
            ds = None
            if rid and p is not None:
                ds = ((p.jobs.get(rid) or {}).get("request") or {}).get("dataset_id")
            groups.setdefault(skeleton(e), []).append({"claim_id": c.id, "run_id": rid, "dataset_id": ds,
                                                       "expression": c.expression, "variables": c.variables,
                                                       "claim_type": c.claim_type.value})
        result.metrics["skeletons"] = {k: len(v) for k, v in groups.items()}
        for sk, members in groups.items():
            if len(members) < 2:
                continue
            if sk in ("C", "x0", "C*x0", "C*x0 + C", "C + x0"):  # trivial forms are not informative analogies
                result.warnings.append(f"trivial shared form {sk!r} ignored")
                continue
            sources = {m["dataset_id"] or m["run_id"] or m["claim_id"] for m in members}
            if len(sources) < 2:
                continue
            result.claims.append(ScientificClaim(
                statement=f"{len(members)} results from {len(sources)} sources share the functional form {sk}.",
                claim_type=ClaimType.ANALOGY, epistemic_status=EpistemicStatus.PROPOSED,
                variables=sorted({v for m in members for v in m["variables"]}), expression=sk,
                assumptions=["the compared equations are each adequately supported in their own domain"],
                supporting_evidence=[Evidence(kind="symbolic_skeleton_match", description="identical canonical form up to constants and variable renaming",
                                              source_run_id=m["run_id"]) for m in members],
                limitations=[ANALOGY_CAVEAT],
                falsification_criteria=["fitting the shared form in one domain fails held-out validation in another"],
                data={"skeleton": sk, "members": members},
            ))
        result.summary = (f"{len(result.claims)} cross-source equation analogies among {len(pairs)} equations."
                          if result.claims else f"No shared non-trivial functional forms among {len(pairs)} equations.")

    def _others(self, request, ctx) -> list[tuple[str, Any, Any]]:
        ids = request.configuration.get("other_dataset_ids") or []
        if not ids:
            raise InputValidationError("configuration.other_dataset_ids is required")
        if len(ids) > 20:
            raise InputValidationError("at most 20 other datasets")
        out = []
        for i in ids:
            out.append((i, ctx.load_frame(i), ctx.descriptor(i)))
        return out

    def _algo_signature_matching(self, request, frame, ctx, result) -> None:
        maxd = config_get(request, "max_distance", 0.5, lo=0.01, hi=10.0)
        sets = [(request.dataset_id, frame), *[(i, f) for i, f, _ in self._others(request, ctx)]]
        sigs = {}
        for ds, f in sets:
            for c in f.select_dtypes("number").columns:
                s = signature(f[c].to_numpy(dtype=float))
                if s:
                    sigs[(ds, str(c))] = s
        result.metrics["signatures"] = {f"{d}:{c}": s for (d, c), s in sigs.items()}
        matches = []
        for (a, sa), (b, sb) in itertools.combinations(sigs.items(), 2):
            if a[0] == b[0]:
                continue
            d, k = sig_distance(sa, sb)
            if k >= 3 and d <= maxd:
                matches.append((d, a, b, k))
        matches.sort()
        for d, a, b, k in matches[:20]:
            result.claims.append(ScientificClaim(
                statement=f"{a[1]} (dataset {a[0]}) and {b[1]} (dataset {b[0]}) have similar statistical signatures (distance {d:.2f} over {k} features).",
                claim_type=ClaimType.ANALOGY, epistemic_status=EpistemicStatus.PROPOSED, variables=[a[1], b[1]],
                assumptions=["signatures are estimated from representative samples"],
                supporting_evidence=[Evidence(kind="signature_distance", description="scaled RMS difference of dimensionless signatures",
                                              statistic={"distance": d, "a": sigs[a], "b": sigs[b]})],
                limitations=[ANALOGY_CAVEAT, "signature estimates are noisy for short series"],
                data={"a": {"dataset_id": a[0], "column": a[1]}, "b": {"dataset_id": b[0], "column": b[1]}},
            ))
        result.summary = f"{len(matches)} cross-dataset signature matches (showing ≤20)." if matches else \
            "No cross-dataset columns with matching signatures."

    def _algo_graph_comparison(self, request, frame, ctx, result) -> None:
        maxd = config_get(request, "max_distance", 1.0, lo=0.01, hi=10.0)
        own = ctx.descriptor(request.dataset_id)
        sigs = {request.dataset_id: graph_signature(frame, getattr(own, "graph", None))}
        for i, f, desc in self._others(request, ctx):
            sigs[i] = graph_signature(f, getattr(desc, "graph", None))
        result.metrics["graph_signatures"] = sigs
        base = sigs[request.dataset_id]
        for other, s in sigs.items():
            if other == request.dataset_id:
                continue
            keys = [k for k in GRAPH_KEYS if base.get(k) is not None and s.get(k) is not None]
            d = float(np.sqrt(np.mean([((base[k] - s[k]) / GRAPH_KEYS[k]) ** 2 for k in keys])))
            similar = d <= maxd
            result.claims.append(ScientificClaim(
                statement=(f"Networks {request.dataset_id} and {other} have " + ("similar" if similar else "different") +
                           f" structural signatures (distance {d:.2f})."),
                claim_type=ClaimType.ANALOGY if similar else ClaimType.NULL_RESULT,
                epistemic_status=EpistemicStatus.PROPOSED if similar else EpistemicStatus.OBSERVED,
                variables=[], supporting_evidence=[Evidence(kind="graph_signature_distance", description="scaled RMS difference",
                                                            statistic={"distance": d, "a": base, "b": s})],
                limitations=[ANALOGY_CAVEAT, "signatures ignore node attributes and dynamics"],
                data={"a": request.dataset_id, "b": other, "distance": d},
            ))
        result.summary = "; ".join(c.statement for c in result.claims)
