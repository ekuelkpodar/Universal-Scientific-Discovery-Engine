"""Module 6: Hierarchical Discovery Engine.

Algorithms
----------
``agglomerative``       Agglomerative clustering (scipy linkage: ward, average, complete, single).
                        Ward by default; ``method=auto`` picks the best cophenetic correlation. The
                        dendrogram is cut at the k maximising the silhouette. A single-Gaussian
                        reference (same mean and covariance, same linkage) gives a max-over-k null
                        for the best silhouette and per-k nulls used to report which levels of the
                        hierarchy stand out (descriptive, not multiplicity-corrected).
``nested_communities``  For graph datasets: Louvain communities split recursively; a community is
                        split further only when its internal modularity exceeds a degree-preserving
                        (configuration-model) null at level alpha. Returns the community tree.

Assumptions and limitations
---------------------------
Every agglomerative method produces a dendrogram, even for structureless data, so the null
comparison is essential. The cophenetic correlation measures how faithfully the tree preserves
distances, not whether the hierarchy is real. Recursive community splitting inherits Louvain's
resolution limit and stochasticity; sequential tests along the tree are not jointly corrected.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get

from ._clustering import gaussian_reference, silhouette
from ._common import (
    cap,
    claim,
    data_matrix,
    degree_preserving_null,
    empirical_p,
    ev,
    graph_from_frame,
    inconclusive,
    induced_subgraph,
    louvain,
    network_viz,
    standardize,
    viz,
)

METHODS = ("ward", "average", "complete", "single")


def _sil_by_k(X: np.ndarray, Z: np.ndarray, k_max: int, seed: int) -> dict[int, float]:
    return {k: silhouette(X, fcluster(Z, k, criterion="maxclust"), seed) for k in range(2, k_max + 1)}


class HierarchicalDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="hierarchical_discovery",
        number=6,
        name="Hierarchical Discovery Engine",
        category="pattern_and_structure",
        description="Finds nested organisation: dendrograms of observations with a null-tested cut, and recursively "
                    "significant community trees in graphs.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "graph"],
        algorithms=[
            algo("agglomerative", "Agglomerative clustering with null-tested cut",
                 "Linkage by cophenetic correlation, silhouette cut, single-Gaussian reference null.",
                 references=["Sokal & Rohlf (1962) Taxon 11:33", "Rousseeuw (1987) J. Comput. Appl. Math. 20:53",
                             "Ward (1963) JASA 58:236"],
                 parameters={"method": {"type": "str", "default": "ward (or auto: best cophenetic)"}, "k_max": {"type": "int", "default": 10},
                             "n_null": {"type": "int", "default": 19}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["O(n^2) memory; at most 5000 rows"]),
            algo("nested_communities", "Recursive Louvain community tree",
                 "Louvain split recursively while internal modularity beats a degree-preserving null.",
                 ModuleStatus.EXPERIMENTAL,
                 references=["Blondel et al. (2008) J. Stat. Mech. P10008", "Peixoto (2014) Phys. Rev. X 4:011047 (context)"],
                 parameters={"n_null": {"type": "int", "default": 19}, "min_size": {"type": "int", "default": 8},
                             "max_depth": {"type": "int", "default": 4}},
                 limitations=["sequential tests are not jointly corrected", "Louvain resolution limit"]),
        ],
        input_schema={"feature_variables": "numeric columns", "graph": "edge list (source, target[, weight])"},
        output_claim_types=[ClaimType.STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="single-Gaussian reference null for dendrogram cuts; configuration-model null at every "
                               "community split",
        limitations=["a dendrogram always exists; only the null comparison supports a hierarchy"],
        references=["Murtagh & Contreras (2012) WIREs Data Min. Knowl. Discov. 2:86"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["dendrogram", "silhouette_curve", "network"],
    )

    def _algo_agglomerative(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                            result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=10, max_rows=5000)
        Xs = standardize(X)
        n = len(Xs)
        method = str(request.configuration.get("method", "ward"))
        if method != "auto" and method not in METHODS:
            raise InputValidationError(f"method must be 'auto' or one of {METHODS}")
        k_max = min(config_get(request, "k_max", 10, lo=2, hi=50), n - 1)
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        seed = request.random_seed
        D = pdist(Xs)
        coph = {}
        links = {}
        for m in METHODS if method == "auto" else (method,):
            links[m] = linkage(Xs, method=m) if m == "ward" else linkage(D, method=m)
            coph[m] = float(cophenet(links[m], D)[0])
        chosen = max(coph, key=coph.get)
        Z = links[chosen]
        sil = _sil_by_k(Xs, Z, k_max, seed)
        k_best = max(sil, key=lambda k: sil[k] if np.isfinite(sil[k]) else -np.inf)
        rng = np.random.default_rng(seed)
        null = np.empty((n_null, k_max - 1))
        for r in range(n_null):
            ctx.report(r / n_null, "Gaussian reference")
            R = gaussian_reference(Xs, rng)
            Zr = linkage(R, method=chosen) if chosen == "ward" else linkage(pdist(R), method=chosen)
            null[r] = list(_sil_by_k(R, Zr, k_max, seed).values())
        null_best = np.nanmax(null, axis=1)
        p = empirical_p(sil[k_best], null_best)
        q95 = np.nanquantile(null, 1 - alpha, axis=0)
        levels = [k for i, k in enumerate(range(2, k_max + 1)) if np.isfinite(sil[k]) and sil[k] > q95[i]]
        labels = fcluster(Z, k_best, criterion="maxclust") - 1
        result.metrics.update(n=n, cophenetic_by_method=coph, method=chosen, silhouette_by_k=sil, k=k_best, p_value=p,
                              null_best_silhouette_q=float(np.quantile(null_best, 1 - alpha)),
                              levels_above_null=levels, linkage=Z[-min(len(Z), 200):].tolist(),
                              cluster_sizes=np.bincount(labels).tolist())
        heights = Z[::-1, 2][: min(len(Z), 50)]
        result.visualizations.append(viz("line", "Merge heights (top of dendrogram)", np.arange(1, len(heights) + 1), heights,
                                         "number of clusters - 1", "merge height"))
        result.visualizations.append(viz("line", "Silhouette by cut", list(sil), list(sil.values()), "k", "silhouette",
                                         null_q=cap(q95)))
        e = ev("null_model", f"best silhouette {sil[k_best]:.3f} at k={k_best} vs single-Gaussian reference (max-over-k, p="
               f"{p:.3g})", supports=p <= alpha, observed=sil[k_best], null=null_best, p_value=p)
        coph_ev = ev("goodness_of_fit", f"cophenetic correlation {coph[chosen]:.3f} ({chosen} linkage)",
                     supports=coph[chosen] > 0.7, cophenetic=coph)
        if p > alpha:
            inconclusive(result, f"Dendrogram cuts are no better than for a single Gaussian population (p={p:.3g}).",
                         "No hierarchical cluster structure beyond chance.", evidence=[e, coph_ev], variables=names,
                         assumptions=["Euclidean distance on standardised variables"])
            return
        contra = [] if coph[chosen] > 0.7 else [coph_ev.model_copy(update={"supports": False})]
        result.summary = (f"{chosen} linkage (cophenetic {coph[chosen]:.3f}); best cut k={k_best} (silhouette "
                          f"{sil[k_best]:.3f}, p={p:.3g}); levels above null: {levels}.")
        result.claims.append(claim(
            f"The observations are organised hierarchically; the dendrogram cut at k={k_best} gives clusters of sizes "
            f"{np.bincount(labels).tolist()}" + (f", with further levels standing out at k={levels}" if len(levels) > 1 else "")
            + ".",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED if not contra else EpistemicStatus.OBSERVED,
            variables=names,
            assumptions=["Euclidean distance on standardised variables is meaningful", f"{chosen} linkage is appropriate"],
            limitations=["per-level comparisons are descriptive (not corrected across k)",
                         "different linkages can give different trees"],
            falsification=["silhouette at the chosen cut not above the Gaussian reference in new data"],
            support=[e, *([coph_ev] if not contra else [])], contra=contra,
            data={"k": k_best, "labels": cap(labels), "levels_above_null": levels, "method": chosen,
                  "cophenetic": coph[chosen]},
        ))

    def _algo_nested_communities(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                 result: DiscoveryResult) -> None:
        G = graph_from_frame(request, frame, min_nodes=10)
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        min_size = config_get(request, "min_size", 8, lo=3)
        max_depth = config_get(request, "max_depth", 4, lo=1, hi=10)
        seed = request.random_seed
        rng = np.random.default_rng(seed)
        counter = [0]

        def split(nodes: set[Any], depth: int) -> dict[str, Any]:
            counter[0] += 1
            ctx.report(min(0.95, counter[0] / 50), f"splitting depth {depth}")
            node: dict[str, Any] = {"size": len(nodes), "depth": depth, "children": []}
            H = induced_subgraph(G, nodes)
            if len(nodes) < 2 * min_size or depth >= max_depth or H.number_of_edges() < 4:
                node["members"] = sorted(map(str, nodes))
                return node
            comms, q = louvain(H, seed)
            comms = [c for c in comms if len(c) > 0]
            if len(comms) < 2:
                node["members"] = sorted(map(str, nodes))
                return node
            null = np.array([louvain(degree_preserving_null(H, rng), seed + r + 1)[1] for r in range(n_null)])
            p = empirical_p(q, null)
            node.update(modularity=q, null_mean=float(null.mean()), p_value=p)
            if p > alpha:
                node["members"] = sorted(map(str, nodes))
                return node
            node["children"] = [split(set(c), depth + 1) for c in sorted(comms, key=lambda c: -len(c))]
            return node

        tree = split(set(G.nodes()), 0)
        leaves: list[list[str]] = []

        def collect(nd: dict[str, Any]) -> int:
            if not nd["children"]:
                leaves.append(nd["members"])
                return 0
            return 1 + max(collect(c) for c in nd["children"])

        depth = collect(tree)
        groups = {m: i for i, leaf in enumerate(leaves) for m in leaf}
        result.metrics.update(n_nodes=G.number_of_nodes(), n_edges=G.number_of_edges(), depth=depth, n_leaves=len(leaves),
                              leaf_sizes=[len(x) for x in leaves], tree=_strip(tree))
        result.visualizations.append(network_viz(nx.relabel_nodes(G, str), groups, "Leaf communities of the nested tree"))
        if depth == 0:
            inconclusive(result, f"Top-level modularity not above the configuration-model null (p={tree.get('p_value', 1):.3g}).",
                         "No significant community structure at any level.",
                         assumptions=["edges are completely observed"], data={"root": _strip(tree)})
            return
        result.summary = f"Community tree of depth {depth} with {len(leaves)} leaf communities."
        result.claims.append(claim(
            f"The graph has nested community structure: {depth} significant level(s), {len(leaves)} leaf communities "
            f"(sizes {sorted([len(x) for x in leaves], reverse=True)[:20]}).",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED,
            assumptions=["edges are completely observed", "modularity is an adequate quality function at each level"],
            limitations=["tests along the tree are sequential and not jointly corrected",
                         "Louvain may skip intermediate levels (resolution effects)"],
            falsification=["splits are not significant on an independent snapshot of the graph"],
            support=[ev("null_model", f"root split modularity {tree['modularity']:.3f} vs null mean {tree['null_mean']:.3f} "
                        f"(p={tree['p_value']:.3g})", p_value=tree["p_value"])],
            data={"tree": _strip(tree), "leaves": leaves[:500]},
        ))


def _strip(node: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in node.items() if k not in ("children", "members")}
    if node.get("members") is not None:
        out["n_members"] = len(node["members"])
        out["members"] = node["members"][:50]
    out["children"] = [_strip(c) for c in node["children"]]
    return out
