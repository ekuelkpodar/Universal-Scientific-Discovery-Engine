"""Module 2: Structural Discovery Engine.

Algorithms
----------
``variable_communities``  Builds a weighted graph of variables (edge weight = |Spearman rho|),
                          detects communities with Louvain modularity maximisation, and tests
                          the modularity against a null in which every column is permuted
                          independently (destroying all dependence while keeping marginals).
``effective_rank``        Singular values of the standardised data matrix compared with the
                          Marchenko-Pastur upper edge for pure noise; also reports the entropy
                          effective rank (Roy & Vetterli 2007).
``graph_communities``     For graph datasets (columns source, target[, weight]): Louvain
                          communities with modularity compared with a degree-preserving
                          (configuration-model, double-edge-swap) null.

Assumptions and limitations
---------------------------
Variable communities summarise marginal dependence (rank correlation) only; they say nothing
about direct or causal links. Louvain is stochastic and has a resolution limit (small
communities in large graphs can be merged). The Marchenko-Pastur criterion assumes i.i.d.
rows and roughly isotropic noise; heteroscedastic or heavy-tailed noise inflates the rank.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get

from ._common import (
    claim,
    data_matrix,
    degree_preserving_null,
    empirical_p,
    ev,
    graph_from_frame,
    inconclusive,
    louvain,
    network_viz,
    standardize,
    viz,
)


def _corr_graph(X: np.ndarray, names: list[str]) -> tuple[nx.Graph, np.ndarray]:
    rho = np.atleast_2d(stats.spearmanr(X).statistic)  # callers guarantee >= 3 columns
    G = nx.Graph()
    G.add_nodes_from(names)
    d = len(names)
    for i in range(d):
        for j in range(i + 1, d):
            w = abs(float(rho[i, j]))
            if w > 0:
                G.add_edge(names[i], names[j], weight=w)
    return G, rho


class StructuralDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="structural_discovery",
        number=2,
        name="Structural Discovery Engine",
        category="pattern_and_structure",
        description="Finds organisation among variables or nodes: modules of mutually dependent variables, the effective "
                    "dimensionality of a data matrix and communities in graphs, each tested against a null model.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "graph"],
        algorithms=[
            algo("variable_communities", "Variable communities on a correlation graph",
                 "Louvain on |Spearman rho| between variables; modularity vs independent-column-permutation null.",
                 references=["Blondel et al. (2008) J. Stat. Mech. P10008", "Newman (2006) PNAS 103:8577"],
                 parameters={"n_null": {"type": "int", "default": 49}, "alpha": {"type": "float", "default": 0.05},
                             "resolution": {"type": "float", "default": 1.0}},
                 limitations=["needs at least 4 variables", "marginal (not partial) dependence"]),
            algo("effective_rank", "Effective rank with a noise floor",
                 "Eigenvalues of the correlation matrix above the Marchenko-Pastur edge; entropy effective rank.",
                 references=["Marchenko & Pastur (1967) Math. USSR-Sbornik 1:457", "Roy & Vetterli (2007) EUSIPCO"],
                 limitations=["assumes i.i.d. rows and homoscedastic noise", "finite-n fluctuations near the edge (Tracy-Widom)"]),
            algo("graph_communities", "Graph communities vs configuration model",
                 "Louvain communities of an edge-list graph; modularity vs degree-preserving rewired graphs.",
                 references=["Blondel et al. (2008) J. Stat. Mech. P10008", "Maslov & Sneppen (2002) Science 296:910"],
                 parameters={"n_null": {"type": "int", "default": 29}, "alpha": {"type": "float", "default": 0.05},
                             "source_column": {"type": "str", "default": "source"},
                             "target_column": {"type": "str", "default": "target"},
                             "weight_column": {"type": "str", "default": "weight"}},
                 limitations=["null graphs are unweighted; weighted modularity is compared with unweighted nulls when "
                              "weights are present", "Louvain resolution limit"]),
        ],
        input_schema={"feature_variables": "numeric columns (default all numeric)",
                      "graph": "or an edge list with columns source, target[, weight]"},
        output_claim_types=[ClaimType.STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="column-permutation null for variable modules, Marchenko-Pastur noise edge for rank, "
                               "degree-preserving rewiring null for graph communities",
        limitations=["structure is descriptive and associational"],
        references=["Fortunato (2010) Phys. Rep. 486:75"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["network", "scree", "modularity_null"],
    )

    def _algo_variable_communities(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                   result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=20, min_cols=4)
        n_null = config_get(request, "n_null", 49, lo=9, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        res = config_get(request, "resolution", 1.0, lo=0.01, hi=10.0)
        seed = request.random_seed
        G, rho = _corr_graph(X, names)
        comms, q = louvain(G, seed, res)
        rng = np.random.default_rng(seed)
        null = []
        for r in range(n_null):
            ctx.report(r / n_null, "permutation null")
            Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
            Gp, _ = _corr_graph(Xp, names)
            null.append(louvain(Gp, seed + r + 1, res)[1])
        null = np.asarray(null)
        p = empirical_p(q, null)
        groups = {n: i for i, c in enumerate(comms) for n in c}
        comm_list = [sorted(c) for c in sorted(comms, key=lambda c: (-len(c), sorted(c)))]
        within = []
        for c in comm_list:
            idx = [names.index(v) for v in c]
            if len(idx) > 1:
                sub = np.abs(rho[np.ix_(idx, idx)])
                within.append(float(sub[np.triu_indices(len(idx), 1)].mean()))
            else:
                within.append(float("nan"))
        result.metrics.update(n=len(X), n_variables=len(names), modularity=q, null_modularity_mean=float(null.mean()),
                              null_modularity_q95=float(np.quantile(null, 0.95)), p_value=p, communities=comm_list,
                              mean_within_abs_rho=within)
        result.visualizations.append(network_viz(G, groups, "Variable graph (|Spearman rho|) coloured by community"))
        result.visualizations.append({"type": "heatmap", "title": "Spearman correlation", "z": np.round(rho, 4).tolist(),
                                      "x": names, "y": names})
        e = ev("null_model", f"modularity {q:.3f} vs independent-permutation null (mean {null.mean():.3f}, 95th pct "
               f"{np.quantile(null, 0.95):.3f}); p = {p:.3g}", supports=p <= alpha, observed=q, null=null, p_value=p)
        multi = [c for c in comm_list if len(c) > 1]
        if p > alpha or len(multi) == 0 or len(comm_list) < 2:
            inconclusive(result, f"Variable modularity {q:.3f} is not above the permutation null (p={p:.3g}).",
                         "No modular organisation of the variables beyond chance.", evidence=[e], variables=names,
                         assumptions=["rows are i.i.d."], data={"modularity": q, "p_value": p})
            return
        result.summary = f"{len(comm_list)} variable communities (modularity {q:.3f}, permutation p={p:.3g})."
        result.claims.append(claim(
            f"The variables form {len(comm_list)} communities of mutually dependent variables: "
            + "; ".join("{" + ", ".join(c) + "}" for c in comm_list) + ".",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=names,
            assumptions=["rows are i.i.d. observations", "rank correlation captures the relevant (monotone) dependence"],
            limitations=["communities reflect marginal association, not direct or causal links",
                         "Louvain is a heuristic; other partitions with similar modularity can exist"],
            falsification=["modularity on new data not above the permutation null",
                           "within-community correlations vanish in independent samples"],
            support=[e], data={"communities": comm_list, "modularity": q, "p_value": p, "mean_within_abs_rho": within},
        ))

    def _algo_effective_rank(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                             result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=10, min_cols=2)
        n, d = X.shape
        Z = standardize(X)
        ev_ = np.linalg.svd(Z / np.sqrt(n - 1), compute_uv=False) ** 2  # eigenvalues of the correlation matrix
        gamma = d / n
        edge = (1 + np.sqrt(gamma)) ** 2
        k = int(np.sum(ev_ > edge))
        pnorm = ev_ / ev_.sum()
        pnorm = pnorm[pnorm > 0]
        erank = float(np.exp(-np.sum(pnorm * np.log(pnorm))))
        result.metrics.update(n=n, d=d, eigenvalues=ev_, marchenko_pastur_edge=edge, rank_above_noise=k,
                              entropy_effective_rank=erank, explained_by_signal=float(ev_[:k].sum() / d) if k else 0.0)
        result.visualizations.append(viz("bar", "Correlation eigenvalues vs Marchenko-Pastur edge", np.arange(1, d + 1), ev_,
                                         "component", "eigenvalue", threshold=edge))
        if gamma > 0.5:
            result.warnings.append(f"d/n = {gamma:.2f} is large; the noise edge is wide and weak structure is hidden")
        e = ev("null_model", f"{k} eigenvalue(s) above the Marchenko-Pastur noise edge {edge:.3f} (d/n={gamma:.3f})",
               supports=k > 0, eigenvalues=ev_[: min(d, 20)], edge=edge)
        if k == 0:
            inconclusive(result, "No eigenvalue exceeds the Marchenko-Pastur noise edge.",
                         "The data matrix shows no low-rank structure distinguishable from noise.", evidence=[e],
                         variables=names, assumptions=["i.i.d. rows, homoscedastic noise"],
                         data={"entropy_effective_rank": erank})
            return
        result.summary = f"Effective rank {k} of {d} (Marchenko-Pastur edge {edge:.3f}); entropy effective rank {erank:.2f}."
        result.claims.append(claim(
            f"The {d} variables are dominated by {k} dimension(s) above the noise floor "
            f"({100 * ev_[:k].sum() / d:.1f}% of total variance).",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=names,
            assumptions=["rows are i.i.d.", "noise is roughly isotropic after standardisation", "n and d are large enough for "
                         "the Marchenko-Pastur asymptotics"],
            limitations=["eigenvalues just above the edge may be finite-sample fluctuations (Tracy-Widom scale)",
                         "rank says how many directions, not what they mean"],
            falsification=["the leading eigenvalues fall below the edge in independent data"],
            support=[e], data={"rank": k, "eigenvalues": ev_, "edge": edge, "entropy_effective_rank": erank},
        ))

    def _algo_graph_communities(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                result: DiscoveryResult) -> None:
        G = graph_from_frame(request, frame)
        n_null = config_get(request, "n_null", 29, lo=9, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        seed = request.random_seed
        comms, q = louvain(G, seed)
        weighted = any(abs(d.get("weight", 1.0) - 1.0) > 1e-12 for _, _, d in G.edges(data=True))
        q_cmp = q if not weighted else louvain(_unweighted(G), seed)[1]
        rng = np.random.default_rng(seed)
        null = []
        for r in range(n_null):
            ctx.report(r / n_null, "configuration-model null")
            null.append(louvain(degree_preserving_null(G, rng), seed + r + 1)[1])
        null = np.asarray(null)
        p = empirical_p(q_cmp, null)
        z = float((q_cmp - null.mean()) / (null.std(ddof=1) + 1e-12))
        groups = {n: i for i, c in enumerate(comms) for n in c}
        comm_list = [sorted(map(str, c)) for c in sorted(comms, key=lambda c: -len(c))]
        result.metrics.update(n_nodes=G.number_of_nodes(), n_edges=G.number_of_edges(), modularity=q,
                              modularity_tested=q_cmp, null_modularity_mean=float(null.mean()), z_score=z, p_value=p,
                              n_communities=len(comms), community_sizes=[len(c) for c in comm_list],
                              membership={str(k): v for k, v in groups.items()})
        result.visualizations.append(network_viz(G, groups, "Graph coloured by Louvain community"))
        result.visualizations.append(viz("bar", "Modularity: observed vs configuration-model null",
                                         ["observed", "null mean", "null 95th pct"],
                                         [q_cmp, float(null.mean()), float(np.quantile(null, 0.95))], "", "modularity"))
        if weighted:
            result.warnings.append("weights present: the null comparison uses the unweighted topology")
        e = ev("null_model", f"modularity {q_cmp:.3f} vs degree-preserving null mean {null.mean():.3f} (z={z:.1f}); p={p:.3g}",
               supports=p <= alpha, observed=q_cmp, null=null, p_value=p, z=z)
        if p > alpha or len(comms) < 2:
            inconclusive(result, f"Modularity {q_cmp:.3f} is not above the configuration-model null (p={p:.3g}).",
                         "No community structure beyond that expected from the degree sequence.", evidence=[e],
                         assumptions=["edges are observed without systematic sampling bias"], data={"p_value": p})
            return
        result.summary = f"{len(comms)} communities (modularity {q:.3f}, z={z:.1f} vs configuration model, p={p:.3g})."
        result.claims.append(claim(
            f"The graph has {len(comms)} communities (sizes {[len(c) for c in comm_list]}) with modularity {q:.3f}, above the "
            "degree-preserving null.",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED,
            assumptions=["the edge list is a complete observation of the graph", "modularity is an appropriate quality function"],
            limitations=["resolution limit: small communities may be merged", "Louvain partitions vary between runs",
                         "community membership does not imply functional similarity"],
            falsification=["modularity not above rewired nulls on an independent snapshot of the graph"],
            support=[e], data={"communities": comm_list[:200], "modularity": q, "p_value": p, "z": z},
        ))


def _unweighted(G: nx.Graph) -> nx.Graph:
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from(G.edges(), weight=1.0)
    return H

