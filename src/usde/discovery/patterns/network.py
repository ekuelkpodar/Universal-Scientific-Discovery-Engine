"""Module 4: Network Discovery Engine.

Algorithms
----------
``correlation_network``          Pairwise Pearson (or Spearman) correlations with Fisher-z tests
                                 and Benjamini-Hochberg FDR; edges carry r, a 95% CI and q.
``partial_correlation_network``  Conditional-independence graph. ``method=precision`` (n >> d):
                                 partial correlations from the inverse covariance with Fisher-z
                                 tests (n - d - 1 degrees of freedom) and BH; ``method=glasso``:
                                 GraphicalLassoCV penalty, edges kept when selected in >= 80% of
                                 half-size subsample refits (stability selection). Edge confidence is the
                                 resampling selection frequency in both cases.
``mutual_information_network``   kNN (Kraskov) mutual information on copula-normalised variables;
                                 p-values against a pooled null of permuted pairs; BH.
``link_prediction``              For graph datasets: hold out 10% of edges, score held-out edges
                                 and sampled non-edges with common neighbours, Jaccard,
                                 Adamic-Adar and preferential attachment; AUC with a one-sided
                                 Mann-Whitney test, repeated over random splits.

Assumptions and limitations
---------------------------
Edges are statistical associations (marginal or conditional), never causal arrows. The
partial-correlation graph equals the conditional-independence graph only for Gaussian data.
Unmeasured variables create edges between their descendants. Link prediction quantifies how
predictable missing links are from local topology; it does not identify why links form.
"""

from __future__ import annotations

import itertools
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import roc_auc_score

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
from usde.validation.metrics import benjamini_hochberg

from ._common import claim, data_matrix, ev, graph_from_frame, inconclusive, network_viz, standardize, viz

_ASSOC_ASSUMPTIONS = ["rows are i.i.d. observations", "no strong outliers dominate the dependence estimates"]
_ASSOC_LIMITS = ["edges are associations, not causal links", "unmeasured common causes create edges"]


def partial_correlations(X: np.ndarray) -> np.ndarray:
    P = np.linalg.pinv(np.cov(X, rowvar=False))
    d = np.sqrt(np.diag(P))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


def _edges_to_graph(names: list[str], edges: list[dict]) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(names)
    for e in edges:
        G.add_edge(e["source"], e["target"], weight=abs(e["weight"]))
    return G


class NetworkDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="network_discovery",
        number=4,
        name="Network Discovery Engine",
        category="pattern_and_structure",
        description="Infers association networks among variables (marginal, partial-correlation and mutual-information "
                    "graphs with per-edge confidence) and evaluates the predictability of links in observed graphs.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "graph"],
        algorithms=[
            algo("correlation_network", "Correlation network", "Fisher-z tests on Pearson/Spearman correlations, BH FDR.",
                 references=["Fisher (1921) Metron 1:3", "Benjamini & Hochberg (1995) JRSS-B 57:289"],
                 parameters={"method": {"type": "str", "default": "pearson"}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["marginal correlation includes indirect associations"]),
            algo("partial_correlation_network", "Partial-correlation (Gaussian graphical model) network",
                 "Precision-matrix Fisher-z tests (n >> d) or GraphicalLassoCV with bootstrap stability selection.",
                 references=["Dempster (1972) Biometrics 28:157", "Friedman, Hastie & Tibshirani (2008) Biostatistics 9:432",
                             "Meinshausen & Bühlmann (2010) JRSS-B 72:417"],
                 parameters={"method": {"type": "str", "default": "auto (precision if n > d + 20 else glasso)"},
                             "alpha": {"type": "float", "default": 0.05}, "n_boot": {"type": "int", "default": 50},
                             "stability_threshold": {"type": "float", "default": 0.8}},
                 limitations=["conditional independence is exact only for Gaussian data"]),
            algo("mutual_information_network", "Mutual-information network",
                 "Kraskov kNN mutual information on normal scores; pooled permutation null; BH.", ModuleStatus.EXPERIMENTAL,
                 references=["Kraskov, Stögbauer & Grassberger (2004) Phys. Rev. E 69:066138"],
                 parameters={"n_null": {"type": "int", "default": 200}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["kNN estimator is biased in small samples", "the pooled null assumes exchangeable margins "
                              "after the copula transform", "includes indirect dependence"]),
            algo("link_prediction", "Topological link prediction",
                 "Held-out edges vs non-edges scored by common neighbours, Jaccard, Adamic-Adar, preferential attachment.",
                 references=["Liben-Nowell & Kleinberg (2007) JASIST 58:1019", "Adamic & Adar (2003) Social Networks 25:211"],
                 parameters={"test_fraction": {"type": "float", "default": 0.1}, "n_splits": {"type": "int", "default": 5}},
                 limitations=["local indices only", "undirected, unweighted topology"]),
        ],
        input_schema={"feature_variables": "numeric columns (default all numeric)",
                      "graph": "edge list with source, target for link_prediction"},
        output_claim_types=[ClaimType.NETWORK, ClaimType.PREDICTIVE, ClaimType.NULL_RESULT],
        validation_methodology="Fisher-z tests with BH FDR, bootstrap edge stability, permutation null for MI, held-out "
                               "edge AUC with Mann-Whitney tests",
        limitations=["association networks do not encode causal direction"],
        references=["Lauritzen (1996) Graphical Models"],
        resources=ResourceRequirements(typical_runtime_s=4),
        visualizations=["network", "heatmap"],
    )

    # ------------------------------------------------------------------ marginal
    def _algo_correlation_network(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                  result: DiscoveryResult) -> None:
        if _edge_list_guard(self, request, frame, ctx, result):
            return
        X, names = data_matrix(request, frame, min_rows=10, min_cols=2)
        n, d = X.shape
        method = str(request.configuration.get("method", "pearson"))
        if method not in ("pearson", "spearman"):
            raise InputValidationError("method must be 'pearson' or 'spearman'")
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        Z = standardize(X) if method == "pearson" else standardize(np.apply_along_axis(stats.rankdata, 0, X))
        R = np.corrcoef(Z, rowvar=False)
        se = (1.03 if method == "spearman" else 1.0) / np.sqrt(n - 3)
        pairs = list(itertools.combinations(range(d), 2))
        r = np.array([R[i, j] for i, j in pairs])
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        p = 2 * stats.norm.sf(np.abs(z) / se)
        rej, q = benjamini_hochberg(p, alpha)
        edges = []
        for (i, j), rr, zz, pp, qq, ok in zip(pairs, r, z, p, q, rej, strict=True):
            if ok:
                edges.append({"source": names[i], "target": names[j], "weight": float(rr),
                              "ci95": [float(np.tanh(zz - 1.96 * se)), float(np.tanh(zz + 1.96 * se))],
                              "p_value": float(pp), "q_value": float(qq)})
        self._finish_association(result, names, edges, len(pairs), f"{method} correlation", alpha,
                                 EpistemicStatus.STATISTICALLY_SUPPORTED, R)

    # ------------------------------------------------------------------ partial
    def _algo_partial_correlation_network(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                          result: DiscoveryResult) -> None:
        if _edge_list_guard(self, request, frame, ctx, result):
            return
        X, names = data_matrix(request, frame, min_rows=20, min_cols=3)
        n, d = X.shape
        Z = standardize(X)
        method = str(request.configuration.get("method", "auto"))
        if method == "auto":
            method = "precision" if n > d + 20 else "glasso"
        if method not in ("precision", "glasso"):
            raise InputValidationError("method must be 'auto', 'precision' or 'glasso'")
        if method == "precision" and n <= d + 5:
            raise InputValidationError("method 'precision' needs n > d + 5; use 'glasso'")
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        n_boot = config_get(request, "n_boot", 50, lo=10, hi=1000)
        thr = config_get(request, "stability_threshold", 0.8, lo=0.5, hi=1.0)
        pairs = list(itertools.combinations(range(d), 2))
        rng = np.random.default_rng(request.random_seed)

        def select_precision(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            Rp = partial_correlations(M)
            r = np.array([Rp[i, j] for i, j in pairs])
            zz = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(len(M) - d - 1)
            pv = 2 * stats.norm.sf(np.abs(zz))
            rej, qv = benjamini_hochberg(pv, alpha)
            return rej, r, np.column_stack([pv, qv])

        if method == "precision":
            sel, r, pq = select_precision(Z)
            pen = None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                cv = GraphicalLassoCV(cv=5).fit(Z)
            pen = float(cv.alpha_)
            Rp = -cv.precision_ / np.outer(np.sqrt(np.diag(cv.precision_)), np.sqrt(np.diag(cv.precision_)))
            r = np.array([Rp[i, j] for i, j in pairs])
            sel = np.abs(r) > 1e-8
            pq = np.full((len(pairs), 2), np.nan)
        freq = np.zeros(len(pairs))
        for b in range(n_boot):
            ctx.report(b / n_boot, "bootstrap edge stability")
            # bootstrap for the precision test; half-size subsamples (stability selection) for the lasso
            idx = rng.integers(0, n, n) if method == "precision" else rng.choice(n, n // 2, replace=False)
            Zb = Z[idx]
            if method == "precision":
                freq += select_precision(Zb)[0]
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        P = GraphicalLasso(alpha=pen, max_iter=200).fit(Zb).precision_
                except (FloatingPointError, ValueError):
                    continue
                freq += np.array([abs(P[i, j]) > 1e-8 for i, j in pairs])
        freq /= n_boot
        keep = sel & (freq >= thr) if method == "glasso" else sel
        edges = []
        for k, (i, j) in enumerate(pairs):
            if keep[k]:
                e = {"source": names[i], "target": names[j], "weight": float(r[k]), "bootstrap_frequency": float(freq[k])}
                if method == "precision":
                    e.update(p_value=float(pq[k, 0]), q_value=float(pq[k, 1]))
                edges.append(e)
        result.metrics.update(method=method, glasso_alpha=pen, n_boot=n_boot)
        if n < 5 * d:
            result.warnings.append(f"n={n} is small relative to d={d}; partial correlations are noisy")
        Rfull = np.eye(d)
        for k, (i, j) in enumerate(pairs):
            Rfull[i, j] = Rfull[j, i] = r[k]
        status = EpistemicStatus.STATISTICALLY_SUPPORTED
        self._finish_association(result, names, edges, len(pairs),
                                 "partial correlation" + (" (graphical lasso)" if method == "glasso" else ""), alpha, status,
                                 Rfull, conditional=True)

    # ------------------------------------------------------------------ mutual information
    def _algo_mutual_information_network(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                         result: DiscoveryResult) -> None:
        if _edge_list_guard(self, request, frame, ctx, result):
            return
        X, names = data_matrix(request, frame, min_rows=30, min_cols=2, max_rows=20000)
        n, d = X.shape
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        n_null = config_get(request, "n_null", 200, lo=50, hi=5000)
        seed = request.random_seed
        U = np.column_stack([stats.norm.ppf((stats.rankdata(X[:, j]) - 0.5) / n) for j in range(d)])
        MI = np.zeros((d, d))
        for j in range(d):
            ctx.report(0.5 * j / d, "mutual information")
            MI[:, j] = mutual_info_regression(U, U[:, j], n_neighbors=3, random_state=seed)
        MI = (MI + MI.T) / 2
        rng = np.random.default_rng(seed)
        null = []
        for b in range(n_null):
            if b % 20 == 0:
                ctx.report(0.5 + 0.5 * b / n_null, "permutation null")
            i, j = rng.choice(d, 2, replace=False)
            null.append(mutual_info_regression(U[:, [i]], rng.permutation(U[:, j]), n_neighbors=3, random_state=seed)[0])
        null = np.sort(np.asarray(null))
        pairs = list(itertools.combinations(range(d), 2))
        mi = np.array([MI[i, j] for i, j in pairs])
        p = (1 + len(null) - np.searchsorted(null, mi, side="left")) / (1 + len(null))
        rej, q = benjamini_hochberg(p, alpha)
        edges = [{"source": names[i], "target": names[j], "weight": float(m), "p_value": float(pp), "q_value": float(qq)}
                 for (i, j), m, pp, qq, ok in zip(pairs, mi, p, q, rej, strict=True) if ok]
        result.metrics["null_mi_q95"] = float(np.quantile(null, 0.95))
        if len(pairs) * (1 / (n_null + 1)) > alpha * 5:
            result.warnings.append("permutation p-value resolution is coarse relative to the number of tests; increase n_null")
        self._finish_association(result, names, edges, len(pairs), "mutual information (nats)", alpha,
                                 EpistemicStatus.STATISTICALLY_SUPPORTED, MI)

    def _finish_association(self, result: DiscoveryResult, names: list[str], edges: list[dict], n_tests: int, what: str,
                            alpha: float, status: EpistemicStatus, M: np.ndarray, conditional: bool = False) -> None:
        G = _edges_to_graph(names, edges)
        result.metrics.update(n_variables=len(names), n_pairs_tested=n_tests, n_edges=len(edges), edges=edges,
                              density=nx.density(G), degree={k: int(v) for k, v in G.degree()})
        result.visualizations.append(network_viz(G, None, f"{what} network"))
        result.visualizations.append({"type": "heatmap", "title": what, "z": np.round(M, 4).tolist(), "x": names, "y": names})
        if not edges:
            inconclusive(result, f"No {what} edge survives the significance/stability criteria ({n_tests} pairs tested).",
                         f"No {what} links among {', '.join(names)} were detected.", variables=names,
                         assumptions=_ASSOC_ASSUMPTIONS)
            return
        result.warnings.append(f"{n_tests} pairs tested; multiplicity controlled by Benjamini-Hochberg / stability selection")
        result.summary = f"{len(edges)} {what} edge(s) among {len(names)} variables."
        result.claims.append(claim(
            f"{'Conditional' if conditional else 'Marginal'} {what} network with {len(edges)} edge(s): "
            + ", ".join(f"{e['source']}–{e['target']}" for e in edges[:30]) + ("…" if len(edges) > 30 else ""),
            ClaimType.NETWORK, status, variables=names,
            assumptions=[*_ASSOC_ASSUMPTIONS, *(["multivariate Gaussian data (partial correlation = conditional dependence)"]
                                                 if conditional else [])],
            limitations=[*_ASSOC_LIMITS, *([] if conditional else ["marginal associations include indirect paths"])],
            falsification=["edges fail to replicate in independent data", "edge signs reverse on new data"],
            support=[ev("statistical_test", f"{len(edges)} of {n_tests} pairs significant/stable at level {alpha}",
                        n_tests=n_tests, n_edges=len(edges))],
            data={"edges": edges, "n_tests": n_tests},
        ))

    # ------------------------------------------------------------------ link prediction
    def _algo_link_prediction(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                              result: DiscoveryResult) -> None:
        G = graph_from_frame(request, frame, min_nodes=10)
        frac = config_get(request, "test_fraction", 0.1, lo=0.02, hi=0.5)
        n_splits = config_get(request, "n_splits", 5, lo=1, hi=50)
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        edges = list(G.edges())
        if len(edges) < 20:
            raise InputValidationError("link prediction needs at least 20 edges")
        nodes = list(G.nodes())
        rng = np.random.default_rng(request.random_seed)
        idx_fns = {
            "common_neighbours": lambda H, pr: [len(list(nx.common_neighbors(H, u, v))) for u, v in pr],
            "jaccard": lambda H, pr: [s for _, _, s in nx.jaccard_coefficient(H, pr)],
            "adamic_adar": lambda H, pr: [s for _, _, s in nx.adamic_adar_index(H, pr)],
            "preferential_attachment": lambda H, pr: [s for _, _, s in nx.preferential_attachment(H, pr)],
        }
        aucs: dict[str, list[float]] = {k: [] for k in idx_fns}
        pvals: dict[str, list[float]] = {k: [] for k in idx_fns}
        for s in range(n_splits):
            ctx.report(s / n_splits, f"split {s + 1}")
            m = max(5, int(frac * len(edges)))
            test_idx = rng.choice(len(edges), m, replace=False)
            pos = [edges[i] for i in test_idx]
            H = G.copy()
            H.remove_edges_from(pos)
            neg = set()
            while len(neg) < m:
                u, v = rng.choice(len(nodes), 2, replace=False)
                a, b = nodes[u], nodes[v]
                if not G.has_edge(a, b):
                    neg.add((a, b))
            neg = list(neg)
            y = np.r_[np.ones(m), np.zeros(m)]
            for k, fn in idx_fns.items():
                sc = np.asarray(fn(H, pos + neg), float)
                aucs[k].append(float(roc_auc_score(y, sc)))
                pvals[k].append(float(stats.mannwhitneyu(sc[:m], sc[m:], alternative="greater").pvalue))
        summary = {k: {"auc_mean": float(np.mean(v)), "auc_sd": float(np.std(v)), "median_p": float(np.median(pvals[k]))}
                   for k, v in aucs.items()}
        best = max(summary, key=lambda k: summary[k]["auc_mean"])
        result.metrics.update(n_nodes=len(nodes), n_edges=len(edges), indices=summary, best_index=best, n_splits=n_splits)
        result.visualizations.append(viz("bar", "Held-out link-prediction AUC", list(summary),
                                         [v["auc_mean"] for v in summary.values()], "index", "AUC"))
        b = summary[best]
        bonf = alpha / len(idx_fns)
        e = ev("held_out_validation", f"{best}: mean AUC {b['auc_mean']:.3f} ± {b['auc_sd']:.3f} over {n_splits} splits; "
               f"median Mann-Whitney p={b['median_p']:.3g} (Bonferroni level {bonf:.3g})",
               supports=b["median_p"] < bonf and b["auc_mean"] > 0.55, **b)
        if not (b["median_p"] < bonf and b["auc_mean"] > 0.55):
            inconclusive(result, f"Held-out links are not predictable from local topology (best AUC {b['auc_mean']:.3f}).",
                         "Missing links are not predictable from neighbourhood structure.", evidence=[e],
                         assumptions=["held-out edges are missing at random"])
            return
        result.summary = f"Held-out links predictable by {best} (AUC {b['auc_mean']:.3f})."
        result.claims.append(claim(
            f"Links in this graph are predictable from local topology: {best} ranks held-out edges above non-edges "
            f"(AUC {b['auc_mean']:.3f}).",
            ClaimType.PREDICTIVE, EpistemicStatus.MODEL_SUPPORTED,
            assumptions=["held-out edges are missing completely at random", "non-edges are true absences"],
            limitations=["predictability does not explain link formation", "AUC on random hold-outs can overstate performance "
                         "for temporally evolving graphs"],
            falsification=["AUC near 0.5 on links that appear later in time"],
            support=[e], data={"indices": summary, "best_index": best},
        ))


def _edge_list_guard(module: NetworkDiscovery, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                     result: DiscoveryResult) -> bool:
    """An edge list (source/target node ids) is not a table of variables: correlating node-id columns is meaningless.
    Without an explicit algorithm such data goes to link prediction; with an association algorithm and no named
    feature columns it is refused. Returns True when the request was handled here."""
    cols = {str(c).lower() for c in frame.columns}
    if request.feature_variables or not {"source", "target"} <= cols:
        return False
    if request.algorithm is None:
        result.algorithm = "link_prediction"
        result.warnings.append("dataset is an edge list; ran link_prediction instead of an association network")
        module._algo_link_prediction(request, frame, ctx, result)
        return True
    raise InputValidationError("dataset looks like an edge list (source/target node ids); association networks need a "
                               "table of variables. Use algorithm 'link_prediction', or name feature_variables explicitly.")
