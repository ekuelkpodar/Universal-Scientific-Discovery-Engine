"""Module 5: Topological Discovery Engine.

Algorithms
----------
``persistent_homology_h0``  Exact 0-dimensional persistent homology of the Vietoris-Rips
                            filtration of a point cloud. H0 classes are born at 0 and die when
                            union-find merges components, i.e. at the edge lengths of the
                            Euclidean minimum spanning tree (Kruskal). Returns the persistence
                            diagram, the Betti-0 curve and the number of "long-lived" components:
                            bars are divided by the median MST edge and tested sequentially:
                            with k components accepted, the (k+1)-th longest bar must exceed the
                            95th percentile of the same bar in clouds drawn from a k-component
                            Gaussian mixture fitted to the current components (parametric
                            bootstrap; k = 0 is one Gaussian with the data's mean and covariance).
                            Conservative: merged clusters inflate the reference, so components can
                            be under-counted. Components are counted at the accepted scale; those smaller than ``min_component_size`` are reported as
                            isolated points (outliers), not structure.
``persistent_homology_rips``  H0 and H1 of the Vietoris-Rips filtration via ripser (optional);
                            H1 bars are compared with the longest H1 bar of the same Gaussian
                            reference.

Assumptions and limitations
---------------------------
Persistence is computed on (optionally standardised) Euclidean coordinates; results depend on
the metric and scaling. The Gaussian reference is a "no topology beyond one blob" null; it is
conservative for heavy-tailed data (outliers create long H0 bars in the null as well) and does
not test against other shapes. Topological features describe the sample's shape, not the
mechanism producing it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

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

from ._clustering import gaussian_reference
from ._common import cap, claim, data_matrix, empirical_p, ev, inconclusive, standardize, viz


def h0_persistence(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deaths of finite H0 bars (sorted descending) and the MST edges (i, j) in the same order.

    Kruskal's algorithm with union-find over all pairwise distances; equivalent to the MST.
    """
    D = squareform(pdist(X))
    T = minimum_spanning_tree(D).tocoo()
    order = np.argsort(-T.data)
    return T.data[order], np.column_stack([T.row[order], T.col[order]])


def union_find_components(n: int, edges: np.ndarray, deaths: np.ndarray, scale: float) -> np.ndarray:
    """Component labels after adding all edges with length < scale."""
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (i, j), d in zip(edges, deaths, strict=True):
        if d < scale:
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return lab


def _mixture_reference(X: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian reference with one component per label (same size, mean and covariance as that group)."""
    out = []
    ridge = 1e-12 * (float(np.var(X)) + 1.0)
    for g in np.unique(labels):
        G = X[labels == g]
        if len(G) < 3:
            out.append(G)  # isolated points are reproduced as they are
            continue
        cov = np.atleast_2d(np.cov(G, rowvar=False)) + ridge * np.eye(X.shape[1])
        out.append(rng.multivariate_normal(G.mean(axis=0), cov, size=len(G), method="svd"))
    return np.vstack(out)


class TopologicalDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="topological_discovery",
        number=5,
        name="Topological Discovery Engine",
        category="pattern_and_structure",
        description="Persistent homology of point clouds: connected components (H0, exact) and loops (H1, via ripser) "
                    "that persist across scales, compared with a single-Gaussian reference.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "point_cloud"],
        algorithms=[
            algo("persistent_homology_h0", "Exact H0 persistent homology", "Union-find over the Vietoris-Rips filtration "
                 "(MST deaths), persistence diagram, Betti-0 curve, Gaussian-reference null.",
                 references=["Edelsbrunner, Letscher & Zomorodian (2002) Discrete Comput. Geom. 28:511",
                             "Carlsson (2009) Bull. AMS 46:255"],
                 parameters={"standardize": {"type": "bool", "default": True}, "n_null": {"type": "int", "default": 19},
                             "alpha": {"type": "float", "default": 0.05}},
                 limitations=["O(n^2) memory; at most 3000 points", "dimension 0 only"]),
            algo("persistent_homology_rips", "Vietoris-Rips H0/H1 (ripser)", "ripser persistence up to dimension 1 with the "
                 "Gaussian-reference null for the longest H1 bar.", ModuleStatus.EXPERIMENTAL, requires=["ripser"],
                 references=["Bauer (2021) J. Appl. Comput. Topol. 5:391"],
                 parameters={"n_null": {"type": "int", "default": 19}, "max_points": {"type": "int", "default": 1000}},
                 limitations=["not exercised by the test-suite when ripser is absent", "cubic worst-case cost"]),
        ],
        input_schema={"feature_variables": "coordinate columns (default all numeric)"},
        output_claim_types=[ClaimType.STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="single-Gaussian reference point clouds with the data's mean and covariance; bars must outlive "
                               "the 95th percentile of the reference's longest bar",
        limitations=["scale- and metric-dependent", "the null is one specific shape (a Gaussian blob)"],
        references=["Ghrist (2008) Bull. AMS 45:61"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["persistence_diagram", "betti_curve"],
    )

    def _points(self, request: DiscoveryRequest, frame: pd.DataFrame, max_rows: int) -> tuple[np.ndarray, list[str]]:
        X, names = data_matrix(request, frame, min_rows=10, max_rows=max_rows)
        if config_get(request, "standardize", True):
            X = standardize(X)
        return X, names

    def _algo_persistent_homology_h0(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                     result: DiscoveryResult) -> None:
        X, names = self._points(request, frame, 3000)
        n = len(X)
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        deaths, mst_edges = h0_persistence(X)
        rng = np.random.default_rng(request.random_seed)
        # Statistic: finite bars divided by the median MST edge (typical neighbour spacing); much more powerful than
        # absolute lengths. Test: sequential parametric bootstrap. With k components accepted, the reference is a
        # mixture of k Gaussians fitted to those components (same sizes, means and covariances); the (k+1)-th longest
        # observed bar must exceed the 95th percentile of the (k+1)-th longest reference bar to accept another split.
        # A component that merges several true clusters is fitted by one wide Gaussian, which makes the test
        # conservative: it may under-count components, but it rarely invents them.
        scale = float(np.median(deaths)) or 1.0
        rel = deaths / scale
        k_max = int(min(config_get(request, "max_components", 12, lo=2, hi=50), len(deaths)))
        null_max, rank_thr, n_sig = [], [], 0
        while n_sig < k_max:
            cut_k = float(0.5 * (deaths[n_sig - 1] + deaths[n_sig])) if n_sig else float(deaths[0]) + 1.0
            groups = union_find_components(n, mst_edges, deaths, cut_k)
            ref_bars = []
            for r in range(n_null):
                ctx.report(min(0.95, (n_sig + r / n_null) / k_max), f"reference with {n_sig + 1} component(s)")
                d0 = h0_persistence(_mixture_reference(X, groups, rng))[0]
                if n_sig == 0:
                    null_max.append(d0[0])
                d0 = d0 / (float(np.median(d0)) or 1.0)
                ref_bars.append(d0[n_sig] if len(d0) > n_sig else 0.0)
            q = float(np.quantile(ref_bars, 1 - alpha))
            rank_thr.append(q)
            if rel[n_sig] <= q:
                break
            n_sig += 1
        null_max = np.asarray(null_max)
        thr = float(np.quantile(null_max, 1 - alpha))
        cut = float(0.5 * (deaths[n_sig - 1] + deaths[n_sig])) if 0 < n_sig < len(deaths) else float(deaths[0]) + 1.0
        min_size = config_get(request, "min_component_size", max(3, int(0.02 * n)), lo=1)
        # components at the accepted cut scale; tiny ones are isolated points/outliers, not structure
        labels = union_find_components(n, mst_edges, deaths, cut)
        sizes = np.bincount(labels)
        big = np.flatnonzero(sizes >= min_size)
        n_small = int(np.sum(sizes < min_size))
        long_lived = deaths[:n_sig]
        p_top = empirical_p(float(deaths[0]), null_max)
        n_comp = max(1, len(big))
        grid = np.linspace(0, deaths[0] * 1.05, 200)
        betti0 = [int(1 + np.sum(deaths > s)) for s in grid]
        result.metrics.update(n=n, finite_bars=len(deaths), longest_finite_bar=float(deaths[0]), null_longest_bar_q=thr,
                              null_longest_bar_mean=float(null_max.mean()), p_value_longest=p_top,
                              relative_bars=rel[: n_sig + 3].tolist(), rank_thresholds=rank_thr, cut_scale=cut,
                              n_long_lived_finite_bars=len(long_lived), n_persistent_components=n_comp,
                              component_sizes=sorted(sizes[big].tolist(), reverse=True), n_small_components=n_small,
                              min_component_size=min_size,
                              persistence_diagram_h0=[[0.0, float(d)] for d in deaths[:2000]] + [[0.0, None]])
        result.visualizations.append(viz("scatter", "H0 persistence diagram (birth 0)", np.zeros(min(len(deaths), 5000)),
                                         deaths, "birth", "death", threshold=thr))
        result.visualizations.append(viz("line", "Betti-0 curve", grid, betti0, "scale", "number of components"))
        e = ev("null_model", f"longest finite H0 bar {deaths[0]:.3f} vs Gaussian reference (95th pct of longest bar "
               f"{thr:.3f}); p={p_top:.3g}", supports=n_comp > 1, observed=deaths[:10], null=null_max, p_value=p_top)
        if n_small:
            result.warnings.append(f"{n_small} isolated point group(s) smaller than {min_size} points were separated at the "
                                   "threshold scale; treated as outliers, not components")
        if n_comp <= 1:
            inconclusive(result, "No finite H0 bar outlives the single-Gaussian reference: one connected component.",
                         "The point cloud shows no persistent separation into components beyond a single blob.",
                         evidence=[e], variables=names, assumptions=["Euclidean metric on the given scaling"])
            return
        result.summary = (f"{n_comp} persistent connected components of at least {min_size} points: {n_comp - 1} finite H0 "
                          f"bar(s) outlive the Gaussian reference (threshold {thr:.3f}) besides the infinite bar.")
        result.claims.append(claim(
            f"The point cloud in ({', '.join(names)}) has {n_comp} persistent connected components "
            f"(component sizes {sorted(sizes[big].tolist(), reverse=True)[:10]}; longest finite H0 bars "
            f"{', '.join(f'{d:.3g}' for d in long_lived[:10])} plus one infinite bar).",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=names,
            assumptions=["Euclidean distance on the (standardised) coordinates is the relevant metric",
                         "the sample covers the underlying shape"],
            limitations=["components smaller than min_component_size are treated as outliers",
                         "persistence depends on scaling of the coordinates"],
            falsification=["the bars shrink below the reference threshold in a new sample"],
            support=[e], data={"long_lived_deaths": long_lived, "threshold": thr, "component_sizes": sizes[big],
                               "labels_at_threshold": cap(labels)},
        ))

    def _algo_persistent_homology_rips(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                       result: DiscoveryResult) -> None:  # pragma: no cover - optional dependency
        from ripser import ripser

        max_points = config_get(request, "max_points", 1000, lo=20, hi=5000)
        X, names = self._points(request, frame, max_points)
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        dg = ripser(X, maxdim=1)["dgms"]
        h1 = dg[1]
        pers = np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.zeros(0)
        rng = np.random.default_rng(request.random_seed)
        null = []
        for r in range(n_null):
            ctx.report(r / n_null, "Gaussian reference")
            h = ripser(gaussian_reference(X, rng), maxdim=1)["dgms"][1]
            null.append(float(np.max(h[:, 1] - h[:, 0])) if len(h) else 0.0)
        thr = float(np.quantile(null, 1 - alpha))
        loops = pers[pers > thr]
        result.metrics.update(n=len(X), h1_bars=len(h1), longest_h1=float(pers[0]) if len(pers) else 0.0, null_threshold=thr,
                              n_persistent_loops=len(loops),
                              diagram_h1=[[float(b), float(d)] for b, d in h1[:2000]])
        result.visualizations.append(viz("scatter", "H1 persistence diagram", h1[:, 0] if len(h1) else [],
                                         h1[:, 1] if len(h1) else [], "birth", "death", threshold=thr))
        e = ev("null_model", f"longest H1 persistence {pers[0] if len(pers) else 0:.3f} vs Gaussian-reference threshold "
               f"{thr:.3f}", supports=len(loops) > 0, null=null)
        if not len(loops):
            inconclusive(result, "No H1 bar outlives the Gaussian reference.", "No persistent loop detected.",
                         evidence=[e], variables=names, assumptions=["Euclidean metric"])
            return
        result.summary = f"{len(loops)} persistent loop(s) (H1)."
        result.claims.append(claim(
            f"The point cloud has {len(loops)} persistent one-dimensional hole(s) (loops).",
            ClaimType.STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=names,
            assumptions=["Euclidean metric on the (standardised) coordinates", "dense enough sampling of the shape"],
            limitations=["noise and sparse sampling create short spurious loops"],
            falsification=["loop persistence falls below the reference threshold in a new sample"],
            support=[e], data={"persistence": loops, "threshold": thr},
        ))
