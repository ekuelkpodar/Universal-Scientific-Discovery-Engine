"""Module 7: Spatial Discovery Engine.

Algorithms
----------
``morans_i``        Global Moran's I with row-standardised k-nearest-neighbour (default k=8) or
                    distance-band weights; two-sided permutation p-value (999 random relabellings).
``variogram``       Empirical semivariogram (equal-width lag bins up to half the maximum distance)
                    with a permutation envelope, and weighted least-squares fits (Cressie weights)
                    of spherical and exponential models with nugget; the model with lower weighted
                    residual is reported with its nugget, sill and practical range.
``dbscan_clusters`` Density-based clustering of point locations. eps is calibrated against
                    complete spatial randomness (CSR) in the bounding box (5th percentile of the
                    k-th-neighbour distance under CSR); clusters must hold more points than DBSCAN
                    finds in CSR simulations. Clark-Evans nearest-neighbour ratio is reported.

Coordinates come from configuration keys ``x``/``y`` (column names), or columns named x,y or
lat,lon / latitude,longitude. Latitude/longitude are projected to local kilometres with an
equirectangular approximation (adequate for regions of a few hundred kilometres).

Assumptions and limitations
---------------------------
Second-order stationarity (variogram, Moran's I); isotropy (no direction dependence is
modelled); CSR nulls ignore edge effects and inhomogeneous intensity. Spatial autocorrelation
is a pattern; it can arise from unmeasured spatially smooth covariates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN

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
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get

from ._common import cap, claim, ev, inconclusive, viz

EARTH_RADIUS_KM = 6371.0


def coordinates(request: DiscoveryRequest, frame: pd.DataFrame) -> tuple[np.ndarray, list[str], bool]:
    cfg = request.configuration
    cols = {c.lower(): c for c in frame.columns}
    geo = False
    if "x" in cfg and "y" in cfg:
        xc, yc = cfg["x"], cfg["y"]
    elif "x" in cols and "y" in cols:
        xc, yc = cols["x"], cols["y"]
    elif "lon" in cols and "lat" in cols:
        xc, yc, geo = cols["lon"], cols["lat"], True
    elif "longitude" in cols and "latitude" in cols:
        xc, yc, geo = cols["longitude"], cols["latitude"], True
    else:
        raise InputValidationError("no coordinates: set configuration x/y or provide columns x,y or lat,lon")
    for c in (xc, yc):
        if c not in frame.columns:
            raise InputValidationError(f"coordinate column {c!r} not in dataset")
    C = frame[[xc, yc]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(C)):
        raise InputValidationError("coordinates contain missing or non-numeric values")
    if geo or cfg.get("geographic"):
        lat0 = np.deg2rad(C[:, 1].mean())
        C = np.column_stack([np.deg2rad(C[:, 0]) * np.cos(lat0), np.deg2rad(C[:, 1])]) * EARTH_RADIUS_KM
        geo = True
    return C, [str(xc), str(yc)], geo


def value_column(request: DiscoveryRequest, frame: pd.DataFrame, coord_cols: list[str]) -> tuple[np.ndarray, str]:
    if request.target_variables:
        col = request.target_variables[0]
    else:
        cands = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in coord_cols and c != request.time_variable]
        if not cands:
            raise InputValidationError("no value column: set target_variables")
        col = cands[0]
    z = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(z)):
        raise InputValidationError(f"value column {col!r} has missing values")
    if np.std(z) == 0:
        raise InputValidationError(f"value column {col!r} is constant")
    return z, str(col)


def spatial_weights(C: np.ndarray, kind: str, k: int, bandwidth: float | None) -> sparse.csr_matrix:
    n = len(C)
    tree = cKDTree(C)
    if kind == "knn":
        _, idx = tree.query(C, k=k + 1)
        rows = np.repeat(np.arange(n), k)
        cols = idx[:, 1:].ravel()
        W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    elif kind == "distance":
        if bandwidth is None:
            raise InputValidationError("distance-band weights need configuration 'bandwidth'")
        W = tree.sparse_distance_matrix(tree, bandwidth, output_type="coo_matrix").tocsr()
        W.data[:] = 1.0
        W.setdiag(0)
        W.eliminate_zeros()
    else:
        raise InputValidationError("weights must be 'knn' or 'distance'")
    rs = np.asarray(W.sum(axis=1)).ravel()
    if np.any(rs == 0):
        raise InputValidationError(f"{int(np.sum(rs == 0))} location(s) have no neighbours; increase bandwidth or k")
    return sparse.diags(1.0 / rs) @ W


def morans_i(z: np.ndarray, W: sparse.csr_matrix) -> float:
    d = z - z.mean()
    return float(d @ (W @ d) / (d @ d))


def _spherical(h, c0, c, a):
    h = np.asarray(h, float)
    r = np.where(h < a, 1.5 * h / a - 0.5 * (h / a) ** 3, 1.0)
    return c0 + c * r


def _exponential(h, c0, c, a):
    return c0 + c * (1 - np.exp(-3.0 * np.asarray(h, float) / a))  # a = practical range


def binned_variogram(C: np.ndarray, z: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pdist(C)
    g = 0.5 * pdist(z[:, None], "sqeuclidean")
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    cnt = np.bincount(b[ok], minlength=len(edges) - 1)
    gam = np.bincount(b[ok], weights=g[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    mid = np.bincount(b[ok], weights=d[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    return mid, gam, cnt


class SpatialDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="spatial_discovery",
        number=7,
        name="Spatial Discovery Engine",
        category="pattern_and_structure",
        description="Detects spatial structure: autocorrelation of a measured value (Moran's I), its scale (variogram) and "
                    "clustering of point locations (DBSCAN against complete spatial randomness).",
        status=ModuleStatus.OPERATIONAL,
        modalities=["spatial", "geospatial"],
        algorithms=[
            algo("morans_i", "Global Moran's I", "kNN or distance-band weights, permutation inference.",
                 references=["Moran (1950) Biometrika 37:17", "Cliff & Ord (1981) Spatial Processes"],
                 parameters={"weights": {"type": "str", "default": "knn"}, "k": {"type": "int", "default": 8},
                             "bandwidth": {"type": "float", "default": None}, "n_perm": {"type": "int", "default": 999},
                             "alpha": {"type": "float", "default": 0.05}},
                 limitations=["global statistic: does not locate hot spots", "sensitive to the weights definition"]),
            algo("variogram", "Empirical semivariogram with model fit", "Binned semivariogram, permutation envelope, "
                 "spherical/exponential WLS fits.", ModuleStatus.EXPERIMENTAL,
                 references=["Matheron (1963) Econ. Geol. 58:1246", "Cressie (1985) Math. Geol. 17:563"],
                 parameters={"n_bins": {"type": "int", "default": 15}, "n_perm": {"type": "int", "default": 99}},
                 limitations=["at most 3000 points (all pairs)", "isotropic models only",
                              "range estimates are imprecise when the range approaches the maximum lag"]),
            algo("dbscan_clusters", "Density-based point clustering vs CSR", "DBSCAN with CSR-calibrated eps; CSR "
                 "simulation null; Clark-Evans ratio.",
                 references=["Ester et al. (1996) KDD-96", "Clark & Evans (1954) Ecology 35:445"],
                 parameters={"min_samples": {"type": "int", "default": 5}, "eps": {"type": "float", "default": "CSR-calibrated"},
                             "n_null": {"type": "int", "default": 19}},
                 limitations=["CSR in the bounding box ignores irregular study regions and edge effects"]),
        ],
        input_schema={"configuration.x/y": "coordinate columns (or columns x,y / lat,lon)",
                      "target_variables": "value column for morans_i / variogram"},
        output_claim_types=[ClaimType.PATTERN, ClaimType.NULL_RESULT],
        validation_methodology="permutation inference for Moran's I and the variogram envelope; CSR simulations for "
                               "point clustering",
        limitations=["assumes stationarity and isotropy", "spatial patterns can reflect unmeasured smooth covariates"],
        references=["Cressie (1993) Statistics for Spatial Data"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["map", "variogram", "moran_null"],
    )

    def _algo_morans_i(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                       result: DiscoveryResult) -> None:
        C, cc, geo = coordinates(request, frame)
        z, name = value_column(request, frame, cc)
        n = len(z)
        if n < 20:
            raise InputValidationError("Moran's I needs at least 20 locations")
        kind = str(request.configuration.get("weights", "knn"))
        k = config_get(request, "k", 8, lo=1, hi=n - 1)
        bw = request.configuration.get("bandwidth")
        n_perm = config_get(request, "n_perm", 999, lo=99, hi=99999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        W = spatial_weights(C, kind, k, float(bw) if bw is not None else None)
        I_obs = morans_i(z, W)
        rng = np.random.default_rng(request.random_seed)
        d = z - z.mean()
        Zp = np.column_stack([rng.permutation(d) for _ in range(n_perm)])
        null = np.einsum("ij,ij->j", Zp, W @ Zp) / (d @ d)
        e_i = -1.0 / (n - 1)
        p = float((1 + np.sum(np.abs(null - e_i) >= abs(I_obs - e_i))) / (n_perm + 1))
        zscore = float((I_obs - null.mean()) / null.std(ddof=1))
        result.metrics.update(n=n, morans_i=I_obs, expected_i=e_i, null_mean=float(null.mean()), null_sd=float(null.std()),
                              z_score=zscore, p_value=p, weights=kind, k=k, geographic=geo)
        result.visualizations.append(viz("scatter", f"{name} at locations", C[:, 0], C[:, 1], cc[0], cc[1], color=cap(z)))
        lag = W @ z
        result.visualizations.append(viz("scatter", "Moran scatter plot", z, lag, name, f"spatial lag of {name}"))
        e = ev("permutation_test", f"Moran's I = {I_obs:.4f} (E = {e_i:.4f}), z = {zscore:.2f}, two-sided permutation p = {p:.3g}"
               f" ({n_perm} permutations)", supports=p <= alpha, I=I_obs, p_value=p, z=zscore)
        if p > alpha:
            inconclusive(result, f"No spatial autocorrelation detected (Moran's I={I_obs:.4f}, p={p:.3g}).",
                         f"No spatial autocorrelation of {name} under {kind} weights.", evidence=[e], variables=[name],
                         assumptions=["exchangeability of values across locations under the null"])
            return
        sign = "positive (similar values cluster)" if I_obs > e_i else "negative (dissimilar values are adjacent)"
        result.summary = f"Moran's I = {I_obs:.3f}: {sign} spatial autocorrelation (p={p:.3g})."
        result.claims.append(claim(
            f"{name} shows {sign} spatial autocorrelation (Moran's I = {I_obs:.3f}).",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name, *cc],
            assumptions=["values are exchangeable across locations under the null", f"{kind} weights capture adjacency"],
            limitations=["global measure; local structure may differ", "can be induced by spatially smooth covariates or trends"],
            falsification=["Moran's I not significant with alternative reasonable weights or in new data"],
            support=[e], data={"morans_i": I_obs, "p_value": p, "z": zscore},
        ))

    def _algo_variogram(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                        result: DiscoveryResult) -> None:
        C, cc, geo = coordinates(request, frame)
        z, name = value_column(request, frame, cc)
        n = len(z)
        if n < 30 or n > 3000:
            raise InputValidationError("variogram needs between 30 and 3000 locations")
        n_bins = config_get(request, "n_bins", 15, lo=5, hi=100)
        n_perm = config_get(request, "n_perm", 99, lo=19, hi=9999)
        dmax = float(pdist(C).max()) / 2
        edges = np.linspace(0, dmax, n_bins + 1)
        h, g, cnt = binned_variogram(C, z, edges)
        ok = cnt >= 30
        if ok.sum() < 4:
            raise InputValidationError("too few point pairs per lag bin; reduce n_bins")
        rng = np.random.default_rng(request.random_seed)
        env = []
        for r in range(n_perm):
            ctx.report(r / n_perm, "permutation envelope")
            env.append(binned_variogram(C, rng.permutation(z), edges)[1])
        env = np.asarray(env)
        lo, hi = np.quantile(env, [0.025, 0.975], axis=0)
        below = ok & (g < lo)
        fits = {}
        var = float(np.var(z, ddof=1))
        for mname, fn in (("spherical", _spherical), ("exponential", _exponential)):
            try:
                p0 = [0.1 * var, var, dmax / 2]
                sigma = np.maximum(g[ok], 1e-12 * var) / np.sqrt(cnt[ok])
                par, cov = curve_fit(fn, h[ok], g[ok], p0=p0, sigma=sigma, bounds=([0, 0, 1e-9], [np.inf, np.inf, 4 * dmax]),
                                     maxfev=20000)
                res = (g[ok] - fn(h[ok], *par)) / sigma
                fits[mname] = {"nugget": float(par[0]), "partial_sill": float(par[1]), "range": float(par[2]),
                               "wsse": float(res @ res), "se": np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()}
            except (RuntimeError, ValueError):
                continue
        result.metrics.update(n=n, lags=h, semivariance=g, pair_counts=cnt, envelope_low=lo, envelope_high=hi, fits=fits,
                              geographic=geo, distance_unit="km" if geo else "coordinate units")
        result.visualizations.append(viz("scatter", "Empirical semivariogram with permutation envelope", h[ok], g[ok], "lag",
                                         "semivariance", envelope_low=cap(lo[ok]), envelope_high=cap(hi[ok])))
        e = ev("permutation_test", f"{int(below.sum())} lag bin(s) below the 2.5% permutation envelope "
               f"(first bin: {g[0]:.4g} vs {lo[0]:.4g})", supports=bool(below[:3].any()), bins_below=below)
        if not below[:3].any() or not fits:
            inconclusive(result, "Short-lag semivariance is not below the permutation envelope: no spatial dependence.",
                         f"No spatial dependence detected for {name}.", evidence=[e], variables=[name],
                         assumptions=["second-order stationarity", "isotropy"])
            return
        best = min(fits, key=lambda m: fits[m]["wsse"])
        f = fits[best]
        ratio = f["nugget"] / (f["nugget"] + f["partial_sill"]) if f["nugget"] + f["partial_sill"] > 0 else float("nan")
        range_se = f["se"][2]
        contra = []
        if f["range"] > 0.9 * dmax:
            contra.append(ev("extrapolation", "fitted range is near the maximum lag; the range is poorly identified",
                             supports=False))
        result.summary = (f"{best} variogram: practical range {f['range']:.4g}, sill {f['nugget'] + f['partial_sill']:.4g}, "
                          f"nugget ratio {ratio:.2f}.")
        result.claims.append(claim(
            f"{name} is spatially dependent up to a practical range of about {f['range']:.4g} "
            f"({'km' if geo else 'coordinate units'}); {best} model, nugget/sill = {ratio:.2f}.",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED if not contra else EpistemicStatus.OBSERVED,
            variables=[name, *cc],
            assumptions=["second-order stationarity", "isotropy", "the chosen parametric model family"],
            limitations=["binned estimates depend on the bin layout", "range and sill are correlated estimates"],
            falsification=["no short-lag dependence in new samples", "a markedly different range in independent data"],
            support=[e, ev("goodness_of_fit", f"{best} model weighted SSE {f['wsse']:.3g}",
                           fits={k: v["wsse"] for k, v in fits.items()})], contra=contra,
            uncertainty=[UncertaintyEstimate(quantity="practical range", kind=UncertaintyKind.PARAMETER, value=f["range"],
                                             lower=f["range"] - 1.96 * range_se, upper=f["range"] + 1.96 * range_se, level=0.95,
                                             method="asymptotic standard error from the weighted least-squares covariance",
                                             interpretation="approximate; ignores correlation between variogram bins")],
            data={"model": best, **f, "nugget_ratio": ratio},
        ))

    def _algo_dbscan_clusters(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                              result: DiscoveryResult) -> None:
        C, cc, geo = coordinates(request, frame)
        n = len(C)
        if n < 30:
            raise InputValidationError("point clustering needs at least 30 points")
        ms = config_get(request, "min_samples", 5, lo=2, hi=100)
        min_cluster = config_get(request, "min_cluster_size", 2 * ms, lo=2)
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        lo, hi = C.min(0), C.max(0)
        area = float(np.prod(hi - lo))
        if area <= 0:
            raise InputValidationError("points are collinear or identical; bounding box has zero area")
        rng = np.random.default_rng(request.random_seed)

        def csr() -> np.ndarray:
            return rng.uniform(lo, hi, size=(n, 2))

        def kdist(P: np.ndarray) -> np.ndarray:
            return cKDTree(P).query(P, k=ms)[0][:, -1]

        eps = request.configuration.get("eps")
        if eps is None:
            eps = float(np.quantile(np.concatenate([kdist(csr()) for _ in range(5)]), 0.05))
        eps = float(eps)

        def clustered(P: np.ndarray) -> tuple[np.ndarray, int, int]:
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(P)
            keep = [c for c in set(lab) - {-1} if np.sum(lab == c) >= min_cluster]
            lab2 = np.where(np.isin(lab, keep), lab, -1)
            return lab2, len(keep), int(np.sum(lab2 >= 0))

        lab, n_cl, n_in = clustered(C)
        null = []
        for r in range(n_null):
            ctx.report(r / n_null, "CSR simulations")
            null.append(clustered(csr())[2] / n)
        null = np.asarray(null)
        frac = n_in / n
        p = float((1 + np.sum(null >= frac)) / (1 + n_null))
        nn = cKDTree(C).query(C, k=2)[0][:, 1]
        r_exp = 0.5 / np.sqrt(n / area)
        ce = float(nn.mean() / r_exp)
        se = 0.26136 / np.sqrt(n * n / area)
        ce_z = float((nn.mean() - r_exp) / se)
        ce_p = float(stats.norm.cdf(ce_z))
        result.metrics.update(n=n, eps=eps, min_samples=ms, n_clusters=n_cl, clustered_fraction=frac,
                              null_clustered_fraction_mean=float(null.mean()), p_value=p, clark_evans_R=ce,
                              clark_evans_z=ce_z, clark_evans_p_clustered=ce_p,
                              cluster_sizes=sorted([int(np.sum(lab == c)) for c in set(lab) - {-1}], reverse=True))
        result.visualizations.append(viz("scatter", "Point locations by DBSCAN cluster (-1 = noise)", C[:, 0], C[:, 1], cc[0],
                                         cc[1], groups=cap(lab)))
        e = ev("null_model", f"{100 * frac:.1f}% of points in {n_cl} dense cluster(s) vs {100 * null.mean():.1f}% under CSR; "
               f"p = {p:.3g}", supports=p <= alpha and n_cl > 0, fraction=frac, null=null, p_value=p)
        e2 = ev("statistical_test", f"Clark-Evans R = {ce:.3f} (z = {ce_z:.2f}, one-sided p(clustered) = {ce_p:.3g}; no edge "
                "correction)", supports=ce_p < alpha, R=ce, z=ce_z)
        if p > alpha or n_cl == 0:
            inconclusive(result, f"No point clusters denser than complete spatial randomness (p={p:.3g}).",
                         "Point locations are consistent with complete spatial randomness at this scale.",
                         evidence=[e, e2], variables=cc, assumptions=["homogeneous intensity in the bounding box under the null"])
            return
        centers = [C[lab == c].mean(0).tolist() for c in sorted(set(lab) - {-1})]
        result.summary = f"{n_cl} dense spatial cluster(s) holding {100 * frac:.1f}% of points (CSR p={p:.3g}, Clark-Evans R={ce:.2f})."
        result.claims.append(claim(
            f"The point locations form {n_cl} cluster(s) denser than complete spatial randomness.",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=cc,
            assumptions=["the bounding box is the study region", "homogeneous Poisson process as the null"],
            limitations=["inhomogeneous intensity (e.g. population density) also produces clusters",
                         "cluster count depends on eps and min_samples"],
            falsification=["clusters vanish in an independent sample of locations", "clustering disappears after adjusting for "
                           "the underlying intensity"],
            support=[e, *([e2] if e2.supports else [])], contra=[] if e2.supports else [e2],
            data={"n_clusters": n_cl, "centers": centers, "labels": cap(lab), "eps": eps},
        ))
