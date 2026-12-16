"""Normalised discrepancy measures between an observed and a simulated pattern.

All functions take ``(observed, simulated, **params)`` as 1-D arrays and return a finite,
non-negative float. Each is made scale-free so that patterns of different units can be
combined in a weighted aggregate. Scale-normalised distances accept ``ref_scale``: the POM
runner passes the observed pattern's scale so that distances between two *simulated* batches
(used for stochastic acceptance thresholds) are measured in the same units:

``wasserstein``      W1 between empirical distributions divided by the observed standard
                     deviation (plus 1e-12). 0 = identical; 1 ≈ shift of one observed sd.
``energy``           energy distance (Székely & Rizzo) divided by the observed sd.
``ks``               two-sample Kolmogorov–Smirnov statistic, already in [0, 1].
``jensen_shannon``   Jensen–Shannon divergence (base 2, in [0, 1]) between histograms on
                     common bins (``bins`` default: Freedman–Diaconis on the pooled sample,
                     clipped to 10–50 bins).
``mmd``              maximum mean discrepancy with a Gaussian RBF kernel, bandwidth = median
                     pairwise distance of the pooled (standardised) sample; square root of the
                     biased V-statistic, in [0, √2]. Samples are subsampled to 400 points.
``dtw``              dynamic time warping with |a-b| cost on series divided by the observed sd,
                     optional Sakoe–Chiba ``window``; total cost divided by (n + m).
``rmse``             RMS difference of two curves (linearly resampled to the observed length)
                     divided by the observed sd (or mean |obs| if sd = 0).
``relative``         mean of |a_i - b_i| / (|a_i| + |b_i|)/2 over vector components (in [0, 2]).
``autocorrelation``  RMS difference of autocorrelation functions (in [0, 2]); ``raw=True``
                     computes ACFs (``max_lag``) from raw series first.
``spectral``         Hellinger distance between normalised power spectra (in [0, 1]);
                     ``raw=True`` computes log-binned spectra from raw series first.
``graph``            mean relative difference of graph statistics vectors
                     (as ``relative``), i.e. a graph-statistics distance.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats

from usde.core.contracts import InputValidationError

from .extractors import _acf, spectrum_bins

EPS = 1e-12


def _arr(x: Any) -> np.ndarray:
    a = np.asarray(x, float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise InputValidationError("pattern has no finite values")
    return a


def _scale(obs: np.ndarray, ref_scale: float | None = None) -> float:
    if ref_scale is not None and np.isfinite(ref_scale) and ref_scale > EPS:
        return float(ref_scale)
    s = float(np.std(obs))
    if s <= EPS:
        s = float(np.mean(np.abs(obs)))
    return s if s > EPS else 1.0


def wasserstein(obs, sim, ref_scale: float | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    return float(stats.wasserstein_distance(o, s) / _scale(o, ref_scale))


def energy(obs, sim, ref_scale: float | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    return float(stats.energy_distance(o, s) / _scale(o, ref_scale))


def ks(obs, sim, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    return float(stats.ks_2samp(o, s).statistic)


def jensen_shannon(obs, sim, bins: int | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    pooled = np.concatenate([o, s])
    lo, hi = float(pooled.min()), float(pooled.max())
    if hi - lo <= EPS:
        return 0.0
    if bins is None:
        iqr = float(np.subtract(*np.percentile(pooled, [75, 25])))
        h = 2 * iqr / len(pooled) ** (1 / 3) if iqr > 0 else (hi - lo) / 10
        bins = int(np.clip(np.ceil((hi - lo) / h), 10, 50))
    edges = np.linspace(lo, hi, int(bins) + 1)
    p = np.histogram(o, edges)[0].astype(float) + 1e-10
    q = np.histogram(s, edges)[0].astype(float) + 1e-10
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(max(js, 0.0))


def mmd(obs, sim, max_points: int = 400, seed: int = 0, ref_scale: float | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    rng = np.random.default_rng(seed)
    if len(o) > max_points:
        o = rng.choice(o, max_points, replace=False)
    if len(s) > max_points:
        s = rng.choice(s, max_points, replace=False)
    sc = _scale(o, ref_scale)
    o, s = o / sc, s / sc
    pooled = np.concatenate([o, s])
    d = np.abs(pooled[:, None] - pooled[None, :])
    bw = float(np.median(d[d > 0])) if np.any(d > 0) else 1.0
    k = np.exp(-(d**2) / (2 * bw * bw))
    n = len(o)
    kxx, kyy, kxy = k[:n, :n].mean(), k[n:, n:].mean(), k[:n, n:].mean()
    return float(np.sqrt(max(kxx + kyy - 2 * kxy, 0.0)))


def dtw_cost(a: np.ndarray, b: np.ndarray, window: int | None = None) -> float:
    """Classic O(n·m) dynamic-programming DTW with |a_i - b_j| cost and optional Sakoe–Chiba band."""
    n, m = len(a), len(b)
    w = max(window if window is not None else max(n, m), abs(n - m))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - w), min(m, i + w)
        cost = np.abs(a[i - 1] - b[j0 - 1:j1])
        prev_row = D[i - 1]
        for jj, j in enumerate(range(j0, j1 + 1)):
            D[i, j] = cost[jj] + min(prev_row[j], prev_row[j - 1], D[i, j - 1])
    return float(D[n, m])


def dtw(obs, sim, window: int | None = None, ref_scale: float | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    sc = _scale(o, ref_scale)
    return dtw_cost(o / sc, s / sc, window) / (len(o) + len(s))


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == n:
        return x
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def rmse(obs, sim, ref_scale: float | None = None, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    s = _resample(s, len(o))
    return float(np.sqrt(np.mean((o - s) ** 2)) / _scale(o, ref_scale))


def relative(obs, sim, **_: Any) -> float:
    o, s = np.asarray(obs, float).ravel(), np.asarray(sim, float).ravel()
    if o.shape != s.shape:
        raise InputValidationError("vector patterns must have equal length")
    den = 0.5 * (np.abs(o) + np.abs(s))
    r = np.where(den > EPS, np.abs(o - s) / np.maximum(den, EPS), 0.0)
    r = r[np.isfinite(r)]
    return float(r.mean()) if r.size else 0.0


def autocorrelation(obs, sim, raw: bool = False, max_lag: int = 20, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    if raw:
        o, s = _acf(o, max_lag), _acf(s, max_lag)
    k = min(len(o), len(s))
    return float(np.sqrt(np.mean((o[:k] - s[:k]) ** 2)))


def spectral(obs, sim, raw: bool = False, n_bins: int = 16, **_: Any) -> float:
    o, s = _arr(obs), _arr(sim)
    if raw:
        o, s = spectrum_bins(o, n_bins), spectrum_bins(s, n_bins)
    k = min(len(o), len(s))
    p, q = np.clip(o[:k], 0, None), np.clip(s[:k], 0, None)
    p = p / p.sum() if p.sum() > 0 else np.full(k, 1 / k)
    q = q / q.sum() if q.sum() > 0 else np.full(k, 1 / k)
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def graph(obs, sim, **kw: Any) -> float:
    return relative(obs, sim, **kw)


DISTANCES: dict[str, Callable[..., float]] = {
    "wasserstein": wasserstein,
    "energy": energy,
    "ks": ks,
    "jensen_shannon": jensen_shannon,
    "mmd": mmd,
    "dtw": dtw,
    "rmse": rmse,
    "relative": relative,
    "autocorrelation": autocorrelation,
    "spectral": spectral,
    "graph": graph,
}


def distance(name: str, obs: Any, sim: Any, params: dict[str, Any] | None = None) -> float:
    if name not in DISTANCES:
        raise InputValidationError(f"unknown distance {name!r}; available: {sorted(DISTANCES)}")
    v = DISTANCES[name](obs, sim, **(params or {}))
    return float(v) if np.isfinite(v) else float("inf")
