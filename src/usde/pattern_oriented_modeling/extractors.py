"""Pattern extractors: turn a frame (observed data or simulator output) into a pattern value.

Every extractor has the signature ``fn(frame, **params) -> numpy.ndarray`` and a *kind* that
fixes how its values are compared (see :mod:`.distances`):

=========================  =======  =====================================================
extractor                  kind     value
=========================  =======  =====================================================
distribution               sample   values of ``column`` (optionally one value per group:
                                    ``reduce`` = last | max | min | sum | mean | argmax)
time_series_curve          curve    mean of ``column`` over groups at each time (``scale``)
timeseries_summary         vector   mean, sd, skewness, excess kurtosis, lag-1 ACF, min,
                                    max, deciles 10/50/90, relative time of the maximum
autocorrelation            curve    ACF at lags 1..max_lag of the group-mean series
power_spectrum             curve    periodogram aggregated into ``n_bins`` log-spaced
                                    frequency bins, normalised to sum to 1
degree_distribution        sample   node degrees of an edge list
clustering_coefficient     sample   local clustering coefficient of every node
graph_statistics           vector   mean degree, degree CV, max degree / n, mean
                                    clustering, degree assortativity, giant fraction
cascade_size_distribution  sample   cascade sizes (log10 if ``log``)
order_parameter_curve      curve    mean ``order`` per sorted unique ``control`` value
extreme_value_quantiles    vector   upper quantiles (default 0.9, 0.95, 0.99, 0.999)
=========================  =======  =====================================================

Groups: when the frame has a ``group`` column (default ``"replicate"``) per-group reductions
and group averages are used, so stochastic replicates are handled consistently for observed
and simulated data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from usde.core.contracts import InputValidationError


def _col(frame: pd.DataFrame, column: str | None) -> str:
    if not column:
        raise InputValidationError("extractor needs a 'column' parameter")
    if column not in frame.columns:
        raise InputValidationError(f"column {column!r} not in frame; columns: {list(frame.columns)[:30]}")
    return column


def _groups(frame: pd.DataFrame, group: str | None) -> list[pd.DataFrame]:
    if group and group in frame.columns:
        return [g for _, g in frame.groupby(group, sort=True)]
    return [frame]


def mean_series(frame: pd.DataFrame, column: str, time: str | None = "t", group: str | None = "replicate") -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of the group-mean of ``column``; rows ordered by time."""
    column = _col(frame, column)
    if time and time in frame.columns:
        if group and group in frame.columns:
            s = frame.groupby(time, sort=True)[column].mean()
        else:
            s = frame[[time, column]].sort_values(time).groupby(time, sort=True)[column].mean()
        return s.index.to_numpy(float), s.to_numpy(float)
    v = frame[column].to_numpy(float)
    return np.arange(len(v), dtype=float), v


def distribution(frame: pd.DataFrame, column: str | None = None, reduce: str | None = None, group: str | None = "replicate",
                 time: str = "t", scale: float = 1.0, **_: Any) -> np.ndarray:
    column = _col(frame, column)
    if reduce is None:
        return frame[column].to_numpy(float) / scale
    out = []
    for g in _groups(frame, group):
        g = g.sort_values(time) if time in g.columns else g
        v = g[column].to_numpy(float)
        if reduce == "last":
            out.append(v[-1])
        elif reduce == "max":
            out.append(v.max())
        elif reduce == "min":
            out.append(v.min())
        elif reduce == "sum":
            out.append(v.sum())
        elif reduce == "mean":
            out.append(v.mean())
        elif reduce == "argmax":
            tt = g[time].to_numpy(float) if time in g.columns else np.arange(len(v), dtype=float)
            out.append(tt[int(np.argmax(v))])
            continue
        else:
            raise InputValidationError("reduce must be one of last, max, min, sum, mean, argmax")
    arr = np.asarray(out, float)
    return arr if reduce == "argmax" else arr / scale


def time_series_curve(frame: pd.DataFrame, column: str | None = None, time: str = "t", group: str | None = "replicate",
                      scale: float = 1.0, **_: Any) -> np.ndarray:
    return mean_series(frame, column, time, group)[1] / scale


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    d = float(np.dot(x, x))
    if d <= 0 or len(x) < 3:
        return np.zeros(max_lag)
    return np.array([np.dot(x[:-k], x[k:]) / d if k < len(x) else 0.0 for k in range(1, max_lag + 1)])


def timeseries_summary(frame: pd.DataFrame, column: str | None = None, time: str = "t", group: str | None = "replicate",
                       **_: Any) -> np.ndarray:
    v = mean_series(frame, column, time, group)[1]
    if len(v) < 4:
        raise InputValidationError("time-series summary needs at least 4 points")
    sd = float(np.std(v))
    sk = float(stats.skew(v)) if sd > 0 else 0.0
    ku = float(stats.kurtosis(v)) if sd > 0 else 0.0
    q = np.quantile(v, [0.1, 0.5, 0.9])
    return np.array([v.mean(), sd, sk, ku, _acf(v, 1)[0], v.min(), v.max(), *q, np.argmax(v) / (len(v) - 1)])


def autocorrelation(frame: pd.DataFrame, column: str | None = None, max_lag: int = 20, time: str = "t",
                    group: str | None = "replicate", **_: Any) -> np.ndarray:
    v = mean_series(frame, column, time, group)[1]
    return _acf(v, int(max_lag))


def spectrum_bins(v: np.ndarray, n_bins: int = 16) -> np.ndarray:
    v = np.asarray(v, float) - np.mean(v)
    pw = np.abs(np.fft.rfft(v)) ** 2
    pw = pw[1:]
    if len(pw) == 0 or pw.sum() <= 0:
        return np.full(n_bins, 1.0 / n_bins)
    edges = np.unique(np.round(np.logspace(0, np.log10(len(pw)), n_bins + 1)).astype(int))
    edges[0] = 0
    out = np.array([pw[a:b].sum() for a, b in zip(edges[:-1], edges[1:], strict=False)])
    out = np.pad(out, (0, n_bins - len(out)))
    return out / out.sum()


def power_spectrum(frame: pd.DataFrame, column: str | None = None, n_bins: int = 16, time: str = "t",
                   group: str | None = "replicate", **_: Any) -> np.ndarray:
    return spectrum_bins(mean_series(frame, column, time, group)[1], int(n_bins))


def _graph(frame: pd.DataFrame, source: str, target: str) -> nx.Graph:
    if source not in frame.columns or target not in frame.columns:
        raise InputValidationError(f"edge list needs columns {source!r} and {target!r}")
    g = nx.Graph()
    n = frame.attrs.get("n_nodes")
    if n is not None:
        g.add_nodes_from(range(int(n)))
    g.add_edges_from(zip(frame[source].tolist(), frame[target].tolist(), strict=True))
    g.remove_edges_from(nx.selfloop_edges(g))
    return g


def degree_distribution(frame: pd.DataFrame, source: str = "source", target: str = "target", **_: Any) -> np.ndarray:
    return np.array([d for _, d in _graph(frame, source, target).degree()], float)


def clustering_coefficient(frame: pd.DataFrame, source: str = "source", target: str = "target", **_: Any) -> np.ndarray:
    return np.array(list(nx.clustering(_graph(frame, source, target)).values()), float)


def graph_statistics(frame: pd.DataFrame, source: str = "source", target: str = "target", **_: Any) -> np.ndarray:
    g = _graph(frame, source, target)
    deg = np.array([d for _, d in g.degree()], float)
    n = max(g.number_of_nodes(), 1)
    mean = deg.mean() if len(deg) else 0.0
    cv = deg.std() / mean if mean > 0 else 0.0
    try:
        assort = nx.degree_assortativity_coefficient(g) if g.number_of_edges() > 1 else 0.0
    except (ZeroDivisionError, ValueError):
        assort = 0.0
    if not np.isfinite(assort):
        assort = 0.0
    giant = max((len(c) for c in nx.connected_components(g)), default=0) / n
    return np.array([mean, cv, deg.max() / n if len(deg) else 0.0, nx.average_clustering(g) if n > 1 else 0.0, assort, giant])


def cascade_size_distribution(frame: pd.DataFrame, column: str = "size", log: bool = True, **_: Any) -> np.ndarray:
    v = frame[_col(frame, column)].to_numpy(float)
    if log:
        if np.any(v <= 0):
            raise InputValidationError("cascade sizes must be positive for log scale")
        return np.log10(v)
    return v


def order_parameter_curve(frame: pd.DataFrame, control: str | None = None, order: str | None = None, **_: Any) -> np.ndarray:
    control, order = _col(frame, control), _col(frame, order)
    return frame.groupby(control, sort=True)[order].mean().to_numpy(float)


def extreme_value_quantiles(frame: pd.DataFrame, column: str | None = None, quantiles: list[float] | None = None,
                            **_: Any) -> np.ndarray:
    q = quantiles or [0.9, 0.95, 0.99, 0.999]
    if any(not 0 < x < 1 for x in q):
        raise InputValidationError("quantiles must lie in (0, 1)")
    return np.quantile(frame[_col(frame, column)].to_numpy(float), q)


EXTRACTORS: dict[str, tuple[Callable[..., np.ndarray], str, str]] = {
    # name: (function, kind, default distance)
    "distribution": (distribution, "sample", "wasserstein"),
    "time_series_curve": (time_series_curve, "curve", "rmse"),
    "timeseries_summary": (timeseries_summary, "vector", "relative"),
    "autocorrelation": (autocorrelation, "curve", "autocorrelation"),
    "power_spectrum": (power_spectrum, "curve", "spectral"),
    "degree_distribution": (degree_distribution, "sample", "wasserstein"),
    "clustering_coefficient": (clustering_coefficient, "sample", "wasserstein"),
    "graph_statistics": (graph_statistics, "vector", "graph"),
    "cascade_size_distribution": (cascade_size_distribution, "sample", "ks"),
    "order_parameter_curve": (order_parameter_curve, "curve", "rmse"),
    "extreme_value_quantiles": (extreme_value_quantiles, "vector", "relative"),
}


def extract(name: str, frame: pd.DataFrame, params: dict[str, Any] | None = None) -> np.ndarray:
    if name not in EXTRACTORS:
        raise InputValidationError(f"unknown pattern extractor {name!r}; available: {sorted(EXTRACTORS)}")
    out = np.asarray(EXTRACTORS[name][0](frame, **(params or {})), float)
    if out.size == 0:
        raise InputValidationError(f"extractor {name!r} produced an empty pattern")
    return out
