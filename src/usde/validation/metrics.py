"""Model-comparison metrics. Each function documents its statistical assumptions."""

from __future__ import annotations

import numpy as np


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def gaussian_loglik(y: np.ndarray, yhat: np.ndarray) -> float:
    """Profile log-likelihood under i.i.d. Gaussian errors with MLE variance."""
    n = len(y)
    s2 = max(float(np.mean((np.asarray(y) - yhat) ** 2)), 1e-300)
    return float(-0.5 * n * (np.log(2 * np.pi * s2) + 1))


def aic(loglik: float, k: int) -> float:
    return float(2 * k - 2 * loglik)


def aicc(loglik: float, k: int, n: int) -> float:
    a = aic(loglik, k)
    return float(a + (2 * k * (k + 1)) / (n - k - 1)) if n - k - 1 > 0 else float("inf")


def bic(loglik: float, k: int, n: int) -> float:
    return float(k * np.log(n) - 2 * loglik)


def akaike_weights(scores: list[float]) -> list[float]:
    s = np.asarray(scores, float)
    d = s - np.nanmin(s)
    w = np.exp(-0.5 * d)
    w[~np.isfinite(w)] = 0
    return (w / w.sum()).tolist() if w.sum() > 0 else [float("nan")] * len(scores)


def benjamini_hochberg(pvalues: list[float] | np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Return (rejected mask, BH-adjusted p-values). Controls FDR under independence/PRDS."""
    p = np.asarray(pvalues, float)
    n = p.size
    if n == 0:
        return np.zeros(0, bool), np.zeros(0)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out <= alpha, out


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points when minimising both coordinates."""
    idx = []
    for i, (a, b) in enumerate(points):
        dominated = any((c <= a and d <= b) and (c < a or d < b) for j, (c, d) in enumerate(points) if j != i)
        if not dominated:
            idx.append(i)
    return idx


def interval_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))
