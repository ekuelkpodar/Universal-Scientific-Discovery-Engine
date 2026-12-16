"""Clustering model selection shared by the pattern (1) and hierarchical (6) modules.

The null model for "there are clusters" is a single multivariate Gaussian with the data's
mean and covariance (the reference distribution of the gap statistic, Tibshirani et al.
2001, but Gaussian rather than uniform): the best silhouette over k is recomputed on samples
from that reference; the observed best silhouette must exceed it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

ClusterFn = Callable[[np.ndarray, int], np.ndarray]


def kmeans_labels(seed: int, n_init: int = 4) -> ClusterFn:
    def fn(X: np.ndarray, k: int) -> np.ndarray:
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)

    return fn


def silhouette(X: np.ndarray, labels: np.ndarray, seed: int, max_n: int = 2000) -> float:
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(X):
        return float("nan")
    return float(silhouette_score(X, labels, sample_size=min(len(X), max_n), random_state=seed))


def silhouette_curve(X: np.ndarray, k_max: int, fn: ClusterFn, seed: int) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    scores: dict[int, float] = {}
    labels: dict[int, np.ndarray] = {}
    for k in range(2, k_max + 1):
        lab = fn(X, k)
        labels[k] = lab
        scores[k] = silhouette(X, lab, seed)
    return scores, labels


def gaussian_reference(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mu = X.mean(axis=0)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    return rng.multivariate_normal(mu, cov, size=len(X), method="svd")


def null_best_silhouettes(X: np.ndarray, k_max: int, fn: ClusterFn, n_null: int, seed: int,
                          progress: Callable[[float], None] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed + 7919)
    out = []
    for r in range(n_null):
        if progress is not None:
            progress(r / n_null)
        Z = gaussian_reference(X, rng)
        sc, _ = silhouette_curve(Z, k_max, fn, seed)
        out.append(np.nanmax(list(sc.values())))
    return np.asarray(out)


def gmm_bic(X: np.ndarray, k_max: int, seed: int) -> dict[int, float]:
    out = {}
    for k in range(1, k_max + 1):
        g = GaussianMixture(n_components=k, covariance_type="full", n_init=2, random_state=seed, reg_covar=1e-6).fit(X)
        out[k] = float(g.bic(X))
    return out


def bootstrap_stability(X: np.ndarray, k: int, labels: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """ARI between the full-data partition and partitions refitted on bootstrap resamples."""
    rng = np.random.default_rng(seed + 31)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        km = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(2**31))).fit(X[idx])
        aris.append(adjusted_rand_score(labels, km.predict(X)))
    return np.asarray(aris)
