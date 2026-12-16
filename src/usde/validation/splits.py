"""Data splits that respect temporal order and avoid leakage."""

from __future__ import annotations

import numpy as np


def holdout_indices(n: int, test_fraction: float = 0.25, *, temporal: bool = False, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train/test indices. ``temporal=True`` holds out the *last* block (extrapolation in time)."""
    n_test = max(1, int(round(n * test_fraction)))
    if temporal:
        return np.arange(n - n_test), np.arange(n - n_test, n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def extrapolation_indices(x: np.ndarray, fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the largest ``fraction`` of x (tests extrapolation beyond the fitted range)."""
    order = np.argsort(x)
    k = max(1, int(round(len(x) * fraction)))
    return np.sort(order[:-k]), np.sort(order[-k:])


def kfold_indices(n: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    return [(np.sort(np.concatenate([f for j, f in enumerate(folds) if j != i])), np.sort(folds[i])) for i in range(k)]
