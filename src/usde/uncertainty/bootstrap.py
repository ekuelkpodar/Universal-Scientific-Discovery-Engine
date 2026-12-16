"""Bootstrap uncertainty."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_ci(
    stat: Callable[[np.ndarray], float | np.ndarray],
    n_items: int,
    *,
    n_boot: int = 200,
    level: float = 0.95,
    seed: int = 0,
    block: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Percentile bootstrap over row indices. ``block`` > 1 uses a moving-block bootstrap for time series."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        if block and block > 1:
            starts = rng.integers(0, max(n_items - block, 1), size=int(np.ceil(n_items / block)))
            idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n_items]
            idx = np.clip(idx, 0, n_items - 1)
        else:
            idx = rng.integers(0, n_items, size=n_items)
        try:
            draws.append(np.asarray(stat(idx), float))
        except Exception:  # noqa: BLE001 - failed resamples are counted, not hidden
            continue
    if not draws:
        raise RuntimeError("all bootstrap resamples failed")
    a = np.stack(draws)
    lo, hi = np.nanquantile(a, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return {"lower": lo, "upper": hi, "std": np.nanstd(a, axis=0), "n_successful": len(draws), "draws": a}
