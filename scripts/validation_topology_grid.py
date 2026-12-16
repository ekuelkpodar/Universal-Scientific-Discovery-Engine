"""Validation grid for H0 component counting (module 5): separated Gaussian clusters at three spreads and
unimodal / non-Gaussian single-component clouds, six seeds. Prints counts and the number of wrong answers.
Run: python scripts/validation_topology_grid.py"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from usde.core.testing import run_on_frame

CENTRES = [(0, 0), (5, 0), (0, 5), (5, 5)]


def count(P: np.ndarray, seed: int) -> int:
    cols = list("abc"[: P.shape[1]])
    r = run_on_frame("topological_discovery", pd.DataFrame(P, columns=cols), algorithm="persistent_homology_h0",
                     random_seed=seed)
    return int(r.metrics["n_persistent_components"])


def main() -> None:
    t0, wrong, total = time.time(), 0, 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        row = []
        for sd in (0.3, 0.5, 0.7):
            for k in (1, 2, 3, 4):
                got = count(np.vstack([rng.normal(c, sd, (60, 2)) for c in CENTRES[:k]]), seed)
                row.append(f"{sd}/{k}:{got}")
                total, wrong = total + 1, wrong + (got != k)
        t = rng.uniform(0, 2 * np.pi, 300)
        singles = {"gauss": rng.multivariate_normal([0, 0], [[4, 1.5], [1.5, 1]], 300), "unif": rng.uniform(0, 1, (300, 2)),
                   "t3": rng.standard_t(3, (300, 3)), "expo": rng.exponential(1, (300, 2)),
                   "ring": np.c_[np.cos(t), np.sin(t)] + 0.05 * rng.standard_normal((300, 2))}
        for name, P in singles.items():
            got = count(P, seed)
            row.append(f"{name}:{got}")
            total, wrong = total + 1, wrong + (got != 1)
        print(" ".join(row))
    print(f"wrong {wrong} of {total}; {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
