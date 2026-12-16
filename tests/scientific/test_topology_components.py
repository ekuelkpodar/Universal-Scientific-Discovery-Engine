"""H0 component counting with the sequential mixture reference (module 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usde.core.testing import run_on_frame

CENTRES = [(0, 0), (5, 0), (0, 5), (5, 5)]


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_separated_components(k, seed):
    rng = np.random.default_rng(seed)
    P = np.vstack([rng.normal(c, 0.3, (60, 2)) for c in CENTRES[:k]])
    r = run_on_frame("topological_discovery", pd.DataFrame(P, columns=["a", "b"]), algorithm="persistent_homology_h0",
                     random_seed=seed)
    assert r.metrics["n_persistent_components"] == k


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unimodal_clouds_stay_single(seed):
    rng = np.random.default_rng(seed)
    clouds = [rng.multivariate_normal([0, 0], [[4, 1.5], [1.5, 1]], 300), rng.uniform(0, 1, (300, 2)),
              rng.standard_t(3, (300, 3))]
    for P in clouds:
        r = run_on_frame("topological_discovery", pd.DataFrame(P, columns=list("abc"[: P.shape[1]])),
                         algorithm="persistent_homology_h0", random_seed=seed)
        assert r.metrics["n_persistent_components"] == 1
        assert not [c for c in r.claims if c.claim_type.value == "structure"]
