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


def test_isolated_tail_points_do_not_count_as_components():
    """Outliers produce long H0 bars, but a bar that splits off fewer than min_component_size points is not tested."""
    rng = np.random.default_rng(0)
    P = np.vstack([rng.normal(c, 0.5, (60, 2)) for c in CENTRES[:3]] + [np.array([[20.0, 20.0], [-15.0, 8.0]])])
    r = run_on_frame("topological_discovery", pd.DataFrame(P, columns=["a", "b"]), algorithm="persistent_homology_h0",
                     random_seed=0)
    assert r.metrics["n_persistent_components"] == 3
    assert r.metrics["n_small_components"] >= 2


def test_size_filter_keeps_only_bars_between_large_groups():
    from usde.discovery.patterns.topological import h0_persistence, size_filtered_bars

    rng = np.random.default_rng(1)
    P = np.vstack([rng.normal((0, 0), 0.2, (30, 2)), rng.normal((10, 0), 0.2, (30, 2)), [[0.0, 40.0]]])
    deaths, edges = h0_persistence(P)
    kept = size_filtered_bars(len(P), edges, deaths, 5)
    assert deaths[0] > 25  # the outlier's bar is the longest overall ...
    assert kept.max() < 25  # ... but it only splits off one point, so it is filtered out
    assert abs(kept[0] - 10.0) < 1.5  # the longest kept bar joins the two 30-point clusters
    assert np.all(kept[1:] < 2.0)  # the rest are short within-cluster merges


def test_false_positive_rate_on_heavy_tailed_blobs_is_controlled():
    """Calibration: a single Student-t(3) blob is split in at most ~alpha of seeds (alpha = 0.05; allow 2 of 20)."""
    splits = 0
    for seed in range(20):
        P = np.random.default_rng(100 + seed).standard_t(3, (200, 2))
        r = run_on_frame("topological_discovery", pd.DataFrame(P, columns=["a", "b"]),
                         algorithm="persistent_homology_h0", random_seed=seed)
        splits += r.metrics["n_persistent_components"] > 1
    assert splits <= 2, splits


def test_rejects_too_few_points():
    r = run_on_frame("topological_discovery", pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 0.0, 1.0]}),
                     algorithm="persistent_homology_h0")
    assert r.status.value == "failed"
