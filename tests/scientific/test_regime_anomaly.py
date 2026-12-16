"""Scientific tests for module 31 (regime discovery) and module 32 (anomaly discovery)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usde.core.contracts import ClaimType, EpistemicStatus, RunStatus
from usde.core.testing import run_on_frame
from usde.registry.modules import get_registry


def ok(r):
    assert r.status == RunStatus.SUCCEEDED, (r.status, r.summary, r.error)
    r.model_dump_json()
    for c in r.claims:
        assert c.assumptions and c.limitations and c.falsification_criteria
    return r


def null(r):
    assert r.status == RunStatus.INCONCLUSIVE, (r.status, r.summary, r.error)
    assert all(c.claim_type == ClaimType.NULL_RESULT for c in r.claims)
    r.model_dump_json()
    return r


def invalid(r):
    assert r.status == RunStatus.FAILED and r.error and r.error.startswith("invalid_input"), (r.status, r.error)


@pytest.mark.parametrize(("mid", "num"), [("regime_discovery", 31), ("anomaly_discovery", 32)])
def test_descriptor(mid, num):
    d = get_registry().describe(mid)
    assert d["id"] == mid and d["number"] == num and d["status"] == "operational"


# ---------------------------------------------------------------------- 31 regimes
def _switching(rng, n=800, stay=0.97, means=(0.0, 2.5), sd=1.0):
    s = np.zeros(n, int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() < stay else 1 - s[t - 1]
    return np.asarray(means)[s] + sd * rng.normal(size=n), s


def test_hmm_recovers_two_regime_switching_process():
    rng = np.random.default_rng(31)
    y, s = _switching(rng)
    r = ok(run_on_frame("regime_discovery", pd.DataFrame({"t": np.arange(len(y)), "y": y}), algorithm="gaussian_hmm",
                        time_variable="t", target_variables=["y"]))
    c = r.claims[0]
    assert c.claim_type == ClaimType.REGIME and c.data["n_regimes"] == 2
    states = np.asarray(c.data["states"])
    acc = max(np.mean(states == s), np.mean(states != s))
    assert acc > 0.9
    means = np.asarray(c.data["means"]).ravel()
    assert abs(means[0] - 0.0) < 0.3 and abs(means[1] - 2.5) < 0.3
    assert min(c.data["expected_durations"]) > 10


def test_hmm_iid_gaussian_is_single_regime():
    rng = np.random.default_rng(32)
    null(run_on_frame("regime_discovery", pd.DataFrame({"y": rng.normal(size=800)}), algorithm="gaussian_hmm"))


def test_change_point_segmentation_and_rolling_gmm():
    rng = np.random.default_rng(33)
    y = np.concatenate([rng.normal(0, 1, 300), rng.normal(3, 1, 300), rng.normal(0, 1, 300)])
    r = ok(run_on_frame("regime_discovery", pd.DataFrame({"y": y}), algorithm="change_point_segmentation"))
    cps = r.claims[0].data["change_points"]
    assert len(cps) == 2 and abs(cps[0] - 300) <= 5 and abs(cps[1] - 600) <= 5
    assert r.claims[0].data["n_regimes"] == 2  # the first and last episodes are the same regime
    null(run_on_frame("regime_discovery", pd.DataFrame({"y": rng.normal(size=900)}), algorithm="change_point_segmentation"))
    v = np.concatenate([rng.normal(0, 0.5, 400), rng.normal(0, 3, 400), rng.normal(0, 0.5, 400)])
    r = ok(run_on_frame("regime_discovery", pd.DataFrame({"y": v}), algorithm="rolling_gmm", configuration={"window": 30}))
    states = np.asarray(r.claims[0].data["states"])
    assert r.claims[0].data["n_regimes"] >= 2
    assert np.mean(states[450:750] != states[100:400][0]) > 0.9
    null(run_on_frame("regime_discovery", pd.DataFrame({"y": rng.normal(size=1200)}), algorithm="rolling_gmm",
                      configuration={"window": 30}))


def test_regime_validation():
    invalid(run_on_frame("regime_discovery", pd.DataFrame({"y": np.arange(20.0)}), algorithm="gaussian_hmm"))
    invalid(run_on_frame("regime_discovery", pd.DataFrame({"y": np.random.default_rng(0).normal(size=100)}),
                         algorithm="change_point_segmentation", configuration={"model": "trend"}))


# ---------------------------------------------------------------------- 32 anomalies
def _injected(rng, n=1000, d=3, k=20, radius=7.0):
    X = rng.normal(size=(n, d))
    idx = rng.choice(n, k, replace=False)
    u = rng.normal(size=(k, d))
    X[idx] = radius * u / np.linalg.norm(u, axis=1, keepdims=True)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(d)]), set(idx.tolist())


@pytest.mark.parametrize("algorithm", ["consensus", "isolation_forest", "local_outlier_factor", "robust_covariance"])
def test_injected_anomalies_recovered(algorithm):
    rng = np.random.default_rng(320)
    df, truth = _injected(rng)
    r = ok(run_on_frame("anomaly_discovery", df, algorithm=algorithm))
    c = r.claims[0]
    assert c.claim_type == ClaimType.ANOMALY and c.epistemic_status == EpistemicStatus.OBSERVED
    flagged = set(r.metrics["flagged_indices"])
    tp = len(flagged & truth)
    assert tp / len(flagged) >= 0.8 and tp / len(truth) >= 0.8


@pytest.mark.parametrize("algorithm", ["consensus", "isolation_forest", "local_outlier_factor", "robust_covariance"])
def test_clean_gaussian_flags_near_nominal_rate(algorithm):
    rng = np.random.default_rng(321)
    df = pd.DataFrame(rng.normal(size=(1000, 3)), columns=["a", "b", "c"])
    r = run_on_frame("anomaly_discovery", df, algorithm=algorithm)
    assert r.status in (RunStatus.SUCCEEDED, RunStatus.INCONCLUSIVE)
    # nominal rate alpha=0.001 -> about 1 expected false flag; allow sampling and threshold-estimation slack
    assert r.metrics["n_flagged"] <= 6
    for c in r.claims:
        assert c.claim_type in (ClaimType.ANOMALY, ClaimType.NULL_RESULT)
        assert c.epistemic_status in (EpistemicStatus.OBSERVED, EpistemicStatus.UNRESOLVED)


def test_rolling_robust_z_time_series():
    rng = np.random.default_rng(322)
    t = np.arange(800)
    base = np.sin(2 * np.pi * t / 100) + 0.3 * rng.normal(size=800)
    y = base.copy()
    spikes = rng.choice(np.arange(20, 780), 10, replace=False)
    y[spikes] += rng.choice([-3.0, 3.0], 10)
    r = ok(run_on_frame("anomaly_discovery", pd.DataFrame({"t": t, "y": y}), algorithm="rolling_robust_z",
                        time_variable="t", target_variables=["y"]))
    flagged = set(r.metrics["flagged_indices"])
    tp = len(flagged & set(spikes.tolist()))
    assert tp / len(flagged) >= 0.8 and tp / 10 >= 0.8
    clean = run_on_frame("anomaly_discovery", pd.DataFrame({"y": rng.normal(size=2000)}), algorithm="rolling_robust_z")
    assert clean.metrics["n_flagged"] <= 3


def test_anomaly_validation():
    invalid(run_on_frame("anomaly_discovery", pd.DataFrame(np.random.default_rng(0).normal(size=(12, 3))), algorithm="consensus"))
    invalid(run_on_frame("anomaly_discovery", pd.DataFrame({"y": np.ones(100)}), algorithm="rolling_robust_z"))
