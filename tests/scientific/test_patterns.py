"""Scientific tests for modules 1-8 (pattern and structure domain).

Each module has a ground-truth recovery test on seeded synthetic data, a negative test on
structureless data, and an input-validation test.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from usde.core.contracts import ClaimType, RunStatus
from usde.core.testing import run_on_frame
from usde.registry.modules import get_registry

MODULES = {
    "pattern_discovery": 1, "structural_discovery": 2, "latent_structure_discovery": 3, "network_discovery": 4,
    "topological_discovery": 5, "hierarchical_discovery": 6, "spatial_discovery": 7, "temporal_discovery": 8,
}


def ok(r):
    assert r.status == RunStatus.SUCCEEDED, (r.status, r.summary, r.error)
    r.model_dump_json()  # everything must serialise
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


def blobs(rng, centers, n, sd):
    X = np.vstack([rng.normal(c, sd, (n, len(c))) for c in centers])
    return X, np.repeat(np.arange(len(centers)), n)


@pytest.mark.parametrize("mid", list(MODULES))
def test_descriptor(mid):
    d = get_registry().describe(mid)
    assert d["id"] == mid and d["number"] == MODULES[mid]
    assert d["status"] in ("operational", "partial", "experimental")
    assert d["available_algorithms"]


# ---------------------------------------------------------------------- 1 pattern
def test_pattern_clustering_recovers_three_clusters():
    rng = np.random.default_rng(1)
    X, truth = blobs(rng, [(0, 0, 0), (4, 0, 0), (0, 4, 4)], 80, 0.6)
    r = ok(run_on_frame("pattern_discovery", pd.DataFrame(X, columns=list("abc")), algorithm="clustering",
                        configuration={"k_max": 5}))
    c = r.claims[0]
    assert c.data["k"] == 3 and r.metrics["k_bic"] == 3
    assert adjusted_rand_score(truth, c.data["labels"]) > 0.95
    assert r.metrics["stability_ari_mean"] > 0.9


def test_pattern_clustering_single_gaussian_is_inconclusive():
    rng = np.random.default_rng(2)
    X = rng.multivariate_normal([0, 0, 0], [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]], 240)
    null(run_on_frame("pattern_discovery", pd.DataFrame(X, columns=list("abc")), algorithm="clustering",
                      configuration={"k_max": 5}))


def test_pattern_motif_recovered_and_absent_in_noise():
    rng = np.random.default_rng(3)
    y = 0.3 * rng.normal(size=1000)
    shape = 3 * np.sin(np.linspace(0, 3 * np.pi, 50)) * np.linspace(0, 1, 50)
    y[100:150] += shape
    y[600:650] += shape
    r = ok(run_on_frame("pattern_discovery", pd.DataFrame({"y": y}), algorithm="motifs", configuration={"window": 50}))
    a, b = r.claims[0].data["index_a"], r.claims[0].data["index_b"]
    assert abs(a - 100) <= 25 and abs(b - 600) <= 25
    # nominal false-positive rate = alpha; a stricter level keeps this single-seed negative test meaningful
    null(run_on_frame("pattern_discovery", pd.DataFrame({"y": rng.normal(size=1000)}), algorithm="motifs",
                      configuration={"window": 50, "n_surrogates": 99, "alpha": 0.01}))


def test_pattern_spectral_peak_and_association_rules():
    rng = np.random.default_rng(4)
    t = np.arange(512)
    r = ok(run_on_frame("pattern_discovery", pd.DataFrame({"y": np.sin(2 * np.pi * t / 32) + rng.normal(size=512)}),
                        algorithm="spectral_peaks"))
    assert abs(r.claims[0].data["period"] - 32) < 1.5
    null(run_on_frame("pattern_discovery", pd.DataFrame({"y": rng.normal(size=512)}), algorithm="spectral_peaks"))
    a = rng.random(600) < 0.3
    b = np.where(a, rng.random(600) < 0.9, rng.random(600) < 0.1)
    df = pd.DataFrame({"a": a, "b": b, "c": rng.random(600) < 0.4})
    r = ok(run_on_frame("pattern_discovery", df, algorithm="association_rules"))
    pairs = {(tuple(c.data["antecedent"]), c.data["consequent"]) for c in r.claims}
    assert (("a",), "b") in pairs
    assert all("c" not in (*ante, cons) for ante, cons in pairs)
    indep = pd.DataFrame({k: rng.random(600) < 0.3 for k in "abc"})
    null(run_on_frame("pattern_discovery", indep, algorithm="association_rules"))


def test_pattern_validation():
    invalid(run_on_frame("pattern_discovery", pd.DataFrame({"y": np.arange(100.0)}), algorithm="motifs",
                         configuration={"window": 60}))
    invalid(run_on_frame("pattern_discovery", pd.DataFrame({"a": np.ones(50), "b": np.arange(50.0)}), algorithm="clustering"))


# ---------------------------------------------------------------------- 2 structural
def _factor_data(rng, n=300, groups=3, per=4, noise=0.7):
    F = rng.normal(size=(n, groups))
    X = np.column_stack([F[:, i // per] + noise * rng.normal(size=n) for i in range(groups * per)])
    return pd.DataFrame(X, columns=[f"v{i}" for i in range(groups * per)])


def test_structural_variable_communities_and_rank():
    rng = np.random.default_rng(5)
    df = _factor_data(rng)
    r = ok(run_on_frame("structural_discovery", df, algorithm="variable_communities"))
    comms = r.claims[0].data["communities"]
    lab = {v: i for i, c in enumerate(comms) for v in c}
    assert adjusted_rand_score(np.repeat([0, 1, 2], 4), [lab[f"v{i}"] for i in range(12)]) == 1.0
    r = ok(run_on_frame("structural_discovery", df, algorithm="effective_rank"))
    assert r.claims[0].data["rank"] == 3
    noise = pd.DataFrame(rng.normal(size=(300, 12)), columns=[f"v{i}" for i in range(12)])
    null(run_on_frame("structural_discovery", noise, algorithm="effective_rank"))
    null(run_on_frame("structural_discovery", noise, algorithm="variable_communities", random_seed=7))


def test_structural_graph_communities_vs_configuration_null():
    G = nx.planted_partition_graph(4, 25, 0.4, 0.02, seed=1)
    r = ok(run_on_frame("structural_discovery", pd.DataFrame(list(G.edges()), columns=["source", "target"]),
                        algorithm="graph_communities"))
    lab = {int(v): i for i, c in enumerate(r.claims[0].data["communities"]) for v in c}
    assert adjusted_rand_score(np.repeat(range(4), 25), [lab[i] for i in range(100)]) > 0.9
    H = nx.gnp_random_graph(100, 0.1, seed=1)
    null(run_on_frame("structural_discovery", pd.DataFrame(list(H.edges()), columns=["source", "target"]),
                      algorithm="graph_communities"))


def test_structural_validation():
    invalid(run_on_frame("structural_discovery", pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0]}),
                         algorithm="variable_communities"))
    invalid(run_on_frame("structural_discovery", pd.DataFrame({"x": [1, 2, 3]}), algorithm="graph_communities"))


# ---------------------------------------------------------------------- 3 latent
def test_latent_pca_fa_recover_two_factors():
    rng = np.random.default_rng(6)
    F = rng.normal(size=(400, 2))
    L = rng.normal(size=(2, 8))
    df = pd.DataFrame(F @ L + 0.5 * rng.normal(size=(400, 8)), columns=[f"v{i}" for i in range(8)])
    assert ok(run_on_frame("latent_structure_discovery", df, algorithm="pca_parallel")).claims[0].data["n_components"] == 2
    assert ok(run_on_frame("latent_structure_discovery", df, algorithm="factor_analysis")).claims[0].data["n_factors"] == 2
    noise = pd.DataFrame(rng.normal(size=(400, 8)), columns=[f"v{i}" for i in range(8)])
    null(run_on_frame("latent_structure_discovery", noise, algorithm="pca_parallel"))
    null(run_on_frame("latent_structure_discovery", noise, algorithm="factor_analysis"))


def test_latent_ica_and_hmm():
    rng = np.random.default_rng(7)
    S = np.column_stack([rng.uniform(-1, 1, 1000), rng.laplace(size=1000)])
    M = S @ np.array([[1, 0.5], [0.3, 1]]).T
    r = ok(run_on_frame("latent_structure_discovery", pd.DataFrame(M, columns=["a", "b"]), algorithm="ica",
                        configuration={"n_components": 2}))
    est = np.asarray(r.claims[0].data["sources_preview"])
    corr = np.abs(np.corrcoef(est.T, S[:200].T)[:2, 2:])
    assert corr.max(axis=1).min() > 0.95
    s = np.zeros(600, int)
    for i in range(1, 600):
        s[i] = s[i - 1] if rng.random() < 0.97 else 1 - s[i - 1]
    y = np.where(s == 0, 0.0, 3.0) + rng.normal(size=600)
    r = ok(run_on_frame("latent_structure_discovery", pd.DataFrame({"y": y}), algorithm="gaussian_hmm",
                        configuration={"max_states": 3}))
    assert r.claims[0].data["n_states"] == 2
    null(run_on_frame("latent_structure_discovery", pd.DataFrame({"y": rng.normal(size=600)}), algorithm="gaussian_hmm",
                      configuration={"max_states": 3}))


def test_latent_validation():
    invalid(run_on_frame("latent_structure_discovery", pd.DataFrame(-np.ones((30, 4)) * np.arange(4) - np.arange(30)[:, None]),
                         algorithm="nmf"))


# ---------------------------------------------------------------------- 4 network
def _chain_ggm(rng, d=8, n=500):
    P = np.eye(d)
    for i in range(d - 1):
        P[i, i + 1] = P[i + 1, i] = 0.4
    X = rng.multivariate_normal(np.zeros(d), np.linalg.inv(P), size=n)
    names = [f"x{i}" for i in range(d)]
    return pd.DataFrame(X, columns=names), {(f"x{i}", f"x{i + 1}") for i in range(d - 1)}


def test_network_partial_correlation_precision_recall():
    rng = np.random.default_rng(8)
    df, truth = _chain_ggm(rng)
    r = ok(run_on_frame("network_discovery", df, algorithm="partial_correlation_network"))
    est = {(e["source"], e["target"]) for e in r.claims[0].data["edges"]}
    assert len(est & truth) / len(est) >= 0.8 and len(est & truth) / len(truth) >= 0.8
    assert all(0 <= e["bootstrap_frequency"] <= 1 for e in r.claims[0].data["edges"])
    noise = pd.DataFrame(rng.normal(size=(500, 8)), columns=df.columns)
    null(run_on_frame("network_discovery", noise, algorithm="partial_correlation_network"))
    null(run_on_frame("network_discovery", noise, algorithm="correlation_network"))
    r = ok(run_on_frame("network_discovery", df, algorithm="correlation_network"))
    assert truth <= {(e["source"], e["target"]) for e in r.claims[0].data["edges"]}


def test_network_link_prediction():
    G = nx.planted_partition_graph(5, 20, 0.5, 0.01, seed=2)
    r = ok(run_on_frame("network_discovery", pd.DataFrame(list(G.edges()), columns=["source", "target"]),
                        algorithm="link_prediction"))
    assert r.metrics["indices"][r.metrics["best_index"]]["auc_mean"] > 0.8
    H = nx.gnp_random_graph(100, 0.08, seed=1)
    null(run_on_frame("network_discovery", pd.DataFrame(list(H.edges()), columns=["source", "target"]),
                      algorithm="link_prediction"))


def test_network_validation():
    rng = np.random.default_rng(9)
    invalid(run_on_frame("network_discovery", pd.DataFrame(rng.normal(size=(30, 3))), algorithm="correlation_network",
                         configuration={"method": "kendall-ish"}))
    invalid(run_on_frame("network_discovery", pd.DataFrame(rng.normal(size=(12, 10))), algorithm="partial_correlation_network",
                         configuration={"method": "precision"}))


# ---------------------------------------------------------------------- 5 topological
def test_topological_two_clusters_one_long_bar():
    rng = np.random.default_rng(10)
    X, _ = blobs(rng, [(0, 0), (5, 5)], 150, 0.5)
    r = ok(run_on_frame("topological_discovery", pd.DataFrame(X, columns=["x", "y"])))
    assert r.metrics["n_persistent_components"] == 2
    assert r.metrics["n_long_lived_finite_bars"] == 1  # one long finite H0 bar besides the infinite one
    null(run_on_frame("topological_discovery", pd.DataFrame(rng.normal(size=(300, 2)), columns=["x", "y"])))


def test_topological_validation():
    invalid(run_on_frame("topological_discovery", pd.DataFrame({"x": ["a"] * 20, "y": ["b"] * 20})))


# ---------------------------------------------------------------------- 6 hierarchical
def test_hierarchical_agglomerative_and_nested():
    rng = np.random.default_rng(11)
    X, truth = blobs(rng, [(0, 0, 0), (5, 5, 0), (0, 5, 5)], 80, 0.6)
    r = ok(run_on_frame("hierarchical_discovery", pd.DataFrame(X, columns=list("abc")), algorithm="agglomerative"))
    assert r.claims[0].data["k"] == 3 and adjusted_rand_score(truth, r.claims[0].data["labels"]) > 0.95
    assert r.metrics["cophenetic_by_method"]["ward"] > 0.8
    null(run_on_frame("hierarchical_discovery", pd.DataFrame(rng.normal(size=(240, 3)), columns=list("abc")),
                      algorithm="agglomerative", configuration={"n_null": 99, "alpha": 0.01}))
    P = np.full((4, 4), 0.01)
    P[0, 1] = P[1, 0] = P[2, 3] = P[3, 2] = 0.12
    np.fill_diagonal(P, 0.5)
    G = nx.stochastic_block_model([20] * 4, P.tolist(), seed=3)
    r = ok(run_on_frame("hierarchical_discovery", pd.DataFrame(list(G.edges()), columns=["source", "target"]),
                        algorithm="nested_communities"))
    lab = {int(m): i for i, leaf in enumerate(r.claims[0].data["leaves"]) for m in leaf}
    assert adjusted_rand_score(np.repeat(range(4), 20), [lab[i] for i in range(80)]) > 0.9
    H = nx.gnp_random_graph(80, 0.1, seed=1)
    null(run_on_frame("hierarchical_discovery", pd.DataFrame(list(H.edges()), columns=["source", "target"]),
                      algorithm="nested_communities"))


def test_hierarchical_validation():
    rng = np.random.default_rng(12)
    invalid(run_on_frame("hierarchical_discovery", pd.DataFrame(rng.normal(size=(50, 2))), algorithm="agglomerative",
                         configuration={"method": "centroidish"}))


# ---------------------------------------------------------------------- 7 spatial
def _gp_field(rng, n=400, practical_range=0.3, nugget=0.2):
    C = rng.uniform(size=(n, 2))
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
    K = np.exp(-3 * D / practical_range)
    z = np.linalg.cholesky(K + 1e-8 * np.eye(n)) @ rng.normal(size=n) + nugget * rng.normal(size=n)
    return pd.DataFrame({"x": C[:, 0], "y": C[:, 1], "z": z})


def test_spatial_moran_and_variogram():
    rng = np.random.default_rng(13)
    df = _gp_field(rng)
    r = ok(run_on_frame("spatial_discovery", df, algorithm="morans_i", target_variables=["z"]))
    assert r.claims[0].data["morans_i"] > 0.2
    r = ok(run_on_frame("spatial_discovery", df, algorithm="variogram", target_variables=["z"]))
    assert 0.15 < r.claims[0].data["range"] < 0.6
    shuffled = df.assign(z=rng.normal(size=len(df)))
    null(run_on_frame("spatial_discovery", shuffled, algorithm="morans_i", target_variables=["z"]))
    null(run_on_frame("spatial_discovery", shuffled, algorithm="variogram", target_variables=["z"]))


def test_spatial_dbscan_against_csr():
    rng = np.random.default_rng(14)
    pts = np.vstack([rng.normal(c, 0.02, (50, 2)) for c in [(0.2, 0.2), (0.8, 0.3), (0.5, 0.8)]] + [rng.uniform(size=(150, 2))])
    r = ok(run_on_frame("spatial_discovery", pd.DataFrame(pts, columns=["lon", "lat"]), algorithm="dbscan_clusters"))
    assert r.claims[0].data["n_clusters"] == 3
    null(run_on_frame("spatial_discovery", pd.DataFrame(rng.uniform(size=(300, 2)), columns=["x", "y"]),
                      algorithm="dbscan_clusters"))


def test_spatial_validation():
    invalid(run_on_frame("spatial_discovery", pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0)}), algorithm="morans_i"))


# ---------------------------------------------------------------------- 8 temporal
def _ar(rng, n, coefs, burn=200):
    e = rng.normal(size=n + burn)
    x = np.zeros(n + burn)
    for t in range(len(coefs), n + burn):
        x[t] = sum(c * x[t - k - 1] for k, c in enumerate(coefs)) + e[t]
    return x[burn:]


def test_temporal_periodicity_autocorrelation_trend():
    rng = np.random.default_rng(15)
    t = np.arange(600)
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"y": np.sin(2 * np.pi * t / 25) + rng.normal(size=600)}),
                        algorithm="periodicity"))
    assert abs(r.claims[0].data["period"] - 25) < 1
    noise = pd.DataFrame({"y": rng.normal(size=600)})
    null(run_on_frame("temporal_discovery", noise, algorithm="periodicity"))
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"y": _ar(rng, 600, [0.5, 0.3])}), algorithm="autocorrelation"))
    assert r.claims[0].data["ar_order"] == 2
    null(run_on_frame("temporal_discovery", noise, algorithm="autocorrelation", configuration={"alpha": 0.01}))
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"t": t, "y": 0.01 * t + rng.normal(size=600)}),
                        algorithm="trend", time_variable="t"))
    lo, hi = r.claims[0].uncertainty[0].lower, r.claims[0].uncertainty[0].upper
    assert lo < 0.01 < hi
    null(run_on_frame("temporal_discovery", noise, algorithm="trend"))
    # autocorrelated but trend-free: the AR-sieve calibration must not report a trend
    null(run_on_frame("temporal_discovery", pd.DataFrame({"y": _ar(rng, 400, [0.7])}), algorithm="trend"))


def test_temporal_change_points_and_cross_correlation():
    rng = np.random.default_rng(16)
    y = np.concatenate([rng.normal(0, 1, 200), rng.normal(2, 1, 200), rng.normal(-1, 1, 200)])
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"y": y}), algorithm="change_points"))
    cps = r.claims[0].data["change_points"]
    assert len(cps) == 2 and abs(cps[0] - 200) <= 5 and abs(cps[1] - 400) <= 5
    null(run_on_frame("temporal_discovery", pd.DataFrame({"y": rng.normal(size=600)}), algorithm="change_points"))
    x = _ar(rng, 600, [0.7])
    yy = np.r_[np.zeros(5), x[:-5]] + 0.5 * rng.normal(size=600)
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"y": yy, "x": x}), algorithm="cross_correlation",
                        target_variables=["y"], feature_variables=["x"]))
    assert r.claims[0].data["lag"] == 5 and r.claims[0].claim_type == ClaimType.STATISTICAL_ASSOCIATION
    null(run_on_frame("temporal_discovery", pd.DataFrame({"y": rng.normal(size=600), "x": x}), algorithm="cross_correlation",
                      target_variables=["y"], feature_variables=["x"]))


def test_temporal_seasonal_decomposition():
    rng = np.random.default_rng(17)
    t = np.arange(480)
    r = ok(run_on_frame("temporal_discovery", pd.DataFrame({"y": 2 * np.sin(2 * np.pi * t / 12) + 0.01 * t + rng.normal(size=480)}),
                        algorithm="seasonal_decomposition"))
    assert r.claims[0].data["period"] == 12
    null(run_on_frame("temporal_discovery", pd.DataFrame({"y": rng.normal(size=480)}), algorithm="seasonal_decomposition",
                      configuration={"period": 12}, random_seed=3))


def test_temporal_validation():
    invalid(run_on_frame("temporal_discovery", pd.DataFrame({"y": np.r_[np.arange(30.0), np.nan]}), algorithm="trend"))
    invalid(run_on_frame("temporal_discovery", pd.DataFrame({"y": np.arange(40.0)}), algorithm="cross_correlation"))
    invalid(run_on_frame("temporal_discovery", pd.DataFrame({"y": np.random.default_rng(0).normal(size=100)}),
                         algorithm="change_points", configuration={"model": "slope"}))
