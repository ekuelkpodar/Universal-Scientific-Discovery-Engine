"""Scientific tests for modules 17, 19, 20, 22, 23, 24 and 30 (causal, Bayesian, statistical,
counterfactual, intervention, dependency and feedback-loop discovery).

Every module gets a ground-truth recovery test on seeded synthetic data, a negative test on data
without structure, and an input-validation test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usde.core.contracts import ClaimType, EpistemicStatus, RunStatus
from usde.core.testing import run_on_frame
from usde.discovery.causality._graph import dag_to_cpdag, edges_to_matrix, shd

OK = (RunStatus.SUCCEEDED,)


def _claims(r, ctype):
    return [c for c in r.claims if c.claim_type == ctype]


# ============================================================================ 17 causal discovery


def test_pc_recovers_collider_and_chain():
    rng = np.random.default_rng(0)
    n = 1500
    a, b = rng.normal(size=n), rng.normal(size=n)
    c = a + b + 0.5 * rng.normal(size=n)
    d = 0.8 * c + 0.5 * rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": b, "c": c, "d": d})
    truth = {"c": ["a", "b"], "d": ["c"]}
    r = run_on_frame("causal_discovery", df, algorithm="pc", configuration={"reference_dag": truth})
    assert r.status in OK, r.error
    names = ["a", "b", "c", "d"]
    est = edges_to_matrix(r.metrics["edges"], names)
    assert shd(est, dag_to_cpdag(names, truth)) == 0
    assert r.metrics["shd_vs_reference_cpdag"] == 0
    assert r.metrics["graph_type"] == "CPDAG"
    directed = {(c.data["source"], c.data["target"]) for c in _claims(r, ClaimType.CAUSAL)}
    assert {("a", "c"), ("b", "c"), ("c", "d")} == directed  # v-structure + Meek R1
    assert all(c.epistemic_status == EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS and c.assumptions
               for c in _claims(r, ClaimType.CAUSAL))
    assert any("confounding" in w for w in r.warnings)


def test_pc_chain_is_unoriented_markov_equivalence():
    rng = np.random.default_rng(1)
    n = 1500
    x = rng.normal(size=n)
    y = x + rng.normal(size=n)
    z = y + rng.normal(size=n)
    r = run_on_frame("causal_discovery", pd.DataFrame({"x": x, "y": y, "z": z}), algorithm="pc")
    assert r.status in OK
    assert not _claims(r, ClaimType.CAUSAL)  # a chain is Markov equivalent to its reversals
    unresolved = _claims(r, ClaimType.STRUCTURE)
    assert {frozenset((c.data["source"], c.data["target"])) for c in unresolved} == {frozenset("xy"), frozenset("yz")}
    assert all(c.epistemic_status == EpistemicStatus.UNRESOLVED for c in unresolved)
    assert r.metrics["separating_sets"]["x|z"] == ["y"]


def test_pc_independent_variables_no_edges():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(500, 5)), columns=list("abcde"))
    r = run_on_frame("causal_discovery", df, algorithm="pc")
    assert r.status == RunStatus.INCONCLUSIVE
    assert r.metrics["edges"] == []
    assert _claims(r, ClaimType.NULL_RESULT)


def _lagged_driver(seed: int, T: int = 600):
    rng = np.random.default_rng(seed)
    x, y = np.zeros(T), np.zeros(T)
    for t in range(2, T):
        x[t] = 0.5 * x[t - 1] + rng.normal()
        y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 2] + rng.normal()
    return x, y


def test_granger_detects_driver_not_reverse():
    x, y = _lagged_driver(3)
    # rows shuffled: the module must restore time order from the time column
    df = pd.DataFrame({"t": np.arange(len(x)), "x": x, "y": y}).sample(frac=1.0, random_state=0)
    r = run_on_frame("causal_discovery", df, algorithm="granger", time_variable="t", feature_variables=["x", "y"])
    assert r.status in OK, r.error
    tests = {(t["cause"], t["effect"]): t for t in r.metrics["tests"]}
    assert tests[("x", "y")]["significant"] and not tests[("y", "x")]["significant"]
    assert r.metrics["lag"] >= 2
    edges = {(c.data["source"], c.data["target"]) for c in _claims(r, ClaimType.CAUSAL)}
    assert edges == {("x", "y")}


def test_granger_independent_series_inconclusive():
    rng = np.random.default_rng(4)
    r = run_on_frame("causal_discovery", pd.DataFrame(rng.normal(size=(400, 3)), columns=list("abc")), algorithm="granger")
    assert r.status == RunStatus.INCONCLUSIVE


def test_direct_lingam_orders_non_gaussian_chain():
    rng = np.random.default_rng(5)
    n = 1500
    x = rng.uniform(-1, 1, n)
    y = 2 * x + rng.uniform(-1, 1, n)
    z = -y + rng.uniform(-1, 1, n)
    r = run_on_frame("causal_discovery", pd.DataFrame({"z": z, "y": y, "x": x}), algorithm="direct_lingam")
    assert r.status in OK, r.error
    assert r.metrics["causal_order"] == ["x", "y", "z"]
    assert {(e["source"], e["target"]) for e in r.metrics["edges"]} == {("x", "y"), ("y", "z")}
    assert r.metrics["graph_type"] == "DAG under LiNGAM assumptions"


def test_notears_recovers_chain_skeleton_and_direction():
    rng = np.random.default_rng(6)
    n = 1000
    x = rng.uniform(-1, 1, n)
    y = 2 * x + rng.uniform(-1, 1, n)
    z = -y + rng.uniform(-1, 1, n)
    r = run_on_frame("causal_discovery", pd.DataFrame({"z": z, "y": y, "x": x}), algorithm="notears")
    assert r.status in OK, r.error
    assert {(e["source"], e["target"]) for e in r.metrics["edges"]} == {("x", "y"), ("y", "z")}
    assert all(c.epistemic_status == EpistemicStatus.PROPOSED for c in _claims(r, ClaimType.CAUSAL))  # experimental


def test_causal_validation_errors():
    r = run_on_frame("causal_discovery", pd.DataFrame({"a": np.arange(50.0)}), algorithm="pc")
    assert r.status == RunStatus.FAILED and "at least two" in r.error
    r = run_on_frame("causal_discovery", pd.DataFrame({"a": np.ones(50), "b": np.arange(50.0)}), algorithm="pc")
    assert r.status == RunStatus.FAILED and "constant" in r.error


# ============================================================================ 19 Bayesian inference


def test_conjugate_linear_covers_truth_and_bayes_factor_prefers_true_model():
    rng = np.random.default_rng(12)
    n = 300
    X = rng.normal(size=(n, 3))
    y = 1.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(size=n)
    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "y": y})
    r = run_on_frame("bayesian_inference", df, algorithm="conjugate_linear", target_variables=["y"])
    assert r.status in OK, r.error
    coefs = {c["term"]: c for c in r.metrics["coefficients"]}
    for term, true in (("x1", 2.0), ("x2", -1.0), ("x3", 0.0)):
        lo, hi = coefs[term]["ci95"]
        assert lo <= true <= hi, (term, lo, hi)
    assert sorted(r.metrics["best_model"]) == ["x1", "x2"]
    assert r.metrics["log_bf_best_vs_full"] > 0  # parsimony: the true subset beats the full model
    assert r.metrics["log_bf_best_vs_null"] > 50
    assert not r.metrics["ppc_misfit_statistics"]
    params = {c.variables[1] for c in _claims(r, ClaimType.PARAMETER)}
    assert params == {"x1", "x2"}
    assert all(u.method for c in r.claims for u in c.uncertainty)


def test_conjugate_linear_noise_prefers_null():
    rng = np.random.default_rng(11)
    df = pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "y"])
    r = run_on_frame("bayesian_inference", df, algorithm="conjugate_linear", target_variables=["y"])
    assert r.status == RunStatus.INCONCLUSIVE
    assert r.metrics["best_model"] == []


def test_metropolis_expression_posterior_and_diagnostics():
    rng = np.random.default_rng(12)
    x = rng.uniform(0, 5, 150)
    y = 2.5 * np.exp(-0.7 * x) + 0.1 * rng.normal(size=150)
    cfg = {"model": "a*exp(-b*x)", "parameters": {"a": {"prior": "normal", "mu": 0, "sigma": 10, "init": 1},
                                                  "b": {"prior": "uniform", "low": 0, "high": 5, "init": 1}},
           "n_samples": 1500, "n_warmup": 1500, "n_chains": 3}
    r = run_on_frame("bayesian_inference", pd.DataFrame({"x": x, "y": y}), algorithm="metropolis", target_variables=["y"], configuration=cfg)
    assert r.status in OK, r.error
    p = r.metrics["parameters"]
    assert p["a"]["ci95"][0] <= 2.5 <= p["a"]["ci95"][1]
    assert p["b"]["ci95"][0] <= 0.7 <= p["b"]["ci95"][1]
    assert r.metrics["max_rhat"] < 1.05 and r.metrics["min_ess"] > 100


def test_bayesian_validation_errors():
    df = pd.DataFrame({"x": np.arange(20.0), "y": np.arange(20.0)})
    r = run_on_frame("bayesian_inference", df, algorithm="conjugate_linear")
    assert r.status == RunStatus.FAILED and "exactly one target" in r.error
    r = run_on_frame("bayesian_inference", df, algorithm="metropolis", target_variables=["y"],
                     configuration={"model": "a*__import__('os')", "parameters": {"a": {}}})
    assert r.status == RunStatus.FAILED
    r = run_on_frame("bayesian_inference", df, algorithm="metropolis", target_variables=["y"],
                     configuration={"model": "a*q", "parameters": {"a": {}}})
    assert r.status == RunStatus.FAILED and "neither data columns" in r.error


# ============================================================================ 20 statistical discovery


def test_association_tests_find_planted_correlation():
    rng = np.random.default_rng(20)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 0.5 * x + rng.normal(size=n), "z": rng.normal(size=n), "w": rng.normal(size=n)})
    r = run_on_frame("statistical_discovery", df, algorithm="association_tests")
    assert r.status in OK
    claims = _claims(r, ClaimType.STATISTICAL_ASSOCIATION)
    assert len(claims) == 1 and set(claims[0].variables) == {"x", "y"}
    lo, hi = claims[0].uncertainty[0].lower, claims[0].uncertainty[0].upper
    true_r = 0.5 / np.sqrt(1.25)
    assert lo <= true_r <= hi
    assert claims[0].epistemic_status == EpistemicStatus.STATISTICALLY_SUPPORTED


def test_association_tests_noise_respects_fdr():
    discoveries = 0
    for s in range(4):
        rng = np.random.default_rng(200 + s)
        df = pd.DataFrame(rng.normal(size=(200, 10)), columns=[f"c{i}" for i in range(10)])
        r = run_on_frame("statistical_discovery", df, algorithm="association_tests", configuration={"n_bootstrap": 0})
        discoveries += len(_claims(r, ClaimType.STATISTICAL_ASSOCIATION))
    assert discoveries <= 2  # under the global null BH controls the family-wise rate at alpha


def test_group_comparison_and_distribution_and_power():
    rng = np.random.default_rng(21)
    g = np.repeat(["ctrl", "trt"], 80)
    out = rng.normal(size=160) + (g == "trt") * 0.8
    r = run_on_frame("statistical_discovery", pd.DataFrame({"g": g, "out": out, "noise": rng.normal(size=160)}),
                     algorithm="group_comparison")
    assert r.status in OK
    sig = {c.data["outcome"] for c in _claims(r, ClaimType.STATISTICAL_ASSOCIATION)}
    assert sig == {"out"}
    lo, hi = _claims(r, ClaimType.STATISTICAL_ASSOCIATION)[0].uncertainty[0].lower, _claims(r, ClaimType.STATISTICAL_ASSOCIATION)[0].uncertainty[0].upper
    assert lo <= -0.8 <= hi  # Hedges' g of ctrl - trt

    df = pd.DataFrame({"a": rng.gamma(3, 2, size=600), "b": rng.lognormal(0, 0.8, size=600), "c": rng.normal(0, 1, size=600)})
    r = run_on_frame("statistical_discovery", df, algorithm="distribution_fitting", target_variables=["a", "b", "c"])
    assert r.status in OK
    best = {c.variables[0]: c.data["best"]["distribution"] for c in _claims(r, ClaimType.MODEL_SELECTION)}
    assert best == {"a": "gamma", "b": "lognormal", "c": "normal"}

    r = run_on_frame("statistical_discovery", pd.DataFrame({"a": rng.normal(size=10)}), algorithm="power_analysis",
                     configuration={"effect_sizes": [0.3], "n_simulations": 2000})
    row = r.metrics["table"][0]
    assert row["n_required"] == 85  # standard table value (Cohen 1988) for r = 0.3, alpha .05, power .8
    assert abs(row["simulated_power_at_n_required"] - 0.8) < 0.04


def test_statistical_validation_errors():
    df = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0) ** 2})
    r = run_on_frame("statistical_discovery", df, algorithm="group_comparison")
    assert r.status == RunStatus.FAILED and "group" in r.error
    r = run_on_frame("statistical_discovery", df, algorithm="distribution_fitting", configuration={"distributions": ["cauchyish"]})
    assert r.status == RunStatus.FAILED and "unknown distributions" in r.error
    r = run_on_frame("statistical_discovery", df, algorithm="power_analysis", configuration={"effect_sizes": [1.5]})
    assert r.status == RunStatus.FAILED


# ============================================================================ 22 counterfactual inference


def _confounded(seed: int, n: int = 2000):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x = 0.8 * z + rng.normal(size=n)
    y = 2.0 * x + 1.5 * z + rng.normal(size=n)
    return pd.DataFrame({"z": z, "x": x, "y": y})


DAG = {"x": ["z"], "y": ["x", "z"]}


def test_scm_counterfactual_matches_known_scm():
    df = _confounded(30)
    r = run_on_frame("counterfactual_inference", df, algorithm="scm_counterfactual", target_variables=["y"],
                     configuration={"dag": DAG, "do": {"x": 1.0}, "units": [0, 1, 2], "n_bootstrap": 100})
    assert r.status in OK, r.error
    # E[y | do(x=1)] = 2*1 + 1.5*E[z] = 2
    claim = _claims(r, ClaimType.CAUSAL)[0]
    assert abs(r.metrics["interventional_means"]["y"] - 2.0) < 0.15
    assert claim.uncertainty[0].lower <= 2.0 <= claim.uncertainty[0].upper + 0.05
    for rec in r.metrics["unit_counterfactuals"]:
        u = rec["unit"]
        truth = df["y"].iloc[u] + 2.0 * (1.0 - df["x"].iloc[u])  # abduction-action-prediction in the true SCM
        assert abs(rec["counterfactual"] - truth) < 0.15
    assert _claims(r, ClaimType.COUNTERFACTUAL)


def test_backdoor_ate_and_confounded_naive_estimate():
    df = _confounded(31)
    r = run_on_frame("counterfactual_inference", df, algorithm="backdoor_ate", target_variables=["y"],
                     configuration={"dag": DAG, "treatment": "x", "n_bootstrap": 200})
    assert r.status in OK
    lo, hi = r.metrics["ate_ci95"]
    assert lo <= 2.0 <= hi
    assert r.metrics["adjustment_set"] == ["z"]
    assert abs(r.metrics["naive_unadjusted_estimate"] - 2.0) > 0.4  # confounding bias without adjustment
    assert 0 < r.metrics["robustness_value"] < 1 and r.metrics["e_value"] > 1
    assert _claims(r, ClaimType.CAUSAL)[0].epistemic_status == EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS


def test_counterfactual_refuses_non_identified_and_no_effect():
    df = _confounded(32)
    r = run_on_frame("counterfactual_inference", df, algorithm="backdoor_ate", target_variables=["y"],
                     configuration={"edges": ["z -> x", "x -> y", "z -> y", "x <-> y"], "treatment": "x"})
    assert r.status == RunStatus.INCONCLUSIVE and _claims(r, ClaimType.NULL_RESULT)
    r = run_on_frame("counterfactual_inference", df, algorithm="scm_counterfactual",
                     configuration={"edges": ["z -- x", "x -> y"], "do": {"x": 0.0}})
    assert r.status == RunStatus.INCONCLUSIVE
    # negative: treatment without effect gives a CI covering zero -> inconclusive
    rng = np.random.default_rng(33)
    z = rng.normal(size=500)
    x = z + rng.normal(size=500)
    y = z + rng.normal(size=500)
    r = run_on_frame("counterfactual_inference", pd.DataFrame({"z": z, "x": x, "y": y}), algorithm="backdoor_ate",
                     target_variables=["y"], configuration={"dag": DAG, "treatment": "x"})
    assert r.status == RunStatus.INCONCLUSIVE
    assert r.metrics["ate_ci95"][0] <= 0 <= r.metrics["ate_ci95"][1]


def test_counterfactual_validation_errors():
    df = _confounded(34, 100)
    r = run_on_frame("counterfactual_inference", df, algorithm="scm_counterfactual", configuration={"dag": {"x": ["y"], "y": ["x"]}, "do": {"x": 1}})
    assert r.status == RunStatus.FAILED and "cycle" in r.error
    r = run_on_frame("counterfactual_inference", df, algorithm="backdoor_ate", target_variables=["y"],
                     configuration={"dag": DAG, "treatment": "x", "adjustment_set": []})
    assert r.status == RunStatus.FAILED and "back-door" in r.error
    r = run_on_frame("counterfactual_inference", df, algorithm="scm_counterfactual", configuration={"do": {"x": 1}})
    assert r.status == RunStatus.FAILED and "causal graph is required" in r.error


# ============================================================================ 23 intervention discovery


def _scm_data(seed: int, n: int = 800):
    rng = np.random.default_rng(seed)
    a, b, w = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    m = 1.5 * a + 0.5 * rng.normal(size=n)
    y = 2.0 * m - 1.0 * b + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "m": m, "y": y, "w": w})


def test_intervention_search_recovers_cheapest_lever():
    df = _scm_data(40)
    cfg = {"dag": {"m": ["a"], "y": ["m", "b"], "w": []}, "target_value": 3.0,
           "interventions": {"a": {"min": -3, "max": 3, "cost_per_unit": 1}, "b": {"min": -3, "max": 3, "cost_per_unit": 5},
                             "w": {"min": -2, "max": 2}}, "n_bootstrap": 60}
    r = run_on_frame("intervention_discovery", df, algorithm="scm_intervention_search", target_variables=["y"], configuration=cfg)
    assert r.status in OK, r.error
    best = r.metrics["recommendations"][0]
    assert list(best["variables"]) == ["a"]
    # analytic optimum: E[y|do(a)] = 3 a + intercepts  ->  a ≈ (3 - c) / 3 with c ≈ 0
    assert abs(best["variables"]["a"] - 1.0) < 0.1
    w_rec = next(x for x in r.metrics["recommendations"] if list(x["variables"]) == ["w"])
    assert w_rec["effect"] == 0.0 and not w_rec["goal_met"]
    claims = _claims(r, ClaimType.INTERVENTION)
    assert claims and all("human" in c.statement.lower() for c in claims)
    assert all(c.epistemic_status in (EpistemicStatus.MODEL_SUPPORTED, EpistemicStatus.PROPOSED) for c in claims)
    from usde.registry.modules import get_registry

    assert get_registry().describe("intervention_discovery")["requires_human_approval"] is True


def test_intervention_search_negative_and_ode():
    df = _scm_data(41)
    cfg = {"dag": {"m": ["a"], "y": ["m", "b"], "w": []}, "target_value": 3.0, "interventions": {"w": {"min": -2, "max": 2}},
           "n_bootstrap": 20}
    r = run_on_frame("intervention_discovery", df, algorithm="scm_intervention_search", target_variables=["y"], configuration=cfg)
    assert r.status == RunStatus.INCONCLUSIVE and _claims(r, ClaimType.NULL_RESULT)
    ode = {"ode": {"x": "a - k*x"}, "parameters": {"k": 0.5}, "parameter_sd": {"k": 0.01}, "controls": {"a": {"min": 0, "max": 10}},
           "initial_state": {"x": 0}, "t_end": 40, "target": "x", "target_value": 5.0, "n_robustness": 20}
    r = run_on_frame("intervention_discovery", df, algorithm="ode_intervention_search", configuration=ode)
    assert r.status in OK, r.error
    assert abs(r.metrics["recommended_controls"]["a"] - 2.5) < 0.05  # steady state a/k = 5


def test_intervention_validation_errors():
    df = _scm_data(42, 100)
    r = run_on_frame("intervention_discovery", df, algorithm="scm_intervention_search", target_variables=["y"],
                     configuration={"dag": {"y": ["m"]}, "interventions": {"y": {}}})
    assert r.status == RunStatus.FAILED and "target itself" in r.error
    r = run_on_frame("intervention_discovery", df, algorithm="scm_intervention_search", target_variables=["y"],
                     configuration={"dag": {"y": ["m"]}, "interventions": {"m": {"min": 2, "max": 1}}})
    assert r.status == RunStatus.FAILED


# ============================================================================ 24 dependency discovery


def test_mutual_information_detects_nonlinear_dependence():
    rng = np.random.default_rng(50)
    n = 400
    x = rng.uniform(-2, 2, n)
    df = pd.DataFrame({"x": x, "y": x ** 2 + 0.3 * rng.normal(size=n), "z": rng.normal(size=n)})
    r = run_on_frame("dependency_discovery", df, algorithm="mutual_information")
    assert r.status in OK
    claims = _claims(r, ClaimType.DEPENDENCY)
    assert len(claims) == 1 and set(claims[0].variables) == {"x", "y"}
    assert abs(claims[0].data["pearson_r"]) < 0.15 and claims[0].data["nonlinear"]


def test_mutual_information_independent_none():
    rng = np.random.default_rng(51)
    r = run_on_frame("dependency_discovery", pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd")), algorithm="mutual_information")
    assert r.status == RunStatus.INCONCLUSIVE
    assert not _claims(r, ClaimType.DEPENDENCY)


def test_conditional_independence_chain():
    rng = np.random.default_rng(52)
    n = 400
    a = rng.normal(size=n)
    b = a + rng.normal(size=n)
    c = b + rng.normal(size=n)
    r = run_on_frame("dependency_discovery", pd.DataFrame({"a": a, "b": b, "c": c}), algorithm="conditional_independence",
                     configuration={"tests": [{"x": "a", "y": "c", "given": ["b"]}, {"x": "a", "y": "c"}]})
    res = {tuple(t["given"]): t["dependent"] for t in r.metrics["tests"]}
    assert res[("b",)] is False and res[()] is True


def test_transfer_entropy_detects_driver_direction():
    rng = np.random.default_rng(53)
    T = 800
    x, y = np.zeros(T), np.zeros(T)
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + rng.normal()
        y[t] = 0.2 * y[t - 1] + 0.8 * x[t - 1] + 0.5 * rng.normal()
    r = run_on_frame("dependency_discovery", pd.DataFrame({"x": x, "y": y}), algorithm="transfer_entropy")
    assert r.status in OK
    sig = {(p["source"], p["target"]) for p in r.metrics["pairs"] if p["significant"]}
    assert sig == {("x", "y")}


def test_functional_dependency_and_validation():
    rng = np.random.default_rng(54)
    n = 300
    city = rng.choice(["A", "B", "C", "D"], n)
    country = np.where(np.isin(city, ["A", "B"]), "X", "Y")
    r = run_on_frame("dependency_discovery", pd.DataFrame({"city": city, "country": country, "colour": rng.choice(["r", "g"], n)}),
                     algorithm="functional_dependency")
    fds = {(c.data["lhs"], c.data["rhs"]) for c in _claims(r, ClaimType.DEPENDENCY)}
    assert fds == {("city", "country")}
    r = run_on_frame("dependency_discovery", pd.DataFrame({"a": rng.normal(size=50)}), algorithm="mutual_information")
    assert r.status == RunStatus.FAILED and "two columns" in r.error
    r = run_on_frame("dependency_discovery", pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)}),
                     algorithm="conditional_independence")
    assert r.status == RunStatus.FAILED


# ============================================================================ 30 feedback loop discovery


def _coupled(seed: int, T: int = 500, k: float = 0.4):
    rng = np.random.default_rng(seed)
    x, y = np.zeros(T), np.zeros(T)
    for t in range(1, T):
        x[t] = 0.6 * x[t - 1] + k * y[t - 1] + rng.normal()
        y[t] = 0.6 * y[t - 1] - k * x[t - 1] + rng.normal()
    return pd.DataFrame({"t": np.arange(T), "x": x, "y": y, "z": rng.normal(size=T)})


def test_feedback_negative_loop_found_as_balancing():
    r = run_on_frame("feedback_loop_discovery", _coupled(60), algorithm="var_granger_loops", time_variable="t",
                     feature_variables=["x", "y", "z"])
    assert r.status in OK, r.error
    loops = r.metrics["loops"]
    supported = [lp for lp in loops if lp["empirically_supported"]]
    assert len(supported) == 1 and set(supported[0]["nodes"]) == {"x", "y"}
    assert supported[0]["polarity"] == "balancing"
    assert r.metrics["var_stable"]
    claim = _claims(r, ClaimType.FEEDBACK)[0]
    assert claim.epistemic_status == EpistemicStatus.STATISTICALLY_SUPPORTED and len(claim.supporting_evidence) == 2


def test_feedback_uncoupled_no_supported_loop():
    r = run_on_frame("feedback_loop_discovery", _coupled(61, k=0.0), algorithm="var_granger_loops", feature_variables=["x", "y", "z"])
    assert r.status == RunStatus.INCONCLUSIVE
    assert not any(lp["empirically_supported"] for lp in r.metrics["loops"])


def test_feedback_edge_list_graph_cycles_and_validation():
    edges = [{"source": "a", "target": "b", "sign": "+"}, {"source": "b", "target": "c", "sign": "-"},
             {"source": "c", "target": "a", "sign": "-"}, {"source": "b", "target": "a", "sign": "-"}]
    df = pd.DataFrame({"q": np.arange(40.0)})
    r = run_on_frame("feedback_loop_discovery", df, algorithm="edge_list_loops", configuration={"edges": edges})
    assert r.status in OK
    pol = {frozenset(lp["nodes"]): lp["polarity"] for lp in r.metrics["loops"]}
    assert pol == {frozenset("abc"): "reinforcing", frozenset("ab"): "balancing"}
    assert all(c.epistemic_status == EpistemicStatus.PROPOSED for c in _claims(r, ClaimType.FEEDBACK))
    assert all("graph cycle" in c.statement for c in _claims(r, ClaimType.FEEDBACK))
    # declared edges confirmed by data become empirically supported
    r = run_on_frame("feedback_loop_discovery", _coupled(62), algorithm="edge_list_loops",
                     configuration={"edges": [["x", "y", "-"], ["y", "x", "+"]]})
    assert r.metrics["n_supported_loops"] == 1
    r = run_on_frame("feedback_loop_discovery", df, algorithm="edge_list_loops", configuration={"edges": [["a", "b", "0"]]})
    assert r.status == RunStatus.FAILED and "non-zero" in r.error
    r = run_on_frame("feedback_loop_discovery", df, algorithm="var_granger_loops")
    assert r.status == RunStatus.FAILED and "two time-series" in r.error


@pytest.mark.parametrize("module_id", ["causal_discovery", "bayesian_inference", "statistical_discovery", "counterfactual_inference",
                                       "intervention_discovery", "dependency_discovery", "feedback_loop_discovery"])
def test_descriptors_registered(module_id):
    from usde.registry.modules import get_registry

    d = get_registry().describe(module_id)
    assert d["status"] == "operational" and d["available_algorithms"]


def test_association_tests_with_target_only_use_other_numeric_columns():
    import numpy as np
    import pandas as pd

    from usde.core.testing import run_on_frame

    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3))
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "y": X[:, 0] + 0.3 * rng.standard_normal(200)})
    r = run_on_frame("statistical_discovery", df, target_variables=["y"])
    assert r.status.value == "succeeded"
    assert {t["y"] for t in r.metrics["tests"]} == {"a", "b", "c"}
