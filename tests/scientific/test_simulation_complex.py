"""Scientific tests for the simulation backend and the complex-systems modules
18 (mechanism), 25 (dynamical systems), 26 (emergence), 27 (phase transitions), 28 (multiscale),
29 (propagation) and 36 (simulation-based inference).

Simulators are checked against analytic behaviour; every module gets a recovery test on seeded
synthetic data with known ground truth, a negative test on data without the structure, and an
input-validation test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from usde.core.contracts import ClaimType, InputValidationError, RunStatus
from usde.core.testing import run_on_frame
from usde.simulation import get_model, list_models

OK = RunStatus.SUCCEEDED
INC = RunStatus.INCONCLUSIVE


def _unc(r, name_part):
    return [u for c in r.claims for u in c.uncertainty if name_part in u.quantity]


# ============================================================================ simulators


def test_registry_lists_models_with_metadata():
    models = list_models()
    ids = {m["id"] for m in models}
    assert {"logistic", "lorenz", "sir", "kuramoto", "heat_equation", "network_sir", "ising_2d", "hawkes_process",
            "barabasi_albert", "vicsek"} <= ids
    json.dumps(models)
    for m in models:
        assert m["parameters"] is not None and m["assumptions"] and m["numerical_limitations"]
    with pytest.raises(InputValidationError):
        get_model("no_such_model")
    with pytest.raises(InputValidationError):
        get_model("logistic").simulate({"r": -1.0}, t_max=10)
    with pytest.raises(InputValidationError):
        get_model("logistic").simulate({"bogus": 1.0}, t_max=10)


def test_logistic_approaches_carrying_capacity():
    d = get_model("logistic").simulate({"r": 0.8, "K": 250.0}, {"N": 2.0}, t_max=40)
    assert d["N"].iloc[-1] == pytest.approx(250.0, rel=1e-4)
    assert np.all(np.diff(d["N"]) >= -1e-9)


def test_harmonic_oscillator_conserves_energy():
    d = get_model("harmonic_oscillator").simulate(t_max=100, n_points=2000)
    e = d["energy"].to_numpy()
    assert np.max(np.abs(e - e[0])) / e[0] < 1e-6


def test_sir_conserves_population():
    d = get_model("sir").simulate(t_max=200)
    total = (d["S"] + d["I"] + d["R"]).to_numpy()
    assert np.allclose(total, total[0], rtol=1e-8)
    assert d["R"].iloc[-1] > 0.5 * total[0]  # R0 = 3 epidemic infects most of the population


def test_ising_magnetisation_drops_above_critical_temperature():
    d = get_model("ising_2d").simulate({"L": 16}, seed=2, n_temperatures=8, n_sweeps=300, n_burn=150)
    low = d.loc[d["T"] < 2.0, "magnetisation"].mean()
    high = d.loc[d["T"] > 2.8, "magnetisation"].mean()
    assert low > 0.85 and high < 0.35  # Onsager Tc = 2.269


def test_network_and_pde_models_run():
    g = get_model("barabasi_albert").simulate({"n": 200, "mean_degree": 4}, seed=1)
    assert {"source", "target"} <= set(g.columns) and len(g) > 300
    h = get_model("heat_equation").simulate(t_max=0.2, n_points=20)
    assert np.isfinite(h.select_dtypes("number").to_numpy()).all()
    a = get_model("network_sir").simulate({"n": 200}, t_max=40, seed=3, n_replicates=2)
    b = get_model("network_sir").simulate({"n": 200}, t_max=40, seed=3, n_replicates=2)
    pd.testing.assert_frame_equal(a, b)  # seeded runs are reproducible


# ============================================================================ 25 dynamical systems


@pytest.fixture(scope="module")
def lorenz():
    d = get_model("lorenz").simulate(t_max=70, n_points=3501)
    return d[d.t >= 10].reset_index(drop=True)


def test_dynamics_lorenz_is_chaotic(lorenz):
    r = run_on_frame("dynamical_systems_discovery", lorenz, target_variables=["x"], time_variable="t")
    assert r.status == OK, r.error
    assert r.metrics["largest_lyapunov"] > 0.4  # true value 0.906
    assert "chao" in r.summary.lower()


def test_dynamics_van_der_pol_is_periodic():
    d = get_model("van_der_pol").simulate(t_max=120, n_points=2401)
    r = run_on_frame("dynamical_systems_discovery", d[d.t >= 20], target_variables=["x"], time_variable="t")
    assert r.status == OK, r.error
    assert r.metrics["periodicity_index"] >= 0.8
    assert "chao" not in r.summary.lower()


def test_dynamics_noise_is_inconclusive():
    rng = np.random.default_rng(0)
    x = np.zeros(2000)
    for i in range(1, 2000):
        x[i] = 0.9 * x[i - 1] + rng.normal()
    r = run_on_frame("dynamical_systems_discovery", pd.DataFrame({"t": np.arange(2000.0), "x": x}),
                     target_variables=["x"], time_variable="t")
    assert r.status == INC


def test_dynamics_fixed_points_of_lorenz(lorenz):
    r = run_on_frame("dynamical_systems_discovery", lorenz, algorithm="fixed_points", configuration={
        "equations": {"x": "sigma*(y-x)", "y": "x*(rho-z)-y", "z": "x*y-beta*z"},
        "parameters": {"sigma": 10, "rho": 28, "beta": 8 / 3},
        "search_box": {"x": [-20, 20], "y": [-20, 20], "z": [-5, 40]}, "n_starts": 60})
    assert r.status == OK, r.error
    zs = sorted(round(fp["point"]["z"], 3) for fp in r.metrics["fixed_points"])
    assert zs == pytest.approx([0.0, 27.0, 27.0], abs=1e-3)


def test_dynamics_validation_error():
    r = run_on_frame("dynamical_systems_discovery", pd.DataFrame({"t": np.arange(20.0), "x": np.arange(20.0)}),
                     target_variables=["x"], time_variable="t")
    assert r.status == RunStatus.FAILED


# ============================================================================ 26 emergence


def test_emergence_kuramoto_synchrony():
    k = get_model("kuramoto")
    on = run_on_frame("emergence_discovery", k.simulate({"N": 30, "K": 4.0, "omega_std": 0.5}, t_max=40, n_points=400, seed=1),
                      algorithm="kuramoto_synchrony", time_variable="t")
    off = run_on_frame("emergence_discovery", k.simulate({"N": 30, "K": 0.0, "omega_std": 0.5}, t_max=40, n_points=400, seed=1),
                       algorithm="kuramoto_synchrony", time_variable="t")
    assert on.status == OK, on.error
    assert off.status == INC


def test_emergence_macro_predictability():
    rng = np.random.default_rng(0)
    n = 600
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = 0.95 * z[i - 1] + rng.normal()
    X = z[:, None] + rng.normal(0, 1.0, (n, 8))
    cols = [f"m{i}" for i in range(8)]
    df = pd.DataFrame(X, columns=cols)
    df["M"] = X.mean(1)
    r = run_on_frame("emergence_discovery", df, algorithm="multi_information", feature_variables=cols)
    assert r.status == OK, r.error
    neg = run_on_frame("emergence_discovery", pd.DataFrame(rng.normal(size=(300, 5))), algorithm="multi_information")
    assert neg.status == INC


def test_emergence_validation_error():
    r = run_on_frame("emergence_discovery", pd.DataFrame({"t": [0.0, 1.0], "x": [1.0, 2.0]}),
                     algorithm="kuramoto_synchrony", time_variable="t")
    assert r.status == RunStatus.FAILED


# ============================================================================ 27 phase transitions


def _synthetic_transition(sizes, rng):
    rows = []
    for L in sizes:
        for T in np.linspace(1.5, 3.0, 16):
            for _ in range(6):
                w = 2.4 / L
                m = 0.5 * (1 + np.tanh((2.27 - T) / w))
                sd = 0.02 + 0.25 * np.exp(-(((T - 2.27) / w) ** 2)) / np.sqrt(L / 8)
                rows.append((L, T, m + rng.normal(0, sd)))
    return pd.DataFrame(rows, columns=["L", "T", "m"])


def test_phase_transition_finite_size_recovered():
    df = _synthetic_transition((8, 16, 32), np.random.default_rng(0))
    r = run_on_frame("phase_transition_discovery", df, target_variables=["m"], feature_variables=["T"],
                     configuration={"size_column": "L"})
    assert r.status == OK, r.error
    assert r.metrics["verdict"] == "transition_supported"
    tc = [u.value for u in r.claims[0].uncertainty if u.value is not None]
    assert tc and abs(tc[0] - 2.27) < 0.3


def test_phase_transition_negative_cases():
    rng = np.random.default_rng(1)
    T = np.repeat(np.linspace(0, 1, 20), 5)
    lin = run_on_frame("phase_transition_discovery", pd.DataFrame({"x": T, "y": 2 * T + rng.normal(0, 0.1, len(T))}),
                       target_variables=["y"], feature_variables=["x"])
    assert lin.status == INC and lin.metrics["verdict"] == "no_transition_evidence"
    step = run_on_frame("phase_transition_discovery", pd.DataFrame({"x": T, "y": (T > 0.5) + rng.normal(0, 0.1, len(T))}),
                        target_variables=["y"], feature_variables=["x"])
    assert step.metrics["verdict"] == "change_point_only"
    assert not any("phase transition is supported" in c.statement.lower() for c in step.claims)


def test_early_warning_signals():
    rng = np.random.default_rng(0)
    n = 600
    x = np.zeros(n)
    phi = np.linspace(0.2, 0.98, n)
    for i in range(1, n):
        x[i] = phi[i] * x[i - 1] + rng.normal()
    r = run_on_frame("phase_transition_discovery", pd.DataFrame({"t": np.arange(n, dtype=float), "x": x}),
                     algorithm="early_warning", target_variables=["x"], time_variable="t")
    assert r.status == OK, r.error
    for i in range(1, n):
        x[i] = 0.5 * x[i - 1] + rng.normal()
    r = run_on_frame("phase_transition_discovery", pd.DataFrame({"t": np.arange(n, dtype=float), "x": x}),
                     algorithm="early_warning", target_variables=["x"], time_variable="t")
    assert r.status == INC


def test_phase_transition_validation_error():
    r = run_on_frame("phase_transition_discovery", pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}),
                     target_variables=["y"], feature_variables=["x"])
    assert r.status == RunStatus.FAILED


# ============================================================================ 28 multiscale


def test_multiscale_dfa_exponents():
    rng = np.random.default_rng(0)
    n = 2048
    brown = np.cumsum(rng.normal(size=n))
    r = run_on_frame("multiscale_discovery", pd.DataFrame({"x": brown}), target_variables=["x"], algorithm="dfa")
    assert r.status == OK, r.error
    assert r.metrics["dfa_alpha"] == pytest.approx(1.5, abs=0.15)
    white = run_on_frame("multiscale_discovery", pd.DataFrame({"x": rng.normal(size=n)}), target_variables=["x"], algorithm="dfa")
    assert white.status == INC
    assert white.metrics["dfa_alpha"] == pytest.approx(0.5, abs=0.1)
    w = run_on_frame("multiscale_discovery", pd.DataFrame({"x": brown}), target_variables=["x"], algorithm="haar_wavelet")
    assert w.status == OK and w.metrics["wavelet_slope"] == pytest.approx(2.0, abs=0.3)


def test_multiscale_validation_error():
    r = run_on_frame("multiscale_discovery", pd.DataFrame({"x": np.arange(10.0)}), target_variables=["x"], algorithm="dfa")
    assert r.status == RunStatus.FAILED


# ============================================================================ 29 propagation


def test_propagation_sir_fit_recovers_r0():
    sir = get_model("sir").simulate({"beta": 0.4, "gamma": 0.1}, {"S": 9990, "I": 10, "R": 0}, t_max=100,
                                     t_eval=np.arange(0, 101, 1.0))
    rng = np.random.default_rng(0)
    cases = rng.poisson(-np.diff(sir["S"].to_numpy()))
    df = pd.DataFrame({"t": np.arange(1, 101, dtype=float), "cases": cases})
    r = run_on_frame("propagation_discovery", df, target_variables=["cases"], time_variable="t",
                     configuration={"population": 10000, "models": ["si", "sir"], "n_starts": 2})
    assert r.status == OK, r.error
    assert r.metrics["best_model"] == "sir"
    r0 = _unc(r, "R0")
    assert r0 and r0[0].lower <= 4.0 <= r0[0].upper


def test_propagation_hawkes_and_cascades():
    h = get_model("hawkes_process").simulate({"mu": 0.5, "alpha": 0.6, "beta": 1.0}, t_max=1000, seed=3)
    r = run_on_frame("propagation_discovery", h, algorithm="hawkes_mle", target_variables=["t"], configuration={"t_end": 1000.0})
    assert r.status == OK, r.error
    lo, hi = r.metrics["branching_ratio_ci95"]
    assert lo <= 0.6 <= hi
    rng = np.random.default_rng(0)
    pois = pd.DataFrame({"t": np.sort(rng.uniform(0, 1000, 500))})
    neg = run_on_frame("propagation_discovery", pois, algorithm="hawkes_mle", target_variables=["t"],
                       configuration={"t_end": 1000.0})
    assert neg.status == INC

    def gw(R):
        tot = g = 1
        while g > 0:
            g = rng.poisson(R * g)
            tot += g
        return tot

    c = run_on_frame("propagation_discovery", pd.DataFrame({"size": [gw(0.6) for _ in range(400)]}),
                     algorithm="cascade_sizes", target_variables=["size"])
    assert c.status == OK, c.error
    assert c.metrics["branching_ratio"] == pytest.approx(0.6, abs=0.1)


def test_propagation_negative_and_validation():
    rng = np.random.default_rng(0)
    flat = pd.DataFrame({"t": np.arange(100.0), "cases": rng.poisson(20, 100)})
    r = run_on_frame("propagation_discovery", flat, target_variables=["cases"], time_variable="t",
                     configuration={"population": 10000, "models": ["si", "sir"], "n_starts": 2})
    assert r.status == INC
    bad = run_on_frame("propagation_discovery", flat, target_variables=["cases"], time_variable="t")  # no population
    assert bad.status == RunStatus.FAILED


# ============================================================================ 18 mechanism discovery

CANDS = [{"model_id": "logistic", "observed": {"N": "y"}}, {"model_id": "exponential_growth", "observed": {"N": "y"}}]


def test_mechanism_logistic_identified():
    rng = np.random.default_rng(0)
    d = get_model("logistic").simulate({"r": 0.5, "K": 100}, {"N": 5}, t_max=30, n_points=61)
    df = pd.DataFrame({"t": d.t, "y": d.N + rng.normal(0, 2, len(d))})
    r = run_on_frame("mechanism_discovery", df, time_variable="t", configuration={"candidates": CANDS})
    assert r.status == OK, r.error
    assert r.metrics["best"].startswith("logistic")
    rr = _unc(r, "r")
    assert any(u.lower <= 0.5 <= u.upper for u in rr)


def test_mechanism_equifinality_and_noise():
    rng = np.random.default_rng(1)
    d = get_model("logistic").simulate({"r": 0.5, "K": 1e4}, {"N": 5}, t_max=4, n_points=40)
    early = pd.DataFrame({"t": d.t, "y": d.N + rng.normal(0, 0.3, len(d))})
    r = run_on_frame("mechanism_discovery", early, time_variable="t", configuration={"candidates": CANDS})
    assert len(r.metrics["equifinal_set"]) == 2  # early exponential phase cannot discriminate
    assert not any(c.claim_type == ClaimType.MECHANISM and c.epistemic_status.value == "model_supported" for c in r.claims)
    noise = pd.DataFrame({"t": np.linspace(0, 30, 61), "y": rng.normal(50, 10, 61)})
    n = run_on_frame("mechanism_discovery", noise, time_variable="t", configuration={"candidates": CANDS})
    assert n.status == INC


def test_mechanism_validation_error():
    df = pd.DataFrame({"t": np.arange(10.0), "y": np.arange(10.0)})
    r = run_on_frame("mechanism_discovery", df, time_variable="t", configuration={"candidates": CANDS[:1]})
    assert r.status == RunStatus.FAILED


# ============================================================================ 36 simulation-based inference

SBI_CFG = {"model_id": "logistic", "priors": {"r": [0.05, 2.0], "K": [20, 300]}, "initial": {"N": 5}}


@pytest.fixture(scope="module")
def logistic_data():
    d = get_model("logistic").simulate({"r": 0.5, "K": 100}, {"N": 5}, t_max=20, n_points=41)
    d["N"] = d["N"] + np.random.default_rng(1).normal(0, 3, len(d))
    return d[["t", "N"]]


@pytest.mark.parametrize("alg,extra", [("rejection_abc", {}),
                                       ("abc_smc", {"n_particles": 80, "n_generations": 4, "max_simulations": 1500})])
def test_sbi_posterior_covers_truth(logistic_data, alg, extra):
    r = run_on_frame("simulation_based_inference", logistic_data, algorithm=alg, time_variable="t", target_variables=["N"],
                     configuration={**SBI_CFG, **extra})
    assert r.status == OK, r.error
    post = r.metrics["posterior"]
    assert post["r"]["q05"] <= 0.5 <= post["r"]["q95"]
    assert post["K"]["q05"] <= 100 <= post["K"]["q95"]
    assert post["K"]["contraction"] < 0.5
    assert r.metrics["coverage"]["n_datasets"] >= 2


def test_sbi_unreproducible_data_inconclusive():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame({"t": np.arange(41) * 0.5, "N": rng.normal(50, 20, 41)})
    r = run_on_frame("simulation_based_inference", noise, time_variable="t", target_variables=["N"],
                     configuration={**SBI_CFG, "coverage_datasets": 0, "n_simulations": 300})
    assert r.status == INC


def test_sbi_validation_errors(logistic_data):
    r = run_on_frame("simulation_based_inference", logistic_data, time_variable="t", target_variables=["N"], configuration={})
    assert r.status == RunStatus.FAILED
    r = run_on_frame("simulation_based_inference", logistic_data, time_variable="t", target_variables=["N"],
                     configuration={"model_id": "logistic", "priors": {"nope": [0, 1]}})
    assert r.status == RunStatus.FAILED
