"""Scientific tests for modules 10, 12, 13, 14, 15, 16 and 21 (equations, invariants, conservation laws,
symmetries, scaling laws, parameters and system identification).

Every module gets: recovery of a known ground truth from seeded synthetic data, a negative test (no
structure → no claim / INCONCLUSIVE) and an input-validation test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from usde.core.contracts import ClaimType, EpistemicStatus, RunStatus
from usde.core.testing import run_on_frame
from usde.registry.modules import get_registry


def _check(res, module_id: str) -> None:
    """Structural checks shared by all runs: JSON-serialisable, claims carry assumptions/methods."""
    json.loads(res.model_dump_json())
    assert get_registry().get(module_id).validate_result(res)["ok"]


def _claims(res, ctype: ClaimType):
    return [c for c in res.claims if c.claim_type == ctype]


# ====================================================================== 10 equation discovery
def test_equation_circle_recovered():
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, 300)
    df = pd.DataFrame({"x": 2 * np.cos(th) + rng.normal(0, 0.01, 300), "y": 2 * np.sin(th) + rng.normal(0, 0.01, 300)})
    res = run_on_frame("equation_discovery", df, algorithm="implicit_nullspace", configuration={"noise": 0.01})
    _check(res, "equation_discovery")
    assert res.status == RunStatus.SUCCEEDED
    c = _claims(res, ClaimType.EQUATION)[0]
    co = c.data["coefficients"]
    assert set(co) == {"1", "x**2", "y**2"}
    assert co["y**2"] / co["x**2"] == pytest.approx(1.0, rel=0.02)
    assert co["1"] / co["x**2"] == pytest.approx(-4.0, rel=0.02)
    assert c.data["exact_within_noise"] is True
    assert "within measurement noise" in c.statement


def test_equation_ideal_gas_recovered():
    rng = np.random.default_rng(1)
    n = 400
    mol, T, V = rng.uniform(0.5, 2, n), rng.uniform(250, 400, n), rng.uniform(0.01, 0.05, n)
    P = mol * 8.314 * T / V * (1 + rng.normal(0, 0.002, n))
    res = run_on_frame("equation_discovery", pd.DataFrame({"P": P, "V": V, "n": mol, "T": T}), algorithm="implicit_nullspace")
    assert res.status == RunStatus.SUCCEEDED
    co = _claims(res, ClaimType.EQUATION)[0].data["coefficients"]
    assert set(co) == {"P*V", "T*n"}
    assert -co["T*n"] / co["P*V"] == pytest.approx(8.314, rel=0.01)


def test_equation_random_data_no_relation():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    res = run_on_frame("equation_discovery", df, algorithm="implicit_nullspace")
    assert res.status == RunStatus.INCONCLUSIVE
    assert not _claims(res, ClaimType.EQUATION)


def test_functional_dependency():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 3, 400)
    df = pd.DataFrame({"x": x, "y": np.sin(3 * x) + rng.normal(0, 0.02, 400), "z": rng.normal(size=400)})
    res = run_on_frame("equation_discovery", df, algorithm="functional_dependency")
    _check(res, "equation_discovery")
    deps = {(tuple(c.data["from"]), c.data["to"]) for c in _claims(res, ClaimType.DEPENDENCY)}
    assert (("x",), "y") in deps
    assert (("y",), "x") not in deps  # sin is many-to-one
    assert not any(to == "z" for _, to in deps)


def test_equation_validation():
    df = pd.DataFrame({"x": np.arange(50.0)})
    res = run_on_frame("equation_discovery", df, algorithm="implicit_nullspace")
    assert res.status == RunStatus.FAILED and "invalid_input" in res.error
    df2 = pd.DataFrame({"x": np.arange(50.0), "y": np.arange(50.0) ** 2})
    res = run_on_frame("equation_discovery", df2, algorithm="implicit_nullspace", configuration={"include": ["bogus"]})
    assert res.status == RunStatus.FAILED and "invalid_input" in res.error


# ====================================================================== 12 invariants
def test_invariant_harmonic_oscillator_energy():
    rng = np.random.default_rng(4)
    w = 1.5
    frames = []
    for k, (A, ph) in enumerate([(1, 0), (2, 1), (0.5, 2)]):
        t = np.linspace(0, 10, 200)
        frames.append(pd.DataFrame({"t": t, "x": A * np.cos(w * t + ph) + rng.normal(0, 0.005, 200),
                                    "v": -A * w * np.sin(w * t + ph) + rng.normal(0, 0.005, 200), "traj": k}))
    res = run_on_frame("invariant_discovery", pd.concat(frames), feature_variables=["x", "v"], time_variable="t",
                       configuration={"trajectory": "traj"})
    _check(res, "invariant_discovery")
    assert res.status == RunStatus.SUCCEEDED
    co = _claims(res, ClaimType.INVARIANT)[0].data["coefficients"]
    assert set(co) == {"x**2", "v**2"}
    assert co["v**2"] / co["x**2"] == pytest.approx(1 / w**2, rel=0.02)


def test_invariant_lotka_volterra():
    a, b, d, g = 1.0, 0.5, 0.2, 0.6
    frames = []
    for k, s0 in enumerate([[2, 1], [4, 2], [1, 3]]):
        sol = solve_ivp(lambda t, s: [a * s[0] - b * s[0] * s[1], d * s[0] * s[1] - g * s[1]], (0, 30), s0,
                        t_eval=np.linspace(0, 30, 300), rtol=1e-10, atol=1e-12)
        frames.append(pd.DataFrame({"t": sol.t, "x": sol.y[0], "y": sol.y[1], "traj": k}))
    res = run_on_frame("invariant_discovery", pd.concat(frames), feature_variables=["x", "y"], time_variable="t",
                       configuration={"trajectory": "traj", "degree": 1, "include": ["poly", "log"]})
    assert res.status == RunStatus.SUCCEEDED
    co = _claims(res, ClaimType.INVARIANT)[0].data["coefficients"]
    # V = δx − γ ln x + βy − α ln y (up to scale)
    ref = co["x"] / d
    assert co["log(x)"] / ref == pytest.approx(-g, rel=0.01)
    assert co["y"] / ref == pytest.approx(b, rel=0.01)
    assert co["log(y)"] / ref == pytest.approx(-a, rel=0.01)


def test_invariant_noise_inconclusive():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"t": np.arange(300.0), "x": rng.normal(size=300), "y": rng.normal(size=300)})
    res = run_on_frame("invariant_discovery", df, feature_variables=["x", "y"], time_variable="t")
    assert res.status == RunStatus.INCONCLUSIVE
    assert not _claims(res, ClaimType.INVARIANT)


def test_invariant_validation():
    df = pd.DataFrame({"x": np.linspace(-1, 1, 50), "y": np.linspace(1, 2, 50)})
    res = run_on_frame("invariant_discovery", df, configuration={"include": ["poly", "log"]})
    assert res.status == RunStatus.FAILED and "strictly positive" in res.error


# ====================================================================== 13 conservation laws
def _sir(mu: float = 0.0, seed: int = 6) -> pd.DataFrame:
    beta, gam, N = 0.3, 0.1, 1000.0
    sol = solve_ivp(lambda t, s: [-beta * s[0] * s[1] / N, beta * s[0] * s[1] / N - (gam + mu) * s[1], gam * s[1]], (0, 100),
                    [990, 10, 0], t_eval=np.linspace(0, 100, 200), rtol=1e-9)
    Y = sol.y.T + np.random.default_rng(seed).normal(0, 0.5, (200, 3))
    return pd.DataFrame({"t": sol.t, "S": Y[:, 0], "I": Y[:, 1], "R": Y[:, 2]})


def test_conservation_sir_exact():
    res = run_on_frame("conservation_law_discovery", _sir(), feature_variables=["S", "I", "R"], time_variable="t")
    _check(res, "conservation_law_discovery")
    cons = _claims(res, ClaimType.CONSERVATION)
    assert len(cons) == 1
    w = cons[0].data["weights"]
    assert w["S"] == pytest.approx(1, abs=0.02) and w["I"] == pytest.approx(1, abs=0.02) and w["R"] == pytest.approx(1, abs=0.02)
    assert cons[0].data["exact_within_noise"] and "exactly conserved within measurement noise" in cons[0].statement
    assert cons[0].epistemic_status == EpistemicStatus.STATISTICALLY_SUPPORTED


def test_conservation_sir_with_deaths_finds_weighted_law():
    # with death rate μ from I, (γ/(γ+μ))(S + I) + R is conserved, S + I + R is not
    res = run_on_frame("conservation_law_discovery", _sir(mu=0.05), feature_variables=["S", "I", "R"], time_variable="t",
                       configuration={"noise": 0.5})
    w = _claims(res, ClaimType.CONSERVATION)[0].data["weights"]
    assert w["R"] == pytest.approx(1, abs=0.02)
    assert w["S"] == pytest.approx(2 / 3, abs=0.02) and w["I"] == pytest.approx(2 / 3, abs=0.02)


def test_flux_balance_recovers_sink():
    res = run_on_frame("conservation_law_discovery", _sir(mu=0.05), algorithm="flux_balance", feature_variables=["S", "I", "R"],
                       time_variable="t", configuration={"flux_variables": ["I"]})
    _check(res, "conservation_law_discovery")
    assert res.status == RunStatus.SUCCEEDED
    assert res.metrics["flux_coefficients"]["I"] == pytest.approx(-0.05, abs=0.005)
    assert "not conserved" in res.claims[0].statement


def test_conservation_random_walks_none():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"t": np.arange(300.0), **{c: np.cumsum(rng.normal(size=300)) for c in "abc"}})
    res = run_on_frame("conservation_law_discovery", df, feature_variables=["a", "b", "c"], time_variable="t")
    assert res.status == RunStatus.INCONCLUSIVE
    assert not _claims(res, ClaimType.CONSERVATION)


def test_conservation_validation():
    res = run_on_frame("conservation_law_discovery", _sir(), algorithm="flux_balance", feature_variables=["S", "I", "R"],
                       configuration={"flux_variables": ["I"]})
    assert res.status == RunStatus.FAILED and "time_variable" in res.error
    res = run_on_frame("conservation_law_discovery", _sir(), feature_variables=["S", "I", "R"], configuration={"trajectory": "nope"})
    assert res.status == RunStatus.FAILED and "invalid_input" in res.error


# ====================================================================== 14 symmetry
def _sym_frame(fn, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (600, 2))
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "y": fn(X[:, 0], X[:, 1]) + rng.normal(0, 0.01, 600)})


def test_symmetry_radial_function():
    res = run_on_frame("symmetry_discovery", _sym_frame(lambda a, b: np.exp(-(a**2 + b**2) / 2)), target_variables=["y"])
    _check(res, "symmetry_discovery")
    found = {c.data["name"] for c in _claims(res, ClaimType.SYMMETRY)}
    assert "rotation in (x1, x2)" in found
    assert {"reflection of x1", "reflection of x2", "exchange x1 ↔ x2"} <= found
    assert "translation of x1" in res.metrics["broken_symmetries"]


def test_symmetry_difference_function():
    res = run_on_frame("symmetry_discovery", _sym_frame(lambda a, b: a - b), target_variables=["y"])
    found = {c.data["name"] for c in _claims(res, ClaimType.SYMMETRY)}
    assert "exchange x1 ↔ x2 (antisymmetric)" in found
    assert "joint translation of all inputs" in found
    assert "rotation in (x1, x2)" not in found
    assert "rotation in (x1, x2)" in res.metrics["broken_symmetries"]


def test_symmetry_noise_inconclusive():
    res = run_on_frame("symmetry_discovery", _sym_frame(lambda a, b: np.random.default_rng(9).normal(size=a.shape)), target_variables=["y"])
    assert res.status == RunStatus.INCONCLUSIVE
    assert not _claims(res, ClaimType.SYMMETRY)


def test_symmetry_validation():
    df = _sym_frame(lambda a, b: a + b)
    res = run_on_frame("symmetry_discovery", df, target_variables=["y", "x1"])
    assert res.status == RunStatus.FAILED and "exactly one target" in res.error
    res = run_on_frame("symmetry_discovery", df, target_variables=["y"], configuration={"model": "magic"})
    assert res.status == RunStatus.FAILED


# ====================================================================== 15 scaling laws
def test_power_law_distribution_recovered():
    rng = np.random.default_rng(3)
    x = (1 - rng.uniform(size=2000)) ** (-1 / 1.5)  # continuous power law, alpha = 2.5, xmin = 1
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"x": x}), algorithm="power_law_distribution", target_variables=["x"],
                       configuration={"n_boot": 50, "n_boot_ci": 20})
    _check(res, "scaling_law_discovery")
    assert res.metrics["alpha"] == pytest.approx(2.5, abs=0.12)
    assert res.metrics["gof_p_value"] >= 0.1
    assert res.metrics["comparisons"]["exponential"]["verdict"] == "power_law_better"
    sc = _claims(res, ClaimType.SCALING)
    assert sc and sc[0].epistemic_status in (EpistemicStatus.STATISTICALLY_SUPPORTED, EpistemicStatus.PROPOSED)


@pytest.mark.parametrize("dist", ["lognormal", "exponential"])
def test_power_law_not_claimed_for_alternatives(dist):
    rng = np.random.default_rng(11)
    x = rng.lognormal(0, 1, 2000) if dist == "lognormal" else rng.exponential(2.0, 2000)
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"x": x}), algorithm="power_law_distribution", target_variables=["x"],
                       configuration={"n_boot": 50, "n_boot_ci": 0})
    for c in _claims(res, ClaimType.SCALING):
        # at most "not ruled out, but an alternative is equally plausible"
        assert c.epistemic_status != EpistemicStatus.STATISTICALLY_SUPPORTED
        assert "not ruled out" in c.statement and "equally plausible" in c.statement


def test_allometric_scaling_recovered_and_linear_rejected():
    rng = np.random.default_rng(12)
    m = 10 ** rng.uniform(0, 3, 200)
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"m": m, "b": 3 * m**0.75 * np.exp(rng.normal(0, 0.1, 200))}),
                       algorithm="allometric", target_variables=["b"], feature_variables=["m"])
    _check(res, "scaling_law_discovery")
    c = _claims(res, ClaimType.SCALING)[0]
    assert c.data["exponent"] == pytest.approx(0.75, abs=0.02)
    assert c.epistemic_status == EpistemicStatus.MODEL_SUPPORTED
    x = rng.uniform(1, 100, 200)
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"m": x, "b": 5 + 3 * x + rng.normal(0, 2, 200)}),
                       algorithm="allometric", target_variables=["b"], feature_variables=["m"])
    assert res.status == RunStatus.INCONCLUSIVE and not _claims(res, ClaimType.SCALING)


def test_scaling_validation():
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"x": np.linspace(-1, 5, 100)}), algorithm="power_law_distribution",
                       target_variables=["x"])
    assert res.status == RunStatus.FAILED and "strictly positive" in res.error
    res = run_on_frame("scaling_law_discovery", pd.DataFrame({"x": np.arange(1.0, 50.0)}), algorithm="allometric", target_variables=["x"])
    assert res.status == RunStatus.FAILED


# ====================================================================== 16 parameters
def test_parameter_logistic_ode():
    rng = np.random.default_rng(13)
    t = np.linspace(0, 20, 60)
    x = 100 / (1 + (100 / 5 - 1) * np.exp(-0.5 * t)) + rng.normal(0, 1.5, 60)
    res = run_on_frame("parameter_discovery", pd.DataFrame({"t": t, "x": x}), algorithm="ode_fit", time_variable="t",
                       configuration={"ode": {"x": "r*x*(1-x/K)"}, "initial": {"r": 1.0, "K": 50.0},
                                      "bounds": {"r": [0, 10], "K": [1, 1000]}, "n_starts": 3, "n_boot": 15, "mcmc_steps": 300})
    _check(res, "parameter_discovery")
    est = res.metrics["estimates"]
    assert est["r"] == pytest.approx(0.5, rel=0.05)
    assert est["K"] == pytest.approx(100, rel=0.03)
    assert res.metrics["identifiable"]
    r_claim = next(c for c in res.claims if c.variables == ["r"])
    assert r_claim.epistemic_status == EpistemicStatus.MODEL_SUPPORTED
    methods = " ".join(u.method for u in r_claim.uncertainty)
    assert "bootstrap" in methods and "Metropolis" in methods and "covariance" in methods
    lo, hi = r_claim.uncertainty[0].lower, r_claim.uncertainty[0].upper
    assert lo < 0.5 < hi


def test_parameter_expression_fit():
    rng = np.random.default_rng(14)
    x = rng.uniform(0, 2, 100)
    res = run_on_frame("parameter_discovery", pd.DataFrame({"x": x, "y": 2 * np.exp(0.8 * x) + rng.normal(0, 0.1, 100)}),
                       algorithm="expression_fit", configuration={"expression": "y = a*exp(b*x)", "n_boot": 50, "mcmc_steps": 800})
    est = res.metrics["estimates"]
    assert est["a"] == pytest.approx(2, rel=0.03) and est["b"] == pytest.approx(0.8, rel=0.03)
    assert all(np.isfinite(v) and v < 1.1 for v in res.metrics["mcmc_rhat"].values())


def test_parameter_non_identifiable_flagged():
    rng = np.random.default_rng(15)
    x = rng.uniform(0, 2, 100)
    res = run_on_frame("parameter_discovery", pd.DataFrame({"x": x, "y": 2 * x + rng.normal(0, 0.1, 100)}), algorithm="expression_fit",
                       target_variables=["y"], configuration={"expression": "a*b*x", "n_boot": 20, "mcmc_steps": 400})
    _check(res, "parameter_discovery")
    assert res.status == RunStatus.INCONCLUSIVE
    assert not res.metrics["identifiable"]
    assert {d["parameter"] for d in res.metrics["non_identifiable"]} == {"a", "b"}
    assert res.metrics["condition_number_relative"] > 1e8
    assert all(c.epistemic_status == EpistemicStatus.UNRESOLVED for c in res.claims)


def test_parameter_validation():
    df = pd.DataFrame({"x": np.arange(20.0), "y": np.arange(20.0)})
    res = run_on_frame("parameter_discovery", df, algorithm="expression_fit", target_variables=["y"])
    assert res.status == RunStatus.FAILED and "expression" in res.error
    res = run_on_frame("parameter_discovery", df, algorithm="expression_fit", target_variables=["y"],
                       configuration={"expression": "a*x", "bounds": {"zz": [0, 1]}})
    assert res.status == RunStatus.FAILED and "not a parameter" in res.error
    res = run_on_frame("parameter_discovery", df, algorithm="expression_fit", target_variables=["y"],
                       configuration={"expression": "__import__('os')"})
    assert res.status == RunStatus.FAILED
    res = run_on_frame("parameter_discovery", df, algorithm="ode_fit", time_variable="x", configuration={"ode": {"q": "k*q"}})
    assert res.status == RunStatus.FAILED and "observed" in res.error


# ====================================================================== 21 system identification
def test_dmd_damped_oscillator():
    rng = np.random.default_rng(16)
    t = np.arange(400) * 0.05
    x = np.exp(-0.1 * t) * np.cos(2 * t) + rng.normal(0, 0.005, 400)
    res = run_on_frame("system_identification", pd.DataFrame({"t": t, "x": x}), algorithm="dmd", time_variable="t", feature_variables=["x"])
    _check(res, "system_identification")
    assert res.status == RunStatus.SUCCEEDED
    mode = res.claims[0].data
    assert abs(mode["angular_frequency"]) == pytest.approx(2.0, rel=0.02)
    assert mode["growth_rate"] == pytest.approx(-0.1, abs=0.01)
    assert res.metrics["forecast_skill"] > 0.5


def test_dmd_white_noise_inconclusive():
    rng = np.random.default_rng(17)
    res = run_on_frame("system_identification", pd.DataFrame({"t": np.arange(400.0), "x": rng.normal(size=400)}), algorithm="dmd",
                       time_variable="t", feature_variables=["x"])
    assert res.status == RunStatus.INCONCLUSIVE
    assert not _claims(res, ClaimType.DYNAMICAL)


def test_arx_recovers_coefficients_and_rejects_noise():
    rng = np.random.default_rng(18)
    n = 1000
    u, e, y = rng.normal(size=n), rng.normal(0, 0.1, n), np.zeros(n)
    for k in range(2, n):
        y[k] = 0.6 * y[k - 1] - 0.2 * y[k - 2] + 0.5 * u[k - 1] + 0.3 * u[k - 2] + e[k]
    res = run_on_frame("system_identification", pd.DataFrame({"t": np.arange(n), "y": y, "u": u}), algorithm="arx",
                       time_variable="t", target_variables=["y"], feature_variables=["u"])
    _check(res, "system_identification")
    order = res.metrics["selected_order"]
    assert order["nb"] == 2 and order["na"] in (2, 3)  # AIC may add a superfluous lag
    co = res.metrics["coefficients"]
    for k, v in {"a1": 0.6, "a2": -0.2, "b_u_1": 0.5, "b_u_2": 0.3, "a3": 0.0}.items():
        assert co.get(k, 0.0) == pytest.approx(v, abs=0.03)
    assert res.claims[0].epistemic_status == EpistemicStatus.MODEL_SUPPORTED
    res = run_on_frame("system_identification", pd.DataFrame({"t": np.arange(n), "y": rng.normal(size=n), "u": u}), algorithm="arx",
                       time_variable="t", target_variables=["y"], feature_variables=["u"])
    assert res.status == RunStatus.INCONCLUSIVE


def test_edmd_koopman_eigenvalues():
    rng = np.random.default_rng(19)
    lam, mu = 0.9, 0.5
    frames = []
    for k in range(8):
        xs, ys = [rng.uniform(-1, 1)], [rng.uniform(-1, 1)]
        for _ in range(30):
            ys.append(mu * ys[-1] + (lam**2 - mu) * xs[-1] ** 2)
            xs.append(lam * xs[-1])
        frames.append(pd.DataFrame({"t": np.arange(31.0), "x": xs, "y": ys, "traj": k}))
    res = run_on_frame("system_identification", pd.concat(frames), algorithm="edmd", time_variable="t", feature_variables=["x", "y"],
                       configuration={"trajectory": "traj"})
    _check(res, "system_identification")
    ev = np.array([z["eigenvalue"][0] for z in res.metrics["koopman_eigenvalues"]])
    for target in (lam, mu, lam**2):
        assert np.min(np.abs(ev - target)) < 1e-3


def test_sysid_validation():
    t = np.sort(np.random.default_rng(20).uniform(0, 10, 100))
    df = pd.DataFrame({"t": t, "x": np.sin(t)})
    res = run_on_frame("system_identification", df, algorithm="dmd", time_variable="t", feature_variables=["x"])
    assert res.status == RunStatus.FAILED and "uniformly" in res.error
    res = run_on_frame("system_identification", df, algorithm="dmd", feature_variables=["x"])
    assert res.status == RunStatus.FAILED and "time_variable" in res.error
    res = run_on_frame("system_identification", df, algorithm="subspace_era", time_variable="t")
    assert res.status == RunStatus.FAILED and "planned" in res.error


def test_registry_descriptors():
    reg = get_registry()
    for mid in ["equation_discovery", "invariant_discovery", "conservation_law_discovery", "symmetry_discovery",
                "scaling_law_discovery", "parameter_discovery", "system_identification"]:
        d = reg.describe(mid)
        assert d["status"] in ("operational", "experimental", "partial")
        assert d["available_algorithms"]
