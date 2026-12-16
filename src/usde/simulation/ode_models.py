"""Ordinary differential equation models (mathematical, dynamical and compartmental).

All models integrate with :func:`scipy.integrate.solve_ivp` (``rtol=1e-8``, ``atol=1e-10`` by
default) and return a wide frame: ``t`` plus one column per state variable plus documented
derived columns (energy, total population, order parameter, ...).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from usde.core.contracts import InputValidationError

from .base import ODEModel, Parameter, SimulationModel, option_choice

_DYN_MODULES = ["dynamical_systems_discovery", "mechanism_discovery", "simulation_based_inference", "equation_discovery"]
_EPI_MODULES = ["propagation_discovery", "mechanism_discovery", "simulation_based_inference", "pattern_oriented_modeling"]


class ExponentialGrowth(ODEModel):
    id = "exponential_growth"
    name = "Exponential growth"
    family = "mathematical"
    formulation = r"\frac{dN}{dt} = r N"
    interpretation = "Unconstrained growth (r>0) or decay (r<0) at a constant per-capita rate."
    parameters = {"r": Parameter(0.3, -5.0, 5.0, "1/time", "per-capita growth rate")}
    state_variables = ["N"]
    initial_conditions = {"N": 1.0}
    initial_description = "N(0) = N0 (default 1)"
    assumptions = ["constant per-capita rate", "no resource limitation", "continuous, deterministic population"]
    observables = ["N"]
    expected_behaviours = ["N(t) = N0 exp(r t)", "doubling time ln 2 / r for r>0"]
    numerical_limitations = ["overflow for large r t (exp(r t) > 1e300)"]
    supported_modules = ["mechanism_discovery", "symbolic_regression", "simulation_based_inference"]
    references = ["Malthus T.R. (1798) An Essay on the Principle of Population"]
    default_t_max = 10.0

    def rhs(self, t, y, p):
        return p["r"] * y


class Logistic(ODEModel):
    id = "logistic"
    name = "Logistic growth"
    family = "mathematical"
    formulation = r"\frac{dN}{dt} = r N \left(1 - \frac{N}{K}\right)"
    interpretation = "Density-dependent growth saturating at carrying capacity K."
    parameters = {
        "r": Parameter(0.5, 0.0, 10.0, "1/time", "intrinsic growth rate"),
        "K": Parameter(100.0, 1e-6, 1e9, "population units", "carrying capacity"),
    }
    state_variables = ["N"]
    initial_conditions = {"N": 5.0}
    initial_description = "N(0) = N0 (default 5)"
    assumptions = ["per-capita growth declines linearly with density", "no delays, age structure or stochasticity"]
    observables = ["N"]
    expected_behaviours = ["N(t) -> K for N0>0", "inflection at N = K/2", "sigmoidal trajectory"]
    numerical_limitations = ["none notable for moderate r"]
    supported_modules = ["mechanism_discovery", "symbolic_regression", "simulation_based_inference", "equation_discovery"]
    references = ["Verhulst P.-F. (1838) Correspondance mathématique et physique 10:113"]
    default_t_max = 30.0

    def rhs(self, t, y, p):
        return p["r"] * y * (1.0 - y / p["K"])


class LotkaVolterra(ODEModel):
    id = "lotka_volterra"
    name = "Lotka–Volterra predator–prey"
    family = "dynamical"
    formulation = r"\dot x = \alpha x - \beta x y,\quad \dot y = \delta x y - \gamma y"
    interpretation = "Prey x grows exponentially and is consumed by predators y, which die without prey."
    parameters = {
        "alpha": Parameter(1.0, 0.0, 20.0, "1/time", "prey growth rate"),
        "beta": Parameter(0.1, 0.0, 10.0, "1/(time·individual)", "predation rate"),
        "delta": Parameter(0.075, 0.0, 10.0, "1/(time·individual)", "predator conversion rate"),
        "gamma": Parameter(1.5, 0.0, 20.0, "1/time", "predator death rate"),
    }
    state_variables = ["x", "y"]
    initial_conditions = {"x": 10.0, "y": 5.0}
    initial_description = "prey x(0)=10, predators y(0)=5"
    assumptions = ["mass-action predation", "no prey self-limitation", "well-mixed populations"]
    observables = ["x", "y"]
    expected_behaviours = ["closed neutral orbits around (gamma/delta, alpha/beta)", "conserved quantity V = delta x - gamma ln x + beta y - alpha ln y"]
    numerical_limitations = ["neutral cycles are structurally unstable; integrator error causes slow drift"]
    supported_modules = _DYN_MODULES
    references = ["Lotka A.J. (1925) Elements of Physical Biology", "Volterra V. (1926) Nature 118:558"]
    default_t_max = 30.0

    def rhs(self, t, y, p):
        x, z = y
        return np.array([p["alpha"] * x - p["beta"] * x * z, p["delta"] * x * z - p["gamma"] * z])


class Lorenz(ODEModel):
    id = "lorenz"
    name = "Lorenz system"
    family = "dynamical"
    formulation = r"\dot x = \sigma (y - x),\ \dot y = x(\rho - z) - y,\ \dot z = x y - \beta z"
    interpretation = "Truncated model of Rayleigh–Bénard convection; chaotic for the classic parameters."
    parameters = {
        "sigma": Parameter(10.0, 0.0, 100.0, "1", "Prandtl number"),
        "rho": Parameter(28.0, 0.0, 300.0, "1", "reduced Rayleigh number"),
        "beta": Parameter(8.0 / 3.0, 0.0, 20.0, "1", "geometric factor"),
    }
    state_variables = ["x", "y", "z"]
    initial_conditions = {"x": 1.0, "y": 1.0, "z": 1.0}
    initial_description = "(1, 1, 1)"
    assumptions = ["three-mode Galerkin truncation"]
    observables = ["x", "y", "z"]
    expected_behaviours = ["strange attractor for sigma=10, rho=28, beta=8/3", "largest Lyapunov exponent ≈ 0.9", "stable fixed point at origin for rho<1"]
    numerical_limitations = ["chaotic: trajectories diverge from the true solution after a few Lyapunov times regardless of tolerance"]
    supported_modules = _DYN_MODULES
    references = ["Lorenz E.N. (1963) J. Atmos. Sci. 20:130"]
    default_t_max = 40.0

    def rhs(self, t, y, p):
        x, yy, z = y
        return np.array([p["sigma"] * (yy - x), x * (p["rho"] - z) - yy, x * yy - p["beta"] * z])


class Rossler(ODEModel):
    id = "rossler"
    name = "Rössler system"
    family = "dynamical"
    formulation = r"\dot x = -y - z,\ \dot y = x + a y,\ \dot z = b + z (x - c)"
    interpretation = "Minimal continuous chaotic flow with a single folding band."
    parameters = {
        "a": Parameter(0.2, -1.0, 1.0, "1", "linear feedback of y"),
        "b": Parameter(0.2, 0.0, 5.0, "1", "constant forcing of z"),
        "c": Parameter(5.7, 0.0, 30.0, "1", "nonlinearity threshold"),
    }
    state_variables = ["x", "y", "z"]
    initial_conditions = {"x": 1.0, "y": 1.0, "z": 0.0}
    initial_description = "(1, 1, 0)"
    assumptions = ["autonomous three-dimensional flow"]
    observables = ["x", "y", "z"]
    expected_behaviours = ["chaotic attractor for a=b=0.2, c=5.7 (largest exponent ≈ 0.07)", "period-doubling route as c increases"]
    numerical_limitations = ["chaotic: pointwise prediction limited to a few Lyapunov times"]
    supported_modules = _DYN_MODULES
    references = ["Rössler O.E. (1976) Phys. Lett. A 57:397"]
    default_t_max = 200.0

    def rhs(self, t, y, p):
        x, yy, z = y
        return np.array([-yy - z, x + p["a"] * yy, p["b"] + z * (x - p["c"])])


class VanDerPol(ODEModel):
    id = "van_der_pol"
    name = "Van der Pol oscillator"
    family = "dynamical"
    method = "LSODA"
    formulation = r"\ddot x - \mu (1 - x^2) \dot x + x = 0"
    interpretation = "Self-sustained relaxation oscillator with nonlinear damping."
    parameters = {"mu": Parameter(1.0, 0.0, 50.0, "1", "nonlinearity / damping strength")}
    state_variables = ["x", "v"]
    initial_conditions = {"x": 2.0, "v": 0.0}
    initial_description = "x(0)=2, v(0)=0"
    assumptions = ["single degree of freedom", "autonomous"]
    observables = ["x", "v"]
    expected_behaviours = ["unique stable limit cycle for mu>0 (amplitude ≈ 2)", "unstable fixed point at the origin", "relaxation oscillations for large mu"]
    numerical_limitations = ["stiff for large mu; LSODA is used by default"]
    supported_modules = _DYN_MODULES
    references = ["van der Pol B. (1926) Phil. Mag. 2:978"]
    default_t_max = 50.0

    def rhs(self, t, y, p):
        x, v = y
        return np.array([v, p["mu"] * (1 - x * x) * v - x])


class Duffing(ODEModel):
    id = "duffing"
    name = "Forced Duffing oscillator"
    family = "dynamical"
    formulation = r"\ddot x + \delta \dot x + \alpha x + \beta x^3 = \gamma \cos(\omega t)"
    interpretation = "Driven nonlinear oscillator; double-well for alpha<0, beta>0; chaotic for some forcings."
    parameters = {
        "delta": Parameter(0.3, 0.0, 10.0, "1/time", "damping"),
        "alpha": Parameter(-1.0, -10.0, 10.0, "1/time²", "linear stiffness"),
        "beta": Parameter(1.0, -10.0, 10.0, "1/(time²·x²)", "cubic stiffness"),
        "gamma": Parameter(0.5, 0.0, 10.0, "x/time²", "forcing amplitude"),
        "omega": Parameter(1.2, 0.0, 20.0, "1/time", "forcing angular frequency"),
    }
    state_variables = ["x", "v"]
    initial_conditions = {"x": 1.0, "v": 0.0}
    initial_description = "x(0)=1, v(0)=0"
    assumptions = ["harmonic forcing", "viscous damping"]
    observables = ["x", "v"]
    expected_behaviours = ["chaotic for delta=0.3, alpha=-1, beta=1, gamma=0.5, omega=1.2", "periodic response for small gamma"]
    numerical_limitations = ["non-autonomous; chaotic regimes sensitive to tolerances"]
    supported_modules = _DYN_MODULES
    references = ["Duffing G. (1918) Erzwungene Schwingungen", "Guckenheimer & Holmes (1983) Nonlinear Oscillations"]
    default_t_max = 200.0

    def rhs(self, t, y, p):
        x, v = y
        return np.array([v, p["gamma"] * np.cos(p["omega"] * t) - p["delta"] * v - p["alpha"] * x - p["beta"] * x**3])


class HarmonicOscillator(ODEModel):
    id = "harmonic_oscillator"
    name = "Harmonic oscillator"
    family = "dynamical"
    formulation = r"\ddot x + \omega^2 x = 0"
    interpretation = "Frictionless linear oscillator; energy is conserved."
    parameters = {"omega": Parameter(1.0, 1e-6, 1e3, "rad/time", "angular frequency")}
    state_variables = ["x", "v"]
    initial_conditions = {"x": 1.0, "v": 0.0}
    initial_description = "x(0)=1, v(0)=0"
    assumptions = ["linear restoring force", "no damping"]
    observables = ["x", "v", "energy"]
    expected_behaviours = ["x(t) = x0 cos(omega t) + v0/omega sin(omega t)", "energy E = v²/2 + omega² x²/2 conserved"]
    numerical_limitations = ["energy drifts at the level of the integration tolerance"]
    supported_modules = [*_DYN_MODULES, "invariant_discovery", "conservation_law_discovery"]
    references = ["Goldstein, Poole & Safko (2002) Classical Mechanics, 3rd ed."]
    default_t_max = 20.0
    output_format = "wide: t, x, v, energy (= v²/2 + ω² x²/2)"

    def rhs(self, t, y, p):
        return np.array([y[1], -p["omega"] ** 2 * y[0]])

    def derived(self, df, p):
        df["energy"] = 0.5 * df["v"] ** 2 + 0.5 * p["omega"] ** 2 * df["x"] ** 2
        return df


class DampedOscillator(ODEModel):
    id = "damped_oscillator"
    name = "Damped harmonic oscillator"
    family = "dynamical"
    formulation = r"\ddot x + 2 \zeta \omega \dot x + \omega^2 x = 0"
    interpretation = "Linear oscillator with viscous damping; decays to the stable fixed point."
    parameters = {
        "omega": Parameter(1.0, 1e-6, 1e3, "rad/time", "natural angular frequency"),
        "zeta": Parameter(0.1, 0.0, 10.0, "1", "damping ratio"),
    }
    state_variables = ["x", "v"]
    initial_conditions = {"x": 1.0, "v": 0.0}
    initial_description = "x(0)=1, v(0)=0"
    assumptions = ["linear restoring force", "viscous damping"]
    observables = ["x", "v", "energy"]
    expected_behaviours = ["underdamped decay for zeta<1, critical at 1, overdamped above", "energy decays monotonically"]
    numerical_limitations = ["none notable"]
    supported_modules = _DYN_MODULES
    references = ["Goldstein, Poole & Safko (2002) Classical Mechanics, 3rd ed."]
    default_t_max = 40.0
    output_format = "wide: t, x, v, energy"

    def rhs(self, t, y, p):
        return np.array([y[1], -2 * p["zeta"] * p["omega"] * y[1] - p["omega"] ** 2 * y[0]])

    def derived(self, df, p):
        df["energy"] = 0.5 * df["v"] ** 2 + 0.5 * p["omega"] ** 2 * df["x"] ** 2
        return df


class Pendulum(ODEModel):
    id = "pendulum"
    name = "Nonlinear pendulum"
    family = "dynamical"
    formulation = r"\ddot\theta = -\frac{g}{L}\sin\theta - b\,\dot\theta"
    interpretation = "Rigid pendulum with optional linear damping."
    parameters = {
        "g": Parameter(9.81, 0.0, 100.0, "m/s²", "gravitational acceleration"),
        "L": Parameter(1.0, 1e-3, 100.0, "m", "length"),
        "b": Parameter(0.0, 0.0, 10.0, "1/s", "damping coefficient"),
    }
    state_variables = ["theta", "omega"]
    initial_conditions = {"theta": 1.0, "omega": 0.0}
    initial_description = "theta(0)=1 rad, omega(0)=0"
    assumptions = ["massless rigid rod", "point mass", "uniform gravity"]
    observables = ["theta", "omega", "energy"]
    expected_behaviours = ["energy per unit mass E = L² ω²/2 + g L (1 - cos θ) conserved when b=0", "period grows with amplitude"]
    numerical_limitations = ["near the separatrix (θ≈π) the period diverges"]
    supported_modules = _DYN_MODULES
    references = ["Goldstein, Poole & Safko (2002) Classical Mechanics, 3rd ed."]
    default_t_max = 20.0
    output_format = "wide: t, theta, omega, energy (per unit mass)"

    def rhs(self, t, y, p):
        return np.array([y[1], -p["g"] / p["L"] * np.sin(y[0]) - p["b"] * y[1]])

    def derived(self, df, p):
        df["energy"] = 0.5 * p["L"] ** 2 * df["omega"] ** 2 + p["g"] * p["L"] * (1 - np.cos(df["theta"]))
        return df


class SIR(ODEModel):
    id = "sir"
    name = "SIR compartmental epidemic"
    family = "propagation"
    formulation = r"\dot S = -\beta S I / N,\ \dot I = \beta S I/N - \gamma I,\ \dot R = \gamma I"
    interpretation = "Well-mixed epidemic with lifelong immunity; R0 = beta/gamma."
    parameters = {
        "beta": Parameter(0.3, 0.0, 10.0, "1/time", "transmission rate"),
        "gamma": Parameter(0.1, 1e-6, 10.0, "1/time", "recovery rate"),
    }
    state_variables = ["S", "I", "R"]
    initial_conditions = {"S": 999.0, "I": 1.0, "R": 0.0}
    initial_description = "counts; N = S+I+R is conserved (default 999, 1, 0)"
    assumptions = ["homogeneous mixing", "exponentially distributed infectious period", "closed population"]
    observables = ["S", "I", "R", "incidence", "N"]
    expected_behaviours = ["S+I+R constant", "epidemic iff R0 S0/N > 1", "final size z solves z = 1 - exp(-R0 z)"]
    numerical_limitations = ["continuous approximation; invalid for very small counts"]
    supported_modules = _EPI_MODULES
    references = ["Kermack W.O. & McKendrick A.G. (1927) Proc. R. Soc. A 115:700"]
    default_t_max = 160.0
    output_format = "wide: t, S, I, R, N (total), incidence (instantaneous beta S I / N)"

    def initial_vector(self, init, p, rng):
        y0 = super().initial_vector(init, p, rng)
        if np.any(y0 < 0) or y0.sum() <= 0:
            raise InputValidationError("compartment sizes must be non-negative with positive total")
        return y0

    def rhs(self, t, y, p):
        s, i, r = y
        n = s + i + r
        inf = p["beta"] * s * i / n
        return np.array([-inf, inf - p["gamma"] * i, p["gamma"] * i])

    def derived(self, df, p):
        df["N"] = df["S"] + df["I"] + df["R"]
        df["incidence"] = p["beta"] * df["S"] * df["I"] / df["N"]
        return df


class SEIR(SIR):
    id = "seir"
    name = "SEIR compartmental epidemic"
    formulation = r"\dot S = -\beta S I/N,\ \dot E = \beta S I/N - \sigma E,\ \dot I = \sigma E - \gamma I,\ \dot R = \gamma I"
    interpretation = "SIR with a latent (exposed, not yet infectious) stage of mean duration 1/sigma."
    parameters = {
        "beta": Parameter(0.5, 0.0, 10.0, "1/time", "transmission rate"),
        "sigma": Parameter(0.2, 1e-6, 10.0, "1/time", "rate of becoming infectious"),
        "gamma": Parameter(0.1, 1e-6, 10.0, "1/time", "recovery rate"),
    }
    state_variables = ["S", "E", "I", "R"]
    initial_conditions = {"S": 999.0, "E": 0.0, "I": 1.0, "R": 0.0}
    initial_description = "counts; N = S+E+I+R is conserved"
    expected_behaviours = ["S+E+I+R constant", "R0 = beta/gamma", "slower initial growth than SIR with equal R0"]
    references = ["Anderson R.M. & May R.M. (1991) Infectious Diseases of Humans"]
    default_t_max = 200.0
    output_format = "wide: t, S, E, I, R, N, incidence"

    def rhs(self, t, y, p):
        s, e, i, r = y
        n = s + e + i + r
        inf = p["beta"] * s * i / n
        return np.array([-inf, inf - p["sigma"] * e, p["sigma"] * e - p["gamma"] * i, p["gamma"] * i])

    def derived(self, df, p):
        df["N"] = df["S"] + df["E"] + df["I"] + df["R"]
        df["incidence"] = p["beta"] * df["S"] * df["I"] / df["N"]
        return df


class SI(SIR):
    id = "si"
    name = "SI compartmental epidemic"
    formulation = r"\dot S = -\beta S I / N,\ \dot I = \beta S I / N"
    interpretation = "Infection without recovery; logistic spread to the whole population."
    parameters = {"beta": Parameter(0.3, 0.0, 10.0, "1/time", "transmission rate")}
    state_variables = ["S", "I"]
    initial_conditions = {"S": 999.0, "I": 1.0}
    initial_description = "counts; N = S+I conserved"
    expected_behaviours = ["I(t) logistic with rate beta", "everyone eventually infected"]
    default_t_max = 60.0
    output_format = "wide: t, S, I, N, incidence"

    def rhs(self, t, y, p):
        s, i = y
        inf = p["beta"] * s * i / (s + i)
        return np.array([-inf, inf])

    def derived(self, df, p):
        df["N"] = df["S"] + df["I"]
        df["incidence"] = p["beta"] * df["S"] * df["I"] / df["N"]
        return df


class Kuramoto(ODEModel):
    id = "kuramoto"
    name = "Kuramoto coupled phase oscillators"
    family = "dynamical"
    formulation = r"\dot\theta_i = \omega_i + \frac{K}{N}\sum_j \sin(\theta_j - \theta_i),\quad r e^{i\psi} = \frac{1}{N}\sum_j e^{i\theta_j}"
    interpretation = "All-to-all coupled phase oscillators; synchronisation emerges above a critical coupling."
    parameters = {
        "N": Parameter(20, 2, 500, "oscillators", "number of oscillators", integer=True),
        "K": Parameter(1.0, 0.0, 50.0, "1/time", "coupling strength"),
        "omega_mean": Parameter(0.0, -100.0, 100.0, "rad/time", "mean natural frequency"),
        "omega_std": Parameter(1.0, 0.0, 50.0, "rad/time", "spread of natural frequencies (Gaussian sd or Lorentzian half-width)"),
    }
    state_variables = ["theta"]
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "phases drawn uniformly on [0, 2π) from the seeded generator"
    assumptions = ["mean-field (all-to-all) coupling", "natural frequencies i.i.d. Gaussian (or Lorentzian)"]
    observables = ["r", "psi", "theta_i"]
    expected_behaviours = ["incoherence (r ≈ 1/sqrt(N)) for K < Kc", "partial synchrony above Kc = 2/(π g(0)) (Gaussian: Kc ≈ 1.596 σ)"]
    numerical_limitations = ["finite-N fluctuations of order 1/sqrt(N)", "cost O(N²) per right-hand-side evaluation"]
    supported_modules = ["emergence_discovery", "phase_transition_discovery", "dynamical_systems_discovery"]
    references = ["Kuramoto Y. (1975) Lecture Notes in Physics 39:420", "Strogatz S.H. (2000) Physica D 143:1"]
    default_t_max = 50.0
    output_format = "wide: t, r (order parameter), psi (mean phase), theta_0..theta_{N-1} (phases wrapped to [0, 2π))"
    supports_noise = False
    method = "RK45"
    options_doc: ClassVar[dict[str, str]] = {
        **ODEModel.options_doc,
        "distribution": "natural frequency distribution: 'gaussian' (default) or 'lorentzian'",
        "rtol": "relative tolerance (default 1e-6 for this model)",
    }

    def _run(self, p, init, t_max, n_points, rng, **options):
        dist = option_choice(options, "distribution", "gaussian", ("gaussian", "lorentzian"))
        options = {k: v for k, v in options.items() if k != "distribution"}
        options.setdefault("rtol", 1e-6)
        options.setdefault("atol", 1e-8)
        return super()._run({**p, "_distribution": dist}, init, t_max, n_points, rng, **options)

    def _prepare(self, p, rng):
        n = int(p["N"])
        if p.get("_distribution") == "lorentzian":
            omega = p["omega_mean"] + p["omega_std"] * np.tan(np.pi * (rng.random(n) - 0.5))
        else:
            omega = rng.normal(p["omega_mean"], p["omega_std"], n)
        return {**p, "omega": omega, "theta0": rng.uniform(0, 2 * np.pi, n)}

    def initial_vector(self, init, p, rng):
        return np.asarray(p["theta0"], float)

    def column_names(self, n_state):
        return [f"theta_{i}" for i in range(n_state)]

    def rhs(self, t, y, p):
        z = np.exp(1j * y).mean()
        return p["omega"] + p["K"] * np.abs(z) * np.sin(np.angle(z) - y)

    def derived(self, df, p):
        th = df[[c for c in df.columns if c.startswith("theta_")]].to_numpy()
        z = np.exp(1j * th).mean(axis=1)
        out = pd.DataFrame({"t": df["t"], "r": np.abs(z), "psi": np.mod(np.angle(z), 2 * np.pi)})
        wrapped = pd.DataFrame(np.mod(th, 2 * np.pi), columns=[f"theta_{i}" for i in range(th.shape[1])])
        res = pd.concat([out, wrapped], axis=1)
        res.attrs["natural_frequencies"] = p["omega"].tolist()
        return res


ODE_MODELS: list[type[SimulationModel]] = [
    ExponentialGrowth, Logistic, LotkaVolterra, Lorenz, Rossler, VanDerPol, Duffing, HarmonicOscillator,
    DampedOscillator, Pendulum, SI, SIR, SEIR, Kuramoto,
]
