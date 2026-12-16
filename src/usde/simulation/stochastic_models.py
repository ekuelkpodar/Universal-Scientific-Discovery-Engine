"""Stochastic and agent-based models: Hawkes process, 2-D Ising model, Vicsek flocking and a
Markov regime-switching autoregression. All randomness comes from the seeded generator."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from usde.core.contracts import InputValidationError

from .base import Parameter, SimulationError, SimulationModel, option_int


class HawkesProcess(SimulationModel):
    id = "hawkes_process"
    name = "Univariate Hawkes process (exponential kernel)"
    family = "propagation"
    formulation = r"\lambda(t) = \mu + \sum_{t_i<t} \alpha\,\beta\,e^{-\beta (t-t_i)}"
    interpretation = "Self-exciting point process: each event raises the intensity; alpha is the branching ratio (mean offspring per event)."
    parameters = {
        "mu": Parameter(0.5, 1e-6, 1e3, "events/time", "background (immigrant) rate"),
        "alpha": Parameter(0.5, 0.0, 0.99, "1", "branching ratio (integral of the kernel); < 1 for stationarity"),
        "beta": Parameter(1.0, 1e-3, 1e3, "1/time", "kernel decay rate"),
    }
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "empty history at t=0"
    assumptions = ["stationary background rate", "exponential excitation kernel", "linear superposition of excitations"]
    solver = "Ogata (1981) thinning; exact for the exponential kernel"
    observables = ["event times", "inter-event times", "counts per window"]
    expected_behaviours = ["stationary mean rate mu / (1 - alpha)", "overdispersed counts (clustering) for alpha > 0"]
    numerical_limitations = ["capped at 500000 events"]
    supported_modules = ["propagation_discovery", "temporal_discovery", "simulation_based_inference"]
    references = ["Hawkes A.G. (1971) Biometrika 58:83", "Ogata Y. (1981) IEEE Trans. Inf. Theory 27:23"]
    default_t_max = 200.0
    output_format = "one row per event: t (event time), interval (time since previous event)"
    supports_noise = False

    def _run(self, p, init, t_max, n_points, rng, **options):
        mu, a, b = p["mu"], p["alpha"], p["beta"]
        t, s = 0.0, 0.0
        events = []
        while True:
            m = mu + s
            w = rng.exponential(1.0 / m)
            t += w
            if t > t_max:
                break
            s *= np.exp(-b * w)
            if rng.random() * m <= mu + s:
                events.append(t)
                s += a * b
                if len(events) > 500_000:
                    raise SimulationError("Hawkes simulation exceeded 500000 events; reduce t_max or mu")
        ev = np.asarray(events)
        return pd.DataFrame({"t": ev, "interval": np.diff(ev, prepend=0.0)})


class Ising2D(SimulationModel):
    id = "ising_2d"
    name = "2-D Ising model (Metropolis)"
    family = "complexity"
    formulation = r"H = -J\sum_{\langle ij\rangle} s_i s_j - h\sum_i s_i,\quad P(\text{flip}) = \min(1, e^{-\Delta H / T})"
    interpretation = "Ferromagnet on an L×L periodic square lattice; spontaneous magnetisation below T_c = 2/ln(1+√2) ≈ 2.269 (J=1, h=0)."
    parameters = {
        "L": Parameter(16, 4, 128, "sites", "linear lattice size", integer=True),
        "J": Parameter(1.0, 0.01, 10.0, "energy", "coupling"),
        "h": Parameter(0.0, -5.0, 5.0, "energy", "external field"),
        "T_min": Parameter(1.5, 0.1, 20.0, "energy/k_B", "lowest temperature"),
        "T_max": Parameter(3.5, 0.1, 20.0, "energy/k_B", "highest temperature"),
    }
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "all spins up at T_min; each next (higher) temperature starts from the previous final state"
    boundary_conditions = "periodic"
    assumptions = ["nearest-neighbour interactions", "Metropolis single-spin dynamics (checkerboard sweeps)", "equilibrium after n_burn sweeps"]
    solver = "vectorised checkerboard Metropolis; observables averaged over n_sweeps after n_burn"
    observables = ["magnetisation |m|", "energy per spin", "susceptibility", "specific heat"]
    expected_behaviours = ["|m| ≈ 1 well below T_c ≈ 2.269, ≈ 0 above", "susceptibility and specific heat peak near T_c (shifted for finite L)"]
    numerical_limitations = ["critical slowing down near T_c", "finite-size rounding of the transition", "n_points ignored; use n_temperatures"]
    supported_modules = ["phase_transition_discovery", "emergence_discovery", "pattern_oriented_modeling"]
    references = ["Onsager L. (1944) Phys. Rev. 65:117", "Metropolis N. et al. (1953) J. Chem. Phys. 21:1087", "Newman M.E.J. & Barkema G.T. (1999) Monte Carlo Methods in Statistical Physics"]
    output_format = "one row per temperature: T, magnetisation, magnetisation_sd, energy, susceptibility, specific_heat, L"
    supports_noise = False
    options_doc: ClassVar[dict[str, str]] = {
        "n_temperatures": "number of temperatures (default 16)",
        "n_sweeps": "measurement sweeps per temperature (default 400)",
        "n_burn": "equilibration sweeps per temperature (default 200)",
    }

    def check_params(self, p):
        if p["T_min"] > p["T_max"]:
            raise InputValidationError("T_min must not exceed T_max")

    def _run(self, p, init, t_max, n_points, rng, **options):
        nt = option_int(options, "n_temperatures", 16, 1, 500)
        sweeps = option_int(options, "n_sweeps", 400, 1, 100000)
        burn = option_int(options, "n_burn", 200, 0, 100000)
        L, J, h = int(p["L"]), p["J"], p["h"]
        N = L * L
        s = np.ones((L, L), dtype=np.int8)
        ii, jj = np.indices((L, L))
        masks = [((ii + jj) % 2 == k) for k in (0, 1)]
        rows = []
        for T in np.linspace(p["T_min"], p["T_max"], nt):
            ms, es = np.empty(sweeps), np.empty(sweeps)
            for sweep in range(burn + sweeps):
                for mk in masks:
                    nb = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
                    dE = 2.0 * s * (J * nb + h)
                    flip = mk & (rng.random((L, L)) < np.exp(-np.clip(dE, 0, None) / T))
                    s[flip] *= -1
                if sweep >= burn:
                    k = sweep - burn
                    m = s.mean()
                    nb = np.roll(s, 1, 0) + np.roll(s, 1, 1)
                    ms[k] = m
                    es[k] = (-J * float((s * nb).sum()) - h * float(s.sum())) / N
            am = np.abs(ms)
            rows.append((T, am.mean(), am.std(), es.mean(), N * am.var() / T, N * es.var() / T**2, L))
        return pd.DataFrame(rows, columns=["T", "magnetisation", "magnetisation_sd", "energy", "susceptibility", "specific_heat", "L"])


class Vicsek(SimulationModel):
    id = "vicsek"
    name = "Vicsek flocking model"
    family = "complexity"
    formulation = r"\theta_i(t+1) = \arg\sum_{|x_j-x_i|<r} e^{i\theta_j(t)} + \eta\,\xi_i,\ \xi_i\sim U(-\tfrac12,\tfrac12);\ x_i(t+1)=x_i(t)+v_0 e^{i\theta_i(t+1)}"
    interpretation = "Self-propelled particles aligning with neighbours; collective motion emerges at low noise / high density."
    parameters = {
        "N": Parameter(100, 2, 2000, "agents", "number of agents", integer=True),
        "L": Parameter(5.0, 0.1, 1000.0, "length", "periodic box side"),
        "v0": Parameter(0.03, 0.0, 10.0, "length/step", "speed"),
        "radius": Parameter(1.0, 0.0, 100.0, "length", "interaction radius"),
        "eta": Parameter(0.5, 0.0, 2 * np.pi, "rad", "noise amplitude"),
    }
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "uniform random positions and headings"
    boundary_conditions = "periodic box"
    assumptions = ["constant speed", "metric (radius-based) alignment", "uniform angular noise"]
    solver = "synchronous discrete-time update, O(N²) neighbour search with minimum-image distances"
    observables = ["polarisation φ = |Σ v_i| / (N v0)"]
    expected_behaviours = ["φ ≈ 1 for small eta at moderate density", "φ ≈ 1/sqrt(N) for eta near 2π", "order–disorder transition as eta increases"]
    numerical_limitations = ["O(N²) per step", "long transients near the transition"]
    supported_modules = ["emergence_discovery", "phase_transition_discovery", "pattern_oriented_modeling"]
    references = ["Vicsek T. et al. (1995) Phys. Rev. Lett. 75:1226"]
    default_t_max = 200.0
    output_format = "t, polarisation (one row per step); with return_agents=True long format t, agent, x, y, vx, vy"
    supports_noise = False
    options_doc: ClassVar[dict[str, str]] = {"return_agents": "return agent positions/velocities in long format (default False)"}

    def _run(self, p, init, t_max, n_points, rng, **options):
        agents = bool(options.get("return_agents", False))
        N, L, v0, r, eta = int(p["N"]), p["L"], p["v0"], p["radius"], p["eta"]
        steps = int(t_max)
        if agents and N * (steps + 1) > 2_000_000:
            raise SimulationError("agent output limited to 2e6 rows")
        pos = rng.uniform(0, L, (N, 2))
        th = rng.uniform(-np.pi, np.pi, N)
        pol = np.empty(steps + 1)
        pol[0] = np.abs(np.exp(1j * th).mean())
        rec = []
        if agents:
            rec.append(self._record(0, pos, th, v0))
        for t in range(1, steps + 1):
            d = pos[:, None, :] - pos[None, :, :]
            d -= L * np.round(d / L)
            nbr = (d**2).sum(-1) <= r * r
            z = nbr @ np.exp(1j * th)
            th = np.angle(z) + eta * (rng.random(N) - 0.5)
            pos = (pos + v0 * np.stack([np.cos(th), np.sin(th)], 1)) % L
            pol[t] = np.abs(np.exp(1j * th).mean())
            if agents:
                rec.append(self._record(t, pos, th, v0))
        if agents:
            return pd.concat(rec, ignore_index=True)
        return pd.DataFrame({"t": np.arange(steps + 1, dtype=float), "polarisation": pol})

    @staticmethod
    def _record(t, pos, th, v0):
        n = len(th)
        return pd.DataFrame({"t": float(t), "agent": np.arange(n), "x": pos[:, 0], "y": pos[:, 1],
                             "vx": v0 * np.cos(th), "vy": v0 * np.sin(th)})


class RegimeSwitchingAR(SimulationModel):
    id = "regime_switching_ar"
    name = "Two-regime Markov-switching AR(1)"
    family = "statistical"
    formulation = r"x_t = c_{k_t} + \phi_{k_t} x_{t-1} + \sigma_{k_t}\varepsilon_t,\quad P(k_t=j\mid k_{t-1}=i)=P_{ij}"
    interpretation = "Time series whose autoregressive dynamics switch between two hidden regimes."
    parameters = {
        "c_1": Parameter(0.0, -100.0, 100.0, "x", "intercept regime 1"),
        "c_2": Parameter(2.0, -100.0, 100.0, "x", "intercept regime 2"),
        "phi_1": Parameter(0.9, -0.999, 0.999, "1", "AR coefficient regime 1"),
        "phi_2": Parameter(0.2, -0.999, 0.999, "1", "AR coefficient regime 2"),
        "sigma_1": Parameter(1.0, 1e-6, 100.0, "x", "innovation sd regime 1"),
        "sigma_2": Parameter(0.5, 1e-6, 100.0, "x", "innovation sd regime 2"),
        "p_11": Parameter(0.98, 0.0, 1.0, "1", "probability of staying in regime 1"),
        "p_22": Parameter(0.95, 0.0, 1.0, "1", "probability of staying in regime 2"),
    }
    state_variables = ["x"]
    initial_conditions = {"x": 0.0}
    initial_description = "x_0 (default 0), regime 1 at t=0"
    assumptions = ["first-order Markov regimes", "Gaussian innovations", "stationary AR within each regime"]
    solver = "direct recursion"
    observables = ["x", "regime"]
    expected_behaviours = ["expected regime duration 1/(1-p_kk)", "regime-dependent mean c_k/(1-phi_k) and variance"]
    numerical_limitations = ["t_max ignored; the series length is n_points"]
    supported_modules = ["regime_discovery", "temporal_discovery", "anomaly_discovery", "simulation_based_inference"]
    references = ["Hamilton J.D. (1989) Econometrica 57:357"]
    output_format = "t (0..n_points-1), x, regime (1 or 2)"

    def _run(self, p, init, t_max, n_points, rng, **options):
        n = n_points
        x, k = np.empty(n), np.empty(n, int)
        x[0], k[0] = init["x"], 1
        eps = rng.standard_normal(n)
        u = rng.random(n)
        for t in range(1, n):
            stay = p["p_11"] if k[t - 1] == 1 else p["p_22"]
            k[t] = k[t - 1] if u[t] < stay else 3 - k[t - 1]
            j = str(k[t])
            x[t] = p[f"c_{j}"] + p[f"phi_{j}"] * x[t - 1] + p[f"sigma_{j}"] * eps[t]
        return pd.DataFrame({"t": np.arange(n, dtype=float), "x": x, "regime": k})


STOCHASTIC_MODELS: list[type[SimulationModel]] = [HawkesProcess, Ising2D, Vicsek, RegimeSwitchingAR]
