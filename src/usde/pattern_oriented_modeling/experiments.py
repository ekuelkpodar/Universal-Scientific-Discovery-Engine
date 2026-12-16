"""Ready-made POM experiments.

``network_epidemic_experiment`` reproduces the reference experiment of the POM subsystem:

* **Observed data**: ``n_observed`` stochastic SIR epidemics simulated on Barabási–Albert graphs
  (n nodes, mean degree 4, beta=0.08, gamma=0.1 per step, 10 initial infected, 60 steps).
* **Candidates** (gamma treated as known, beta calibrated with a uniform prior on [0.02, 0.3]):
  SIR on a Barabási–Albert graph (true mechanism), SIR on an Erdős–Rényi graph of the same mean
  degree (homogeneous contacts), and well-mixed chain-binomial SIR (no network).
* **Calibration patterns**: mean prevalence curve, distribution of epidemic peak prevalence,
  mean incidence curve.
* **Independent validation patterns**: final-size distribution and peak-time distribution
  (never used for fitting).

The heterogeneous-contact mechanism leaves signatures (earlier, sharper peaks with smaller final
sizes at equal transmissibility) that the homogeneous alternatives cannot reproduce jointly.
"""

from __future__ import annotations

from typing import Any

from usde.simulation.registry import get_model

from .runner import run_pom_experiment
from .specs import POMExperimentSpec

TRUE_PARAMS = {"mean_degree": 4.0, "beta": 0.08, "gamma": 0.1, "initial_infected": 10}


def network_epidemic_experiment(n_nodes: int = 300, epidemics_per_call: int = 20, n_replicates: int = 3,
                                n_prior_samples: int = 60, t_steps: int = 60, observed_seed: int = 12345,
                                seed: int = 1, simulation_budget: int = 3000) -> POMExperimentSpec:
    n_obs = epidemics_per_call * n_replicates  # observed sample size = one simulation batch
    observed = get_model("network_sir").simulate({"n": n_nodes, **TRUE_PARAMS}, t_max=t_steps, seed=observed_seed,
                                                 n_replicates=n_obs, graph="barabasi_albert")
    fixed = {"n": n_nodes, "mean_degree": 4.0, "gamma": 0.1, "initial_infected": 10}
    prior = {"beta": {"low": 0.02, "high": 0.3}}
    opts = {"n_replicates": epidemics_per_call}
    candidates = [
        {"model_id": "network_sir", "label": "SIR on Barabási–Albert network", "priors": prior, "fixed_params": fixed,
         "options": {**opts, "graph": "barabasi_albert"}, "t_max": t_steps},
        {"model_id": "network_sir", "label": "SIR on Erdős–Rényi network", "priors": prior, "fixed_params": fixed,
         "options": {**opts, "graph": "erdos_renyi"}, "t_max": t_steps},
        {"model_id": "stochastic_sir", "label": "well-mixed SIR", "priors": prior, "fixed_params": fixed,
         "options": opts, "t_max": t_steps},
    ]
    calibration = [
        {"id": "prevalence_curve", "extractor": "time_series_curve", "params": {"column": "I", "scale": n_nodes},
         "description": "mean fraction infected over time"},
        {"id": "peak_prevalence", "extractor": "distribution", "params": {"column": "I", "reduce": "max", "scale": n_nodes},
         "description": "distribution of the epidemic peak prevalence across epidemics"},
        {"id": "incidence_curve", "extractor": "time_series_curve", "params": {"column": "new_infections", "scale": n_nodes},
         "description": "mean new infections per step"},
    ]
    validation = [
        {"id": "final_size", "extractor": "distribution", "params": {"column": "R", "reduce": "last", "scale": n_nodes},
         "description": "final-size distribution (fraction ever infected)"},
        {"id": "peak_time", "extractor": "distribution", "params": {"column": "I", "reduce": "argmax"}, "weight": 0.5,
         "description": "distribution of the time of peak prevalence"},
    ]
    return POMExperimentSpec(
        name="network_sir_mechanism_identification", observed_frame=observed, candidates=candidates,
        calibration_patterns=calibration, validation_patterns=validation, n_prior_samples=n_prior_samples,
        n_replicates=n_replicates, simulation_budget=simulation_budget, seed=seed,
    )


def run_network_epidemic_demo(**kwargs: Any) -> dict[str, Any]:
    return run_pom_experiment(network_epidemic_experiment(**kwargs))
