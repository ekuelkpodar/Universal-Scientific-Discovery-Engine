"""Module 36: Simulation-Based Inference Engine.

Infers the parameters of a registry simulator (``usde.simulation``) from observed data when the
likelihood is unavailable, by comparing summary statistics of simulated and observed data.

Algorithms
----------
``rejection_abc``   Rejection approximate Bayesian computation (Pritchard et al. 1999; Beaumont et al.
                    2002): ``n_simulations`` draws from the (uniform / log-uniform) prior, accept the
                    ``accept_fraction`` closest in summary-statistic distance.
``abc_smc``         ABC population Monte Carlo / sequential Monte Carlo (Beaumont et al. 2009; Toni et
                    al. 2009): a decreasing tolerance schedule (``quantile`` of the previous
                    generation's distances), Gaussian perturbation kernel with twice the weighted
                    particle covariance, importance weights prior/Σ w K.
``neural_posterior`` Neural posterior estimation with the ``sbi`` package (requires sbi and torch).

Summary statistics are POM pattern extractors (``usde.pattern_oriented_modeling``): by default
the trajectory of each observed variable (``time_series_curve`` compared with the normalised RMSE),
or any list of ``{"extractor", "params", "distance", "weight"}``. Per-summary distances are
normalised by their median over the prior-predictive pool and averaged with weights.

Checks reported with every posterior:

* posterior predictive check: R² of the posterior-median simulation against the data; a model
  that cannot reproduce the data yields INCONCLUSIVE;
* posterior contraction (posterior sd / prior sd) per parameter;
* simulation-based calibration of coverage (Talts et al. 2018, lightweight): for
  ``coverage_datasets`` synthetic data sets drawn from the prior the same ABC is rerun and the
  fraction of true parameters inside the 90% credible interval is reported (default 3 data sets).

Limitations: ABC posteriors are approximations whose width depends on the tolerance and the
summary statistics (insufficient summaries widen or bias them); deterministic simulators are
compared with noisy data through the distance only (no explicit noise model).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from usde.core.contracts import (
    ClaimType,
    DiscoveryResult,
    EpistemicStatus,
    Evidence,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
    RunStatus,
    ScientificClaim,
    UncertaintyEstimate,
    UncertaintyKind,
    USDEError,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.pattern_oriented_modeling.distances import distance
from usde.pattern_oriented_modeling.extractors import EXTRACTORS, extract
from usde.simulation.registry import get_model

REFS = [
    "Pritchard J.K. et al. (1999) Mol. Biol. Evol. 16:1791",
    "Beaumont M.A., Zhang W. & Balding D.J. (2002) Genetics 162:2025",
    "Beaumont M.A., Cornuet J.-M., Marin J.-M. & Robert C.P. (2009) Biometrika 96:983",
    "Toni T. et al. (2009) J. R. Soc. Interface 6:187",
    "Talts S. et al. (2018) arXiv:1804.06788 (simulation-based calibration)",
    "Cranmer K., Brehmer J. & Louppe G. (2020) PNAS 117:30055",
    "Greenberg D., Nonnenmacher M. & Macke J. (2019) ICML (sbi / SNPE)",
]


class _Problem:
    """Simulator, priors, summaries and the observed data in model-column naming."""

    def __init__(self, request, frame: pd.DataFrame) -> None:
        c = request.configuration
        if "model_id" not in c:
            raise InputValidationError("configuration.model_id (simulation registry id) is required")
        self.model = get_model(c["model_id"])
        pri = c.get("priors")
        if not isinstance(pri, dict) or not pri:
            raise InputValidationError("configuration.priors = {param: [low, high] | {low, high, scale}} is required")
        self.names, self.lo, self.hi, self.log = [], [], [], []
        for k, v in pri.items():
            if k not in self.model.parameters:
                raise InputValidationError(f"model {self.model.id!r} has no parameter {k!r}")
            if isinstance(v, dict):
                lo, hi, sc = float(v["low"]), float(v["high"]), v.get("scale", "linear")
            else:
                lo, hi = map(float, v)
                sc = "linear"
            spec = self.model.parameters[k]
            if not (lo < hi) or lo < spec.min or hi > spec.max:
                raise InputValidationError(f"prior of {k!r} must satisfy {spec.min} <= low < high <= {spec.max}")
            if sc == "log" and lo <= 0:
                raise InputValidationError(f"log-uniform prior of {k!r} needs low > 0")
            self.names.append(k)
            self.lo.append(lo)
            self.hi.append(hi)
            self.log.append(sc == "log")
        self.lo_i = np.array([math.log(a) if lg else a for a, lg in zip(self.lo, self.log, strict=True)])
        self.hi_i = np.array([math.log(a) if lg else a for a, lg in zip(self.hi, self.log, strict=True)])
        self.fixed = dict(c.get("fixed_params") or {})
        self.initial = dict(c.get("initial") or {}) or None
        self.options = dict(c.get("options") or {})
        tcol = request.time_variable
        omap = c.get("observed_map") or {v: v for v in request.target_variables}
        if not omap:
            raise InputValidationError("give target_variables (named like model outputs) or configuration.observed_map {model_col: data_col}")
        for mc, dc in omap.items():
            if dc not in frame.columns:
                raise InputValidationError(f"observed column {dc!r} not in dataset")
        self.omap = {str(k): str(v) for k, v in omap.items()}
        cols = list(self.omap.values()) + ([tcol] if tcol else [])
        obs = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(obs) < 5:
            raise InputValidationError("need at least 5 complete observations")
        obs = obs.rename(columns={v: k for k, v in self.omap.items()})
        self.t_eval = None
        if tcol:
            obs = obs.rename(columns={tcol: "t"}).sort_values("t")
            t = obs["t"].to_numpy(float)
            self.t0 = float(t[0])
            obs["t"] = t - self.t0
            self.t_max = float(obs["t"].iloc[-1])
            if "t_eval" in self.model.options_doc:
                self.t_eval = obs["t"].to_numpy(float)
        else:
            self.t_max = c.get("t_max")
        self.obs = obs.reset_index(drop=True)
        self.n_points = int(c.get("n_points", max(len(obs), 2)))
        sums = c.get("summaries") or [{"extractor": "time_series_curve", "params": {"column": k}} for k in self.omap]
        self.summaries = []
        for i, s in enumerate(sums):
            if not isinstance(s, dict) or s.get("extractor") not in EXTRACTORS:
                raise InputValidationError(f"summary {i} needs a known 'extractor' ({sorted(EXTRACTORS)})")
            self.summaries.append({"extractor": s["extractor"], "params": dict(s.get("params") or {}),
                                   "distance": s.get("distance") or EXTRACTORS[s["extractor"]][2], "weight": float(s.get("weight", 1.0))})
        self.s_obs = [extract(s["extractor"], self.obs, s["params"]) for s in self.summaries]
        self.ref = [float(np.std(v)) if np.std(v) > 0 else (float(np.mean(np.abs(v))) or 1.0) for v in self.s_obs]
        self.w = np.array([s["weight"] for s in self.summaries])
        self.calls = 0

    # parameter transforms (internal = log for log-uniform priors) -------------------------------------
    def to_params(self, z: np.ndarray) -> dict[str, float]:
        p = dict(self.fixed)
        for k, v, lg in zip(self.names, z, self.log, strict=True):
            p[k] = float(math.exp(v) if lg else v)
        return p

    def prior_draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.lo_i + rng.random((n, len(self.names))) * (self.hi_i - self.lo_i)

    def in_support(self, z: np.ndarray) -> bool:
        return bool(np.all(z >= self.lo_i) and np.all(z <= self.hi_i))

    def simulate(self, z: np.ndarray, seed: int) -> pd.DataFrame | None:
        self.calls += 1
        opts = dict(self.options)
        if self.t_eval is not None:
            opts["t_eval"] = self.t_eval
        try:
            return self.model.simulate(self.to_params(z), self.initial, t_max=self.t_max, n_points=self.n_points, seed=seed, **opts)
        except (USDEError, ValueError, FloatingPointError):
            return None

    def raw_distances(self, sim: pd.DataFrame | None, s_obs: list[np.ndarray] | None = None) -> np.ndarray:
        s_obs = s_obs or self.s_obs
        if sim is None:
            return np.full(len(self.summaries), np.inf)
        out = []
        for s, so, ref in zip(self.summaries, s_obs, self.ref, strict=True):
            try:
                out.append(distance(s["distance"], so, extract(s["extractor"], sim, s["params"]), {"ref_scale": ref}))
            except (InputValidationError, ValueError, KeyError):
                out.append(np.inf)
        return np.asarray(out)


def _rejection(prob: _Problem, rng: np.random.Generator, n_sim: int, frac: float, s_obs=None, ctx=None,
               scales: np.ndarray | None = None) -> dict[str, Any]:
    Z = prob.prior_draw(rng, n_sim)
    D = []
    for i, z in enumerate(Z):
        if ctx is not None and i % 50 == 0:
            ctx.report(0.8 * i / n_sim, "simulating from the prior")
        D.append(prob.raw_distances(prob.simulate(z, int(rng.integers(2**31))), s_obs))
    D = np.asarray(D)
    if scales is None:
        scales = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 1.0 for c in D.T])
        scales[~(scales > 0)] = 1.0
    agg = (D / scales) @ prob.w / prob.w.sum()
    agg[~np.isfinite(agg)] = np.inf
    n_acc = max(2, int(round(frac * n_sim)))
    idx = np.argsort(agg)[:n_acc]
    idx = idx[np.isfinite(agg[idx])]
    return {"Z": Z[idx], "w": np.full(len(idx), 1.0 / max(len(idx), 1)), "eps": float(agg[idx].max()) if len(idx) else np.inf,
            "scales": scales, "n_failed": int(np.sum(~np.isfinite(agg))), "distances": agg[idx]}


def _smc(prob: _Problem, rng: np.random.Generator, n_part: int, n_gen: int, q: float, max_sim: int, s_obs=None, ctx=None,
         scales: np.ndarray | None = None) -> dict[str, Any]:
    start = prob.calls
    pop = _rejection(prob, rng, 5 * n_part, 0.2, s_obs, None, scales)
    Z, w, dist, scales = pop["Z"], pop["w"], pop["distances"], pop["scales"]
    eps_hist = [pop["eps"]]
    for g in range(1, n_gen):
        if ctx is not None:
            ctx.report(0.1 + 0.7 * g / n_gen, f"ABC-SMC generation {g}")
        eps = float(np.quantile(dist, q))
        cov = 2.0 * np.atleast_2d(np.cov(Z.T, aweights=w)) + 1e-12 * np.eye(Z.shape[1])
        try:
            L = np.linalg.cholesky(cov)
            Linv = np.linalg.inv(L)
        except np.linalg.LinAlgError:
            break
        newZ, newD = [], []
        while len(newZ) < n_part and prob.calls - start < max_sim:
            z = Z[rng.choice(len(Z), p=w)] + L @ rng.standard_normal(Z.shape[1])
            if not prob.in_support(z):
                continue
            d = prob.raw_distances(prob.simulate(z, int(rng.integers(2**31))), s_obs)
            agg = float((d / scales) @ prob.w / prob.w.sum())
            if agg <= eps:
                newZ.append(z)
                newD.append(agg)
        if len(newZ) < max(5, n_part // 4):
            break
        newZ = np.asarray(newZ)
        # importance weights: uniform prior on the box / mixture of perturbation kernels
        diff = (newZ[:, None, :] - Z[None, :, :]) @ Linv.T
        K = np.exp(-0.5 * np.sum(diff**2, axis=-1))
        neww = 1.0 / np.maximum(K @ w, 1e-300)
        Z, w, dist = newZ, neww / neww.sum(), np.asarray(newD)
        eps_hist.append(eps)
    return {"Z": Z, "w": w, "eps": eps_hist[-1], "eps_history": eps_hist, "scales": scales, "distances": dist}


def _summaries(prob: _Problem, Z: np.ndarray, w: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for j, k in enumerate(prob.names):
        x = np.exp(Z[:, j]) if prob.log[j] else Z[:, j]
        order = np.argsort(x)
        cw = np.cumsum(w[order])
        cw /= cw[-1]

        def q(p, x=x, order=order, cw=cw):
            return float(x[order][min(np.searchsorted(cw, p), len(cw) - 1)])

        mean = float(np.sum(w * x))
        sd = float(np.sqrt(np.sum(w * (x - mean) ** 2)))
        prior_sd = (prob.hi_i[j] - prob.lo_i[j]) / math.sqrt(12)
        post_sd_i = float(np.sqrt(np.sum(w * (Z[:, j] - np.sum(w * Z[:, j])) ** 2)))
        out[k] = {"mean": mean, "sd": sd, "median": q(0.5), "q05": q(0.05), "q95": q(0.95), "q025": q(0.025), "q975": q(0.975),
                  "contraction": post_sd_i / prior_sd if prior_sd > 0 else float("nan")}
    return out


class SimulationBasedInference(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="simulation_based_inference",
        number=36,
        name="Simulation-Based Inference Engine",
        category="autonomous_scientific_intelligence",
        description="Likelihood-free Bayesian parameter inference for registry simulators (rejection ABC, ABC-SMC, neural posterior "
                    "estimation) using POM summary statistics, with posterior predictive and coverage checks.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "simulation"],
        algorithms=[
            algo("rejection_abc", "Rejection ABC", "Prior sampling and acceptance of the closest simulations.",
                 references=REFS[:2],
                 parameters={"model_id": {"type": "str", "required": True}, "priors": {"type": "dict", "required": True},
                             "n_simulations": {"type": "int", "default": 600}, "accept_fraction": {"type": "float", "default": 0.05},
                             "summaries": {"type": "list[dict]", "default": "trajectory of each observed variable"},
                             "coverage_datasets": {"type": "int", "default": 3}},
                 limitations=["inefficient for many parameters or tight posteriors"]),
            algo("abc_smc", "ABC sequential Monte Carlo (population Monte Carlo)",
                 "Adaptive tolerance schedule with importance-weighted particle populations.", references=REFS[2:4],
                 parameters={"n_particles": {"type": "int", "default": 150}, "n_generations": {"type": "int", "default": 4},
                             "quantile": {"type": "float", "default": 0.5}, "max_simulations": {"type": "int", "default": 4000}},
                 limitations=["tolerance schedule is heuristic", "budget may stop the schedule early"]),
            algo("neural_posterior", "Neural posterior estimation (sbi)", "SNPE/NPE with the sbi package on summary vectors.",
                 ModuleStatus.EXPERIMENTAL, requires=["sbi", "torch"], references=REFS[5:7],
                 parameters={"n_simulations": {"type": "int", "default": 1000}},
                 limitations=["requires the optional sbi and torch packages", "not covered by the default test suite"]),
        ],
        input_schema={"target_variables": "observed columns named like simulator outputs (or configuration.observed_map)",
                      "time_variable": "time column (optional)", "configuration": "model_id, priors, fixed_params, options, summaries"},
        output_claim_types=[ClaimType.PARAMETER, ClaimType.NULL_RESULT],
        validation_methodology="posterior predictive check, posterior contraction, simulation-based calibration of credible-interval coverage",
        limitations=["approximate posteriors conditional on the simulator being correct",
                     "summary statistics may be insufficient (information loss)"],
        references=REFS,
        resources=ResourceRequirements(typical_runtime_s=15),
        visualizations=["posterior_histograms", "posterior_predictive"],
    )

    # ------------------------------------------------------------------ shared reporting
    def _report(self, request, prob: _Problem, post: dict[str, Any], result: DiscoveryResult, method: str, ctx, runner) -> None:
        Z, w = post["Z"], post["w"]
        if len(Z) < 2:
            raise InputValidationError("no accepted simulations; widen the priors or check the simulator settings")
        summ = _summaries(prob, Z, w)
        med = np.array([math.log(summ[k]["median"]) if lg else summ[k]["median"] for k, lg in zip(prob.names, prob.log, strict=True)])
        sim = prob.simulate(med, request.random_seed)
        ppc = {}
        if sim is not None:
            for mc in prob.omap:
                if mc in sim.columns and len(sim) == len(prob.obs):
                    y, yh = prob.obs[mc].to_numpy(float), sim[mc].to_numpy(float)
                    ss = np.sum((y - y.mean()) ** 2)
                    ppc[mc] = float(1 - np.sum((y - yh) ** 2) / ss) if ss > 0 else float("nan")
        ppc_r2 = float(np.nanmean(list(ppc.values()))) if ppc else float("nan")
        # coverage (lightweight simulation-based calibration)
        n_cov = config_get(request, "coverage_datasets", 3, lo=0, hi=50)
        coverage = None
        if n_cov > 0:
            rng = np.random.default_rng(request.random_seed + 99)
            hits, total = 0, 0
            per = []
            noise = float(request.configuration.get("coverage_noise", 0.0))
            for k in range(n_cov):
                ctx.report(0.85 + 0.1 * k / n_cov, "coverage check")
                z_true = prob.prior_draw(rng, 1)[0]
                syn = prob.simulate(z_true, int(rng.integers(2**31)))
                if syn is None:
                    continue
                if noise > 0:
                    syn = syn.copy()
                    for mc in prob.omap:
                        if mc in syn.columns:
                            syn[mc] = syn[mc] + rng.normal(0, noise, len(syn))
                try:
                    s_syn = [extract(s["extractor"], syn, s["params"]) for s in prob.summaries]
                except (InputValidationError, ValueError, KeyError):
                    continue
                p2 = runner(prob, rng, s_syn, post["scales"])
                s2 = _summaries(prob, p2["Z"], p2["w"])
                inside = []
                for j, name in enumerate(prob.names):
                    tv = math.exp(z_true[j]) if prob.log[j] else z_true[j]
                    inside.append(bool(s2[name]["q05"] <= tv <= s2[name]["q95"]))
                hits += sum(inside)
                total += len(inside)
                per.append({"true": prob.to_params(z_true), "inside_90": inside})
            coverage = {"nominal": 0.9, "empirical": hits / total if total else None, "n_datasets": len(per), "details": per}
            if total and hits / total < 0.6:
                result.warnings.append(f"credible intervals under-cover on synthetic data ({hits}/{total} inside the 90% interval)")
        result.metrics.update(method=method, posterior=summ, n_accepted=int(len(Z)), tolerance=post.get("eps"),
                              eps_history=post.get("eps_history"), simulations=prob.calls, posterior_predictive_r2=ppc,
                              coverage=coverage, summary_statistics=[s["extractor"] for s in prob.summaries])
        for j, k in enumerate(prob.names[:3]):
            x = np.exp(Z[:, j]) if prob.log[j] else Z[:, j]
            h, e = np.histogram(x, bins=20, weights=w)
            result.visualizations.append({"type": "bar", "title": f"Posterior of {k}", "x": ((e[:-1] + e[1:]) / 2).tolist(),
                                          "y": h.tolist(), "x_label": k, "y_label": "posterior weight"})
        contr = [summ[k]["contraction"] for k in prob.names]
        uninformative = all(c > 0.8 for c in contr)
        if not np.isfinite(ppc_r2) and not ppc:
            ppc_ok = True  # non-trajectory summaries: rely on the tolerance only
        else:
            ppc_ok = np.isfinite(ppc_r2) and ppc_r2 >= 0.5
        if not ppc_ok or uninformative:
            result.status = RunStatus.INCONCLUSIVE
            why = ("the posterior-median simulation does not reproduce the data (R² = %.2f)" % ppc_r2) if not ppc_ok else \
                "the data barely constrain the parameters (posterior ≈ prior)"
            result.summary = f"Simulation-based inference inconclusive: {why}."
            result.claims.append(ScientificClaim(
                statement=f"The data do not support a calibrated parameterisation of {prob.model.id}: {why}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=list(prob.omap.values()),
                assumptions=["the simulator and summaries are adequate for the data"],
                limitations=["the model may be misspecified or the summaries insufficient"],
                data={"posterior_predictive_r2": ppc, "contraction": dict(zip(prob.names, contr, strict=True))}))
            return
        result.summary = (f"{method}: posterior for {', '.join(prob.names)} of {prob.model.id} "
                          + "; ".join(f"{k} ≈ {summ[k]['median']:.4g} [{summ[k]['q05']:.4g}, {summ[k]['q95']:.4g}]" for k in prob.names)
                          + (f"; posterior predictive R² = {ppc_r2:.3f}" if np.isfinite(ppc_r2) else "") + ".")
        cov_ok = coverage is None or coverage["empirical"] is None or coverage["empirical"] >= 0.6
        for k in prob.names:
            s = summ[k]
            result.claims.append(ScientificClaim(
                statement=f"{k} of {prob.model.id} ≈ {s['median']:.4g} (90% credible interval {s['q05']:.4g}–{s['q95']:.4g}).",
                claim_type=ClaimType.PARAMETER,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if cov_ok else EpistemicStatus.PROPOSED,
                variables=list(prob.omap.values()),
                assumptions=["the simulator is a correct description of the data-generating process",
                             "uniform/log-uniform priors as specified", "the summary statistics are informative"],
                supporting_evidence=[Evidence(kind="posterior_predictive_check", description=f"posterior-median simulation R² = {ppc_r2:.3f}",
                                              statistic={"r2": ppc}),
                                     *([Evidence(kind="coverage_check", supports=cov_ok,
                                                 description=f"empirical coverage of 90% intervals on {coverage['n_datasets']} synthetic data sets: "
                                                             f"{coverage['empirical']}", statistic={"coverage": coverage["empirical"]})]
                                       if coverage else [])],
                limitations=["ABC approximation: posterior width depends on the tolerance", "conditional on the model structure"],
                falsification_criteria=["posterior predictive checks fail on new data", "independent measurement of the parameter disagrees"],
                uncertainty=[UncertaintyEstimate(quantity=k, kind=UncertaintyKind.PARAMETER, value=s["median"], lower=s["q05"], upper=s["q95"],
                                                 level=0.9, method=f"{method} posterior quantiles ({len(Z)} particles)",
                                                 interpretation="approximate Bayesian credible interval given the prior, simulator and summaries")],
                data={**s, "prior": [prob.lo[prob.names.index(k)], prob.hi[prob.names.index(k)]]},
            ))

    # ------------------------------------------------------------------ algorithms
    def _algo_rejection_abc(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        prob = _Problem(request, frame)
        n_sim = config_get(request, "n_simulations", 600, lo=50, hi=200000)
        frac = config_get(request, "accept_fraction", 0.05, lo=0.001, hi=0.5)
        rng = np.random.default_rng(request.random_seed)
        post = _rejection(prob, rng, n_sim, frac, None, ctx)
        if post["n_failed"]:
            result.warnings.append(f"{post['n_failed']} prior simulations failed and were discarded")
        n_cov_sim = max(50, n_sim // 2)

        def runner(p, r, s_syn, scales):
            return _rejection(p, r, n_cov_sim, frac, s_syn, None, scales)

        self._report(request, prob, post, result, "rejection ABC", ctx, runner)

    def _algo_abc_smc(self, request, frame, ctx, result) -> None:
        prob = _Problem(request, frame)
        n_part = config_get(request, "n_particles", 150, lo=20, hi=20000)
        n_gen = config_get(request, "n_generations", 4, lo=1, hi=30)
        q = config_get(request, "quantile", 0.5, lo=0.1, hi=0.95)
        max_sim = config_get(request, "max_simulations", 4000, lo=100, hi=1_000_000)
        rng = np.random.default_rng(request.random_seed)
        post = _smc(prob, rng, n_part, n_gen, q, max_sim, None, ctx)
        if len(post["eps_history"]) < n_gen:
            result.warnings.append(f"ABC-SMC stopped after {len(post['eps_history'])} of {n_gen} generations (budget or degeneracy)")

        def runner(p, r, s_syn, scales):
            return _smc(p, r, max(20, n_part // 2), max(1, n_gen - 1), q, max_sim // 4, s_syn, None, scales)

        self._report(request, prob, post, result, "ABC-SMC", ctx, runner)

    def _algo_neural_posterior(self, request, frame, ctx, result) -> None:  # pragma: no cover - optional dependency
        import torch
        from sbi import inference as sbi_inf
        from sbi.utils import BoxUniform

        prob = _Problem(request, frame)
        n_sim = config_get(request, "n_simulations", 1000, lo=100, hi=200000)
        rng = np.random.default_rng(request.random_seed)
        Z = prob.prior_draw(rng, n_sim)
        X, keep = [], []
        for i, z in enumerate(Z):
            if i % 50 == 0:
                ctx.report(0.7 * i / n_sim, "simulating")
            sim = prob.simulate(z, int(rng.integers(2**31)))
            if sim is None:
                continue
            try:
                X.append(np.concatenate([extract(s["extractor"], sim, s["params"]) for s in prob.summaries]))
                keep.append(i)
            except (InputValidationError, ValueError, KeyError):
                continue
        x_obs = np.concatenate(prob.s_obs)
        Xa = np.asarray([x for x in X if len(x) == len(x_obs)], float)
        Za = Z[[k for k, x in zip(keep, X, strict=True) if len(x) == len(x_obs)]]
        prior = BoxUniform(low=torch.tensor(prob.lo_i, dtype=torch.float32), high=torch.tensor(prob.hi_i, dtype=torch.float32))
        cls = getattr(sbi_inf, "NPE", None) or sbi_inf.SNPE
        inf = cls(prior=prior)
        inf.append_simulations(torch.tensor(Za, dtype=torch.float32), torch.tensor(Xa, dtype=torch.float32))
        est = inf.train()
        posterior = inf.build_posterior(est)
        samples = posterior.sample((2000,), x=torch.tensor(x_obs, dtype=torch.float32)).numpy()
        post = {"Z": samples, "w": np.full(len(samples), 1 / len(samples)), "eps": None, "scales": np.ones(len(prob.summaries))}
        request.configuration["coverage_datasets"] = 0
        self._report(request, prob, post, result, "neural posterior estimation (sbi)", ctx, lambda *a: post)
