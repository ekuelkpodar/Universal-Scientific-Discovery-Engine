"""Pattern-oriented modelling (POM) experiment runner.

Procedure (Grimm et al. 2005; Wiegand et al. 2003; Beaumont et al. 2002 for the ABC step):

1. **Independence check.** Calibration and validation pattern sets must be disjoint, both by id
   and by what they measure (extractor + parameters). A pattern used for calibration can never
   count as independent validation; overlap raises ``InputValidationError``.
2. **Observed patterns** are extracted from ``observed_frame`` (or given directly).
3. **Calibration (rejection ABC).** For every candidate mechanism, ``n_prior_samples`` parameter
   vectors are drawn from the priors by Latin hypercube sampling. Each is simulated
   ``n_replicates`` times with distinct seeds (stochasticity); replicate outputs are stacked with
   a ``replicate`` column and patterns are extracted from the stack. Per-pattern distances
   ``d_i`` are normalised by the median ``d_i`` over the whole simulation pool (all candidates)
   so patterns contribute comparably, and aggregated as ``D = Σ w_i d_i / Σ w_i``. The best
   ``acceptance_fraction`` of samples forms the approximate posterior.
4. **Racing, confirmation and acceptance thresholds.** The ``n_race`` best samples are
   re-simulated ``n_race_batches`` more times and the lowest mean ``D`` is retained (this removes
   the winner's-curse bias of picking the single luckiest simulation). The retained vector is re-simulated in
   ``n_confirm`` independent batches. The observed-vs-simulated distance is compared with the
   distances between the model's own batches (its stochastic self-discrepancy): pattern ``i`` is
   reproduced when the mean observed distance is below ``threshold_factor`` × the
   ``threshold_quantile`` of the self-distances (floor 0.05 in normalised units, so that
   deterministic models are not rejected for numerical noise), or below an explicit
   ``PatternSpec.threshold``.
5. **Rejection and Pareto set.** A mechanism failing any calibration pattern is rejected. The
   Pareto set holds the candidates that are not dominated on the vector of per-pattern
   discrepancies.
6. **Independent validation.** Every calibrated candidate is simulated again with fresh seeds and
   compared on the validation patterns (never used for fitting), with the same threshold logic.
   ``validation_mode="best"`` (default) re-simulates the calibrated point estimate in
   ``n_validation_draws`` batches; ``"posterior"`` uses draws from the ABC posterior (propagates
   parameter uncertainty; conservative when the posterior is coarse). Rankings on
   calibration and validation are reported for the survivors.

Limitations: the threshold logic assumes the observed data have the same sample size as one
simulation batch; ABC with a small budget gives coarse posteriors; pool-median normalisation
depends on the candidate set.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc

from usde.core.contracts import InputValidationError, USDEError
from usde.simulation.registry import get_model

from .distances import distance
from .extractors import extract
from .specs import CandidateSpec, PatternSpec, POMExperimentSpec

THRESHOLD_FLOOR = 0.05


def check_independence(calibration: list[PatternSpec], validation: list[PatternSpec]) -> None:
    for name, ps in (("calibration", calibration), ("validation", validation)):
        ids = [p.id for p in ps]
        if len(set(ids)) != len(ids):
            raise InputValidationError(f"duplicate pattern ids in the {name} set")
    cal_ids = {p.id for p in calibration}
    cal_sig = {p.signature(): p.id for p in calibration}
    for p in validation:
        if p.id in cal_ids:
            raise InputValidationError(
                f"pattern {p.id!r} is used for calibration and cannot count as independent validation")
        if p.signature() in cal_sig:
            raise InputValidationError(
                f"validation pattern {p.id!r} measures the same quantity as calibration pattern "
                f"{cal_sig[p.signature()]!r} (same extractor and parameters); it is not independent")


def _draw_priors(cand: CandidateSpec, n: int, seed: int) -> list[dict[str, float]]:
    names = list(cand.priors)
    if not names:
        return [dict(cand.fixed_params) for _ in range(n)]
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    out = []
    for row in u:
        p = dict(cand.fixed_params)
        for k, name in enumerate(names):
            pr = cand.priors[name]
            if pr.scale == "log":
                p[name] = float(math.exp(math.log(pr.low) + row[k] * (math.log(pr.high) - math.log(pr.low))))
            else:
                p[name] = float(pr.low + row[k] * (pr.high - pr.low))
        out.append(p)
    return out


class _Sim:
    """Simulates a candidate in batches of replicates, counting calls against the budget."""

    def __init__(self, spec: POMExperimentSpec) -> None:
        self.spec = spec
        self.calls = 0
        self.failures = 0
        self._seed = spec.seed * 1_000_003 + 17

    def batch(self, cand: CandidateSpec, params: dict[str, float]) -> pd.DataFrame | None:
        model = get_model(cand.model_id)
        frames = []
        offset = 0
        for r in range(self.spec.n_replicates):
            self.calls += 1
            self._seed += 1
            try:
                df = model.simulate(params, cand.initial or None, t_max=cand.t_max, n_points=cand.n_points,
                                    seed=self._seed, **cand.options)
            except (USDEError, ValueError, FloatingPointError):
                self.failures += 1
                return None
            df = df.copy()
            if "replicate" in df.columns:
                df["replicate"] = df["replicate"].to_numpy() + offset
                offset = int(df["replicate"].max()) + 1
            else:
                df["replicate"] = r
                offset = r + 1
            frames.append(df)
        return pd.concat(frames, ignore_index=True)


def _patterns(frame: pd.DataFrame, pats: list[PatternSpec]) -> dict[str, np.ndarray] | None:
    try:
        return {p.id: extract(p.extractor, frame, p.params) for p in pats}
    except (InputValidationError, ValueError, KeyError):
        return None


def _dists(obs: dict[str, np.ndarray], sim: dict[str, np.ndarray] | None, pats: list[PatternSpec],
           ref: dict[str, float]) -> np.ndarray:
    if sim is None:
        return np.full(len(pats), np.inf)
    out = []
    for p in pats:
        try:
            out.append(distance(p.resolved_distance(), obs[p.id], sim[p.id], {"ref_scale": ref[p.id], **p.distance_params}))
        except (InputValidationError, ValueError):
            out.append(np.inf)
    return np.asarray(out, float)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        f = float(x)
        return f if math.isfinite(f) else None
    return x


def _evaluate_batches(sim: _Sim, cand: CandidateSpec, param_sets: list[dict[str, float]], obs: dict[str, np.ndarray],
                      pats: list[PatternSpec], scales: np.ndarray | None, spec: POMExperimentSpec,
                      ref: dict[str, float]) -> dict[str, Any]:
    """Distances of observed vs batches, the self-distances between batches, thresholds and pass flags."""
    pvals = []
    d_obs = []
    for params in param_sets:
        b = sim.batch(cand, params)
        pv = _patterns(b, pats) if b is not None else None
        pvals.append(pv)
        d_obs.append(_dists(obs, pv, pats, ref))
    d_obs = np.asarray(d_obs)
    valid = [p for p in pvals if p is not None]
    self_d = []
    for j, a in enumerate(valid):
        for k, b in enumerate(valid):
            if j != k:
                self_d.append(_dists(a, b, pats, ref))
    self_d = np.asarray(self_d) if self_d else np.full((1, len(pats)), np.nan)
    with np.errstate(all="ignore"):
        mean_obs = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.inf for c in d_obs.T])
        sd_obs = np.array([np.std(c[np.isfinite(c)]) if np.isfinite(c).sum() > 1 else np.nan for c in d_obs.T])
        q_self = np.array([np.quantile(c[np.isfinite(c)], spec.threshold_quantile) if np.isfinite(c).any() else np.nan
                           for c in self_d.T])
    out = {"d_obs": d_obs, "mean": mean_obs, "sd": sd_obs, "self_quantile": q_self, "patterns": {}}
    sc = scales if scales is not None else np.ones(len(pats))
    for i, p in enumerate(pats):
        if p.threshold is not None:
            thr, source = p.threshold, "explicit"
        else:
            base = q_self[i] if np.isfinite(q_self[i]) else 0.0
            thr = spec.threshold_factor * base
            if scales is not None:
                thr = max(thr, THRESHOLD_FLOOR * sc[i])
            source = f"{spec.threshold_factor} x q{spec.threshold_quantile:.2f} of the model's own between-batch distances"
        passed = bool(np.isfinite(mean_obs[i]) and mean_obs[i] <= thr)
        out["patterns"][p.id] = {
            "distance": p.resolved_distance(),
            "discrepancy_mean": mean_obs[i],
            "discrepancy_sd": sd_obs[i],
            "normalised_discrepancy": mean_obs[i] / sc[i] if sc[i] > 0 else mean_obs[i],
            "self_discrepancy_quantile": q_self[i],
            "threshold": thr,
            "threshold_source": source,
            "reproduced": passed,
            "weight": p.weight,
        }
    return out


def run_pom_experiment(spec: POMExperimentSpec | dict[str, Any], progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Run a pattern-oriented modelling experiment and return a JSON-serialisable report."""
    if isinstance(spec, dict):
        try:
            spec = POMExperimentSpec(**spec)
        except Exception as exc:  # pydantic ValidationError -> structured input error
            raise InputValidationError(f"invalid POM experiment spec: {exc}") from None
    check_independence(spec.calibration_patterns, spec.validation_patterns)
    labels = [c.name for c in spec.candidates]
    if len(set(labels)) != len(labels):
        raise InputValidationError("candidate labels must be unique (set 'label' when reusing a model id)")
    for c in spec.candidates:
        model = get_model(c.model_id)
        model.validate_params({**c.fixed_params, **{k: v.low for k, v in c.priors.items()}})
        model.validate_params({**c.fixed_params, **{k: v.high for k, v in c.priors.items()}})
    cal, val = spec.calibration_patterns, spec.validation_patterns

    # observed patterns
    if (spec.observed_frame is None) == (spec.observed_patterns is None):
        raise InputValidationError("give exactly one of observed_frame or observed_patterns")
    if spec.observed_frame is not None:
        if not isinstance(spec.observed_frame, pd.DataFrame) or spec.observed_frame.empty:
            raise InputValidationError("observed_frame must be a non-empty pandas DataFrame")
        obs = {p.id: extract(p.extractor, spec.observed_frame, p.params) for p in [*cal, *val]}
    else:
        missing = [p.id for p in [*cal, *val] if p.id not in spec.observed_patterns]
        if missing:
            raise InputValidationError(f"observed_patterns lacks {missing}")
        obs = {k: np.asarray(v, float) for k, v in spec.observed_patterns.items()}
    ref = {p.id: _ref_scale(obs[p.id]) for p in [*cal, *val]}

    # budget
    n_c, r = len(spec.candidates), spec.n_replicates
    fixed = (spec.n_confirm + spec.n_validation_draws + spec.n_race * spec.n_race_batches) * r
    n_prior = spec.n_prior_samples
    warnings: list[str] = []
    if n_c * (n_prior * r + fixed) > spec.simulation_budget:
        n_prior = (spec.simulation_budget // n_c - fixed) // r
        if n_prior < 5:
            raise InputValidationError(
                f"simulation_budget {spec.simulation_budget} too small: needs at least {n_c * (5 * r + fixed)} simulations")
        warnings.append(f"n_prior_samples reduced from {spec.n_prior_samples} to {n_prior} to respect the simulation budget")

    sim = _Sim(spec)
    report = lambda f, m: progress(f, m) if progress else None  # noqa: E731
    w_cal = np.array([p.weight for p in cal])
    w_val = np.array([p.weight for p in val])

    # ---------------------------------------------------------------- 1. prior sampling (ABC)
    n_lhs = max(5, int(math.ceil(0.5 * n_prior)))
    n_gen = spec.n_refinement_generations if n_prior - n_lhs >= spec.n_refinement_generations else 0
    gen_sizes = [len(c) for c in np.array_split(np.arange(n_prior - n_lhs), n_gen)] if n_gen else []
    pool: dict[str, dict[str, Any]] = {}
    for ci, cand in enumerate(spec.candidates):
        thetas = _draw_priors(cand, n_lhs, spec.seed + 101 * ci)
        dmat = []
        for si, th in enumerate(thetas):
            report((ci + 0.5 * si / n_lhs) / (n_c + 1), f"calibrating {cand.name} (prior sampling)")
            b = sim.batch(cand, th)
            dmat.append(_dists(obs, _patterns(b, cal) if b is not None else None, cal, ref))
        pool[cand.name] = {"thetas": thetas, "d": np.asarray(dmat)}
    all_d = np.vstack([v["d"] for v in pool.values()])
    if spec.normalise == "pool_median":
        scales = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 1.0 for c in all_d.T])
        scales[~(scales > 0)] = 1.0
    else:
        scales = np.ones(len(cal))
    # refinement generations (population Monte Carlo steps) around the currently accepted samples
    rng_ref = np.random.default_rng(spec.seed + 3)
    for gi, n_ref in enumerate(gen_sizes):
        for ci, cand in enumerate(spec.candidates):
            entry = pool[cand.name]
            D = (entry["d"] / scales) @ w_cal / w_cal.sum()
            new_thetas = _perturb(cand, entry["thetas"], D, spec.acceptance_fraction, n_ref, rng_ref)
            dmat = []
            for si, th in enumerate(new_thetas):
                report((ci + 0.5 + 0.5 * (gi + si / n_ref) / len(gen_sizes)) / (n_c + 1), f"calibrating {cand.name} (refinement)")
                b = sim.batch(cand, th)
                dmat.append(_dists(obs, _patterns(b, cal) if b is not None else None, cal, ref))
            if new_thetas:
                entry["thetas"] = entry["thetas"] + new_thetas
                entry["d"] = np.vstack([entry["d"], np.asarray(dmat)])

    # ---------------------------------------------------------------- 2. posterior, confirmation, thresholds
    results: dict[str, dict[str, Any]] = {}
    for ci, cand in enumerate(spec.candidates):
        report((n_c + ci / max(n_c, 1) * 0.5) / (n_c + 1), f"confirming {cand.name}")
        d = pool[cand.name]["d"]
        D = (d / scales) @ w_cal / w_cal.sum()
        D[~np.isfinite(D)] = np.inf
        order = np.argsort(D)
        n_acc = max(1, int(round(spec.acceptance_fraction * len(D))))
        acc = [i for i in order[:n_acc] if np.isfinite(D[i])]
        entry: dict[str, Any] = {"model_id": cand.model_id, "label": cand.name, "n_prior_samples": len(D),
                                 "n_failed_samples": int(np.sum(~np.isfinite(D)))}
        if not acc:
            entry.update(rejected=True, rejection_reasons=["every prior sample failed to simulate"], calibration=None)
            results[cand.name] = entry
            continue
        thetas = pool[cand.name]["thetas"]
        # racing: the single lowest D is optimistically biased by simulation noise (winner's curse);
        # the top n_race samples get n_race_batches extra batches and the best mean D wins.
        race = acc[: spec.n_race]
        race_D = []
        for i in race:
            extra = [D[i]]
            for _ in range(spec.n_race_batches):
                b = sim.batch(cand, thetas[i])
                dd = _dists(obs, _patterns(b, cal) if b is not None else None, cal, ref)
                extra.append(float((dd / scales) @ w_cal / w_cal.sum()))
            race_D.append(float(np.mean(extra)))
        best_i = race[int(np.argmin(race_D))]
        best = thetas[best_i]
        acc = [best_i] + [i for i in acc if i != best_i]
        free = list(cand.priors)
        post = {k: np.array([thetas[i][k] for i in acc]) for k in free}
        entry["posterior"] = {k: {"mean": v.mean(), "sd": v.std(), "q05": np.quantile(v, 0.05), "q95": np.quantile(v, 0.95),
                                  "prior": [cand.priors[k].low, cand.priors[k].high]} for k, v in post.items()}
        entry["best_params"] = {k: best[k] for k in free}
        entry["fixed_params"] = dict(cand.fixed_params)
        entry["acceptance_threshold_D"] = float(D[acc[-1]])
        entry["accepted_samples"] = len(acc)
        conf = _evaluate_batches(sim, cand, [best] * spec.n_confirm, obs, cal, scales, spec, ref)
        Dc = float(np.sum(w_cal * conf["mean"] / scales) / w_cal.sum())
        failed = [pid for pid, v in conf["patterns"].items() if not v["reproduced"]]
        entry["calibration"] = {"patterns": conf["patterns"], "D": Dc}
        entry["rejected"] = bool(failed)
        entry["rejection_reasons"] = [f"fails calibration pattern {pid!r}" for pid in failed]
        entry["_norm_vec"] = conf["mean"] / scales
        entry["_accepted_thetas"] = [thetas[i] for i in acc]
        results[cand.name] = entry

    # Pareto set over calibration patterns
    names_ok = [n for n, e in results.items() if e.get("calibration")]
    vecs = [results[n]["_norm_vec"] for n in names_ok]
    pareto = _pareto(vecs)
    pareto_set = [names_ok[i] for i in pareto]
    for n in names_ok:
        results[n]["pareto_optimal"] = n in pareto_set

    # ---------------------------------------------------------------- 3. independent validation
    rng = np.random.default_rng(spec.seed + 7)
    val_raw: dict[str, dict[str, Any]] = {}
    for ci, n in enumerate(names_ok):
        report((n_c + 0.5 + 0.5 * ci / max(len(names_ok), 1)) / (n_c + 1), f"validating {n}")
        cand = next(c for c in spec.candidates if c.name == n)
        acc = results[n]["_accepted_thetas"]
        if spec.validation_mode == "posterior":
            draws = [acc[int(i)] for i in rng.integers(0, len(acc), spec.n_validation_draws)]
        else:
            draws = [acc[0]] * spec.n_validation_draws
        val_raw[n] = _evaluate_batches(sim, cand, draws, obs, val, None, spec, ref)
    if val_raw:
        allv = np.vstack([v["d_obs"] for v in val_raw.values()])
        vscales = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 1.0 for c in allv.T])
        vscales[~(vscales > 0)] = 1.0
        if spec.normalise == "none":
            vscales = np.ones(len(val))
        for n, v in val_raw.items():
            for i, p in enumerate(val):
                pv = v["patterns"][p.id]
                pv["normalised_discrepancy"] = pv["discrepancy_mean"] / vscales[i]
                if p.threshold is None:  # re-apply floor in pool-normalised units
                    pv["threshold"] = max(pv["threshold"], THRESHOLD_FLOOR * vscales[i])
                    pv["reproduced"] = bool(np.isfinite(pv["discrepancy_mean"]) and pv["discrepancy_mean"] <= pv["threshold"])
            Dv = float(np.sum(w_val * v["mean"] / vscales) / w_val.sum())
            results[n]["validation"] = {"patterns": v["patterns"], "D": Dv,
                                        "validated": all(x["reproduced"] for x in v["patterns"].values()),
                                        "evaluated_as_survivor": not results[n]["rejected"]}

    survivors = [n for n in names_ok if not results[n]["rejected"]]
    rank_cal = sorted(names_ok, key=lambda n: results[n]["calibration"]["D"])
    rank_val_all = sorted(names_ok, key=lambda n: results[n]["validation"]["D"]) if val_raw else []
    rank_val = [n for n in rank_val_all if n in survivors]
    verdict: dict[str, Any]
    if not survivors:
        verdict = {"conclusion": "all candidate mechanisms rejected on the calibration patterns", "supported_mechanism": None}
    else:
        best_cal = min(survivors, key=lambda n: results[n]["calibration"]["D"])
        best_val = rank_val[0]
        ok = best_cal == best_val and results[best_cal]["validation"]["validated"]
        verdict = {
            "best_on_calibration": best_cal,
            "best_on_validation": best_val,
            "supported_mechanism": best_cal if ok else None,
            "conclusion": (
                f"{best_cal} reproduces all calibration patterns, ranks best among survivors on calibration and on the "
                f"independent validation patterns, and reproduces the validation patterns"
                if ok else
                "no single mechanism is best on both calibration and independent validation patterns (or the best one "
                "fails validation); the comparison is inconclusive"
            ),
        }
    for e in results.values():
        e.pop("_norm_vec", None)
        e.pop("_accepted_thetas", None)
    if sim.failures:
        warnings.append(f"{sim.failures} simulation calls failed (numerical failure or invalid parameter combination)")
    if spec.n_replicates < 3:
        warnings.append("fewer than 3 replicates per parameter set: stochastic variability is poorly controlled")
    rep = {
        "experiment": spec.name,
        "calibration_patterns": [p.model_dump() for p in cal],
        "validation_patterns": [p.model_dump() for p in val],
        "independence_check": "passed: calibration and validation sets share no pattern id or measured quantity",
        "candidates": results,
        "pattern_scales": {"calibration": dict(zip([p.id for p in cal], scales, strict=True)),
                           "method": "median distance over the simulation pool" if spec.normalise == "pool_median" else "none"},
        "pareto_set": pareto_set,
        "survivors": survivors,
        "ranking_calibration": rank_cal,
        "ranking_validation": rank_val,
        "ranking_validation_all_candidates": rank_val_all,
        "verdict": verdict,
        "simulations_used": sim.calls,
        "simulation_budget": spec.simulation_budget,
        "settings": {"n_prior_samples": n_prior, "n_race": spec.n_race, "n_race_batches": spec.n_race_batches, "n_replicates": r, "n_confirm": spec.n_confirm,
                     "n_validation_draws": spec.n_validation_draws, "validation_mode": spec.validation_mode, "acceptance_fraction": spec.acceptance_fraction,
                     "threshold_quantile": spec.threshold_quantile, "threshold_factor": spec.threshold_factor,
                     "seed": spec.seed},
        "observed_patterns": {k: v for k, v in obs.items()},
        "warnings": warnings,
    }
    return _jsonable(rep)


def _ref_scale(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0
    sd = float(np.std(v))
    if sd <= 1e-12:
        sd = float(np.mean(np.abs(v)))
    return sd if sd > 1e-12 else 1.0


def _perturb(cand: CandidateSpec, thetas: list[dict[str, float]], D: np.ndarray, frac: float, n: int,
             rng: np.random.Generator) -> list[dict[str, float]]:
    """Gaussian perturbation (2 x weighted covariance, Beaumont et al. 2009) of accepted samples, in
    log space for log-uniform priors; proposals outside the prior box are redrawn (then clipped)."""
    names = list(cand.priors)
    if not names:
        return []
    ok = np.flatnonzero(np.isfinite(D))
    if ok.size == 0:
        return []
    k = max(2, int(round(frac * len(D))))
    acc = ok[np.argsort(D[ok])][:k]
    logs = [cand.priors[m].scale == "log" for m in names]

    def tf(v: float, i: int) -> float:
        return math.log(v) if logs[i] else v

    X = np.array([[tf(thetas[a][m], i) for i, m in enumerate(names)] for a in acc])
    lo = np.array([tf(cand.priors[m].low, i) for i, m in enumerate(names)])
    hi = np.array([tf(cand.priors[m].high, i) for i, m in enumerate(names)])
    cov = 2.0 * np.atleast_2d(np.cov(X.T)) if len(X) > 1 else np.diag(((hi - lo) / 10) ** 2)
    cov += np.diag(((hi - lo) * 1e-3) ** 2)
    out = []
    for _ in range(n):
        parent = X[int(rng.integers(len(X)))]
        for _try in range(20):
            prop = rng.multivariate_normal(parent, cov)
            if np.all(prop >= lo) and np.all(prop <= hi):
                break
        prop = np.clip(prop, lo, hi)
        th = dict(cand.fixed_params)
        for i, m in enumerate(names):
            th[m] = float(math.exp(prop[i]) if logs[i] else prop[i])
        out.append(th)
    return out


def _pareto(vecs: list[np.ndarray]) -> list[int]:
    if not vecs:
        return []
    idx = []
    for i, a in enumerate(vecs):
        dominated = any(np.all(b <= a) and np.any(b < a) for j, b in enumerate(vecs) if j != i)
        if not dominated:
            idx.append(i)
    return idx
