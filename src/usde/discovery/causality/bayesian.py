"""Module 19: Bayesian Inference Engine.

Algorithms
----------
``conjugate_linear``  Bayesian linear regression with the conjugate Normal-Inverse-Gamma prior
                      (Zellner g-prior on standardised slopes, g = n by default, or an independent
                      ridge-type prior). Exact posterior Student-t intervals, closed-form marginal
                      likelihoods for every feature subset (up to 2^12 models), posterior model
                      probabilities, Bayes factors and posterior inclusion probabilities, plus
                      posterior predictive checks (Bayesian p-values for mean, sd, min, max, skewness,
                      kurtosis).
``metropolis``        Adaptive random-walk Metropolis for a user model ``y ~ Normal(f(x; θ), σ²)`` where
                      ``f`` is a safely parsed expression (usde.expressions.safe) and priors on θ come from
                      the configuration. Runs ≥ 2 chains from dispersed starts around the MAP and reports
                      split-R-hat and effective sample size.
``pymc_linear``       Bayesian linear regression sampled with PyMC/NUTS (optional dependency ``pymc``).

Assumptions and limitations
---------------------------
Gaussian, homoscedastic, independent errors. Bayes factors depend on the prior (Lindley's paradox);
the g-prior with g = n is the unit-information prior whose log Bayes factors approximate BIC
differences. Random-walk Metropolis mixes poorly beyond ~10 parameters or with strong posterior
correlations; convergence diagnostics are necessary but not sufficient.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy import optimize, special, stats

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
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
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.expressions.safe import parse_expression, to_callable

from ._mcmc import ess, rw_metropolis, split_rhat

PRIORS = {"normal", "uniform", "lognormal", "halfnormal", "student_t", "gamma"}


def _prior_logpdf(spec: dict[str, Any]):
    kind = str(spec.get("prior", "normal")).lower()
    if kind not in PRIORS:
        raise InputValidationError(f"unknown prior {kind!r}; available: {sorted(PRIORS)}")
    try:
        if kind == "normal":
            d = stats.norm(float(spec.get("mu", 0.0)), float(spec.get("sigma", 10.0)))
        elif kind == "uniform":
            lo, hi = float(spec["low"]), float(spec["high"])
            if hi <= lo:
                raise InputValidationError("uniform prior needs high > low")
            d = stats.uniform(lo, hi - lo)
        elif kind == "lognormal":
            d = stats.lognorm(s=float(spec.get("sigma", 1.0)), scale=np.exp(float(spec.get("mu", 0.0))))
        elif kind == "halfnormal":
            d = stats.halfnorm(scale=float(spec.get("sigma", 10.0)))
        elif kind == "student_t":
            d = stats.t(float(spec.get("df", 3.0)), float(spec.get("mu", 0.0)), float(spec.get("sigma", 10.0)))
        else:
            d = stats.gamma(float(spec.get("shape", 2.0)), scale=float(spec.get("scale", 1.0)))
    except (KeyError, TypeError, ValueError) as exc:
        raise InputValidationError(f"bad prior specification {spec!r}: {exc}") from None
    return d


def nig_posterior(D: np.ndarray, y: np.ndarray, m0: np.ndarray, V0: np.ndarray, a0: float, b0: float) -> dict[str, Any]:
    """Conjugate NIG update and log marginal likelihood (e.g. Murphy 2012, §7.6.3)."""
    n = len(y)
    V0_inv = np.linalg.inv(V0)
    Vn = np.linalg.inv(V0_inv + D.T @ D)
    mn = Vn @ (V0_inv @ m0 + D.T @ y)
    an = a0 + n / 2
    bn = b0 + 0.5 * float(y @ y + m0 @ V0_inv @ m0 - mn @ np.linalg.solve(Vn, mn))
    bn = max(bn, 1e-300)
    logml = (-n / 2 * np.log(2 * np.pi) + 0.5 * np.linalg.slogdet(Vn)[1] - 0.5 * np.linalg.slogdet(V0)[1]
             + a0 * np.log(b0) - an * np.log(bn) + special.gammaln(an) - special.gammaln(a0))
    return {"mn": mn, "Vn": Vn, "an": an, "bn": bn, "logml": float(logml)}


def _kass_raftery(log_bf: float) -> str:
    b = 2 * log_bf
    if b < 0:
        return "favours the alternative"
    if b < 2:
        return "not worth more than a bare mention"
    if b < 6:
        return "positive"
    if b < 10:
        return "strong"
    return "very strong"


class BayesianInference(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="bayesian_inference",
        number=19,
        name="Bayesian Inference Engine",
        category="causal_and_mechanistic",
        description="Posterior inference for regression and user-specified parametric models: conjugate Bayesian linear "
                    "regression with Bayes-factor model comparison and posterior predictive checks, and MCMC for "
                    "arbitrary safe expressions with convergence diagnostics.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular"],
        algorithms=[
            algo("conjugate_linear", "Conjugate Bayesian linear regression", "Normal-Inverse-Gamma posterior, exact marginal "
                 "likelihoods over feature subsets, Bayes factors, inclusion probabilities, posterior predictive checks.",
                 references=["Zellner (1986) in Bayesian Inference and Decision Techniques, 233-243",
                             "Kass & Raftery (1995) JASA 90:773", "Gelman, Meng & Stern (1996) Statistica Sinica 6:733"],
                 parameters={"prior": {"type": "str", "default": "g_prior", "description": "g_prior or independent"},
                             "g": {"type": "float", "default": "n"}, "prior_scale": {"type": "float", "default": 10.0},
                             "max_subset_features": {"type": "int", "default": 12}, "n_ppc": {"type": "int", "default": 1000}},
                 limitations=["linear-Gaussian model", "Bayes factors are prior-sensitive"]),
            algo("metropolis", "Random-walk Metropolis for an expression model", "Adaptive RW Metropolis for y ~ N(f(x;θ), σ²) "
                 "with configurable priors; multi-chain split-R-hat and ESS.",
                 references=["Metropolis et al. (1953) J. Chem. Phys. 21:1087", "Haario, Saksman & Tamminen (2001) Bernoulli 7:223",
                             "Gelman et al. (2013) Bayesian Data Analysis, 3rd ed."],
                 parameters={"model": {"type": "str", "description": "expression of feature columns and parameters"},
                             "parameters": {"type": "dict", "description": "{name: {prior, mu/sigma/low/high, init}}"},
                             "noise_sigma": {"type": "float", "default": None, "description": "fixed noise sd; estimated if absent"},
                             "n_chains": {"type": "int", "default": 4}, "n_samples": {"type": "int", "default": 2000},
                             "n_warmup": {"type": "int", "default": 2000}},
                 limitations=["Gaussian likelihood only", "mixes poorly in high dimensions or with strong correlations"]),
            algo("pymc_linear", "PyMC NUTS linear regression", "Bayesian linear regression with weakly informative priors sampled by NUTS.",
                 ModuleStatus.EXPERIMENTAL, requires=["pymc"], references=["Hoffman & Gelman (2014) JMLR 15:1593"],
                 limitations=["needs the optional package pymc"]),
        ],
        input_schema={"target_variables": "exactly one numeric column", "feature_variables": "numeric columns (default all other numeric)"},
        output_claim_types=[ClaimType.PARAMETER, ClaimType.MODEL_SELECTION, ClaimType.NULL_RESULT],
        validation_methodology="coverage of true coefficients by posterior intervals on simulated data, Bayes-factor recovery "
                               "of the generating feature subset, posterior predictive checks, multi-chain R-hat and ESS",
        limitations=["posterior conclusions are conditional on the likelihood and prior",
                     "posterior predictive p-values are conservative (data used twice)"],
        references=["Gelman et al. (2013) Bayesian Data Analysis, 3rd ed., CRC Press"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["posterior_intervals", "posterior_predictive_pvalues", "trace"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if len(request.target_variables) != 1:
            raise InputValidationError("Bayesian inference needs exactly one target variable")

    def _xy(self, request, frame, feats: list[str] | None = None):
        target = request.target_variables[0]
        feats = feats if feats is not None else (request.feature_variables or
                                                 [c for c in frame.select_dtypes("number").columns if c != target])
        if not feats:
            raise InputValidationError("no numeric feature columns")
        M, cols = numeric_matrix(frame, [*feats, target], min_rows=10)
        return M[:, :-1], M[:, -1], cols[:-1], target

    # ------------------------------------------------------------------ conjugate
    def _algo_conjugate_linear(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, y, feats, target = self._xy(request, frame)
        n, p = X.shape
        if n <= p + 2:
            raise InputValidationError(f"need more rows ({n}) than features + 2 ({p + 2})")
        mu, sd = X.mean(axis=0), X.std(axis=0)
        if np.any(sd == 0):
            raise InputValidationError("constant feature column")
        Z = (X - mu) / sd
        prior = str(request.configuration.get("prior", "g_prior"))
        if prior not in ("g_prior", "independent"):
            raise InputValidationError("prior must be 'g_prior' or 'independent'")
        g = config_get(request, "g", float(n), lo=1e-6)
        tau = config_get(request, "prior_scale", 10.0, lo=1e-6)
        a0 = b0 = 1e-3
        max_sub = config_get(request, "max_subset_features", 12, lo=1, hi=16)

        def fit(S: tuple[int, ...]) -> dict[str, Any]:
            D = np.column_stack([np.ones(n), Z[:, list(S)]])
            V0 = np.zeros((len(S) + 1, len(S) + 1))
            V0[0, 0] = 1e4
            if S:
                ZS = Z[:, list(S)]
                V0[1:, 1:] = g * np.linalg.pinv(ZS.T @ ZS) if prior == "g_prior" else tau ** 2 * np.eye(len(S))
            return nig_posterior(D, y, np.zeros(len(S) + 1), V0, a0, b0)

        full = fit(tuple(range(p)))
        # coefficients on the original scale: beta_j = b_j / sd_j ; intercept = b0 - sum b_j mu_j / sd_j
        Tm = np.zeros((p + 1, p + 1))
        Tm[0, 0] = 1.0
        Tm[0, 1:] = -mu / sd
        Tm[1:, 1:] = np.diag(1 / sd)
        loc = Tm @ full["mn"]
        scale2 = full["bn"] / full["an"] * np.diag(Tm @ full["Vn"] @ Tm.T)
        dfree = 2 * full["an"]
        names = ["intercept", *feats]
        q = stats.t.ppf(0.975, dfree)
        coef_table = [{"term": nm, "posterior_mean": float(m), "posterior_sd": float(np.sqrt(s2 * dfree / (dfree - 2))),
                       "ci95": [float(m - q * np.sqrt(s2)), float(m + q * np.sqrt(s2))],
                       "prob_positive": float(stats.t.sf(0, dfree, m, np.sqrt(s2)))}
                      for nm, m, s2 in zip(names, loc, scale2, strict=True)]
        sigma_mean = full["bn"] / (full["an"] - 1) if full["an"] > 1 else float("nan")
        # ---- model comparison over subsets
        models = []
        if p <= max_sub:
            subsets = [S for k in range(p + 1) for S in itertools.combinations(range(p), k)]
            for m_i, S in enumerate(subsets):
                if m_i % 64 == 0:
                    ctx.report(0.1 + 0.5 * m_i / len(subsets), "marginal likelihoods")
                models.append({"features": [feats[k] for k in S], "log_marginal_likelihood": fit(S)["logml"]})
        else:
            result.warnings.append(f"{p} features exceed max_subset_features={max_sub}; only full and null models compared")
            models = [{"features": feats, "log_marginal_likelihood": full["logml"]},
                      {"features": [], "log_marginal_likelihood": fit(())["logml"]}]
        lml = np.array([m["log_marginal_likelihood"] for m in models])
        post = np.exp(lml - special.logsumexp(lml))
        for m, pp in zip(models, post, strict=True):
            m["posterior_probability"] = float(pp)
        models.sort(key=lambda m: -m["log_marginal_likelihood"])
        best = models[0]
        incl = {f: float(sum(m["posterior_probability"] for m in models if f in m["features"])) for f in feats}
        null_lml = next(m["log_marginal_likelihood"] for m in models if not m["features"])
        full_lml = next(m["log_marginal_likelihood"] for m in models if len(m["features"]) == p)
        log_bf_next = best["log_marginal_likelihood"] - models[1]["log_marginal_likelihood"] if len(models) > 1 else float("inf")
        log_bf_null = best["log_marginal_likelihood"] - null_lml
        log_bf_full = best["log_marginal_likelihood"] - full_lml
        # ---- posterior predictive checks (full model)
        rng = np.random.default_rng(request.random_seed)
        n_ppc = config_get(request, "n_ppc", 1000, lo=50, hi=20000)
        D = np.column_stack([np.ones(n), Z])
        sig2 = full["bn"] / rng.gamma(full["an"], 1.0, size=n_ppc)
        L = np.linalg.cholesky(full["Vn"] + 1e-12 * np.eye(p + 1))
        betas = full["mn"][None, :] + (np.sqrt(sig2)[:, None] * (rng.standard_normal((n_ppc, p + 1)) @ L.T))
        yrep = betas @ D.T + np.sqrt(sig2)[:, None] * rng.standard_normal((n_ppc, n))
        stat_fns = {"mean": np.mean, "sd": np.std, "min": np.min, "max": np.max,
                    "skewness": lambda a, axis=None: stats.skew(a, axis=axis),
                    "kurtosis": lambda a, axis=None: stats.kurtosis(a, axis=axis)}
        ppc = {}
        for nm, fn in stat_fns.items():
            obs = float(fn(y))
            rep = np.asarray(fn(yrep, axis=1))
            ppc[nm] = {"observed": obs, "p_value": float(np.mean(rep >= obs))}
        # two-sided Bonferroni across the checked statistics so a correct model is rarely flagged by chance
        thr = 0.05 / (2 * len(ppc))
        misfit = [k for k, v in ppc.items() if v["p_value"] < thr or v["p_value"] > 1 - thr]
        result.metrics.update(n_samples=n, prior=prior, g=g if prior == "g_prior" else None, coefficients=coef_table,
                              sigma2_posterior_mean=float(sigma_mean), models=models[:50], inclusion_probabilities=incl,
                              best_model=best["features"], log_bf_best_vs_next=float(log_bf_next),
                              log_bf_best_vs_null=float(log_bf_null), log_bf_best_vs_full=float(log_bf_full),
                              posterior_predictive=ppc, ppc_misfit_statistics=misfit)
        result.visualizations.append({"type": "bar", "title": "Posterior means with 95% credible intervals",
                                      "x": feats, "y": [c["posterior_mean"] for c in coef_table[1:]],
                                      "error_low": [c["ci95"][0] for c in coef_table[1:]], "error_high": [c["ci95"][1] for c in coef_table[1:]],
                                      "x_label": "feature", "y_label": f"coefficient on {target}"})
        result.visualizations.append({"type": "bar", "title": "Posterior predictive p-values", "x": list(ppc),
                                      "y": [v["p_value"] for v in ppc.values()], "x_label": "statistic", "y_label": "Bayesian p-value"})
        result.visualizations.append({"type": "bar", "title": "Posterior inclusion probabilities", "x": feats,
                                      "y": [incl[f] for f in feats], "x_label": "feature", "y_label": "P(included | data)"})
        if n < 10 * (p + 1):
            result.warnings.append(f"small sample relative to features (n={n}, p={p}); posteriors are prior-sensitive")
        if misfit:
            result.warnings.append(f"posterior predictive checks flag {misfit}: the linear-Gaussian model misfits these aspects")
        if p > 1:
            result.warnings.append(f"{2 ** p if p <= max_sub else 2} models compared; Bayes factors depend on the prior (g={g:.3g})")
        assumptions = ["linear relationship between features and target", "independent Gaussian errors with constant variance",
                       f"conjugate Normal-Inverse-Gamma prior ({prior}" + (f", g={g:.3g})" if prior == "g_prior" else ")")]
        ppc_ev = Evidence(kind="posterior_predictive_check", supports=not misfit,
                          description="posterior predictive p-values " + ", ".join(f"{k}: {v['p_value']:.2f}" for k, v in ppc.items()),
                          statistic={k: v["p_value"] for k, v in ppc.items()})
        if not best["features"]:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"The intercept-only model has the highest marginal likelihood (BF vs next = "
                              f"{np.exp(min(log_bf_next, 700)):.3g}); no feature is supported as a predictor of {target}.")
            result.claims.append(ScientificClaim(
                statement=f"No evidence that {', '.join(feats)} linearly predict {target} (intercept-only model preferred).",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[target, *feats],
                assumptions=assumptions, supporting_evidence=[Evidence(kind="bayes_factor", description="intercept-only model has "
                                                                     "the highest marginal likelihood", statistic={"log_bf_vs_next": float(log_bf_next)})],
                limitations=["a nonlinear relationship would not be detected by this model"]))
            return
        bf_label = _kass_raftery(log_bf_next)
        result.claims.append(ScientificClaim(
            statement=f"Best linear model for {target} uses {best['features']} (posterior probability "
                      f"{best['posterior_probability']:.3f}; Bayes factor vs next best = {np.exp(min(log_bf_next, 700)):.3g}, {bf_label}).",
            claim_type=ClaimType.MODEL_SELECTION,
            epistemic_status=EpistemicStatus.MODEL_SUPPORTED if (2 * log_bf_next >= 2 and not misfit) else EpistemicStatus.PROPOSED,
            variables=[target, *best["features"]], assumptions=[*assumptions, "uniform prior over feature subsets"],
            supporting_evidence=[Evidence(kind="bayes_factor", description=f"log BF best vs next = {log_bf_next:.3f}; vs null = "
                                          f"{log_bf_null:.3f}; vs full = {log_bf_full:.3f}",
                                          statistic={"log_bf_vs_next": float(log_bf_next), "log_bf_vs_null": float(log_bf_null),
                                                     "log_bf_vs_full": float(log_bf_full)}), *([ppc_ev] if not misfit else [])],
            contradictory_evidence=[ppc_ev] if misfit else [],
            limitations=["Bayes factors change with the prior scale (Lindley's paradox)", "only linear subsets were compared"],
            alternatives=[str(m["features"]) for m in models[1:4]],
            falsification_criteria=["the selected subset loses to another on new data from the same population"],
            data={"best_model": best, "inclusion_probabilities": incl, "top_models": models[:10]}))
        for c, f_i in zip(coef_table[1:], range(p), strict=True):
            lo, hi = c["ci95"]
            if lo <= 0 <= hi:
                continue
            f = feats[f_i]
            result.claims.append(ScientificClaim(
                statement=f"Coefficient of {f} on {target}: posterior mean {c['posterior_mean']:.4g}, 95% credible interval "
                          f"[{lo:.4g}, {hi:.4g}] (adjusted for the other features).",
                claim_type=ClaimType.PARAMETER,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if not misfit else EpistemicStatus.PROPOSED,
                variables=[target, f], assumptions=assumptions,
                supporting_evidence=[Evidence(kind="posterior", description=f"P(coef > 0 | data) = {c['prob_positive']:.4f}",
                                              statistic={"prob_positive": c["prob_positive"], "inclusion_probability": incl[f]})]
                + ([ppc_ev] if not misfit else []),
                contradictory_evidence=[ppc_ev] if misfit else [],
                limitations=["partial (adjusted) association; not a causal effect without a causal design"],
                falsification_criteria=[f"credible interval for {f} on new data excludes {c['posterior_mean']:.3g}"],
                validity_domain={f: [float(X[:, f_i].min()), float(X[:, f_i].max())]},
                uncertainty=[UncertaintyEstimate(quantity=f"coefficient of {f}", kind=UncertaintyKind.PARAMETER,
                                                 value=c["posterior_mean"], lower=lo, upper=hi, level=0.95,
                                                 method="exact marginal Student-t posterior of the conjugate NIG model",
                                                 interpretation="95% posterior credible interval given the model and prior")],
                data=c))
        result.summary = (f"Best subset {best['features']} (posterior prob. {best['posterior_probability']:.3f}); "
                          f"{len(result.claims) - 1} coefficients with 95% credible intervals excluding zero.")

    # ------------------------------------------------------------------ Metropolis
    def _algo_metropolis(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cfg = request.configuration
        model = cfg.get("model")
        params_cfg = cfg.get("parameters")
        if not isinstance(model, str) or not isinstance(params_cfg, dict) or not params_cfg:
            raise InputValidationError("metropolis needs configuration 'model' (expression) and 'parameters' ({name: prior spec})")
        pnames = [str(k) for k in params_cfg]
        expr = parse_expression(model, variables=list(frame.columns) + pnames, allow_new_symbols=True)
        free = sorted(str(s) for s in expr.free_symbols)
        feats = [s for s in free if s not in pnames]
        unknown = [s for s in feats if s not in frame.columns]
        if unknown:
            raise InputValidationError(f"model symbols {unknown} are neither data columns nor declared parameters")
        target = request.target_variables[0]
        M, _ = numeric_matrix(frame, [*feats, target] if feats else [target], min_rows=5)
        Xf, y = M[:, :-1], M[:, -1]
        f = to_callable(expr, [*feats, *pnames])
        priors = [_prior_logpdf(params_cfg[k] if isinstance(params_cfg[k], dict) else {}) for k in pnames]
        fixed_sigma = cfg.get("noise_sigma")
        est_sigma = fixed_sigma is None
        sig_prior = stats.halfnorm(scale=float(cfg.get("noise_prior_scale", 2 * np.std(y) or 1.0)))
        n = len(y)
        cols = [Xf[:, k] for k in range(Xf.shape[1])]

        def logpost(th: np.ndarray) -> float:
            lp = 0.0
            for pr, v in zip(priors, th[: len(pnames)], strict=True):
                lp += pr.logpdf(v)
            if not np.isfinite(lp):
                return -np.inf
            if est_sigma:
                s = np.exp(th[-1])
                lp += sig_prior.logpdf(s) + th[-1]  # Jacobian of log transform
            else:
                s = float(fixed_sigma)
            pred = f(*cols, *th[: len(pnames)]) if cols else f(*th[: len(pnames)]) * np.ones(n)
            r = y - pred
            if not np.all(np.isfinite(r)):
                return -np.inf
            return float(lp - n * np.log(s) - 0.5 * float(r @ r) / s ** 2)

        init = []
        for k, pr in zip(pnames, priors, strict=True):
            spec = params_cfg[k] if isinstance(params_cfg[k], dict) else {}
            init.append(float(spec.get("init", pr.median())))
        if est_sigma:
            init.append(np.log(np.std(y) or 1.0))
        x0 = np.array(init, float)
        if not np.isfinite(logpost(x0)):
            raise InputValidationError("initial parameter values have zero posterior density; set 'init' inside the prior support")
        opt = optimize.minimize(lambda t: -logpost(t) if np.isfinite(logpost(t)) else 1e300, x0, method="Nelder-Mead",
                                options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
        x_map = opt.x if np.isfinite(logpost(opt.x)) else x0
        n_chains = config_get(request, "n_chains", 4, lo=2, hi=16)
        n_samples = config_get(request, "n_samples", 2000, lo=200, hi=100_000)
        n_warmup = config_get(request, "n_warmup", 2000, lo=200, hi=100_000)
        rng = np.random.default_rng(request.random_seed)
        init_scale = 0.1 * (np.abs(x_map) + 0.1)
        chains = []
        accs = []
        for c in range(n_chains):
            start = x_map + init_scale * rng.standard_normal(len(x_map))
            tries = 0
            while not np.isfinite(logpost(start)) and tries < 50:
                start = x_map + 0.1 * init_scale * rng.standard_normal(len(x_map))
                tries += 1
            if not np.isfinite(logpost(start)):
                start = x_map

            def rep(fr, c=c):
                ctx.report((c + fr) / n_chains, f"chain {c + 1}/{n_chains}")

            draws, acc = rw_metropolis(logpost, start, n_warmup, n_samples, rng, init_scale, rep)
            chains.append(draws)
            accs.append(acc)
        C = np.stack(chains)  # (m, n, d)
        all_names = [*pnames, *(["sigma"] if est_sigma else [])]
        if est_sigma:
            C[:, :, -1] = np.exp(C[:, :, -1])
        summ = {}
        for k, nm in enumerate(all_names):
            ch = C[:, :, k]
            flat = ch.ravel()
            summ[nm] = {"mean": float(flat.mean()), "sd": float(flat.std()), "median": float(np.median(flat)),
                        "ci95": [float(np.quantile(flat, 0.025)), float(np.quantile(flat, 0.975))],
                        "rhat": split_rhat(ch), "ess": ess(ch), "map": float(np.exp(x_map[k]) if (est_sigma and nm == "sigma") else x_map[k])}
        max_rhat = max(s["rhat"] for s in summ.values())
        min_ess = min(s["ess"] for s in summ.values())
        converged = max_rhat < 1.05 and min_ess >= 100
        post_mean = np.array([summ[k]["mean"] for k in pnames])
        pred = f(*cols, *post_mean) if cols else f(*post_mean) * np.ones(n)
        resid = y - pred
        tss = float(np.sum((y - y.mean()) ** 2))
        r2v = 1 - float(resid @ resid) / tss if tss > 0 else float("nan")
        result.metrics.update(model=model, parameters=summ, acceptance_rates=accs, max_rhat=max_rhat, min_ess=min_ess,
                              converged=converged, n_chains=n_chains, n_samples=n_samples, n_warmup=n_warmup,
                              r2_at_posterior_mean=r2v)
        result.visualizations.append({"type": "line", "title": f"Trace of {all_names[0]} (chain 1, thinned)",
                                      "x": list(range(0, n_samples, max(1, n_samples // 1000))),
                                      "y": C[0, :: max(1, n_samples // 1000), 0].tolist(), "x_label": "iteration", "y_label": all_names[0]})
        result.visualizations.append({"type": "scatter", "title": "Residuals at posterior mean", "x": pred.tolist()[:5000],
                                      "y": resid.tolist()[:5000], "x_label": "fitted", "y_label": "residual"})
        assumptions = [f"{target} ~ Normal({model}, sigma²) with independent errors",
                       "priors as configured: " + ", ".join(f"{k}: {params_cfg[k]}" for k in pnames)]
        diag_ev = Evidence(kind="mcmc_diagnostics", supports=converged,
                           description=f"{n_chains} chains × {n_samples} draws; max split-R-hat {max_rhat:.3f}, min ESS {min_ess:.0f}",
                           statistic={"max_rhat": max_rhat, "min_ess": min_ess, "acceptance": accs})
        if not converged:
            result.status = RunStatus.INCONCLUSIVE
            result.warnings.append(f"MCMC not converged (max R-hat {max_rhat:.3f}, min ESS {min_ess:.0f}); increase n_samples/n_warmup "
                                   "or reparameterise; posterior summaries are unreliable")
        for nm in pnames:
            s = summ[nm]
            result.claims.append(ScientificClaim(
                statement=f"Posterior of {nm}: mean {s['mean']:.4g}, 95% credible interval [{s['ci95'][0]:.4g}, {s['ci95'][1]:.4g}]",
                claim_type=ClaimType.PARAMETER,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if converged else EpistemicStatus.UNRESOLVED,
                variables=[target, *feats], expression=model, assumptions=assumptions,
                supporting_evidence=[diag_ev] if converged else [], contradictory_evidence=[] if converged else [diag_ev],
                limitations=["conditional on the model form and priors", "random-walk Metropolis; check diagnostics"],
                falsification_criteria=["posterior predictive misfit on new data", "estimates shift strongly under reasonable priors"],
                uncertainty=[UncertaintyEstimate(quantity=nm, kind=UncertaintyKind.PARAMETER, value=s["mean"], lower=s["ci95"][0],
                                                 upper=s["ci95"][1], level=0.95,
                                                 method=f"equal-tailed quantiles of {n_chains}×{n_samples} random-walk Metropolis draws",
                                                 interpretation="95% posterior credible interval given model and priors",
                                                 details={"rhat": s["rhat"], "ess": s["ess"]})],
                data={"parameter": nm, **s}))
        result.summary = (f"MCMC for {target} = {model}: " + ", ".join(f"{k}={summ[k]['mean']:.4g}" for k in pnames)
                          + f" (max R-hat {max_rhat:.3f}, min ESS {min_ess:.0f}).")

    # ------------------------------------------------------------------ PyMC
    def _algo_pymc_linear(self, request, frame, ctx, result) -> None:  # pragma: no cover - optional dependency
        import pymc as pm

        X, y, feats, target = self._xy(request, frame)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        Z = (X - mu) / np.where(sd > 0, sd, 1)
        ysd = float(np.std(y)) or 1.0
        with pm.Model():
            b0 = pm.Normal("intercept", float(np.mean(y)), 10 * ysd)
            beta = pm.Normal("beta", 0.0, 10 * ysd, shape=Z.shape[1])
            sigma = pm.HalfNormal("sigma", 2 * ysd)
            pm.Normal("y", b0 + pm.math.dot(Z, beta), sigma, observed=y)
            idata = pm.sample(draws=config_get(request, "n_samples", 1000, lo=100), tune=config_get(request, "n_warmup", 1000, lo=100),
                              chains=config_get(request, "n_chains", 4, lo=2), random_seed=request.random_seed,
                              progressbar=False, compute_convergence_checks=False)
        B = np.asarray(idata.posterior["beta"].values) / sd  # (chains, draws, p) on original scale
        rh = [split_rhat(B[:, :, k]) for k in range(B.shape[2])]
        es = [ess(B[:, :, k]) for k in range(B.shape[2])]
        converged = max(rh) < 1.05 and min(es) >= 100
        for k, f in enumerate(feats):
            flat = B[:, :, k].ravel()
            lo, hi = np.quantile(flat, [0.025, 0.975])
            if lo <= 0 <= hi:
                continue
            result.claims.append(ScientificClaim(
                statement=f"Coefficient of {f} on {target}: posterior mean {flat.mean():.4g}, 95% CI [{lo:.4g}, {hi:.4g}] (PyMC NUTS)",
                claim_type=ClaimType.PARAMETER,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if converged else EpistemicStatus.UNRESOLVED,
                variables=[target, f], assumptions=["linear Gaussian model", "weakly informative Normal priors"],
                limitations=["adjusted association, not a causal effect"],
                uncertainty=[UncertaintyEstimate(quantity=f"coefficient of {f}", kind=UncertaintyKind.PARAMETER, value=float(flat.mean()),
                                                 lower=float(lo), upper=float(hi), level=0.95, method="NUTS posterior quantiles (PyMC)",
                                                 interpretation="95% posterior credible interval")],
                data={"rhat": rh[k], "ess": es[k]}))
        result.metrics.update(max_rhat=max(rh), min_ess=min(es), converged=converged)
        if not converged:
            result.status = RunStatus.INCONCLUSIVE
            result.warnings.append("NUTS diagnostics indicate non-convergence")
