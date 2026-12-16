"""Module 15: Scaling Law Discovery Engine.

Algorithms
----------
``power_law_distribution``  Heavy-tailed distributions following Clauset, Shalizi & Newman (2009):
        x_min chosen by minimising the Kolmogorov–Smirnov distance, continuous MLE
        α = 1 + n / Σ ln(x/x_min) or discrete MLE via the Hurwitz zeta function, a semi-parametric
        bootstrap goodness-of-fit p-value (x_min re-estimated in every replicate), a non-parametric
        bootstrap CI for α and x_min, and likelihood-ratio comparisons of the tail against the
        exponential, log-normal and stretched-exponential distributions (Vuong's test) and the power
        law with exponential cut-off (nested LR test). A power law is never inferred from a straight
        log–log plot.
``allometric``  Bivariate scaling y = a·x^b: OLS on log y vs log x with t-based CIs, a test for
        curvature (quadratic term in log x), and K-fold cross-validated comparison with linear
        (y = c + d·x) and exponential (y = a·e^{bx}) alternatives on held-out folds, on both the log
        scale and the raw scale; an alternative that is better on either scale defeats the power law.

Decision rules (conservative)
-----------------------------
* GoF p < 0.1 → the power law is ruled out.
* Any alternative significantly better (p < 0.1) → the power law is disfavoured.
* A power law is *statistically supported* only when GoF p ≥ 0.1, it beats every non-nested
  alternative significantly, the cut-off model is not significantly better and the tail spans at
  least ``min_decades`` decades. Otherwise, when it is not ruled out, the claim is only "power law
  not ruled out, but <alternatives> equally plausible" with status PROPOSED.

Limitations: data must be independent draws; the discrete sampler in the bootstrap uses Clauset's
approximation; the discrete alternatives are normalised by summation up to 10× the largest value.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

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
from usde.validation.splits import kfold_indices

from . import _powerlaw as pl


def _linear_logspace(x: np.ndarray, y: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """y = c + d·x fitted with the same multiplicative (log-scale) error model as the power law; returns [d, c]."""
    from scipy.optimize import least_squares

    d0, c0 = np.polyfit(x, y, 1)
    floor = float(y.min()) * 1e-3

    def res(p: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(p[1] + p[0] * x, floor)) - ly

    return least_squares(res, np.array([d0, c0])).x


_CLAUSET = "Clauset, Shalizi & Newman (2009) SIAM Review 51:661-703"


class ScalingLawDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="scaling_law_discovery",
        number=15,
        name="Scaling Law Discovery Engine",
        category="mathematical_and_physical_law",
        description="Tests power-law distributions rigorously (KS x_min, MLE, bootstrap GoF, likelihood-ratio tests) and bivariate allometric scaling against alternatives.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular"],
        algorithms=[
            algo(
                "power_law_distribution", "Clauset–Shalizi–Newman power-law analysis",
                "KS-minimising x_min, MLE α, semi-parametric bootstrap GoF, Vuong tests vs exponential, log-normal, stretched exponential and cut-off power law.",
                references=[_CLAUSET, "Vuong (1989) Econometrica 57:307-333"],
                parameters={
                    "discrete": {"type": "bool | 'auto'", "default": "auto"}, "n_boot": {"type": "int", "default": 100},
                    "n_boot_ci": {"type": "int", "default": 50}, "min_tail": {"type": "int", "default": 50},
                    "min_decades": {"type": "float", "default": 1.0}, "significance": {"type": "float", "default": 0.1},
                    "n_xmin": {"type": "int", "default": 60, "description": "number of x_min candidates scanned (same in every bootstrap replicate)"},
                },
                limitations=["needs independent observations", "bootstrap p-values have Monte-Carlo error ~ 1/sqrt(n_boot)"],
            ),
            algo(
                "allometric", "Allometric scaling y = a x^b",
                "Log–log OLS with CIs, curvature test and cross-validated comparison (log and raw error scales) with linear and exponential models.",
                references=["Warton et al. (2006) Biol. Rev. 81:259-291", "West, Brown & Enquist (1997) Science 276:122"],
                parameters={"k_folds": {"type": "int", "default": 5}, "margin": {"type": "float", "default": 0.05},
                            "min_decades": {"type": "float", "default": 1.0}},
                limitations=["OLS on logs assumes multiplicative errors in y and no error in x (use major-axis methods otherwise)"],
            ),
        ],
        input_schema={
            "power_law_distribution": "one positive numeric column (target_variables[0] or the only feature)",
            "allometric": "target_variables=[y], feature_variables=[x], both strictly positive",
        },
        output_claim_types=[ClaimType.SCALING, ClaimType.NULL_RESULT],
        validation_methodology="bootstrap goodness of fit, likelihood-ratio tests against alternative heavy/light tails, cross-validated model comparison",
        limitations=["a straight log–log plot is not evidence of a power law",
                     "log-normal and power-law tails are often statistically indistinguishable",
                     "scaling exponents over less than a decade are weakly constrained"],
        references=[_CLAUSET],
        resources=ResourceRequirements(typical_runtime_s=8),
        visualizations=["ccdf_loglog", "loglog_fit"],
    )

    # ------------------------------------------------------------------ helpers
    def _single(self, request: DiscoveryRequest, frame) -> tuple[np.ndarray, str]:
        cols = request.target_variables or request.feature_variables
        if len(cols) != 1:
            raise InputValidationError("power_law_distribution needs exactly one variable (target_variables=[col])")
        x, names = numeric_matrix(frame, cols, min_rows=20)
        x = x[:, 0]
        if np.any(x <= 0):
            raise InputValidationError(f"{names[0]} must be strictly positive for a power-law analysis ({int(np.sum(x <= 0))} non-positive values)")
        return x, names[0]

    # ------------------------------------------------------------------ distributions
    def _algo_power_law_distribution(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        x, name = self._single(request, frame)
        disc_cfg = request.configuration.get("discrete", "auto")
        discrete = bool(np.all(np.equal(np.mod(x, 1), 0))) if disc_cfg == "auto" else bool(disc_cfg)
        if discrete and np.any(np.mod(x, 1) != 0):
            raise InputValidationError("discrete=True but the data contain non-integer values")
        n_boot = config_get(request, "n_boot", 100, lo=10, hi=5000)
        n_boot_ci = config_get(request, "n_boot_ci", 50, lo=0, hi=2000)
        min_tail = config_get(request, "min_tail", 50, lo=10, hi=100000)
        min_dec = config_get(request, "min_decades", 1.0, lo=0.0, hi=10.0)
        sig = config_get(request, "significance", 0.1, lo=0.001, hi=0.5)
        n_xmin = config_get(request, "n_xmin", 60, lo=5, hi=1000)
        if len(x) < min_tail:
            raise InputValidationError(f"need at least min_tail={min_tail} observations, have {len(x)}")
        rng = np.random.default_rng(request.random_seed)
        ctx.report(0.02, "x_min scan")
        fit = pl.fit_power_law(x, discrete, min_tail=min_tail, n_xmin=n_xmin)
        tail = np.sort(x[x >= fit.xmin])
        decades = float(np.log10(tail.max() / fit.xmin))
        gof = pl.gof_bootstrap(x, fit, discrete, n_boot, rng, min_tail, n_xmin=n_xmin,
                               report=lambda f: ctx.report(0.05 + 0.5 * f, "bootstrap GoF"))
        ci = None
        if n_boot_ci > 0:
            a_b, xm_b = [], []
            for b in range(n_boot_ci):
                ctx.report(0.55 + 0.3 * b / n_boot_ci, "bootstrap CI")
                try:
                    fb = pl.fit_power_law(rng.choice(x, len(x), replace=True), discrete, min_tail=min_tail, n_xmin=n_xmin)
                except ValueError:
                    continue
                a_b.append(fb.alpha)
                xm_b.append(fb.xmin)
            if a_b:
                ci = {"alpha": [float(np.quantile(a_b, 0.025)), float(np.quantile(a_b, 0.975))], "alpha_sd": float(np.std(a_b)),
                      "xmin": [float(np.quantile(xm_b, 0.025)), float(np.quantile(xm_b, 0.975))], "n_successful": len(a_b)}
        ctx.report(0.88, "alternative distributions")
        l_pl = pl.loglik_power_law(tail, fit.xmin, fit.alpha, discrete)
        alts = pl.fit_alternatives(tail, fit.xmin, discrete)
        comparisons = {}
        for a_name, a in alts.items():
            v = pl.vuong(l_pl, a["loglik"], a["nested"])
            if a["nested"]:
                verdict = "alternative_better" if v["p_value"] < sig else "indistinguishable"
            elif v["p_value"] >= sig:
                verdict = "indistinguishable"
            else:
                verdict = "power_law_better" if v["R"] > 0 else "alternative_better"
            comparisons[a_name] = {**v, "params": a["params"], "verdict": verdict}
        asym_se = (fit.alpha - 1) / np.sqrt(fit.n_tail)
        result.metrics.update(
            discrete=discrete, n=len(x), xmin=fit.xmin, alpha=fit.alpha, alpha_asymptotic_se=float(asym_se), n_tail=fit.n_tail,
            ks_distance=fit.ks, gof_p_value=gof["p_value"], gof_n_boot=gof["n_successful"], tail_decades=decades,
            bootstrap_ci=ci, comparisons=comparisons,
        )
        # CCDF plot
        ccdf_y = 1.0 - np.arange(len(tail)) / len(tail)
        step = max(1, len(tail) // 2000)
        model_ccdf = ((tail / fit.xmin) ** (1 - fit.alpha)).tolist()
        result.visualizations.append({"type": "line", "title": "Tail CCDF (log–log) with fitted power law", "x": tail[::step].tolist(),
                                      "y": ccdf_y[::step].tolist(), "y_model": model_ccdf[::step], "log_x": True, "log_y": True,
                                      "x_label": name, "y_label": "P(X ≥ x | X ≥ x_min)"})
        result.visualizations.append({"type": "bar", "title": "Log-likelihood ratio power law vs alternative (R > 0 favours power law)",
                                      "x": list(comparisons), "y": [c["R"] for c in comparisons.values()], "x_label": "alternative", "y_label": "R"})
        better_alt = [k for k, c in comparisons.items() if c["verdict"] == "alternative_better"]
        indist = [k for k, c in comparisons.items() if c["verdict"] == "indistinguishable"]
        ev_gof = Evidence(kind="goodness_of_fit", supports=gof["p_value"] >= sig,
                          description=f"semi-parametric bootstrap KS test, {gof['n_successful']} replicates: p = {gof['p_value']:.3f}",
                          statistic={"ks": fit.ks, "p_value": gof["p_value"]})
        lr_ev = [Evidence(kind="likelihood_ratio_test", supports=c["verdict"] != "alternative_better",
                          description=f"power law vs {k}: R = {c['R']:.3g}, p = {c['p_value']:.3g} ({c['test']}) → {c['verdict'].replace('_', ' ')}",
                          statistic={"R": c["R"], "p_value": c["p_value"]}) for k, c in comparisons.items()]
        unc = [UncertaintyEstimate(quantity="alpha", kind=UncertaintyKind.PARAMETER, value=fit.alpha, lower=fit.alpha - 1.96 * asym_se,
                                   upper=fit.alpha + 1.96 * asym_se, level=0.95, method="asymptotic MLE standard error (α−1)/√n_tail",
                                   interpretation="conditional on the selected x_min")]
        if ci:
            unc.append(UncertaintyEstimate(quantity="alpha", kind=UncertaintyKind.SAMPLING, value=fit.alpha, lower=ci["alpha"][0],
                                           upper=ci["alpha"][1], level=0.95, method=f"non-parametric bootstrap ({ci['n_successful']} resamples, x_min re-estimated)",
                                           interpretation="includes x_min selection uncertainty"))
            unc.append(UncertaintyEstimate(quantity="x_min", kind=UncertaintyKind.SAMPLING, value=fit.xmin, lower=ci["xmin"][0],
                                           upper=ci["xmin"][1], level=0.95, method="non-parametric bootstrap", interpretation="range of KS-selected lower cut-offs"))
        common = dict(
            variables=[name],
            assumptions=["observations are independent and identically distributed", "the tail above x_min follows one distribution"],
            limitations=["power-law and log-normal tails are often indistinguishable with finite samples",
                         "x_min selection by KS can favour short tails", "no mechanism is implied"],
            falsification_criteria=["larger samples in which an alternative is significantly better",
                                    "bootstrap goodness-of-fit p < 0.1 on new data"],
            validity_domain={name: [fit.xmin, float(tail.max())]},
            uncertainty=unc,
            data={"alpha": fit.alpha, "xmin": fit.xmin, "n_tail": fit.n_tail, "gof_p_value": gof["p_value"], "comparisons":
                  {k: {kk: vv for kk, vv in c.items() if kk != "params"} | {"params": c["params"]} for k, c in comparisons.items()},
                  "tail_decades": decades, "discrete": discrete},
        )
        kind = "discrete" if discrete else "continuous"
        if gof["p_value"] < sig or better_alt:
            reason = (f"bootstrap goodness-of-fit p = {gof['p_value']:.3f} < {sig}" if gof["p_value"] < sig
                      else f"{', '.join(better_alt)} fit{'s' if len(better_alt) == 1 else ''} the tail significantly better")
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No power law in {name}: {reason}."
            result.claims.append(ScientificClaim(
                statement=f"The distribution of {name} is not supported as a power law above x_min = {fit.xmin:.4g} ({reason}).",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.CONTRADICTED,
                supporting_evidence=[e for e in [ev_gof, *lr_ev] if not e.supports], contradictory_evidence=[e for e in [ev_gof, *lr_ev] if e.supports],
                **common))
            return
        if decades < min_dec:
            result.warnings.append(f"tail spans only {decades:.2f} decades (< {min_dec}); scaling cannot be established over such a range")
        supported = not indist and decades >= min_dec
        if supported:
            statement = (f"{name} follows a {kind} power law P(x) ∝ x^(−{fit.alpha:.3f}) for x ≥ {fit.xmin:.4g} "
                         f"({fit.n_tail} tail points, {decades:.1f} decades); GoF p = {gof['p_value']:.2f} and it beats "
                         f"{', '.join(comparisons)} in likelihood-ratio tests")
            status = EpistemicStatus.STATISTICALLY_SUPPORTED
        else:
            caveats = []
            if indist:
                caveats.append(f"{', '.join(indist)} {'is' if len(indist) == 1 else 'are'} equally plausible")
            if decades < min_dec:
                caveats.append(f"the tail spans only {decades:.2f} decades")
            statement = (f"Power law not ruled out for {name} (α = {fit.alpha:.3f}, x ≥ {fit.xmin:.4g}, GoF p = {gof['p_value']:.2f}), "
                         f"but {' and '.join(caveats)}")
            status = EpistemicStatus.PROPOSED
        result.summary = statement + "."
        result.claims.append(ScientificClaim(
            statement=statement, claim_type=ClaimType.SCALING, epistemic_status=status,
            expression=f"x**(-{fit.alpha:.4g})", supporting_evidence=[ev_gof, *[e for e in lr_ev if e.supports]],
            contradictory_evidence=[e for e in lr_ev if not e.supports],
            alternatives=[f"{k} ({c['params']})" for k, c in comparisons.items() if c["verdict"] != "power_law_better"],
            **common))

    # ------------------------------------------------------------------ allometry
    def _algo_allometric(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        if len(request.target_variables) != 1 or len(request.feature_variables) != 1:
            raise InputValidationError("allometric needs target_variables=[y] and feature_variables=[x]")
        M, cols = numeric_matrix(frame, [request.feature_variables[0], request.target_variables[0]], min_rows=10)
        x, y = M[:, 0], M[:, 1]
        xn, yn = cols
        if np.any(x <= 0) or np.any(y <= 0):
            raise InputValidationError("allometric scaling needs strictly positive x and y")
        k = config_get(request, "k_folds", 5, lo=2, hi=20)
        margin = config_get(request, "margin", 0.05, lo=0.0, hi=1.0)
        min_dec = config_get(request, "min_decades", 1.0, lo=0.0, hi=10.0)
        n = len(x)
        lx, ly = np.log(x), np.log(y)
        res = stats.linregress(lx, ly)
        b, la = float(res.slope), float(res.intercept)
        tcrit = float(stats.t.ppf(0.975, n - 2))
        b_ci = [b - tcrit * res.stderr, b + tcrit * res.stderr]
        # curvature: quadratic term in log x
        Xq = np.column_stack([np.ones(n), lx - lx.mean(), (lx - lx.mean()) ** 2])
        beta, *_ = np.linalg.lstsq(Xq, ly, rcond=None)
        rq = ly - Xq @ beta
        s2 = float(rq @ rq) / (n - 3)
        se_q = float(np.sqrt(s2 * np.linalg.inv(Xq.T @ Xq)[2, 2]))
        p_curv = float(2 * stats.t.sf(abs(beta[2] / se_q), n - 3)) if se_q > 0 else 0.0
        floor = float(y.min()) / 10

        def cv_scores() -> dict[str, dict[str, float]]:
            errs: dict[str, list[float]] = {"power": [], "linear": [], "exponential": []}
            errs_raw: dict[str, list[float]] = {"power": [], "linear": [], "exponential": []}
            for tr, te in kfold_indices(n, k, seed=request.random_seed):
                pw = np.polyfit(lx[tr], ly[tr], 1)
                ln_log = _linear_logspace(x[tr], y[tr], ly[tr])
                ln_raw = np.polyfit(x[tr], y[tr], 1)
                ex = np.polyfit(x[tr], ly[tr], 1)
                preds = {"power": np.exp(np.polyval(pw, lx[te])), "linear": np.polyval(ln_log, x[te]),
                         "exponential": np.exp(np.polyval(ex, x[te]))}
                for m, pr in preds.items():
                    errs[m].extend((np.log(np.maximum(pr, floor)) - ly[te]).tolist())
                    raw = np.polyval(ln_raw, x[te]) if m == "linear" else pr
                    errs_raw[m].extend((raw - y[te]).tolist())
            return {m: {"log_rmse": float(np.sqrt(np.mean(np.square(errs[m])))), "rmse": float(np.sqrt(np.mean(np.square(errs_raw[m]))))}
                    for m in errs}

        cv = cv_scores()
        decades = float(np.log10(x.max() / x.min()))
        pw_err, pw_raw = cv["power"]["log_rmse"], cv["power"]["rmse"]
        # linear through the origin is itself a power law with b = 1
        linear_equiv = b_ci[0] <= 1 <= b_ci[1]
        # an alternative beats the power law if it is better by `margin` on either error scale
        beaten_by = [m for m in ("linear", "exponential")
                     if (cv[m]["log_rmse"] < pw_err * (1 - margin) or cv[m]["rmse"] < pw_raw * (1 - margin))
                     and not (m == "linear" and linear_equiv)]
        beats = {m: pw_err < cv[m]["log_rmse"] * (1 - margin) and pw_raw < cv[m]["rmse"] * (1 - margin)
                 for m in ("linear", "exponential")}
        best = min(cv, key=lambda m: cv[m]["log_rmse"])
        result.metrics.update(exponent=b, exponent_ci95=b_ci, prefactor=float(np.exp(la)), r2_loglog=float(res.rvalue**2),
                              curvature_coefficient=float(beta[2]), curvature_p_value=p_curv, cv=cv, best_model=best,
                              x_decades=decades, n=n)
        grid = np.geomspace(x.min(), x.max(), 100)
        result.visualizations.append({"type": "scatter", "title": f"log–log: {yn} vs {xn}", "x": x[:5000].tolist(), "y": y[:5000].tolist(),
                                      "x_fit": grid.tolist(), "y_fit": (np.exp(la) * grid**b).tolist(), "log_x": True, "log_y": True,
                                      "x_label": xn, "y_label": yn})
        result.visualizations.append({"type": "bar", "title": f"{k}-fold CV RMSE of log {yn}", "x": list(cv),
                                      "y": [cv[m]["log_rmse"] for m in cv], "x_label": "model", "y_label": "held-out log RMSE"})
        ev_cv = [Evidence(kind="held_out_validation", supports=beats[m] or (m == "linear" and linear_equiv),
                          description=(f"{k}-fold CV power vs {m}: log-RMSE {pw_err:.4g} vs {cv[m]['log_rmse']:.4g}, "
                                       f"RMSE {pw_raw:.4g} vs {cv[m]['rmse']:.4g}"),
                          statistic={"power": cv["power"], m: cv[m]}) for m in ("linear", "exponential")]
        ev_curv = Evidence(kind="statistical_test", supports=p_curv >= 0.01,
                           description=f"quadratic term in log x: {beta[2]:.3g} (p = {p_curv:.3g})", statistic={"p_value": p_curv})
        if beaten_by:
            best = min(beaten_by, key=lambda m: cv[m]["log_rmse"] / pw_err + cv[m]["rmse"] / pw_raw)
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No power-law scaling: the {best} model predicts held-out {yn} better."
            result.claims.append(ScientificClaim(
                statement=f"{yn} does not scale as a power of {xn}: the {best} model has lower cross-validated error "
                          f"(log-RMSE {cv[best]['log_rmse']:.3g} vs {pw_err:.3g}; RMSE {cv[best]['rmse']:.3g} vs {pw_raw:.3g})",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.CONTRADICTED, variables=[yn, xn],
                assumptions=["the compared models exhaust the plausible simple forms"],
                supporting_evidence=[e for e in ev_cv if not e.supports], limitations=["only three functional forms compared"],
                data={"cv": cv, "exponent_if_forced": b}))
            return
        strong = all(e.supports for e in ev_cv) and ev_curv.supports and decades >= min_dec
        if decades < min_dec:
            result.warnings.append(f"x spans only {decades:.2f} decades; the exponent is weakly constrained and alternatives hard to exclude")
        if not ev_curv.supports:
            result.warnings.append("significant curvature in log–log space: a pure power law is at best an approximation")
        stmt = f"{yn} ≈ {np.exp(la):.4g}·{xn}^{b:.3f} (exponent 95% CI [{b_ci[0]:.3f}, {b_ci[1]:.3f}], {decades:.1f} decades of {xn})"
        if not strong:
            weak = [e.description for e in [*ev_cv, ev_curv] if not e.supports]
            stmt += "; not conclusive: " + "; ".join(weak) if weak else f"; range below {min_dec} decades"
        result.summary = stmt
        result.claims.append(ScientificClaim(
            statement=stmt, claim_type=ClaimType.SCALING,
            epistemic_status=EpistemicStatus.MODEL_SUPPORTED if strong else EpistemicStatus.PROPOSED,
            variables=[yn, xn], expression=f"{np.exp(la):.6g}*{xn}**{b:.6g}",
            assumptions=["multiplicative (log-normal) errors in y", "negligible error in x", "independent observations"],
            supporting_evidence=[e for e in [*ev_cv, ev_curv] if e.supports],
            contradictory_evidence=[e for e in [*ev_cv, ev_curv] if not e.supports],
            limitations=["OLS slope is biased towards 0 when x is noisy (consider reduced major axis)",
                         "an empirical scaling relation, not a mechanism"],
            alternatives=[f"{m} (CV log-RMSE {cv[m]['log_rmse']:.3g})" for m in ("linear", "exponential")],
            falsification_criteria=[f"data outside [{x.min():.3g}, {x.max():.3g}] deviating from the fitted exponent",
                                    "significant curvature in log–log residuals with more data"],
            validity_domain={xn: [float(x.min()), float(x.max())]},
            uncertainty=[UncertaintyEstimate(quantity="scaling exponent b", kind=UncertaintyKind.PARAMETER, value=b, lower=b_ci[0],
                                             upper=b_ci[1], level=0.95, method="OLS on log–log data, t-distribution",
                                             interpretation="assumes homoscedastic Gaussian errors in log y")],
            data={"exponent": b, "prefactor": float(np.exp(la)), "cv": cv, "curvature_p_value": p_curv},
        ))
