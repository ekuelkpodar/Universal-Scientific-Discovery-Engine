"""Module 29: Propagation Discovery Engine.

Algorithms
----------
``compartmental_fit``  Fits SI, SIR and SEIR ODE models (simulation registry) to an incidence or prevalence
                       series by multi-start nonlinear least squares on the square-root scale (variance
                       stabilisation for counts). Parameters are fitted in log space (beta, gamma, sigma and
                       the initial number infected I0). Models are compared by AIC (Akaike weights).
                       Asymptotic covariance from the Jacobian gives parameter and R0 = beta/gamma
                       confidence intervals (delta method) and an identifiability report (parameter
                       correlations, condition number).
``r0_growth_rate``     Early exponential growth rate r from a log-linear fit of incidence over the growth
                       phase; R0 by Wallinga & Lipsitch (2007) for a gamma-distributed generation interval
                       (exponential by default: R0 = 1 + r·Tg); CI from the OLS interval of r.
``cascade_sizes``      Cascade-size distribution: Galton–Watson branching ratio (Poisson offspring, total
                       size ~ Borel) with bootstrap CI and a parametric-bootstrap goodness-of-fit test; tail
                       comparison power law (Clauset et al. 2009, KS-chosen x_min) vs exponential via the
                       Vuong likelihood-ratio test.
``hawkes_mle``         Univariate Hawkes process with exponential kernel λ(t) = μ + Σ αβ e^{−β(t−t_i)} by
                       maximum likelihood (Ozaki recursion). α is the branching ratio (mean offspring per
                       event). Wald CIs from a numerical Hessian; likelihood-ratio test against a homogeneous
                       Poisson process (boundary-corrected χ̄² p-value).

Identifiability notes: from a single incidence curve beta and gamma are strongly correlated before
the peak; sigma (SEIR) and gamma trade off; I0 and beta trade off early. These are reported as
warnings with the estimated correlation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import least_squares, minimize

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
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.simulation.registry import get_model
from usde.validation.metrics import aic, akaike_weights, gaussian_loglik, r2

REFS = {
    "km": "Kermack W.O. & McKendrick A.G. (1927) Proc. R. Soc. A 115:700",
    "wl": "Wallinga J. & Lipsitch M. (2007) Proc. R. Soc. B 274:599",
    "clauset": "Clauset A., Shalizi C.R. & Newman M.E.J. (2009) SIAM Rev. 51:661",
    "vuong": "Vuong Q.H. (1989) Econometrica 57:307",
    "hawkes": "Hawkes A.G. (1971) Biometrika 58:83",
    "ozaki": "Ozaki T. (1979) Ann. Inst. Stat. Math. 31:145",
    "harris": "Harris T.E. (1963) The Theory of Branching Processes",
    "chowell": "Chowell G. (2017) Infect. Dis. Model. 2:379",
}

_PARAMS = {"si": ["beta"], "sir": ["beta", "gamma"], "seir": ["beta", "sigma", "gamma"]}


def _excitation_sums(t: np.ndarray, b: float) -> np.ndarray:
    """A_i = Σ_{j<i} exp(-b (t_i - t_j)), vectorised in blocks so that exponents stay below e^600."""
    n = len(t)
    A = np.empty(n)
    carry, s = 0.0, 0
    span = 600.0 / b
    while s < n:
        e = int(np.searchsorted(t, t[s] + span, side="right"))
        e = max(e, s + 1)
        ref = t[s]
        w = np.exp(b * (t[s:e] - ref))
        excl = np.concatenate([[0.0], np.cumsum(w)[:-1]])
        A[s:e] = np.exp(-b * (t[s:e] - ref)) * (carry + excl)
        if e < n:
            carry = float(np.exp(-b * (t[e] - ref)) * (carry + w.sum()))
        s = e
    return A


def _hawkes_nll(theta: np.ndarray, t: np.ndarray, T: float) -> float:
    mu, a, b = np.exp(theta[0]), 1 / (1 + np.exp(-theta[1])), np.exp(theta[2])
    if not np.isfinite(b) or b <= 0 or b > 1e8:
        return 1e300
    A = _excitation_sums(t, b)
    lam = mu + a * b * A
    comp = mu * T + a * np.sum(1 - np.exp(-b * (T - t)))
    return float(-(np.sum(np.log(lam)) - comp))


def _num_hessian(f, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


class PropagationDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="propagation_discovery",
        number=29,
        name="Propagation Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Characterises spreading processes: compartmental model comparison with R0 and identifiability, growth-rate R0, "
                    "cascade-size branching analysis and self-exciting (Hawkes) event dynamics.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "event_times", "cascades"],
        algorithms=[
            algo("compartmental_fit", "SI / SIR / SEIR fit and comparison",
                 "Multi-start least squares (sqrt scale) through the simulation registry; AIC comparison; R0 CI; identifiability.",
                 references=[REFS["km"], REFS["chowell"]],
                 parameters={"population": {"type": "float", "required": True}, "observable": {"default": "incidence"},
                             "models": {"default": ["si", "sir", "seir"]}, "n_starts": {"type": "int", "default": 4}},
                 limitations=["deterministic models; process noise and reporting delays are ignored",
                              "under-reporting is not modelled (population = effectively susceptible pool)"]),
            algo("r0_growth_rate", "R0 from the early growth rate", "Log-linear growth rate with the Wallinga–Lipsitch relation.",
                 references=[REFS["wl"]],
                 parameters={"generation_interval_mean": {"type": "float", "required": True},
                             "generation_interval_sd": {"type": "float", "default": "= mean (exponential)"},
                             "fit_until_fraction_of_peak": {"type": "float", "default": 0.5}},
                 limitations=["requires a clean exponential phase", "depends on the assumed generation-interval distribution"]),
            algo("cascade_sizes", "Cascade-size distribution analysis",
                 "Branching ratio (Borel), parametric-bootstrap GOF, power-law vs exponential tail (Vuong).",
                 references=[REFS["harris"], REFS["clauset"], REFS["vuong"]],
                 parameters={"size_column": {"default": "target_variables[0]"}, "n_boot": {"type": "int", "default": 200}},
                 limitations=["assumes single-seed cascades with i.i.d. Poisson offspring for the branching ratio"]),
            algo("hawkes_mle", "Hawkes process MLE (exponential kernel)",
                 "Maximum likelihood μ, branching ratio α, decay β; LRT against Poisson.",
                 references=[REFS["hawkes"], REFS["ozaki"]],
                 parameters={"t_end": {"type": "float", "default": "last event time"}, "max_events": {"type": "int", "default": 20000}},
                 limitations=["univariate, stationary background rate", "exponential kernel only"]),
        ],
        input_schema={"target_variables": "[incidence/prevalence series | cascade sizes | event times]",
                      "time_variable": "time column (compartmental_fit, r0_growth_rate)"},
        output_claim_types=[ClaimType.PROPAGATION, ClaimType.PARAMETER, ClaimType.MODEL_SELECTION, ClaimType.NULL_RESULT],
        validation_methodology="AIC with Akaike weights, asymptotic and bootstrap CIs, parametric-bootstrap goodness of fit, "
                               "likelihood-ratio tests against non-propagating (Poisson) nulls",
        limitations=["fitted transmission parameters are conditional on the assumed model structure",
                     "single outbreaks rarely identify all parameters; see identifiability warnings"],
        references=list(REFS.values()),
        resources=ResourceRequirements(typical_runtime_s=10),
        visualizations=["model_fits", "cascade_ccdf", "intensity"],
    )

    # ------------------------------------------------------------------ compartmental
    def _predict(self, model_id: str, theta: np.ndarray, t_rel: np.ndarray, N: float, observable: str, dt: float) -> np.ndarray:
        names = _PARAMS[model_id]
        vals = np.exp(theta)
        params = dict(zip(names, vals[: len(names)], strict=True))
        i0 = float(min(vals[-1], 0.5 * N))
        init = {"S": N - i0, "I": i0}
        if model_id in ("sir", "seir"):
            init["R"] = 0.0
        if model_id == "seir":
            init["E"] = 0.0
        te = np.concatenate([[0.0], t_rel + dt]) if observable == "incidence" else t_rel
        df = get_model(model_id).simulate(params, init, t_max=float(te[-1]), t_eval=te, rtol=1e-5, atol=1e-7)
        if observable == "prevalence":
            return df["I"].to_numpy()
        cum = N - df["S"].to_numpy()
        return np.diff(cum)

    def _algo_compartmental_fit(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        from .dynamical import series_from_frame

        t, y, col = series_from_frame(request, frame, min_len=10)
        N = request.configuration.get("population")
        try:
            N = float(N)
        except (TypeError, ValueError):
            raise InputValidationError("compartmental_fit needs configuration.population (number of susceptible hosts)") from None
        if not np.isfinite(N) or N <= 0:
            raise InputValidationError("population must be positive")
        if np.any(y < 0):
            raise InputValidationError("counts must be non-negative")
        if y.max() > N:
            raise InputValidationError("observed counts exceed the population")
        observable = request.configuration.get("observable", "incidence")
        if observable not in ("incidence", "prevalence"):
            raise InputValidationError("observable must be 'incidence' or 'prevalence'")
        models = request.configuration.get("models") or ["si", "sir", "seir"]
        bad = [m for m in models if m not in _PARAMS]
        if bad:
            raise InputValidationError(f"unknown models {bad}; choose from {list(_PARAMS)}")
        dt = float(np.mean(np.diff(t)))
        t_rel = t - t[0]
        n_starts = config_get(request, "n_starts", 4, lo=1, hi=50)
        rng = np.random.default_rng(request.random_seed)
        sy = np.sqrt(y)
        fits: dict[str, dict[str, Any]] = {}
        horizon = max(t_rel[-1], dt)
        for mi, m in enumerate(models):
            names = [*_PARAMS[m], "I0"]
            lo = np.log([1e-3 / dt] * len(_PARAMS[m]) + [1e-3])
            hi = np.log([20.0 / dt] * len(_PARAMS[m]) + [max(0.2 * N, 2.0)])
            best = None
            for k in range(n_starts):
                ctx.report((mi + k / n_starts) / len(models), f"fitting {m}")
                rates = rng.uniform(np.log(1.0 / horizon), np.log(2.0 / dt), len(_PARAMS[m]))
                x0 = np.clip(np.concatenate([rates, [np.log(max(y[0], 1.0))]]), lo + 1e-6, hi - 1e-6)

                def resid(th, m=m):
                    try:
                        pred = self._predict(m, th, t_rel, N, observable, dt)
                    except Exception:  # noqa: BLE001 - failed integrations are penalised
                        return np.full(len(y), 1e3)
                    return np.sqrt(np.clip(pred, 0, None)) - sy

                try:
                    fit = least_squares(resid, x0, bounds=(lo, hi), x_scale=1.0, max_nfev=200)
                except Exception:  # noqa: BLE001
                    continue
                if best is None or fit.cost < best.cost:
                    best = fit
            if best is None:
                continue
            pred = self._predict(m, best.x, t_rel, N, observable, dt)
            res = np.sqrt(np.clip(pred, 0, None)) - sy
            k = len(names) + 1
            ll = gaussian_loglik(sy, np.sqrt(np.clip(pred, 0, None)))
            J = best.jac
            s2 = float(np.sum(res**2) / max(len(y) - len(names), 1))
            try:
                cov = s2 * np.linalg.inv(J.T @ J)
                cond = float(np.linalg.cond(J.T @ J))
            except np.linalg.LinAlgError:
                cov, cond = np.full((len(names), len(names)), np.nan), float("inf")
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = cov / np.outer(se, se)
            fits[m] = {"names": names, "theta": best.x, "params": dict(zip(names, np.exp(best.x).tolist(), strict=True)),
                       "se_log": dict(zip(names, se.tolist(), strict=True)), "cov": cov, "corr": corr, "cond": cond,
                       "aic": aic(ll, k), "r2_sqrt": r2(sy, np.sqrt(np.clip(pred, 0, None))), "pred": pred}
        if not fits:
            raise InputValidationError("no compartmental model could be fitted")
        w = akaike_weights([f["aic"] for f in fits.values()])
        for f, wi in zip(fits.values(), w, strict=True):
            f["akaike_weight"] = wi
        best_m = min(fits, key=lambda m: fits[m]["aic"])
        bf = fits[best_m]
        result.metrics["models"] = {m: {"params": f["params"], "aic": f["aic"], "akaike_weight": f["akaike_weight"],
                                        "r2_sqrt_scale": f["r2_sqrt"], "condition_number": f["cond"],
                                        "correlation": np.nan_to_num(f["corr"]).round(4).tolist(), "param_order": f["names"]}
                                    for m, f in fits.items()}
        result.metrics["best_model"] = best_m
        result.visualizations.append({"type": "line", "title": f"{col}: observed and fitted ({best_m.upper()})", "x": t.tolist(),
                                      "y": y.tolist(), "y2": bf["pred"].tolist(), "x_label": "time", "y_label": col})
        ident = []
        for m, f in fits.items():
            for i in range(len(f["names"])):
                for j in range(i + 1, len(f["names"])):
                    c = f["corr"][i, j]
                    if np.isfinite(c) and abs(c) > 0.95:
                        ident.append(f"{m.upper()}: {f['names'][i]} and {f['names'][j]} are nearly non-identifiable (correlation {c:.3f})")
            if not np.isfinite(f["cond"]) or f["cond"] > 1e8:
                ident.append(f"{m.upper()}: ill-conditioned information matrix (condition number {f['cond']:.2g})")
        result.warnings.extend(ident)
        result.metrics["identifiability_notes"] = ident
        if bf["r2_sqrt"] < 0.7:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No compartmental model describes {col} (best {best_m.upper()}, R² on sqrt scale {bf['r2_sqrt']:.2f})."
            result.claims.append(ScientificClaim(
                statement=f"{col} is not described by SI, SIR or SEIR dynamics.", claim_type=ClaimType.NULL_RESULT,
                epistemic_status=EpistemicStatus.UNRESOLVED, variables=[col],
                assumptions=["closed homogeneous population", "deterministic dynamics"],
                limitations=["multiple waves, interventions or reporting artefacts are not modelled"],
                data={"best_model": best_m, "r2_sqrt": bf["r2_sqrt"]}))
            return
        unc = []
        p = bf["params"]
        for name in bf["names"]:
            s = bf["se_log"][name]
            if np.isfinite(s):
                unc.append(UncertaintyEstimate(quantity=name, kind=UncertaintyKind.PARAMETER, value=p[name],
                                               lower=float(p[name] * np.exp(-1.96 * s)), upper=float(p[name] * np.exp(1.96 * s)), level=0.95,
                                               method="asymptotic covariance s²(JᵀJ)⁻¹ of the sqrt-scale least-squares fit, log-parameter Wald interval",
                                               interpretation="approximate 95% interval conditional on the model structure"))
        r0 = None
        if "gamma" in p:
            ib, ig = bf["names"].index("beta"), bf["names"].index("gamma")
            v = bf["cov"][ib, ib] + bf["cov"][ig, ig] - 2 * bf["cov"][ib, ig]
            r0 = p["beta"] / p["gamma"]
            if np.isfinite(v) and v >= 0:
                unc.append(UncertaintyEstimate(quantity="R0 = beta/gamma", kind=UncertaintyKind.PARAMETER, value=r0,
                                               lower=float(r0 * np.exp(-1.96 * np.sqrt(v))), upper=float(r0 * np.exp(1.96 * np.sqrt(v))),
                                               level=0.95, method="delta method on log(beta) - log(gamma) with the asymptotic covariance",
                                               interpretation="basic reproduction number in a fully susceptible, homogeneously mixing population"))
            result.metrics["R0"] = r0
        weight = bf["akaike_weight"]
        status = EpistemicStatus.MODEL_SUPPORTED if (weight >= 0.7 and not any(best_m.upper() in s for s in ident)) else EpistemicStatus.PROPOSED
        if weight < 0.7:
            result.warnings.append(f"model selection is uncertain (Akaike weight of {best_m.upper()} = {weight:.2f})")
        result.summary = (f"{best_m.upper()} best describes {col} (Akaike weight {weight:.2f}, R² sqrt-scale {bf['r2_sqrt']:.3f})"
                          + (f"; R0 ≈ {r0:.2f}" if r0 is not None else "") + ".")
        result.claims.append(ScientificClaim(
            statement=f"The spread is best described by a {best_m.upper()} model" + (f" with R0 ≈ {r0:.2f}" if r0 is not None else "") + ".",
            claim_type=ClaimType.PROPAGATION, epistemic_status=status, variables=[col],
            expression={"si": "dI/dt = beta S I/N", "sir": "dS/dt=-beta S I/N, dI/dt=beta S I/N - gamma I",
                        "seir": "dS/dt=-beta S I/N, dE/dt=beta S I/N - sigma E, dI/dt=sigma E - gamma I"}[best_m],
            assumptions=["homogeneous mixing in a closed population of the given size", "exponentially distributed stage durations",
                         "counts with variance roughly proportional to the mean (sqrt-scale least squares)"],
            supporting_evidence=[Evidence(kind="model_comparison", description=f"AIC weights {dict(zip(fits, np.round(w, 3).tolist(), strict=True))}",
                                          statistic={m: f["aic"] for m, f in fits.items()})],
            contradictory_evidence=[Evidence(kind="identifiability", supports=False, description=s) for s in ident if best_m.upper() in s],
            limitations=["parameters are conditional on the assumed model", "process noise and reporting delays are ignored"],
            alternatives=[m.upper() for m in fits if m != best_m],
            falsification_criteria=["future incidence outside the fitted model's trajectory", "independent estimates of the infectious period disagree"],
            uncertainty=unc,
            data={"model": best_m, "params": p, "R0": r0, "akaike_weights": dict(zip(fits, w, strict=True))},
        ))

    # ------------------------------------------------------------------ R0 from growth rate
    def _algo_r0_growth_rate(self, request, frame, ctx, result) -> None:
        from .dynamical import series_from_frame

        t, y, col = series_from_frame(request, frame, min_len=6)
        tg = request.configuration.get("generation_interval_mean")
        try:
            tg = float(tg)
        except (TypeError, ValueError):
            raise InputValidationError("r0_growth_rate needs configuration.generation_interval_mean") from None
        sd = float(request.configuration.get("generation_interval_sd", tg))
        if tg <= 0 or sd <= 0:
            raise InputValidationError("generation interval mean and sd must be positive")
        frac = config_get(request, "fit_until_fraction_of_peak", 0.5, lo=0.05, hi=1.0)
        ipk = int(np.argmax(y))
        end = int(np.argmax(y[: ipk + 1] >= frac * y[ipk])) if ipk > 0 else 0
        end = max(end, 4)
        mask = (np.arange(len(y)) <= end) & (y > 0)
        if mask.sum() < 4:
            raise InputValidationError("too few positive counts in the growth phase")
        res = stats.linregress(t[mask], np.log(y[mask]))
        r, se = float(res.slope), float(res.stderr)
        tcrit = stats.t.ppf(0.975, mask.sum() - 2)

        def R(rr: float) -> float:
            k = (tg / sd) ** 2
            return float((1 + rr * sd**2 / tg) ** k) if 1 + rr * sd**2 / tg > 0 else float("nan")

        lo, hi = R(r - tcrit * se), R(r + tcrit * se)
        R0 = R(r)
        result.metrics.update(growth_rate=r, growth_rate_se=se, doubling_time=float(np.log(2) / r) if r > 0 else None,
                              R0=R0, R0_ci95=[lo, hi], n_points_fitted=int(mask.sum()), r_squared=float(res.rvalue**2))
        result.visualizations.append({"type": "scatter", "title": "Early growth (log scale)", "x": t[mask].tolist(),
                                      "y": np.log(y[mask]).tolist(), "x_label": "time", "y_label": f"log {col}"})
        if not (r - tcrit * se > 0):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No significant exponential growth (r = {r:.3g} ± {tcrit * se:.2g})."
            result.claims.append(ScientificClaim(statement=f"No supercritical spread (R0 > 1) is supported by the early growth of {col}.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 assumptions=["the fitted window is the initial growth phase"],
                                                 limitations=["short windows give imprecise growth rates"], data=result.metrics.copy()))
            return
        result.summary = f"Early growth rate r = {r:.3g}/time (doubling {np.log(2) / r:.3g}); R0 ≈ {R0:.2f} (95% CI {lo:.2f}–{hi:.2f})."
        result.claims.append(ScientificClaim(
            statement=f"The early growth of {col} implies R0 ≈ {R0:.2f} (95% CI {lo:.2f}–{hi:.2f}) for the assumed generation interval.",
            claim_type=ClaimType.PARAMETER, epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=[col],
            assumptions=["exponential growth in a fully susceptible population", f"gamma-distributed generation interval (mean {tg}, sd {sd})",
                         "constant reporting fraction"],
            supporting_evidence=[Evidence(kind="regression", description=f"log-linear fit R² = {res.rvalue**2:.3f} on {mask.sum()} points",
                                          statistic={"r": r, "se": se})],
            limitations=["R0 depends strongly on the assumed generation interval", "early stochasticity and reporting changes bias r"],
            falsification_criteria=["growth rate changes without intervention", "serial-interval data inconsistent with the assumption"],
            uncertainty=[UncertaintyEstimate(quantity="R0", kind=UncertaintyKind.PARAMETER, value=R0, lower=lo, upper=hi, level=0.95,
                                             method="Wallinga–Lipsitch transform of the OLS 95% interval of the growth rate",
                                             interpretation="excludes uncertainty about the generation-interval distribution")],
            data=result.metrics.copy(),
        ))

    # ------------------------------------------------------------------ cascades
    def _algo_cascade_sizes(self, request, frame, ctx, result) -> None:
        col = request.configuration.get("size_column") or (request.target_variables[0] if request.target_variables else "size")
        if col not in frame.columns:
            raise InputValidationError(f"cascade size column {col!r} not found")
        s = frame[col].dropna().to_numpy(float)
        if len(s) < 30:
            raise InputValidationError("need at least 30 cascades")
        if np.any(s < 1) or np.any(np.abs(s - np.round(s)) > 1e-9):
            raise InputValidationError("cascade sizes must be positive integers")
        s = s.astype(int)
        mean = float(s.mean())
        Rhat = 1 - 1 / mean
        rng = np.random.default_rng(request.random_seed)
        n_boot = config_get(request, "n_boot", 200, lo=20, hi=5000)
        boots = [1 - 1 / rng.choice(s, len(s)).mean() for _ in range(n_boot)]
        lo, hi = np.quantile(boots, [0.025, 0.975])

        def borel_sample(R: float, n: int) -> np.ndarray:
            out = np.empty(n, int)
            for i in range(n):
                tot, gen = 1, 1
                while gen > 0 and tot < 100000:
                    gen = int(rng.poisson(R * gen))
                    tot += gen
                out[i] = tot
            return out

        def ks_disc(a: np.ndarray, R: float) -> float:
            k = np.arange(1, max(a.max(), 2) + 1)
            with np.errstate(all="ignore"):
                logp = -R * k + (k - 1) * np.log(max(R, 1e-300) * k) - np.array([np.sum(np.log(np.arange(1, kk + 1))) for kk in k])
            cdf = np.cumsum(np.exp(logp)) if R > 0 else np.ones(len(k))
            emp = np.searchsorted(np.sort(a), k, side="right") / len(a)
            return float(np.max(np.abs(emp - cdf)))

        gof_p = None
        if 0 <= Rhat < 0.98:
            d0 = ks_disc(s, Rhat)
            ds = []
            for _ in range(config_get(request, "n_gof", 100, lo=20, hi=2000)):
                b = borel_sample(Rhat, len(s))
                ds.append(ks_disc(b, 1 - 1 / b.mean()))
            gof_p = float((1 + np.sum(np.asarray(ds) >= d0)) / (len(ds) + 1))
        tail = self._tail(s)
        result.metrics.update(n_cascades=len(s), mean_size=mean, max_size=int(s.max()), branching_ratio=Rhat,
                              branching_ratio_ci95=[float(lo), float(hi)], borel_gof_p=gof_p, tail=tail)
        u, c = np.unique(s, return_counts=True)
        ccdf = 1 - np.cumsum(c) / c.sum() + c / c.sum()
        result.visualizations.append({"type": "scatter", "title": "Cascade size CCDF (log-log)", "x": np.log10(u).tolist(),
                                      "y": np.log10(ccdf).tolist(), "x_label": "log10 size", "y_label": "log10 P(S ≥ s)"})
        claims_ok = False
        if lo > 0.02:
            claims_ok = True
            fits = gof_p is not None and gof_p > 0.05
            result.claims.append(ScientificClaim(
                statement=f"Cascades propagate with a branching ratio R ≈ {Rhat:.3f} (95% CI {lo:.3f}–{hi:.3f}); "
                          + ("subcritical" if hi < 1 else "near-critical") + " spreading.",
                claim_type=ClaimType.PROPAGATION,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if fits else EpistemicStatus.PROPOSED, variables=[col],
                assumptions=["single-seed cascades", "Galton–Watson branching with i.i.d. Poisson offspring (Borel total size)"],
                supporting_evidence=[Evidence(kind="goodness_of_fit", supports=bool(fits),
                                              description=f"parametric-bootstrap KS test of the Borel law, p = {gof_p}",
                                              statistic={"p_value": gof_p})] if gof_p is not None else [],
                limitations=["network structure (heterogeneous degrees, saturation) violates the i.i.d. offspring assumption",
                             "R estimated from mean size is sensitive to the largest cascades"],
                falsification_criteria=["mean cascade size inconsistent with R on new cascades"],
                uncertainty=[UncertaintyEstimate(quantity="branching ratio", kind=UncertaintyKind.PARAMETER, value=Rhat, lower=float(lo),
                                                 upper=float(hi), level=0.95, method=f"nonparametric bootstrap of cascades ({n_boot} resamples)",
                                                 interpretation="mean offspring per active node under the branching-process model")],
                data={"branching_ratio": Rhat, "ci95": [float(lo), float(hi)], "borel_gof_p": gof_p},
            ))
        if tail and tail["vuong_p"] < 0.05 and tail["vuong_R"] > 0:
            claims_ok = True
            result.claims.append(ScientificClaim(
                statement=f"Cascade sizes have a heavy (power-law-like) tail, exponent α ≈ {tail['alpha']:.2f} above x_min = {tail['xmin']}.",
                claim_type=ClaimType.PROPAGATION, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
                assumptions=["independent cascades", "continuous approximation of the discrete power law"],
                supporting_evidence=[Evidence(kind="likelihood_ratio", description=f"Vuong test power law vs exponential, p = {tail['vuong_p']:.3g}",
                                              statistic=tail)],
                limitations=["power-law tails are hard to distinguish from lognormal or truncated forms", "few tail observations"],
                falsification_criteria=["exponential or lognormal tail preferred on larger samples"],
                data=tail,
            ))
        if not claims_ok:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"Cascades are essentially non-propagating (branching ratio {Rhat:.3f}, 95% CI {lo:.3f}–{hi:.3f})."
            result.claims.append(ScientificClaim(statement=f"No propagation beyond the seed is supported for {col}.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 assumptions=["single-seed cascades"], limitations=["rare large cascades may be unobserved"],
                                                 data=result.metrics.copy()))
            return
        result.summary = f"Branching ratio {Rhat:.3f} (95% CI {lo:.3f}–{hi:.3f}); mean cascade size {mean:.2f}."

    @staticmethod
    def _tail(s: np.ndarray) -> dict[str, Any] | None:
        u = np.unique(s)
        if len(u) < 5:
            return None
        best = None
        for xmin in u[: max(1, len(u) - 3)]:
            x = s[s >= xmin].astype(float)
            if len(x) < 20:
                break
            alpha = 1 + len(x) / np.sum(np.log(x / (xmin - 0.5)))
            xs = np.sort(x)
            cdf_e = np.arange(1, len(xs) + 1) / len(xs)
            cdf_m = 1 - (xs / (xmin - 0.5)) ** (1 - alpha)
            D = float(np.max(np.abs(cdf_e - cdf_m)))
            if best is None or D < best[0]:
                best = (D, xmin, alpha, x)
        if best is None:
            return None
        D, xmin, alpha, x = best
        lp = np.log(alpha - 1) - np.log(xmin - 0.5) - alpha * np.log(x / (xmin - 0.5))
        lam = 1 / np.mean(x - (xmin - 0.5))
        le = np.log(lam) - lam * (x - (xmin - 0.5))
        d = lp - le
        R = float(d.sum())
        sd = float(d.std(ddof=1)) if len(d) > 1 else np.nan
        z = R / (np.sqrt(len(d)) * sd) if sd and sd > 0 else 0.0
        p = float(2 * stats.norm.sf(abs(z)))
        return {"xmin": int(xmin), "alpha": float(alpha), "ks_distance": D, "n_tail": int(len(x)), "vuong_R": R, "vuong_p": p}

    # ------------------------------------------------------------------ Hawkes
    def _algo_hawkes_mle(self, request, frame, ctx, result) -> None:
        col = request.target_variables[0] if request.target_variables else (request.time_variable or "t")
        if col not in frame.columns:
            raise InputValidationError(f"event-time column {col!r} not found")
        t = np.sort(frame[col].dropna().to_numpy(float))
        if len(t) < 20:
            raise InputValidationError("need at least 20 events")
        mx = config_get(request, "max_events", 20000, lo=100, hi=200000)
        if len(t) > mx:
            raise InputValidationError(f"more than {mx} events; raise max_events or subsample")
        t0 = float(request.configuration.get("t_start", min(0.0, t[0])))
        T = float(request.configuration.get("t_end", t[-1])) - t0
        t = t - t0
        if T <= 0 or t[-1] > T + 1e-9:
            raise InputValidationError("t_end must not precede the last event")
        rate = len(t) / T
        best = None
        rng = np.random.default_rng(request.random_seed)
        for k in range(config_get(request, "n_starts", 5, lo=1, hi=50)):
            ctx.report(k / 5, "likelihood optimisation")
            x0 = np.array([np.log(rate * rng.uniform(0.2, 0.9)), rng.normal(0, 1), np.log(rng.uniform(0.2, 5) / np.median(np.diff(t)) + 1e-9)])
            res = minimize(_hawkes_nll, x0, args=(t, T), method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-8})
            if best is None or res.fun < best.fun:
                best = res
        th = best.x
        mu, a, b = float(np.exp(th[0])), float(1 / (1 + np.exp(-th[1]))), float(np.exp(th[2]))
        nll1 = float(best.fun)
        nll0 = float(-(len(t) * np.log(rate) - rate * T))
        LR = max(0.0, 2 * (nll0 - nll1))
        p = float(0.5 * stats.chi2.sf(LR, 1)) if LR > 0 else 0.5
        H = _num_hessian(lambda z: _hawkes_nll(z, t, T), th)
        try:
            cov = np.linalg.inv(H)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            se = np.full(3, np.nan)

        def logit_ci(v, s):
            lo_, hi_ = v - 1.96 * s, v + 1.96 * s
            return float(1 / (1 + np.exp(-lo_))), float(1 / (1 + np.exp(-hi_)))
        a_lo, a_hi = logit_ci(th[1], se[1]) if np.isfinite(se[1]) else (np.nan, np.nan)
        result.metrics.update(mu=mu, branching_ratio=a, beta=b, branching_ratio_ci95=[a_lo, a_hi], log_likelihood=-nll1,
                              poisson_log_likelihood=-nll0, lr_statistic=LR, p_value=p, n_events=len(t), stationary_rate=mu / (1 - a))
        grid = np.linspace(0, T, 400)
        lam = np.array([mu + a * b * np.sum(np.exp(-b * (g - t[t < g]))) for g in grid])
        result.visualizations.append({"type": "line", "title": "Fitted conditional intensity", "x": (grid + t0).tolist(), "y": lam.tolist(),
                                      "x_label": "time", "y_label": "λ(t)"})
        memory = 1.0 / (b * T)  # excitation decay time as a fraction of the observation window
        result.metrics["excitation_memory_fraction"] = memory
        if p < 0.05 and (memory > 0.1 or a > 0.98):
            # kernel decays over a large part of the record (or explosive fit): the "excitation" is
            # indistinguishable from a slow trend in the background rate, so no self-excitation claim
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"Hawkes fit is not identifiable: excitation decay time 1/β = {1 / b:.3g} is {memory:.0%} of the "
                              f"record (branching ratio {a:.3f}); a slowly varying background rate explains the data equally well.")
            result.warnings.append("degenerate Hawkes fit (long-memory kernel or branching ratio at the boundary)")
            result.claims.append(ScientificClaim(
                statement="Self-excitation cannot be separated from a slowly varying background rate in these event times.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[col],
                assumptions=["exponential excitation kernel"],
                limitations=["a longer record or a model with an explicit time-varying background is needed"],
                alternatives=["inhomogeneous Poisson process with a trend"], data=result.metrics.copy()))
            return
        if p >= 0.05:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No self-excitation: Hawkes vs Poisson LR = {LR:.2f}, p = {p:.3f}."
            result.claims.append(ScientificClaim(statement="Event times are compatible with a homogeneous Poisson process (no self-excitation).",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 assumptions=["stationary background rate"],
                                                 limitations=["weak excitation needs long records to detect"], data=result.metrics.copy()))
            return
        result.summary = f"Self-exciting dynamics: branching ratio {a:.3f} (95% CI {a_lo:.3f}–{a_hi:.3f}), μ = {mu:.3g}, β = {b:.3g}."
        result.claims.append(ScientificClaim(
            statement=f"Events are self-exciting: each event triggers on average {a:.2f} further events (branching ratio), "
                      f"with excitation decaying at rate β ≈ {b:.3g}.",
            claim_type=ClaimType.PROPAGATION, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
            assumptions=["stationary background rate μ", "exponential excitation kernel", "complete event record"],
            supporting_evidence=[Evidence(kind="likelihood_ratio", description=f"Hawkes vs Poisson LR = {LR:.2f}, χ̄² p = {p:.2g}",
                                          statistic={"LR": LR, "p_value": p})],
            limitations=["a time-varying background rate can masquerade as self-excitation",
                         "the LRT reference distribution is approximate (β unidentified under the null)"],
            alternatives=["inhomogeneous Poisson process with trends or seasonality", "Cox process"],
            falsification_criteria=["residual (time-rescaled) inter-event times deviate from Exp(1)"],
            uncertainty=[UncertaintyEstimate(quantity="branching ratio", kind=UncertaintyKind.PARAMETER, value=a, lower=a_lo, upper=a_hi,
                                             level=0.95, method="Wald interval on the logit scale from the numerical Hessian of the log-likelihood",
                                             interpretation="mean number of direct offspring per event; < 1 for a stationary process")],
            data=result.metrics.copy(),
        ))
