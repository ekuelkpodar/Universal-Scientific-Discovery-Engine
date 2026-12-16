"""Module 8: Temporal Discovery Engine.

Algorithms
----------
``periodicity``             Periodogram peaks tested against a local, AR(1)-flattened background
                            (exact F(2, 2k) p-values, Bonferroni over frequencies).
``autocorrelation``         Sample ACF and PACF (Durbin-Levinson) with +-1.96/sqrt(n) bands, Ljung-Box
                            portmanteau test, AR order by AIC.
``trend``                   Mann-Kendall monotonic trend test (tie-corrected) with Theil-Sen slope
                            and its rank-based interval; when lag-1 autocorrelation is significant
                            the null distribution of S is obtained by an AR-sieve bootstrap.
``change_points``           PELT exact penalised segmentation for changes in mean or in mean and
                            variance (Gaussian likelihood, BIC-type penalty c*log n).
``cross_correlation``       Lead-lag between two series after Box-Jenkins pre-whitening (AR model of
                            the input applied to both); Bonferroni band over the lags examined.
``seasonal_decomposition``  Classical additive decomposition (centred moving-average trend,
                            phase-averaged seasonal component); seasonal strength
                            F_s = max(0, 1 - Var(R)/Var(S + R)) tested against shuffles of the
                            detrended series.

Assumptions and limitations
---------------------------
Series are evenly sampled and ordered by ``time_variable`` when given. Autocorrelation inflates
false positives of naive trend and change-point tests (mitigated, not eliminated, by the AR-sieve bootstrap and
conservative penalties). Lead-lag relationships are associations; they are not causal evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get

from ._common import cap, claim, ev, inconclusive, ordered_frame, series, viz
from ._timeseries import (
    acf,
    ar_filter,
    ccf,
    fit_ar,
    ljung_box,
    mann_kendall,
    pacf,
    pelt,
    periodogram_peaks,
    sen_slope,
    sieve_bootstrap_mann_kendall,
)
from .pattern import add_periodogram, periodic_claim

_TS_ASSUME = ["observations are evenly spaced and in time order"]


def _time_axis(request: DiscoveryRequest, frame: pd.DataFrame, n: int) -> np.ndarray:
    if request.time_variable:
        t = pd.to_numeric(ordered_frame(request, frame)[request.time_variable], errors="coerce").to_numpy(float)
        if np.all(np.isfinite(t)) and len(t) == n:
            return t
    return np.arange(n, dtype=float)


def classical_decomposition(y: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    if period % 2 == 0:
        w = np.r_[0.5, np.ones(period - 1), 0.5] / period
    else:
        w = np.ones(period) / period
    trend = np.convolve(y, w, mode="same")
    h = len(w) // 2
    trend[:h] = np.nan
    trend[n - h:] = np.nan
    det = y - trend
    phase = np.arange(n) % period
    means = np.array([np.nanmean(det[phase == k]) for k in range(period)])
    means -= means.mean()
    seasonal = means[phase]
    resid = y - trend - seasonal
    return trend, seasonal, resid


def seasonal_strength(seasonal: np.ndarray, resid: np.ndarray) -> float:
    ok = np.isfinite(resid)
    v = np.var(seasonal[ok] + resid[ok])
    return float(max(0.0, 1 - np.var(resid[ok]) / v)) if v > 0 else 0.0


class TemporalDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="temporal_discovery",
        number=8,
        name="Temporal Discovery Engine",
        category="pattern_and_structure",
        description="Finds temporal regularities in series: periodicities, serial dependence, monotonic trends, change "
                    "points, lead-lag relations between two series and seasonal structure.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series"],
        algorithms=[
            algo("periodicity", "Periodogram periodicity test", "Local-background F tests with Bonferroni correction.",
                 references=["Schuster (1898) Terr. Magn. 3:13", "Percival & Walden (1993) Spectral Analysis for Physical Applications"],
                 parameters={"alpha": {"type": "float", "default": 0.01}, "sampling_rate": {"type": "float", "default": 1.0}}),
            algo("autocorrelation", "ACF / PACF / Ljung-Box", "Serial dependence diagnostics and AR order selection.",
                 references=["Box & Jenkins (1976) Time Series Analysis", "Ljung & Box (1978) Biometrika 65:297"],
                 parameters={"max_lag": {"type": "int", "default": "min(40, n/4)"}, "alpha": {"type": "float", "default": 0.05}}),
            algo("trend", "Mann-Kendall trend test with Theil-Sen slope", "Rank trend test (AR-sieve bootstrap under autocorrelation).",
                 references=["Mann (1945) Econometrica 13:245", "Kendall (1975) Rank Correlation Methods", "Sen (1968) JASA 63:1379",
                             "Bühlmann (1997) Bernoulli 3:123 (AR-sieve bootstrap)"],
                 parameters={"alpha": {"type": "float", "default": 0.05}},
                 limitations=["monotonic trends only", "O(n^2) pairs (subsampled above 2000 points for the slope)"]),
            algo("change_points", "PELT change-point detection", "Exact penalised segmentation of mean or mean+variance.",
                 references=["Killick, Fearnhead & Eckley (2012) JASA 107:1590", "Yao (1988) Stat. Probab. Lett. 6:181"],
                 parameters={"model": {"type": "str", "default": "meanvar"}, "penalty": {"type": "float", "default": "c*log(n)"},
                             "min_size": {"type": "int", "default": "max(5, n/100)"}},
                 limitations=["independent Gaussian segments assumed; autocorrelation causes over-segmentation"]),
            algo("cross_correlation", "Pre-whitened cross-correlation", "Lead-lag between two series with a Bonferroni band.",
                 references=["Box & Jenkins (1976) Time Series Analysis", "Haugh (1976) JASA 71:378"],
                 parameters={"max_lag": {"type": "int", "default": "min(50, n/5)"}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["linear lead-lag only", "association, not causation"]),
            algo("seasonal_decomposition", "Classical seasonal decomposition", "Moving-average decomposition and seasonal "
                 "strength with a shuffle null.", ModuleStatus.EXPERIMENTAL,
                 references=["Wang, Smith & Hyndman (2006) Data Min. Knowl. Discov. 13:335"],
                 parameters={"period": {"type": "int", "default": "dominant periodogram peak"}, "n_null": {"type": "int", "default": 99}},
                 limitations=["fixed additive seasonal pattern", "integer period"]),
        ],
        input_schema={"target_variables": "series column (default first numeric)", "feature_variables": "second series for "
                      "cross_correlation", "time_variable": "ordering column"},
        output_claim_types=[ClaimType.PATTERN, ClaimType.STATISTICAL_ASSOCIATION, ClaimType.NULL_RESULT],
        validation_methodology="exact spectral F tests with Bonferroni, Ljung-Box, Mann-Kendall (TFPW), BIC-type penalties, "
                               "pre-whitened CCF bands, shuffle nulls",
        limitations=["assumes even sampling", "autocorrelation and nonstationarity can mimic one another"],
        references=["Brockwell & Davis (1991) Time Series: Theory and Methods"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["series", "periodogram", "acf", "segments", "ccf"],
    )

    def _algo_periodicity(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                          result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=32)
        fs = config_get(request, "sampling_rate", 1.0, lo=1e-12)
        alpha = config_get(request, "alpha", 0.01, lo=1e-9, hi=0.5)
        res = periodogram_peaks(y, fs=fs, alpha=alpha)
        add_periodogram(result, res, name)
        result.metrics.update(n=len(y), n_frequencies_tested=res["n_tests"], peaks=res["peaks"])
        if not res["peaks"]:
            inconclusive(result, "No periodicity: no spectral peak exceeds the local background after Bonferroni.",
                         f"No periodic component detected in {name}.", variables=[name], assumptions=_TS_ASSUME)
            return
        result.summary = "Periodicities at period(s) " + ", ".join(f"{pk['period']:.4g}" for pk in res["peaks"]) + "."
        for pk in res["peaks"]:
            result.claims.append(periodic_claim(name, pk, res["n_tests"], ClaimType.PATTERN))

    def _algo_autocorrelation(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                              result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=20)
        n = len(y)
        L = config_get(request, "max_lag", int(min(40, n // 4)), lo=1, hi=n // 2)
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        r = acf(y, L)
        pr = pacf(y, L)
        band = 1.96 / np.sqrt(n)
        h = min(20, max(1, n // 5))
        q, p = ljung_box(y, h)
        coef, order = fit_ar(y, min(10, L))
        result.metrics.update(n=n, acf=r, pacf=pr, band=band, ljung_box_Q=q, ljung_box_lags=h, ljung_box_p=p,
                              ar_order_aic=order, ar_coefficients=coef)
        lags = np.arange(L + 1)
        result.visualizations.append(viz("bar", f"ACF of {name}", lags, r, "lag", "autocorrelation", band=band))
        result.visualizations.append(viz("bar", f"PACF of {name}", lags[1:], pr[1:], "lag", "partial autocorrelation", band=band))
        e = ev("statistical_test", f"Ljung-Box Q({h}) = {q:.2f}, p = {p:.3g}", supports=p < alpha, Q=q, p_value=p, lags=h)
        if p >= alpha:
            inconclusive(result, f"No serial dependence (Ljung-Box p={p:.3g}).",
                         f"{name} is consistent with white noise up to lag {h}.", evidence=[e], variables=[name],
                         assumptions=_TS_ASSUME)
            return
        sig = [int(k) for k in lags[1:] if abs(r[k]) > band]
        result.summary = f"Serial dependence (Ljung-Box p={p:.3g}); AIC-selected AR order {order}."
        result.claims.append(claim(
            f"{name} is serially dependent (lag-1 autocorrelation {r[1]:.3f}; AR({order}) selected by AIC).",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name],
            assumptions=[*_TS_ASSUME, "second-order stationarity for interpreting the ACF"],
            limitations=["trends and level shifts also produce slowly decaying autocorrelation",
                         "AR order selection is approximate"],
            falsification=["Ljung-Box not significant on new data from the same process"],
            support=[e], data={"acf": r, "pacf": pr, "significant_acf_lags": sig, "ar_order": order, "ar_coefficients": coef},
        ))

    def _algo_trend(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                    result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=10)
        n = len(y)
        if n > 20000:
            raise InputValidationError("trend test limited to 20000 points (O(n^2)); aggregate the series first")
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        t = _time_axis(request, frame, n)
        mk = mann_kendall(y)
        sen = sen_slope(y, t, seed=request.random_seed)
        resid = y - sen["slope"] * t
        r1 = float(acf(resid, 1)[1])
        used = "mann_kendall"
        decision = mk
        if abs(r1) > 1.96 / np.sqrt(n) and n > 10:
            decision = sieve_bootstrap_mann_kendall(y, sen["slope"], t, n_boot=199 if n <= 3000 else 99,
                                                    seed=request.random_seed)
            used = "ar_sieve_bootstrap_mann_kendall"
            result.warnings.append(f"lag-1 autocorrelation {r1:.2f} after detrending; Mann-Kendall p-value calibrated by an "
                                   f"AR({decision['ar_order']}) sieve bootstrap")
        result.metrics.update(n=n, mann_kendall=mk, decision_test=used, decision=decision, sen_slope=sen, lag1_resid_acf=r1)
        step = max(1, n // 5000)
        result.visualizations.append(viz("line", f"{name} with Theil-Sen trend", t[::step], y[::step], "time", name,
                                         trend=cap((sen["intercept"] + sen["slope"] * t)[::step])))
        e = ev("statistical_test", f"{used}: z = {decision['z']:.2f}, p = {decision['p_value']:.3g}, Kendall tau = "
               f"{decision['tau']:.3f}", supports=decision["p_value"] < alpha, **decision)
        if decision["p_value"] >= alpha:
            inconclusive(result, f"No monotonic trend ({used} p={decision['p_value']:.3g}).",
                         f"No monotonic trend in {name}.", evidence=[e], variables=[name], assumptions=_TS_ASSUME,
                         data={"sen_slope": sen["slope"]})
            return
        direction = "increasing" if sen["slope"] > 0 else "decreasing"
        unc = []
        if sen["lower"] is not None:
            unc.append(UncertaintyEstimate(quantity="Theil-Sen slope", kind=UncertaintyKind.SAMPLING, value=sen["slope"],
                                           lower=sen["lower"], upper=sen["upper"], level=0.95,
                                           method="rank-based interval from the Mann-Kendall variance (Gilbert 1987)",
                                           interpretation="95% interval for the median pairwise slope under independence"))
        result.summary = f"Monotonic {direction} trend: Sen slope {sen['slope']:.4g} per time unit ({used} p={decision['p_value']:.3g})."
        result.claims.append(claim(
            f"{name} has a monotonic {direction} trend (Theil-Sen slope {sen['slope']:.4g} per time unit).",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name],
            assumptions=[*_TS_ASSUME, "residual autocorrelation, if any, is captured by a finite-order AR model"],
            limitations=["monotonic trend only; cyclic or step changes can also trigger the test",
                         "slope is valid only within the observed time range"],
            falsification=["the trend reverses or vanishes when the series is extended"],
            support=[e], uncertainty=unc, validity={"time": [float(t.min()), float(t.max())]},
            data={"slope": sen["slope"], "intercept": sen["intercept"], "test": used, **decision},
        ))

    def _algo_change_points(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                            result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=20)
        n = len(y)
        model = str(request.configuration.get("model", "meanvar"))
        if model not in ("mean", "meanvar"):
            raise InputValidationError("model must be 'mean' or 'meanvar'")
        min_size = config_get(request, "min_size", max(5, n // 100), lo=2, hi=n // 2)
        pen = request.configuration.get("penalty")
        res = detect_change_points(y, model, None if pen is None else float(pen), min_size, ctx)
        cps = res["change_points"]
        t = _time_axis(request, frame, n)
        result.metrics.update(n=n, **{k: v for k, v in res.items() if k != "segments"}, segments=res["segments"])
        step = max(1, n // 5000)
        fitted = np.concatenate([np.full(s["end"] - s["start"], s["mean"]) for s in res["segments"]])
        result.visualizations.append(viz("line", f"{name} with segment means", t[::step], y[::step], "time", name,
                                         fitted=cap(fitted[::step]), change_points=[float(t[c]) for c in cps]))
        within_r1 = res["within_segment_lag1_acf"]
        if abs(within_r1) > 0.3:
            result.warnings.append(f"within-segment lag-1 autocorrelation {within_r1:.2f}: change points may be over-detected")
        if not cps:
            inconclusive(result, "No change point: the penalised likelihood prefers a single segment.",
                         f"No change in {'mean' if model == 'mean' else 'mean or variance'} of {name}.",
                         variables=[name], assumptions=[*_TS_ASSUME, "independent Gaussian noise within segments"],
                         data={"penalty": res["penalty"]})
            return
        result.summary = f"{len(cps)} change point(s) at time(s) " + ", ".join(f"{t[c]:.4g}" for c in cps) + "."
        result.claims.append(claim(
            f"{name} changes {'level' if model == 'mean' else 'level and/or variability'} at {len(cps)} point(s): "
            + ", ".join(f"t={t[c]:.4g}" for c in cps) + ".",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED if abs(within_r1) <= 0.3 else EpistemicStatus.OBSERVED,
            variables=[name],
            assumptions=[*_TS_ASSUME, "piecewise-constant mean (and variance) with independent Gaussian noise"],
            limitations=["locations are point estimates (no interval)", "gradual changes are approximated by steps",
                         "autocorrelation causes spurious change points"],
            falsification=["the segments' means do not differ in replicate series", "a smooth trend model fits equally well"],
            support=[ev("model_selection", f"penalised cost {res['cost']:.1f} vs {res['cost_no_change']:.1f} with no change "
                        f"(penalty {res['penalty']:.1f} per change)", cost=res["cost"], cost_no_change=res["cost_no_change"],
                        penalty=res["penalty"])],
            data={"change_points": cps, "change_times": [float(t[c]) for c in cps], "segments": res["segments"]},
        ))

    def _algo_cross_correlation(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                result: DiscoveryResult) -> None:
        y, yname = series(request, frame, min_len=30, index=0)
        x, xname = series(request, frame, min_len=30, index=1)
        n = len(y)
        L = config_get(request, "max_lag", int(min(50, n // 5)), lo=1, hi=n // 3)
        alpha = config_get(request, "alpha", 0.05, lo=1e-9, hi=0.5)
        coef, order = fit_ar(x, 10)
        xf, yf = ar_filter(x, coef), ar_filter(y, coef)
        lags, r = ccf(xf, yf, L)
        m = len(xf)
        crit = float(stats.norm.ppf(1 - alpha / (2 * len(lags))) / np.sqrt(m))
        k = int(np.argmax(np.abs(r)))
        lag, rk = int(lags[k]), float(r[k])
        sig_lags = [int(lg) for lg, rr in zip(lags, r, strict=True) if abs(rr) > crit]
        result.metrics.update(n=n, prewhitening_ar_order=order, lags=lags, ccf=r, bonferroni_band=crit, best_lag=lag,
                              best_r=rk, significant_lags=sig_lags)
        result.visualizations.append(viz("bar", f"Pre-whitened CCF: corr({xname}_t, {yname}_t+k)", lags, r, "lag k",
                                         "cross-correlation", band=crit))
        e = ev("statistical_test", f"max |CCF| {abs(rk):.3f} at lag {lag} vs Bonferroni band ±{crit:.3f} over {len(lags)} lags "
               f"(pre-whitened with AR({order}))", supports=abs(rk) > crit, r=rk, lag=lag, band=crit)
        if abs(rk) <= crit:
            inconclusive(result, "No cross-correlation outside the Bonferroni band after pre-whitening.",
                         f"No lead-lag association between {xname} and {yname} within ±{L} steps.", evidence=[e],
                         variables=[xname, yname], assumptions=_TS_ASSUME)
            return
        if lag > 0:
            rel = f"{xname} leads {yname} by {lag} step(s)"
        elif lag < 0:
            rel = f"{yname} leads {xname} by {-lag} step(s)"
        else:
            rel = f"{xname} and {yname} co-move contemporaneously"
        result.summary = f"{rel} (pre-whitened r = {rk:.3f})."
        result.claims.append(claim(
            f"{rel}: pre-whitened cross-correlation {rk:.3f} at lag {lag}.",
            ClaimType.STATISTICAL_ASSOCIATION, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[xname, yname],
            assumptions=[*_TS_ASSUME, "the AR pre-whitening filter of the input adequately whitens it", "linear association"],
            limitations=["a lead-lag association is not causal evidence; common drivers with different delays produce it",
                         "only lags within ±max_lag were examined"],
            falsification=["the lagged association is absent in new data", "it disappears after conditioning on common drivers"],
            support=[e], data={"lag": lag, "r": rk, "significant_lags": sig_lags},
        ))

    def _algo_seasonal_decomposition(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                     result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=24)
        n = len(y)
        period = request.configuration.get("period")
        if period is None:
            pk = periodogram_peaks(y, alpha=0.01)["peaks"]
            if not pk:
                inconclusive(result, "No period given and no significant periodicity found; nothing to decompose.",
                             f"No seasonal component detected in {name}.", variables=[name], assumptions=_TS_ASSUME)
                return
            period = int(round(pk[0]["period"]))
        period = int(period)
        if period < 2 or n < 2 * period + 2:
            raise InputValidationError(f"period must be >= 2 and the series must cover at least two periods (n={n})")
        n_null = config_get(request, "n_null", 99, lo=19, hi=9999)
        trend, seas, resid = classical_decomposition(y, period)
        fs = seasonal_strength(seas, resid)
        ok = np.isfinite(trend)
        det = (y - trend)[ok]
        rng = np.random.default_rng(request.random_seed)
        null = []
        for _ in range(n_null):
            yy = y.copy()
            yy[ok] = trend[ok] + rng.permutation(det)
            _, s2, r2 = classical_decomposition(yy, period)
            null.append(seasonal_strength(s2, r2))
        null = np.asarray(null)
        p = float((1 + np.sum(null >= fs)) / (1 + n_null))
        result.metrics.update(n=n, period=period, seasonal_strength=fs, null_strength_mean=float(null.mean()), p_value=p,
                              seasonal_pattern=seas[:period])
        step = max(1, n // 5000)
        result.visualizations.append(viz("line", f"Decomposition of {name}", np.arange(n)[::step], y[::step], "index", name,
                                         trend=cap(trend[::step]), seasonal=cap(seas[::step])))
        e = ev("null_model", f"seasonal strength {fs:.3f} vs shuffled-detrended null mean {null.mean():.3f}; p = {p:.3g}",
               supports=p <= 0.05, strength=fs, p_value=p)
        if p > 0.05:
            inconclusive(result, f"Seasonal strength {fs:.3f} not above the shuffle null (p={p:.3g}).",
                         f"No stable seasonal pattern of period {period} in {name}.", evidence=[e], variables=[name],
                         assumptions=_TS_ASSUME)
            return
        result.summary = f"Additive seasonal pattern of period {period} (strength {fs:.2f}, p={p:.3g})."
        result.claims.append(claim(
            f"{name} has a stable additive seasonal pattern with period {period} (seasonal strength {fs:.2f}).",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name],
            assumptions=[*_TS_ASSUME, "the seasonal pattern is fixed and additive"],
            limitations=["moving-average trend loses period/2 points at each end", "evolving seasonality is averaged"],
            falsification=["the seasonal profile differs between halves of the series"],
            support=[e], data={"period": period, "strength": fs, "seasonal_profile": seas[:period]},
        ))


def detect_change_points(y: np.ndarray, model: str, penalty: float | None, min_size: int,
                         ctx: ExecutionContext | None = None) -> dict:
    """PELT plus a within-segment autocorrelation diagnostic (shared with regime_discovery)."""
    res = pelt(y, model=model, penalty=penalty, min_size=min_size,
               progress=(lambda f: ctx.report(0.9 * f, "PELT")) if ctx is not None else None)
    resid = np.concatenate([y[s["start"]:s["end"]] - s["mean"] for s in res["segments"]])
    res["within_segment_lag1_acf"] = float(acf(resid, 1)[1])
    return res
