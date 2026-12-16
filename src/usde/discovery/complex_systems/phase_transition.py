"""Module 27: Phase Transition Discovery Engine.

Algorithms
----------
``order_parameter_fit``  Order parameter m versus a control parameter x. Competing descriptions are
                         fitted by least squares and compared by BIC: linear, sigmoid (4 parameters,
                         midpoint x_c and width w) and step (change point). Fluctuations ("susceptibility")
                         are the variance of m across repeated measurements at each control value (or a
                         supplied ``susceptibility_column``); the location of the fluctuation peak gets a
                         bootstrap confidence interval (resampling within control values). With a
                         ``size_column`` (system size), every size is analysed separately and finite-size
                         behaviour is checked: genuine transitions sharpen (sigmoid width decreases) and/or
                         their fluctuation peak grows with size.
``early_warning``        Early-warning signals of an approaching critical transition in a time series:
                         rolling variance and lag-1 autocorrelation of Gaussian-detrended residuals, trend
                         measured by Kendall τ, significance by phase-randomised surrogates
                         (Dakos et al. 2012).

Distinguishing a transition from a change point: an abrupt change of m alone (step/sigmoid beating
the linear model) is reported as a *change point*, explicitly not as a phase transition. Evidence
for a (finite-size rounded) transition requires in addition an interior fluctuation peak located at
the sigmoid midpoint; MODEL_SUPPORTED status additionally requires finite-size sharpening across
system sizes. Early-warning signals are reported as consistent with critical slowing down, never
as proof of an upcoming transition.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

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
from usde.validation.metrics import bic, gaussian_loglik

from .dynamical import phase_randomised

REFS = [
    "Stanley H.E. (1971) Introduction to Phase Transitions and Critical Phenomena",
    "Binder K. (1981) Z. Phys. B 43:119",
    "Scheffer M. et al. (2009) Nature 461:53",
    "Dakos V. et al. (2012) PLoS ONE 7:e41010",
    "Kendall M.G. (1938) Biometrika 30:81",
]


def _sigmoid(x, a, b, c, w):
    return a + b / (1.0 + np.exp(-np.clip((x - c) / w, -60, 60)))


def fit_models(x: np.ndarray, y: np.ndarray) -> dict[str, dict[str, Any]]:
    n = len(x)
    out: dict[str, dict[str, Any]] = {}
    A = np.column_stack([np.ones(n), x])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = A @ coef
    out["linear"] = {"params": {"intercept": coef[0], "slope": coef[1]}, "pred": pred, "k": 3}
    xs = np.unique(x)
    best = None
    for c in (xs[:-1] + xs[1:]) / 2:
        hi = x > c
        if hi.sum() < 2 or (~hi).sum() < 2:
            continue
        a, b = y[~hi].mean(), y[hi].mean()
        sse = float(np.sum((y - np.where(hi, b, a)) ** 2))
        if best is None or sse < best[0]:
            best = (sse, c, a, b)
    if best is not None:
        _, c, a, b = best
        out["step"] = {"params": {"low_level": a, "high_level": b, "change_point": c}, "pred": np.where(x > c, b, a), "k": 4}
    span = float(x.max() - x.min()) or 1.0
    fits = []
    for c0 in np.quantile(x, [0.25, 0.5, 0.75]) if best is None else [best[1], *np.quantile(x, [0.3, 0.7])]:
        for w0 in (span / 20, span / 5):
            for sgn in (1, -1):
                p0 = [y.min() if sgn > 0 else y.max(), sgn * (y.max() - y.min()), c0, w0]
                p0 = [y[x <= c0].mean(), y[x > c0].mean() - y[x <= c0].mean(), c0, w0] if best is not None else p0
                try:
                    p, _ = curve_fit(_sigmoid, x, y, p0=p0, maxfev=4000,
                                     bounds=([-np.inf, -np.inf, x.min(), span * 1e-4], [np.inf, np.inf, x.max(), 10 * span]))
                except (RuntimeError, ValueError):
                    continue
                pr = _sigmoid(x, *p)
                fits.append((float(np.sum((y - pr) ** 2)), p, pr))
    if fits:
        sse, p, pr = min(fits, key=lambda f: f[0])
        out["sigmoid"] = {"params": {"baseline": p[0], "amplitude": p[1], "midpoint": p[2], "width": p[3]}, "pred": pr, "k": 5}
    for v in out.values():
        ll = gaussian_loglik(y, v["pred"])
        v["bic"] = bic(ll, v["k"], n)
        v["rss"] = float(np.sum((y - v["pred"]) ** 2))
    return out


class PhaseTransitionDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="phase_transition_discovery",
        number=27,
        name="Phase Transition Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Distinguishes evidence for phase transitions (abrupt order-parameter change + fluctuation peak + finite-size "
                    "sharpening) from mere change points, and detects early-warning signals of critical transitions.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series", "simulation_sweeps"],
        algorithms=[
            algo("order_parameter_fit", "Order-parameter analysis",
                 "Linear vs sigmoid vs step fits (BIC), susceptibility peak with bootstrap CI, finite-size analysis.",
                 references=REFS[:2],
                 parameters={"size_column": {"type": "str", "default": None}, "susceptibility_column": {"type": "str", "default": None},
                             "n_boot": {"type": "int", "default": 200}, "delta_bic": {"type": "float", "default": 10.0}},
                 limitations=["needs repeated measurements per control value (or a susceptibility column) for fluctuation evidence",
                              "finite-size scaling exponents are not estimated"]),
            algo("early_warning", "Early-warning signals (critical slowing down)",
                 "Rolling variance and lag-1 autocorrelation trends (Kendall τ) with phase-randomised surrogate significance.",
                 references=REFS[2:5],
                 parameters={"window_fraction": {"type": "float", "default": 0.5}, "bandwidth_fraction": {"type": "float", "default": 0.1},
                             "n_surrogates": {"type": "int", "default": 99}},
                 limitations=["false positives under non-stationary forcing or changing noise", "false negatives for noise-induced transitions"]),
        ],
        input_schema={"feature_variables": "[control parameter] (order_parameter_fit)", "target_variables": "[order parameter or series]",
                      "time_variable": "time column (early_warning)", "configuration.size_column": "system size column (optional)"},
        output_claim_types=[ClaimType.PHASE_TRANSITION, ClaimType.REGIME, ClaimType.NULL_RESULT],
        validation_methodology="BIC model comparison, bootstrap CI of the critical point, finite-size consistency across sizes, "
                               "surrogate tests for early-warning trends",
        limitations=["a change point is not a phase transition; finite data can only show rounded, finite-size transitions",
                     "critical exponents and universality classes are out of scope"],
        references=REFS,
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["order_parameter_fits", "susceptibility", "early_warning_indicators"],
    )

    # ------------------------------------------------------------------ order parameter
    def _analyse(self, x: np.ndarray, y: np.ndarray, chi: np.ndarray | None, request, seed: int) -> dict[str, Any]:
        fits = fit_models(x, y)
        best = min(fits, key=lambda k: fits[k]["bic"])
        d_bic = fits["linear"]["bic"] - fits[best]["bic"]
        xs = np.unique(x)
        groups = [np.flatnonzero(x == v) for v in xs]
        out: dict[str, Any] = {"fits": {k: {kk: vv for kk, vv in v.items() if kk != "pred"} for k, v in fits.items()},
                               "best_model": best, "delta_bic_vs_linear": d_bic, "control_values": xs.tolist()}
        span = float(xs.max() - xs.min())
        if chi is not None:
            curve = np.array([chi[g].mean() for g in groups])
            peak = xs[int(np.argmax(curve))]
            boot = []
            rng = np.random.default_rng(seed)
            for _ in range(config_get(request, "n_boot", 200, lo=20, hi=5000)):
                noisy = curve + rng.normal(0, 1, len(curve)) * np.array([chi[g].std() / np.sqrt(max(len(g), 1)) if len(g) > 1
                                                                          else 0.05 * abs(curve).max() for g in groups])
                boot.append(xs[int(np.argmax(noisy))])
            method = "parametric bootstrap of the supplied susceptibility curve (Gaussian perturbation, 5% when no repeats)"
        else:
            reps = np.array([len(g) for g in groups])
            if np.median(reps) < 2:
                out["susceptibility"] = None
                return out
            curve = np.array([y[g].var(ddof=1) if len(g) > 1 else np.nan for g in groups])
            peak = xs[int(np.nanargmax(curve))]
            rng = np.random.default_rng(seed)
            boot = []
            for _ in range(config_get(request, "n_boot", 200, lo=20, hi=5000)):
                c = [y[rng.choice(g, len(g))].var(ddof=1) if len(g) > 1 else np.nan for g in groups]
                boot.append(xs[int(np.nanargmax(c))])
            method = "nonparametric bootstrap within control values (variance of the order parameter)"
        lo, hi = np.quantile(boot, [0.025, 0.975])
        interior = bool(xs[0] < peak < xs[-1])
        narrow = bool((hi - lo) <= 0.3 * span)
        mid = fits.get("sigmoid", {}).get("params", {}).get("midpoint")
        w = abs(fits.get("sigmoid", {}).get("params", {}).get("width", np.inf))
        step = np.median(np.diff(xs)) if len(xs) > 1 else span
        at_mid = bool(mid is not None and abs(peak - mid) <= max(3 * w, 2 * step))
        out["susceptibility"] = {"curve": curve.tolist(), "peak": float(peak), "ci95": [float(lo), float(hi)], "method": method,
                                 "interior": interior, "narrow": narrow, "at_sigmoid_midpoint": at_mid,
                                 "peak_height": float(np.nanmax(curve))}
        return out

    def _algo_order_parameter_fit(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        if len(request.target_variables) != 1:
            raise InputValidationError("order_parameter_fit needs one target (order parameter)")
        control = request.configuration.get("control") or (request.feature_variables[0] if request.feature_variables else None)
        if control is None or control not in frame.columns:
            raise InputValidationError("give the control parameter as feature_variables[0] (or configuration.control)")
        order = request.target_variables[0]
        size_col = request.configuration.get("size_column")
        chi_col = request.configuration.get("susceptibility_column")
        for c in (size_col, chi_col):
            if c is not None and c not in frame.columns:
                raise InputValidationError(f"column {c!r} not in dataset")
        cols = [control, order, *([size_col] if size_col else []), *([chi_col] if chi_col else [])]
        df = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()
        if df[control].nunique() < 5:
            raise InputValidationError("need at least 5 distinct control-parameter values")
        sizes = sorted(df[size_col].unique()) if size_col else [None]
        per_size = {}
        for i, s in enumerate(sizes):
            ctx.report(i / len(sizes), f"size {s}")
            sub = df if s is None else df[df[size_col] == s]
            if sub[control].nunique() < 5:
                continue
            per_size[s] = self._analyse(sub[control].to_numpy(float), sub[order].to_numpy(float),
                                        sub[chi_col].to_numpy(float) if chi_col else None, request, request.random_seed + i)
        if not per_size:
            raise InputValidationError("no system size has at least 5 control values")
        main_key = max(k for k in per_size if k is not None) if size_col else None
        main = per_size[main_key]
        dbic_thr = config_get(request, "delta_bic", 10.0, lo=0.0, hi=1000.0)
        nonlinear = main["best_model"] in ("sigmoid", "step") and main["delta_bic_vs_linear"] >= dbic_thr
        sus = main["susceptibility"]
        fluct = bool(sus and sus["interior"] and sus["narrow"] and sus["at_sigmoid_midpoint"])
        fss: dict[str, Any] | None = None
        if size_col and len(per_size) >= 2:
            ks = sorted(per_size)
            widths = [abs(per_size[k]["fits"].get("sigmoid", {}).get("params", {}).get("width", np.nan)) for k in ks]
            heights = [per_size[k]["susceptibility"]["peak_height"] if per_size[k]["susceptibility"] else np.nan for k in ks]
            peaks = [per_size[k]["susceptibility"]["peak"] if per_size[k]["susceptibility"] else np.nan for k in ks]
            rho_w = stats.spearmanr(ks, widths).statistic if np.all(np.isfinite(widths)) else np.nan
            sharpen = bool(np.isfinite(rho_w) and rho_w < 0 and widths[-1] < 0.8 * widths[0])
            if chi_col:  # a susceptibility such as N var(m) grows at a transition
                rho_h = stats.spearmanr(ks, heights).statistic if np.all(np.isfinite(heights)) else np.nan
                grows = bool(np.isfinite(rho_h) and rho_h > 0)
            else:
                grows = False
            fss = {"sizes": [float(k) for k in ks], "sigmoid_widths": widths, "susceptibility_peak_heights": heights,
                   "susceptibility_peaks": peaks, "width_size_spearman": rho_w, "sharpening": sharpen, "peak_growth": grows}
        result.metrics.update(per_size={str(k): v for k, v in per_size.items()}, nonlinear_change=nonlinear,
                              fluctuation_peak=fluct, finite_size=fss)
        sig = main["fits"].get("sigmoid", {}).get("params", {})
        x_all = np.unique(df[control])
        result.visualizations.append({"type": "scatter", "title": f"{order} vs {control}", "x": df[control].tolist()[:5000],
                                      "y": df[order].tolist()[:5000], "x_label": control, "y_label": order})
        if sus:
            result.visualizations.append({"type": "line", "title": "Fluctuations (susceptibility)", "x": main["control_values"],
                                          "y": sus["curve"], "x_label": control, "y_label": "susceptibility / variance"})
        fs_ok = bool(fss and (fss["sharpening"] or fss["peak_growth"]))
        if not nonlinear:
            result.status = RunStatus.INCONCLUSIVE
            result.metrics["verdict"] = "no_transition_evidence"
            result.summary = (f"No abrupt change: the linear model is not beaten by ≥ {dbic_thr} BIC "
                              f"(best {main['best_model']}, ΔBIC = {main['delta_bic_vs_linear']:.1f}).")
            result.claims.append(ScientificClaim(
                statement=f"{order} varies smoothly with {control}; no phase transition or change point is supported.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[control, order],
                assumptions=["the sampled control range contains the putative transition"],
                limitations=["a transition outside the sampled range, or below the resolution of the control grid, would be missed"],
                data={"delta_bic_vs_linear": main["delta_bic_vs_linear"]}))
            return
        xc = sig.get("midpoint", main["fits"].get("step", {}).get("params", {}).get("change_point"))
        unc = []
        if sus:
            unc.append(UncertaintyEstimate(quantity="critical control value (fluctuation peak)", kind=UncertaintyKind.SAMPLING,
                                           value=sus["peak"], lower=sus["ci95"][0], upper=sus["ci95"][1], level=0.95, method=sus["method"],
                                           interpretation="location of maximal fluctuations for the largest system size; finite-size "
                                                          "shifted estimate of the critical point"))
        ev_fit = Evidence(kind="model_comparison", description=f"{main['best_model']} beats linear by ΔBIC = {main['delta_bic_vs_linear']:.1f}",
                          statistic={"delta_bic": main["delta_bic_vs_linear"]})
        common_lim = ["control grid resolution limits the precision of the critical point"]
        if fluct:
            contra = [] if fs_ok or not fss else [Evidence(kind="finite_size", supports=False,
                                                           description="no sharpening or fluctuation growth with system size", statistic=fss)]
            status = EpistemicStatus.MODEL_SUPPORTED if fs_ok else EpistemicStatus.OBSERVED
            verdict = "transition_supported" if fs_ok else "transition_consistent"
            result.metrics["verdict"] = verdict
            result.summary = (f"Evidence for a {'finite-size-sharpening ' if fs_ok else ''}transition at {control} ≈ {sus['peak']:.4g} "
                              f"(95% CI {sus['ci95'][0]:.4g}–{sus['ci95'][1]:.4g})"
                              + ("" if fs_ok else "; without finite-size data this could still be a sharp crossover") + ".")
            ev = [ev_fit, Evidence(kind="fluctuation_peak", description=f"interior susceptibility peak at {sus['peak']:.4g}, at the sigmoid midpoint",
                                   statistic=sus)]
            if fs_ok:
                ev.append(Evidence(kind="finite_size", description="transition sharpens / fluctuations grow with system size", statistic=fss))
            result.claims.append(ScientificClaim(
                statement=(f"{order} undergoes a transition as {control} crosses ≈ {sus['peak']:.4g}: abrupt change, a fluctuation peak at "
                           f"the same point" + (" and sharpening with system size." if fs_ok else
                                                ". Finite-size evidence is missing, so a sharp crossover is not excluded.")),
                claim_type=ClaimType.PHASE_TRANSITION, epistemic_status=status, variables=[control, order],
                assumptions=["measurements at each control value are equilibrium/steady-state samples",
                             "fluctuations are measured consistently across control values"],
                supporting_evidence=ev, contradictory_evidence=contra,
                limitations=[*common_lim, "finite systems show rounded transitions; order and universality class are not determined"],
                alternatives=["smooth crossover", "change point caused by an external switch"],
                falsification_criteria=["no sharpening at larger system sizes", "fluctuation peak not reproduced in new sweeps"],
                validity_domain={control: [float(x_all.min()), float(x_all.max())]}, uncertainty=unc,
                data={"critical_point": sus["peak"], "sigmoid": sig, "finite_size": fss, "verdict": verdict},
            ))
            return
        result.metrics["verdict"] = "change_point_only"
        reason = ("no repeated measurements or susceptibility to assess fluctuations" if not sus else
                  "the fluctuation peak is absent, at the boundary, imprecise or away from the jump")
        result.warnings.append("abrupt change without fluctuation evidence: reported as a change point, NOT as a phase transition")
        result.summary = (f"Change point in {order} at {control} ≈ {xc:.4g} ({reason}). This is a mere change point, not evidence of a "
                          f"phase transition.")
        result.claims.append(ScientificClaim(
            statement=(f"{order} changes abruptly near {control} ≈ {xc:.4g}. This is a change point only; there is no fluctuation "
                       f"(susceptibility) evidence, so it is not evidence of a phase transition."),
            claim_type=ClaimType.REGIME, epistemic_status=EpistemicStatus.OBSERVED, variables=[control, order],
            assumptions=["the abrupt change is not an artefact of the measurement protocol"],
            supporting_evidence=[ev_fit],
            contradictory_evidence=[Evidence(kind="fluctuation_peak", supports=False, description=reason, statistic=sus or {})],
            limitations=[*common_lim, "a change point can arise from an external switch, a regime change, or a smooth but steep crossover"],
            alternatives=["phase transition (would require fluctuation peak and finite-size sharpening)", "steep smooth crossover"],
            falsification_criteria=["the jump disappears on refined control grids"],
            uncertainty=unc,
            data={"change_point": xc, "best_model": main["best_model"], "verdict": "change_point_only"},
        ))

    # ------------------------------------------------------------------ early warning
    def _algo_early_warning(self, request, frame, ctx, result) -> None:
        from .dynamical import series_from_frame

        t, x, col = series_from_frame(request, frame, min_len=60)
        wf = config_get(request, "window_fraction", 0.5, lo=0.1, hi=0.9)
        bw = config_get(request, "bandwidth_fraction", 0.1, lo=0.01, hi=0.5)
        n = len(x)
        trend = gaussian_filter1d(x, sigma=max(1.0, bw * n), mode="nearest")
        res = x - trend
        w = max(10, int(wf * n))

        def indicators(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
            s = pd.Series(r)
            var = s.rolling(w).var().to_numpy()[w - 1:]
            ac = s.rolling(w).apply(lambda a: np.corrcoef(a[:-1], a[1:])[0, 1], raw=True).to_numpy()[w - 1:]
            idx = np.arange(len(var))
            tv = stats.kendalltau(idx, var).statistic
            ta = stats.kendalltau(idx[np.isfinite(ac)], ac[np.isfinite(ac)]).statistic
            return var, ac, float(tv), float(ta)

        var, ac, tau_v, tau_a = indicators(res)
        n_s = config_get(request, "n_surrogates", 99, lo=19, hi=999)
        rng = np.random.default_rng(request.random_seed)
        sv, sa = [], []
        for i in range(n_s):
            if i % 10 == 0:
                ctx.report(i / n_s, "surrogates")
            _, _, a, b = indicators(phase_randomised(res, rng))
            sv.append(a)
            sa.append(b)
        sv, sa = np.asarray(sv), np.asarray(sa)
        p_v = float((1 + np.sum(sv >= tau_v)) / (n_s + 1))
        p_a = float((1 + np.sum(sa >= tau_a)) / (n_s + 1))
        result.metrics.update(kendall_tau_variance=tau_v, kendall_tau_ar1=tau_a, p_variance=p_v, p_ar1=p_a, window=w,
                              n_surrogates=n_s)
        tt = t[w - 1:]
        result.visualizations.append({"type": "line", "title": "Rolling variance", "x": tt.tolist()[:5000], "y": var.tolist()[:5000],
                                      "x_label": "time", "y_label": "variance"})
        result.visualizations.append({"type": "line", "title": "Rolling lag-1 autocorrelation", "x": tt.tolist()[:5000],
                                      "y": np.nan_to_num(ac).tolist()[:5000], "x_label": "time", "y_label": "AR(1)"})
        if not (tau_v > 0 and tau_a > 0 and p_v < 0.05 and p_a < 0.05):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"No significant early-warning signal (τ_var = {tau_v:.2f}, p = {p_v:.3f}; τ_AR1 = {tau_a:.2f}, p = {p_a:.3f}).")
            result.claims.append(ScientificClaim(
                statement=f"No joint rise of variance and autocorrelation (critical slowing down) is detected in {col}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[col],
                assumptions=["detrending bandwidth and window are appropriate"],
                limitations=["transitions without critical slowing down (noise-induced, rate-induced) give no warning"],
                data=result.metrics.copy()))
            return
        result.summary = (f"Rising variance (τ = {tau_v:.2f}, p = {p_v:.3f}) and lag-1 autocorrelation (τ = {tau_a:.2f}, p = {p_a:.3f}): "
                          "consistent with critical slowing down. This does not establish that a transition will occur.")
        result.claims.append(ScientificClaim(
            statement=f"{col} shows early-warning signals consistent with critical slowing down (rising variance and lag-1 autocorrelation).",
            claim_type=ClaimType.PHASE_TRANSITION, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
            assumptions=["the system approaches a local bifurcation slowly relative to its intrinsic time scale",
                         "noise properties are stationary", "the Gaussian detrending removes the slow trend only"],
            supporting_evidence=[Evidence(kind="surrogate_test", description=f"Kendall τ of indicators vs {n_s} phase-randomised surrogates",
                                          statistic=result.metrics.copy())],
            limitations=["early-warning indicators are not proof of an approaching transition",
                         "changing noise intensity or sampling can produce the same trends", "single-series evidence; no replication"],
            alternatives=["increasing external noise", "non-stationary forcing"],
            falsification_criteria=["indicators stop rising while the control parameter keeps changing",
                                    "no transition after the indicators saturate on long records"],
            data=result.metrics.copy(),
        ))
