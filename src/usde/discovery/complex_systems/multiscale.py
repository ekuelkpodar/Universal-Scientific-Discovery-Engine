"""Module 28: Multiscale Discovery Engine.

Algorithms
----------
``dfa``                  Detrended fluctuation analysis (DFA-1, Peng et al. 1994): F(s) of the integrated,
                         mean-removed series in windows of size s with linear detrending; the scaling
                         exponent α is the slope of log F vs log s (α≈0.5 white noise, ≈1 1/f noise,
                         ≈1.5 Brownian motion; Hurst H = α for fGn). CI from a residual bootstrap of the
                         log-log regression; null from shuffled series (which destroy temporal correlation).
``haar_wavelet``         Haar discrete wavelet transform implemented in numpy: detail energy per dyadic
                         level j (scale 2^j). The slope β of log2 E_j vs j characterises the spectral
                         exponent (white noise β≈0, random walk β≈2 for detail-coefficient variance);
                         compared with shuffled surrogates. Also reports the scale of maximal energy.
``multiscale_entropy``   Sample entropy SampEn(m=2, r=0.15·sd) of coarse-grained series at scales
                         1..τ_max (Costa et al. 2002), compared with shuffled surrogates; complexity
                         index = area under the MSE curve.
``coarse_graining``      Aggregated-variance method: Var of block means of size s scales as s^(2H−2);
                         the Hurst exponent H from the slope, with a shuffled null.

Assumptions: equally spaced observations; stationarity of increments (DFA, aggregated variance);
long enough series (≥ 256 points; ≥ 2^8 for the wavelet spectrum). Limitations: crossovers in
scaling are summarised by a single exponent; short series bias all estimators.
"""

from __future__ import annotations

import numpy as np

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

from .dynamical import series_from_frame

REFS = {
    "peng": "Peng C.-K. et al. (1994) Phys. Rev. E 49:1685",
    "costa": "Costa M., Goldberger A.L. & Peng C.-K. (2002) Phys. Rev. Lett. 89:068102",
    "richman": "Richman J.S. & Moorman J.R. (2000) Am. J. Physiol. 278:H2039",
    "mallat": "Mallat S. (1989) IEEE Trans. PAMI 11:674",
    "abry": "Abry P. & Veitch D. (1998) IEEE Trans. Inf. Theory 44:2",
    "beran": "Beran J. (1994) Statistics for Long-Memory Processes",
}


def dfa(x: np.ndarray, scales: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    y = np.cumsum(x - np.mean(x))
    n = len(y)
    if scales is None:
        scales = np.unique(np.floor(np.logspace(np.log10(8), np.log10(n // 4), 16)).astype(int))
    F = []
    for s in scales:
        k = n // s
        seg = y[: k * s].reshape(k, s)
        t = np.arange(s)
        A = np.column_stack([t, np.ones(s)])
        coef = np.linalg.lstsq(A, seg.T, rcond=None)[0]
        resid = seg.T - A @ coef
        F.append(np.sqrt(np.mean(resid**2)))
    return np.asarray(scales, float), np.asarray(F)


def haar_energies(x: np.ndarray) -> np.ndarray:
    """Mean squared Haar detail coefficients per level j = 1..J (orthonormal Haar DWT)."""
    n = 2 ** int(np.floor(np.log2(len(x))))
    a = np.asarray(x[:n], float) - np.mean(x[:n])
    out = []
    while len(a) >= 2:
        even, odd = a[0::2], a[1::2]
        d = (even - odd) / np.sqrt(2)
        a = (even + odd) / np.sqrt(2)
        out.append(float(np.mean(d**2)))
    return np.asarray(out)


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    """SampEn = -ln(A/B): B = template matches of length m, A of length m+1 (Chebyshev, no self-matches)."""
    x = np.asarray(x, float)
    n = len(x)
    if r is None:
        r = 0.15 * np.std(x)
    if n <= m + 1:
        return float("nan")

    def count(mm: int) -> int:
        T = np.stack([x[i: n - m + i] for i in range(mm)], axis=1)  # same number of templates (n-m) for m and m+1
        c = 0
        for i in range(len(T) - 1):
            d = np.max(np.abs(T[i + 1:] - T[i]), axis=1)
            c += int(np.sum(d <= r))
        return c

    B, A = count(m), count(m + 1)
    if A == 0 or B == 0:
        return float("nan")
    return float(-np.log(A / B))


def coarse_grain(x: np.ndarray, s: int) -> np.ndarray:
    k = len(x) // s
    return x[: k * s].reshape(k, s).mean(axis=1)


def _slope(lx: np.ndarray, ly: np.ndarray) -> tuple[float, float]:
    A = np.column_stack([lx, np.ones_like(lx)])
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ coef
    dof = max(len(lx) - 2, 1)
    se = float(np.sqrt(np.sum(resid**2) / dof / np.sum((lx - lx.mean()) ** 2)))
    return float(coef[0]), se


class MultiscaleDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="multiscale_discovery",
        number=28,
        name="Multiscale Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Scale-dependent structure of time series: DFA scaling exponents, Haar wavelet energy spectra, multiscale "
                    "sample entropy and coarse-grained variance scaling, each against shuffled surrogates.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series"],
        algorithms=[
            algo("dfa", "Detrended fluctuation analysis", "DFA-1 scaling exponent α with bootstrap CI and shuffled null.",
                 references=[REFS["peng"]], parameters={"n_boot": {"type": "int", "default": 200}, "n_null": {"type": "int", "default": 99}},
                 limitations=["crossovers between scaling regimes are averaged"]),
            algo("haar_wavelet", "Haar wavelet energy spectrum", "Numpy Haar DWT, energy per dyadic scale and spectral slope.",
                 references=[REFS["mallat"], REFS["abry"]], parameters={"n_null": {"type": "int", "default": 99}},
                 limitations=["Haar wavelets have one vanishing moment (polynomial trends leak into coarse scales)"]),
            algo("multiscale_entropy", "Multiscale sample entropy", "SampEn(m=2, r=0.15 sd) of coarse-grained series vs shuffled surrogates.",
                 references=[REFS["costa"], REFS["richman"]],
                 parameters={"max_scale": {"type": "int", "default": 10}, "m": {"type": "int", "default": 2},
                             "r": {"type": "float", "default": 0.15}, "max_points": {"type": "int", "default": 3000}},
                 limitations=["O(N²) per scale; series truncated to max_points", "undefined when no template matches exist"]),
            algo("coarse_graining", "Aggregated-variance (coarse-graining) Hurst estimate",
                 "Variance of block means vs block size s ∝ s^(2H-2).", references=[REFS["beran"]],
                 limitations=["biased for short series and strong short-range correlation"]),
        ],
        input_schema={"target_variables": "one numeric series", "time_variable": "uniform time column (optional)"},
        output_claim_types=[ClaimType.SCALING, ClaimType.MULTISCALE, ClaimType.NULL_RESULT],
        validation_methodology="shuffled surrogates (destroy temporal correlation, keep the distribution), bootstrap CIs of slopes",
        limitations=["single-exponent summaries of possibly multifractal or crossover behaviour",
                     "nonstationary trends can mimic long-range correlation"],
        references=list(REFS.values()),
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["loglog_fluctuation", "wavelet_energy", "mse_curve"],
    )

    def _series(self, request, frame, min_len=256):
        _, x, col = series_from_frame(request, frame, min_len=min_len)
        return x, col

    def _null_claim(self, result, statement, data):
        result.status = RunStatus.INCONCLUSIVE
        result.claims.append(ScientificClaim(
            statement=statement, claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
            assumptions=["shuffled surrogates represent the absence of temporal correlation"],
            limitations=["weak correlations may be missed in short series"], data=data))

    def _scaling_claim(self, result, *, col, quantity, value, ci, null_vals, statement, interpretation, data, method):
        lo_n, hi_n = float(np.quantile(null_vals, 0.025)), float(np.quantile(null_vals, 0.975))
        # The regression CI ignores the correlation of fluctuations across scales and is too narrow on its own, so the
        # estimate must also be far from the shuffled-null distribution (|z| > 3; the null spread reflects the
        # estimator's sampling variability when there is no correlation structure).
        sd_n = float(np.std(null_vals, ddof=1)) or 1e-12
        z = (value - float(np.mean(null_vals))) / sd_n
        outside = (ci[0] > hi_n or ci[1] < lo_n) and abs(z) > 3.0
        result.metrics.update({quantity: value, f"{quantity}_ci95": list(ci), "null_range_95": [lo_n, hi_n],
                               f"{quantity}_null_z": z})
        if not outside:
            result.summary = f"{quantity} = {value:.3f} (95% CI {ci[0]:.3f}–{ci[1]:.3f}) is not clearly separated from the shuffled null [{lo_n:.3f}, {hi_n:.3f}] (z = {z:.1f}; |z| > 3 required)."
            self._null_claim(result, f"No scale-dependent (correlated) structure beyond shuffled data is detected in {col}.",
                             {quantity: value, "ci95": list(ci), "null_range": [lo_n, hi_n]})
            return
        result.summary = f"{quantity} = {value:.3f} (95% CI {ci[0]:.3f}–{ci[1]:.3f}); shuffled null [{lo_n:.3f}, {hi_n:.3f}]. {interpretation}"
        result.claims.append(ScientificClaim(
            statement=statement, claim_type=ClaimType.SCALING, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
            assumptions=["stationary increments", "a single power law over the fitted range of scales"],
            supporting_evidence=[Evidence(kind="null_model", description=f"{len(null_vals)} shuffled surrogates: 95% range [{lo_n:.3f}, {hi_n:.3f}]",
                                          statistic={"null_range": [lo_n, hi_n]})],
            limitations=["trends and nonstationarity can mimic long-range correlation", "crossovers are averaged into one exponent"],
            alternatives=["short-range correlated process with a long correlation time", "deterministic trend"],
            falsification_criteria=["exponent within the shuffled range on independent records"],
            uncertainty=[UncertaintyEstimate(quantity=quantity, kind=UncertaintyKind.PARAMETER, value=value, lower=ci[0], upper=ci[1],
                                             level=0.95, method=method,
                                             interpretation="uncertainty of the fitted log-log slope over the chosen scale range")],
            data=data,
        ))

    # ------------------------------------------------------------------ algorithms
    def _algo_dfa(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        x, col = self._series(request, frame)
        s, F = dfa(x)
        ls, lF = np.log10(s), np.log10(F)
        alpha, se = _slope(ls, lF)
        rng = np.random.default_rng(request.random_seed)
        resid = lF - (alpha * ls + (lF.mean() - alpha * ls.mean()))
        boot = []
        for _ in range(config_get(request, "n_boot", 200, lo=20, hi=5000)):
            yb = alpha * ls + (lF.mean() - alpha * ls.mean()) + rng.choice(resid, len(resid))
            boot.append(_slope(ls, yb)[0])
        ci = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))
        null = []
        n_null = config_get(request, "n_null", 99, lo=5, hi=999)
        for i in range(n_null):
            ctx.report(i / n_null, "shuffled DFA")
            ss, Fs = dfa(rng.permutation(x), s.astype(int))
            null.append(_slope(np.log10(ss), np.log10(Fs))[0])
        result.visualizations.append({"type": "scatter", "title": "DFA fluctuation function", "x": ls.tolist(), "y": lF.tolist(),
                                      "x_label": "log10 window size", "y_label": "log10 F(s)"})
        kind = ("anti-persistent" if alpha < 0.5 else "long-range correlated (persistent)" if alpha < 1.0 else
                "1/f-like" if alpha < 1.2 else "non-stationary, random-walk-like")
        self._scaling_claim(result, col=col, quantity="dfa_alpha", value=alpha, ci=ci, null_vals=np.asarray(null),
                            statement=f"{col} shows power-law fluctuation scaling with DFA exponent α ≈ {alpha:.2f} ({kind}).",
                            interpretation=f"Interpretation: {kind}.",
                            data={"alpha": alpha, "regression_se": se, "scales": s.tolist(), "F": F.tolist(), "interpretation": kind},
                            method="residual bootstrap of the log-log regression (200 resamples)")

    def _algo_haar_wavelet(self, request, frame, ctx, result) -> None:
        x, col = self._series(request, frame)
        E = haar_energies(x)
        J = np.arange(1, len(E) + 1)
        use = slice(0, max(3, len(E) - 2))  # coarsest levels have few coefficients
        lj, lE = J[use].astype(float), np.log2(E[use])
        beta, se = _slope(lj, lE)
        ci = (beta - 1.96 * se, beta + 1.96 * se)
        rng = np.random.default_rng(request.random_seed)
        null = [_slope(lj, np.log2(haar_energies(rng.permutation(x))[use]))[0] for _ in range(config_get(request, "n_null", 99, lo=5, hi=999))]
        frac = E * (2.0 ** -J)  # energy share per level (coefficients halve each level)
        result.metrics.update(level_energy=E.tolist(), dominant_level=int(J[np.argmax(frac)]), energy_fraction=(frac / frac.sum()).tolist())
        result.visualizations.append({"type": "bar", "title": "Haar detail energy per level", "x": J.tolist(), "y": np.log2(E).tolist(),
                                      "x_label": "level j (scale 2^j samples)", "y_label": "log2 mean squared detail"})
        self._scaling_claim(result, col=col, quantity="wavelet_slope", value=beta, ci=ci, null_vals=np.asarray(null),
                            statement=f"Haar wavelet energy of {col} scales as 2^({beta:.2f} j) across dyadic scales (spectral exponent ≈ {beta:.2f}).",
                            interpretation="Non-zero slope: energy is redistributed across scales relative to uncorrelated noise.",
                            data={"slope": beta, "levels": J.tolist(), "energies": E.tolist()},
                            method="ordinary least squares standard error of the log2 energy slope (normal approximation)")

    def _algo_multiscale_entropy(self, request, frame, ctx, result) -> None:
        x, col = self._series(request, frame, min_len=200)
        mp = config_get(request, "max_points", 3000, lo=200, hi=20000)
        x = x[:mp]
        tau_max = config_get(request, "max_scale", 10, lo=2, hi=50)
        m = config_get(request, "m", 2, lo=1, hi=5)
        rf = config_get(request, "r", 0.15, lo=0.01, hi=1.0)
        r = rf * np.std(x)
        if len(x) // tau_max < 30:
            raise InputValidationError("series too short for the requested max_scale")
        scales = np.arange(1, tau_max + 1)
        mse = np.array([sample_entropy(coarse_grain(x, s), m, r) for s in scales])
        rng = np.random.default_rng(request.random_seed)
        nulls = []
        for i in range(config_get(request, "n_null", 5, lo=2, hi=100)):
            ctx.report(i / 5, "surrogate MSE")
            xs = rng.permutation(x)
            nulls.append([sample_entropy(coarse_grain(xs, s), m, r) for s in scales])
        nulls = np.asarray(nulls)
        ci_data = float(np.nansum(mse))
        ci_null = np.nansum(nulls, axis=1)
        result.metrics.update(mse=mse.tolist(), null_mse_mean=np.nanmean(nulls, 0).tolist(), complexity_index=ci_data,
                              null_complexity_index=ci_null.tolist())
        result.visualizations.append({"type": "line", "title": "Multiscale entropy", "x": scales.tolist(), "y": np.nan_to_num(mse).tolist(),
                                      "x_label": "scale", "y_label": "sample entropy"})
        if not np.all(np.isfinite(mse)):
            result.warnings.append("sample entropy undefined at some scales (no template matches)")
        slope_data = _slope(scales[np.isfinite(mse)].astype(float), mse[np.isfinite(mse)])[0]
        slope_null = np.array([_slope(scales[np.isfinite(n)].astype(float), n[np.isfinite(n)])[0] for n in nulls])
        result.metrics.update(mse_slope=slope_data, null_mse_slope=slope_null.tolist())
        lo, hi = float(slope_null.min()), float(slope_null.max())
        differs = slope_data > hi + 0.02 or slope_data < lo - 0.02
        if not differs:
            result.summary = f"MSE curve slope {slope_data:.3f} within the shuffled range [{lo:.3f}, {hi:.3f}]: no multiscale structure."
            self._null_claim(result, f"The entropy-vs-scale profile of {col} is compatible with uncorrelated data.", result.metrics.copy())
            return
        trend = "is maintained or increases" if slope_data > hi else "decreases faster than for shuffled data"
        result.summary = f"Sample entropy of {col} {trend} across scales (slope {slope_data:.3f} vs shuffled [{lo:.3f}, {hi:.3f}])."
        result.claims.append(ScientificClaim(
            statement=f"{col} carries scale-dependent structure: its sample entropy {trend} with coarse-graining "
                      f"(complexity index {ci_data:.2f}).",
            claim_type=ClaimType.MULTISCALE, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
            assumptions=["stationarity", f"tolerance r = {rf} sd of the original series at all scales"],
            supporting_evidence=[Evidence(kind="null_model", description="MSE slope outside the range of shuffled surrogates",
                                          statistic={"slope": slope_data, "null_range": [lo, hi]})],
            limitations=["entropy differences can reflect variance changes under coarse-graining",
                         "few surrogates: the range is a coarse null band"],
            falsification_criteria=["MSE profile indistinguishable from shuffled data on new records"],
            data=result.metrics.copy(),
        ))

    def _algo_coarse_graining(self, request, frame, ctx, result) -> None:
        x, col = self._series(request, frame)
        n = len(x)
        sizes = np.unique(np.floor(np.logspace(0, np.log10(n // 10), 15)).astype(int))

        def hurst(z: np.ndarray) -> tuple[float, float, list[float]]:
            v = [float(np.var(coarse_grain(z, s))) for s in sizes]
            sl, se = _slope(np.log10(sizes.astype(float)), np.log10(v))
            return 1 + sl / 2, se / 2, v

        H, se, var = hurst(x)
        rng = np.random.default_rng(request.random_seed)
        null = [hurst(rng.permutation(x))[0] for _ in range(config_get(request, "n_null", 99, lo=5, hi=999))]
        result.visualizations.append({"type": "scatter", "title": "Aggregated variance", "x": np.log10(sizes).tolist(),
                                      "y": np.log10(var).tolist(), "x_label": "log10 block size", "y_label": "log10 variance"})
        self._scaling_claim(result, col=col, quantity="hurst_aggregated_variance", value=H, ci=(H - 1.96 * se, H + 1.96 * se),
                            null_vals=np.asarray(null),
                            statement=f"Block-mean variance of {col} decays as s^({2 * H - 2:.2f}): Hurst exponent H ≈ {H:.2f} "
                                      f"({'persistent' if H > 0.5 else 'anti-persistent'}).",
                            interpretation="H differs from 0.5 (uncorrelated).",
                            data={"H": H, "block_sizes": sizes.tolist(), "variances": var},
                            method="OLS standard error of the log-log slope (normal approximation; optimistic for correlated residuals)")
