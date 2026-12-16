"""Numpy/scipy time-series statistics shared by the pattern, temporal, regime and anomaly modules.

* ``periodogram_peaks``: Hann-windowed periodogram; each ordinate is compared with a local
  background (running median / ln 2), under which the ratio is ~Exp(1); Bonferroni over
  frequencies.
* ``acf``/``pacf``/``ljung_box``: sample autocorrelation, Durbin-Levinson partial
  autocorrelation, Ljung-Box portmanteau test.
* ``mann_kendall``/``sen_slope``: rank trend test with tie correction; Theil-Sen slope.
* ``pelt``: exact penalised segmentation (Killick et al. 2012) for Gaussian mean or
  mean-and-variance changes.
* ``matrix_profile``: z-normalised matrix profile by the STOMP recurrence (O(n^2)).
* ``phase_randomize``: Fourier surrogates preserving the power spectrum.
* ``fit_ar``/``ar_filter``/``ccf``: least-squares AR fitting (AIC order), prewhitening and
  cross-correlation.
"""

from __future__ import annotations

import numpy as np
from scipy import signal, stats


# ---------------------------------------------------------------------- spectra
def periodogram_peaks(y: np.ndarray, *, fs: float = 1.0, alpha: float = 0.05, max_peaks: int = 5,
                      half_width: int | None = None, guard: int = 3) -> dict:
    """Significant spectral peaks against a local background.

    The background at frequency i is the mean periodogram over a window of +-``half_width``
    bins excluding the +-``guard`` bins around i. For a locally flat spectrum the ratio
    P_i / background is F(2, 2k)-distributed (k = bins averaged), which gives exact
    per-frequency p-values; Bonferroni over all tested frequencies controls the family-wise
    error. Red backgrounds are handled by first dividing by a fitted AR(1) spectral shape and
    then by the locality of the window.
    """
    y = signal.detrend(np.asarray(y, float), type="linear")
    n = len(y)
    f, P = signal.periodogram(y, fs=fs, window="boxcar", detrend=False, scaling="density")
    keep = (f > 0) & (f < fs / 2)
    f, P = f[keep], P[keep]
    m = len(P)
    if m < 16:
        return {"frequencies": f, "power": P, "background": P, "peaks": [], "n_tests": 0}
    h = half_width or max(12, m // 12)
    # pre-flatten by an AR(1) spectral shape so that the local window sees a ~flat spectrum
    yc = y - y.mean()
    phi = float(np.clip(np.dot(yc[:-1], yc[1:]) / np.dot(yc, yc), 0.0, 0.95))
    shape = 1.0 / (1 + phi**2 - 2 * phi * np.cos(2 * np.pi * f / fs))
    Pw = P / shape
    cs = np.concatenate([[0.0], np.cumsum(Pw)])
    idx = np.arange(m)

    def window_sum(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo, hi = np.clip(lo, 0, m), np.clip(hi, 0, m)
        return cs[hi] - cs[lo], hi - lo

    s_out, c_out = window_sum(idx - h, idx + h + 1)
    s_in, c_in = window_sum(idx - guard, idx + guard + 1)
    k = np.maximum(c_out - c_in, 1)
    bg = np.maximum((s_out - s_in) / k, 1e-300) * shape
    ratio = P / bg
    p = stats.f.sf(ratio, 2, 2 * k)
    p_bonf = np.minimum(1.0, p * m)
    peaks = []
    for i in range(m):
        lo, hi = max(0, i - guard), min(m, i + guard + 1)
        if P[i] < P[lo:hi].max() or p_bonf[i] >= alpha:
            continue
        peaks.append({"frequency": float(f[i]), "period": float(1.0 / f[i]), "power": float(P[i]),
                      "background": float(bg[i]), "ratio": float(ratio[i]), "p_value": float(p[i]),
                      "p_bonferroni": float(p_bonf[i]),
                      "period_resolution": [float(1 / min(f[i] + fs / n, fs / 2)), float(1 / max(f[i] - fs / n, fs / n))]})
    peaks.sort(key=lambda d: -d["ratio"])
    return {"frequencies": f, "power": P, "background": bg, "peaks": peaks[:max_peaks], "n_tests": m}


# ---------------------------------------------------------------------- autocorrelation
def acf(y: np.ndarray, nlags: int) -> np.ndarray:
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(y, nfft)
    r = np.fft.irfft(F * np.conj(F), nfft)[: nlags + 1]
    return r / r[0]


def pacf(y: np.ndarray, nlags: int) -> np.ndarray:
    """Durbin-Levinson recursion on the sample ACF; element 0 is 1."""
    r = acf(y, nlags)
    out = np.zeros(nlags + 1)
    out[0] = 1.0
    phi = np.zeros(nlags + 1)
    v = 1.0
    for k in range(1, nlags + 1):
        a = (r[k] - np.dot(phi[1:k], r[1:k][::-1])) / v
        new = phi.copy()
        new[k] = a
        new[1:k] = phi[1:k] - a * phi[1:k][::-1]
        phi = new
        v *= 1 - a * a
        out[k] = a
        if v <= 1e-12:
            break
    return out


def ljung_box(y: np.ndarray, h: int, fitted_params: int = 0) -> tuple[float, float]:
    n = len(y)
    r = acf(y, h)[1:]
    q = float(n * (n + 2) * np.sum(r**2 / (n - np.arange(1, h + 1))))
    dof = max(h - fitted_params, 1)
    return q, float(stats.chi2.sf(q, dof))


# ---------------------------------------------------------------------- trend
def mann_kendall(y: np.ndarray) -> dict:
    y = np.asarray(y, float)
    n = len(y)
    s = 0.0
    for i in range(n - 1):
        s += np.sign(y[i + 1:] - y[i]).sum()
    _, counts = np.unique(y, return_counts=True)
    ties = counts[counts > 1]
    var = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    if s > 0:
        z = (s - 1) / np.sqrt(var)
    elif s < 0:
        z = (s + 1) / np.sqrt(var)
    else:
        z = 0.0
    p = float(2 * stats.norm.sf(abs(z)))
    tau = s / (0.5 * n * (n - 1))
    return {"S": float(s), "var_S": float(var), "z": float(z), "p_value": p, "tau": float(tau)}


def sieve_bootstrap_mann_kendall(y: np.ndarray, slope: float, t: np.ndarray | None = None, *, n_boot: int = 199,
                                 seed: int = 0) -> dict:
    """Mann-Kendall S calibrated by an AR-sieve bootstrap (trend-free AR surrogates).

    An AR(p) model (order by AIC) is fitted to the Sen-detrended series; surrogate series are
    simulated from it with resampled innovations and no trend; the two-sided p-value is the
    fraction of surrogates with |S*| >= |S|.
    """
    y = np.asarray(y, float)
    n = len(y)
    t = np.arange(n, dtype=float) if t is None else np.asarray(t, float)
    mk = mann_kendall(y)
    resid = y - slope * t
    coef, order = fit_ar(resid, 10)
    innov = ar_filter(resid, coef)
    innov = innov - innov.mean()
    rng = np.random.default_rng(seed)
    burn = 100
    null = np.empty(n_boot)
    for b in range(n_boot):
        e = rng.choice(innov, n + burn, replace=True)
        x = signal.lfilter([1.0], np.r_[1.0, -coef], e)[burn:]
        null[b] = mann_kendall(x)["S"]
    p = float((1 + np.sum(np.abs(null) >= abs(mk["S"]))) / (1 + n_boot))
    return {**mk, "p_value": p, "ar_order": order, "ar_coefficients": coef.tolist(), "n_boot": n_boot,
            "null_S_sd": float(null.std())}


def sen_slope(y: np.ndarray, t: np.ndarray | None = None, *, max_pairs: int = 2_000_000, seed: int = 0) -> dict:
    y = np.asarray(y, float)
    n = len(y)
    t = np.arange(n, dtype=float) if t is None else np.asarray(t, float)
    if n * (n - 1) // 2 <= max_pairs:
        i, j = np.triu_indices(n, 1)
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, max_pairs)
        j = rng.integers(0, n, max_pairs)
        ok = i != j
        i, j = np.minimum(i[ok], j[ok]), np.maximum(i[ok], j[ok])
    dt = t[j] - t[i]
    ok = dt != 0
    slopes = (y[j] - y[i])[ok] / dt[ok]
    slope = float(np.median(slopes))
    # rank-based 95% interval (Gilbert 1987) using the Mann-Kendall variance
    mk = mann_kendall(y) if n <= 5000 else None
    lo = hi = None
    if mk is not None:
        c = 1.96 * np.sqrt(mk["var_S"])
        N = len(slopes)
        m1, m2 = int(np.floor((N - c) / 2)), int(np.ceil((N + c) / 2))
        ss = np.sort(slopes)
        if 0 <= m1 < N and 0 <= m2 < N:
            lo, hi = float(ss[m1]), float(ss[m2])
    intercept = float(np.median(y - slope * t))
    return {"slope": slope, "lower": lo, "upper": hi, "intercept": intercept}


# ---------------------------------------------------------------------- change points
def robust_noise_sd(y: np.ndarray) -> float:
    d = np.diff(np.asarray(y, float))
    mad = np.median(np.abs(d - np.median(d))) * 1.4826
    s = mad / np.sqrt(2.0)
    return float(s if s > 0 else np.std(y) + 1e-12)


def pelt(y: np.ndarray, *, model: str = "meanvar", penalty: float | None = None, min_size: int = 10,
         progress=None) -> dict:
    """Exact penalised segmentation. Costs are -2 log-likelihood up to constants.

    ``mean``: Gaussian mean changes with a common variance estimated robustly from first
    differences. ``meanvar``: mean and variance both change. Default penalty is a
    conservative BIC-type ``c * log(n)`` with c = 3 (mean) or 4 (meanvar).
    """
    y = np.asarray(y, float)
    n = len(y)
    if model not in ("mean", "meanvar"):
        raise ValueError("model must be 'mean' or 'meanvar'")
    S1 = np.concatenate([[0.0], np.cumsum(y)])
    S2 = np.concatenate([[0.0], np.cumsum(y * y)])
    sigma2 = robust_noise_sd(y) ** 2
    var_floor = 1e-6 * max(np.var(y), 1e-300)
    if penalty is None:
        penalty = (3.0 if model == "mean" else 4.0) * np.log(n)

    def cost(s: np.ndarray, t: int) -> np.ndarray:
        m = t - s
        sm = S1[t] - S1[s]
        ss = (S2[t] - S2[s]) - sm * sm / m
        if model == "mean":
            return ss / sigma2
        return m * np.log(np.maximum(ss / m, var_floor))

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    R = np.array([0], dtype=int)
    for t in range(min_size, n + 1):
        if progress is not None and t % 500 == 0:
            progress(t / n)
        s_new = t - min_size
        if s_new >= min_size and np.isfinite(F[s_new]):
            R = np.append(R, s_new)
        c = F[R] + cost(R, t)
        j = int(np.argmin(c))
        F[t] = c[j] + penalty
        last[t] = R[j]
        R = R[c <= F[t]]
    cps = []
    t = n
    while t > 0:
        s = int(last[t])
        if s > 0:
            cps.append(s)
        t = s
    cps = sorted(cps)
    bounds = [0, *cps, n]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        seg = y[a:b]
        segs.append({"start": a, "end": b, "mean": float(seg.mean()), "std": float(seg.std(ddof=1)) if b - a > 1 else 0.0})
    total_cost_null = float(cost(np.array([0]), n)[0])
    return {"change_points": cps, "segments": segs, "penalty": float(penalty), "model": model,
            "cost": float(F[n] + penalty), "cost_no_change": total_cost_null, "noise_sd": float(np.sqrt(sigma2))}


# ---------------------------------------------------------------------- motifs
def matrix_profile(y: np.ndarray, m: int, *, exclusion: int | None = None, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """z-normalised Euclidean matrix profile (self-join) by the STOMP recurrence."""
    y = np.asarray(y, float)
    n = len(y)
    L = n - m + 1
    if L < 3:
        raise ValueError("series too short for the window")
    ez = int(np.ceil(m / 2)) if exclusion is None else int(exclusion)
    c1 = np.concatenate([[0.0], np.cumsum(y)])
    c2 = np.concatenate([[0.0], np.cumsum(y * y)])
    mu = (c1[m:] - c1[:-m]) / m
    sig = np.sqrt(np.maximum((c2[m:] - c2[:-m]) / m - mu**2, 0.0))
    sig = np.maximum(sig, 1e-8 * max(np.std(y), 1e-300))
    W = np.lib.stride_tricks.sliding_window_view(y, m)
    qt0 = W @ y[:m]
    qt = qt0.copy()
    P = np.full(L, np.inf)
    Ix = np.zeros(L, dtype=int)
    for i in range(L):
        if i > 0:
            qt[1:] = qt[:-1] - y[i - 1] * y[: L - 1] + y[i + m - 1] * y[m: m + L - 1]
            qt[0] = qt0[i]
        corr = (qt - m * mu[i] * mu) / (m * sig[i] * sig)
        d = 2 * m * (1 - np.clip(corr, -1, 1))
        d[max(0, i - ez): i + ez + 1] = np.inf
        j = int(np.argmin(d))
        P[i] = d[j]
        Ix[i] = j
        if progress is not None and i % 500 == 0:
            progress(i / L)
    return np.sqrt(np.maximum(P, 0.0)), Ix


def phase_randomize(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = np.asarray(y, float)
    n = len(y)
    F = np.fft.rfft(y - y.mean())
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n) + y.mean()


# ---------------------------------------------------------------------- AR / cross-correlation
def fit_ar(y: np.ndarray, max_order: int = 10) -> tuple[np.ndarray, int]:
    """Least-squares AR fit, order by AIC. Returns coefficients (lag 1..p) and p."""
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    best = (np.inf, np.zeros(0), 0)
    pmax = min(max_order, n // 5)
    for p in range(0, pmax + 1):
        if p == 0:
            resid = y[pmax:]
            coef = np.zeros(0)
        else:
            Xl = np.column_stack([y[pmax - k: n - k] for k in range(1, p + 1)])
            coef = np.linalg.lstsq(Xl, y[pmax:], rcond=None)[0]
            resid = y[pmax:] - Xl @ coef
        s2 = max(float(np.mean(resid**2)), 1e-300)
        aic = len(resid) * np.log(s2) + 2 * p
        if aic < best[0]:
            best = (aic, coef, p)
    return best[1], best[2]


def ar_filter(y: np.ndarray, coef: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float) - np.mean(y)
    p = len(coef)
    if p == 0:
        return y
    out = y[p:].copy()
    for k in range(1, p + 1):
        out -= coef[k - 1] * y[p - k: len(y) - k]
    return out


def ccf(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """r[k] = corr(x_t, y_{t+k}); positive k means x leads y."""
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    n = len(x)
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.empty(len(lags))
    for i, k in enumerate(lags):
        if k >= 0:
            r[i] = np.sum(x[: n - k] * y[k:]) / n
        else:
            r[i] = np.sum(x[-k:] * y[: n + k]) / n
    return lags, r
