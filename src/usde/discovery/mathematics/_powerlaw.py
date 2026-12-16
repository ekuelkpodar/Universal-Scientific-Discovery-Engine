"""Private statistical machinery for power-law distributions (Clauset, Shalizi & Newman 2009).

Continuous and discrete power laws above x_min, x_min by KS minimisation, MLE exponents, a
semi-parametric bootstrap goodness-of-fit test and maximum-likelihood fits of the alternative tail
distributions (exponential, log-normal, stretched exponential, power law with exponential cut-off),
all truncated to x >= x_min, for Vuong likelihood-ratio comparisons.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, special, stats

ALPHA_BOUNDS = (1.0001, 8.0)


@dataclass
class PLFit:
    xmin: float
    alpha: float
    ks: float
    n_tail: int


# ---------------------------------------------------------------------- power law
def alpha_continuous(tail: np.ndarray, xmin: float) -> float:
    s = float(np.sum(np.log(tail / xmin)))
    return 1.0 + len(tail) / s if s > 0 else float("inf")


def alpha_discrete(tail: np.ndarray, xmin: float) -> float:
    slog = float(np.sum(np.log(tail)))
    n = len(tail)

    def nll(a: float) -> float:
        z = special.zeta(a, xmin)
        return float(n * np.log(z) + a * slog) if z > 0 and np.isfinite(z) else 1e300

    a0 = 1.0 + n / max(float(np.sum(np.log(tail / (xmin - 0.5)))), 1e-12)  # continuous approximation as a start
    lo, hi = ALPHA_BOUNDS
    r = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    return float(r.x) if r.success else float(np.clip(a0, lo, hi))


def ks_continuous(tail_sorted: np.ndarray, xmin: float, alpha: float) -> float:
    n = len(tail_sorted)
    cdf = 1.0 - (tail_sorted / xmin) ** (1.0 - alpha)
    i = np.arange(1, n + 1)
    return float(max(np.max(np.abs(i / n - cdf)), np.max(np.abs((i - 1) / n - cdf))))


def ks_discrete(tail_sorted: np.ndarray, xmin: float, alpha: float) -> float:
    vals, counts = np.unique(tail_sorted, return_counts=True)
    emp = np.cumsum(counts) / len(tail_sorted)
    zmin = special.zeta(alpha, xmin)
    cdf = 1.0 - special.zeta(alpha, vals + 1) / zmin
    return float(np.max(np.abs(emp - cdf)))


def fit_power_law(x: np.ndarray, discrete: bool, min_tail: int = 50, n_xmin: int = 60) -> PLFit:
    """Scan x_min candidates (quantile-spaced unique values) and keep the one minimising KS distance."""
    xs = np.sort(x)
    uniq = np.unique(xs)
    # candidates leave at least min_tail points in the tail
    n_at_least = len(xs) - np.searchsorted(xs, uniq, side="left")
    cand = uniq[n_at_least >= min_tail]
    if len(cand) == 0:
        raise ValueError(f"fewer than {min_tail} observations available for the tail")
    if len(cand) > n_xmin:
        cand = cand[np.unique(np.linspace(0, len(cand) - 1, n_xmin).round().astype(int))]
    best: PLFit | None = None
    for xm in cand:
        tail = xs[xs >= xm]
        if discrete:
            a = alpha_discrete(tail, xm)
            d = ks_discrete(tail, xm, a)
        else:
            a = alpha_continuous(tail, xm)
            if not np.isfinite(a):
                continue
            d = ks_continuous(tail, xm, a)
        if best is None or d < best.ks:
            best = PLFit(float(xm), float(a), float(d), len(tail))
    if best is None:
        raise ValueError("no valid x_min candidate")
    return best


def sample_power_law(rng: np.random.Generator, n: int, xmin: float, alpha: float, discrete: bool) -> np.ndarray:
    u = rng.uniform(size=n)
    if discrete:  # Clauset et al. (2009) eq. D.6 approximation
        return np.floor((xmin - 0.5) * (1 - u) ** (-1.0 / (alpha - 1.0)) + 0.5)
    return xmin * (1 - u) ** (-1.0 / (alpha - 1.0))


def gof_bootstrap(x: np.ndarray, fit: PLFit, discrete: bool, n_boot: int, rng: np.random.Generator,
                  min_tail: int, report: Callable[[float], None] | None = None, n_xmin: int = 60) -> dict:
    """Semi-parametric bootstrap p-value of the KS statistic (x_min re-estimated in every replicate)."""
    below = x[x < fit.xmin]
    n = len(x)
    p_tail = fit.n_tail / n
    ds, alphas = [], []
    for b in range(n_boot):
        if report:
            report(b / max(n_boot, 1))
        nt = rng.binomial(n, p_tail)
        syn = sample_power_law(rng, nt, fit.xmin, fit.alpha, discrete)
        if len(below) and n - nt > 0:
            syn = np.concatenate([syn, rng.choice(below, n - nt, replace=True)])
        try:
            f = fit_power_law(syn, discrete, min_tail=min_tail, n_xmin=n_xmin)
        except ValueError:
            continue
        ds.append(f.ks)
        alphas.append(f.alpha)
    ds_arr = np.asarray(ds)
    p = float(np.mean(ds_arr >= fit.ks)) if ds_arr.size else float("nan")
    return {"p_value": p, "n_successful": int(ds_arr.size), "ks_synthetic_median": float(np.median(ds_arr)) if ds_arr.size else None,
            "alpha_synthetic": alphas}


# ---------------------------------------------------------------------- pointwise log-likelihoods (tail only)
def loglik_power_law(tail: np.ndarray, xmin: float, alpha: float, discrete: bool) -> np.ndarray:
    if discrete:
        return -alpha * np.log(tail) - np.log(special.zeta(alpha, xmin))
    return np.log(alpha - 1.0) - np.log(xmin) - alpha * np.log(tail / xmin)


def _discrete_support(tail: np.ndarray, xmin: float) -> np.ndarray:
    upper = int(min(max(10 * tail.max(), xmin + 1000), xmin + 2_000_000))
    return np.arange(int(xmin), upper + 1, dtype=float)


def _fit_generic(nll: Callable[[np.ndarray], float], starts: list[np.ndarray], bounds: list[tuple[float, float]]) -> np.ndarray | None:
    best = None
    for s in starts:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            try:
                r = optimize.minimize(nll, s, method="L-BFGS-B", bounds=bounds)
            except (ValueError, FloatingPointError):
                continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    return None if best is None else best.x


def fit_alternatives(tail: np.ndarray, xmin: float, discrete: bool) -> dict[str, dict]:
    """MLE of alternative tail models; returns {name: {params, loglik (pointwise array), nested}}."""
    out: dict[str, dict] = {}
    ks = _discrete_support(tail, xmin) if discrete else None

    # exponential (shifted)
    if discrete:
        lam = float(np.log1p(1.0 / max(np.mean(tail - xmin), 1e-12)))
        ll = np.log1p(-np.exp(-lam)) - lam * (tail - xmin)
    else:
        lam = 1.0 / max(float(np.mean(tail - xmin)), 1e-300)
        ll = np.log(lam) - lam * (tail - xmin)
    out["exponential"] = {"params": {"lambda": lam}, "loglik": ll, "nested": False}

    # log-normal (truncated at x_min)
    def ll_lognormal(p: np.ndarray, x: np.ndarray) -> np.ndarray:
        mu, ls = p
        s = np.exp(ls)
        if discrete:
            logf = stats.norm.logpdf((np.log(ks) - mu) / s) - np.log(ks)
            logz = special.logsumexp(logf)
            return stats.norm.logpdf((np.log(x) - mu) / s) - np.log(x) - logz
        return stats.norm.logpdf((np.log(x) - mu) / s) - np.log(x) - ls - stats.norm.logsf((np.log(xmin) - mu) / s)

    lx = np.log(tail)
    starts = [np.array([lx.mean(), np.log(max(lx.std(), 0.1))]), np.array([np.log(xmin), np.log(2.0)]),
              np.array([np.log(xmin) - 5, np.log(3.0)])]
    p = _fit_generic(lambda q: -float(np.sum(ll_lognormal(q, tail))), starts,
                     [(np.log(xmin) - 40, np.log(tail.max()) + 5), (np.log(0.01), np.log(50.0))])
    if p is not None:
        out["lognormal"] = {"params": {"mu": float(p[0]), "sigma": float(np.exp(p[1]))}, "loglik": ll_lognormal(p, tail), "nested": False}

    # stretched exponential (Weibull) truncated at x_min, in units of x_min
    def ll_stretched(p: np.ndarray, x: np.ndarray) -> np.ndarray:
        llam, beta = p
        lam_ = np.exp(llam)
        if discrete:
            kk = ks / xmin
            logf = (beta - 1) * np.log(kk) - lam_ * kk**beta
            logz = special.logsumexp(logf)
            xx = x / xmin
            return (beta - 1) * np.log(xx) - lam_ * xx**beta - logz
        xx = x / xmin
        return np.log(beta) + llam + (beta - 1) * np.log(xx) - lam_ * (xx**beta - 1) - np.log(xmin)

    p = _fit_generic(lambda q: -float(np.sum(ll_stretched(q, tail))),
                     [np.array([0.0, 0.5]), np.array([-2.0, 0.3]), np.array([1.0, 1.0])],
                     [(-20.0, 10.0), (0.01, 5.0)])
    if p is not None:
        out["stretched_exponential"] = {"params": {"lambda_per_xmin_units": float(np.exp(p[0])), "beta": float(p[1])},
                                        "loglik": ll_stretched(p, tail), "nested": False}

    # power law with exponential cut-off (nests the power law at lambda = 0)
    def log_norm_tpl(a: float, lam_: float) -> float:
        if discrete:
            kk = ks / xmin
            return float(special.logsumexp(-a * np.log(kk) - lam_ * (kk - 1)))
        f = lambda s: np.exp((1 - a) * s - lam_ * np.expm1(s))  # noqa: E731
        with np.errstate(all="ignore"):
            val, _ = integrate.quad(f, 0, np.inf, limit=200)
        return float(np.log(val)) if val > 0 else float("inf")

    def ll_tpl(p: np.ndarray, x: np.ndarray) -> np.ndarray:
        a, llam = p
        lam_ = np.exp(llam)
        xx = x / xmin
        base = -a * np.log(xx) - lam_ * (xx - 1) - log_norm_tpl(a, lam_)
        return base if discrete else base - np.log(xmin)

    a_pl = alpha_discrete(tail, xmin) if discrete else alpha_continuous(tail, xmin)
    p = _fit_generic(lambda q: -float(np.sum(ll_tpl(q, tail))),
                     [np.array([min(a_pl, 7.5), np.log(1e-4)]), np.array([max(a_pl - 0.5, 0.1), np.log(1e-2)]), np.array([1.0, np.log(0.1)])],
                     [(0.0, 8.0), (np.log(1e-9), np.log(1e3))])
    if p is not None:
        out["truncated_power_law"] = {"params": {"alpha": float(p[0]), "lambda_per_xmin_units": float(np.exp(p[1]))},
                                      "loglik": ll_tpl(p, tail), "nested": True}
    return out


def vuong(l_pl: np.ndarray, l_alt: np.ndarray, nested: bool) -> dict:
    """Log-likelihood ratio R = Σ(l_pl − l_alt) with Vuong's normalised test (or χ² for nested models)."""
    d = l_pl - l_alt
    R = float(np.sum(d))
    n = len(d)
    if nested:
        lr = max(-2 * R, 0.0)  # alternative nests the power law: LR >= 0 favours the alternative
        p = float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0
        return {"R": R, "p_value": p, "test": "nested likelihood ratio (chi2, 1 dof, boundary-corrected)"}
    sd = float(np.std(d))
    p = float(special.erfc(abs(R) / (sd * np.sqrt(2 * n)))) if sd > 0 else 1.0
    return {"R": R, "p_value": p, "test": "Vuong normalised likelihood ratio (two-sided)"}
