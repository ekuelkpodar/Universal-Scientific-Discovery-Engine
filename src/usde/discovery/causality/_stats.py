"""Private statistical helpers shared by the causality and feedback modules.

Contents: Fisher-z partial-correlation tests, ordinary least squares with standard errors,
vector autoregression (lag selection by AIC/BIC) and Granger F-tests, an augmented
Dickey-Fuller statistic, and small information-theoretic estimators (KSG mutual information,
plug-in discrete entropies). Every function is pure numpy/scipy and never mutates its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import special, stats
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------- correlation tests


def partial_corr(C: np.ndarray, i: int, j: int, S: tuple[int, ...] | list[int]) -> float:
    """Partial correlation of i and j given S from a correlation (or covariance) matrix."""
    if not S:
        r = C[i, j] / np.sqrt(C[i, i] * C[j, j])
    else:
        idx = [i, j, *S]
        sub = C[np.ix_(idx, idx)]
        try:
            P = np.linalg.pinv(sub)
        except np.linalg.LinAlgError:
            return 0.0
        den = np.sqrt(abs(P[0, 0] * P[1, 1]))
        r = -P[0, 1] / den if den > 0 else 0.0
    return float(np.clip(r, -0.999999, 0.999999))


def fisher_z_test(C: np.ndarray, n: int, i: int, j: int, S: tuple[int, ...] | list[int]) -> tuple[float, float, float]:
    """Fisher-z test of zero partial correlation. Returns (r, z statistic, two-sided p)."""
    r = partial_corr(C, i, j, S)
    dof = n - len(S) - 3
    if dof <= 0:
        return r, 0.0, 1.0
    z = float(np.sqrt(dof) * np.arctanh(r))
    p = float(2 * stats.norm.sf(abs(z)))
    return r, z, p


# ---------------------------------------------------------------------------- least squares


@dataclass
class OLSFit:
    coef: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    resid: np.ndarray
    rss: float
    dof: int
    sigma2: float
    r2: float


def ols(X: np.ndarray, y: np.ndarray) -> OLSFit:
    """Ordinary least squares (X already contains an intercept column if wanted)."""
    n, k = X.shape
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    rss = float(resid @ resid)
    dof = max(n - k, 1)
    sigma2 = rss / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    cov = sigma2 * XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2v = 1 - rss / tss if tss > 0 else float("nan")
    return OLSFit(coef, se, cov, resid, rss, dof, sigma2, r2v)


def t_pvalues(fit: OLSFit) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(fit.se > 0, fit.coef / fit.se, 0.0)
    return 2 * stats.t.sf(np.abs(t), fit.dof)


# ---------------------------------------------------------------------------- VAR / Granger


def lag_design(Y: np.ndarray, p: int, start: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Design for a VAR(p): rows t = start..T-1, columns [1, Y_{t-1}, ..., Y_{t-p}] (variable-major per lag).

    ``start`` (>= p) lets models with different lags share the same estimation sample.
    """
    T, d = Y.shape
    s = p if start is None else start
    rows = T - s
    X = np.ones((rows, 1 + d * p))
    for lag in range(1, p + 1):
        X[:, 1 + (lag - 1) * d: 1 + lag * d] = Y[s - lag: T - lag]
    return X, Y[s:]


def col_index(var: int, lag: int, d: int) -> int:
    """Column of variable ``var`` at lag ``lag`` (1-based) in :func:`lag_design`."""
    return 1 + (lag - 1) * d + var


@dataclass
class VARFit:
    p: int
    coefs: np.ndarray  # (1 + d*p, d)
    resid: np.ndarray  # (T-p, d)
    sigma: np.ndarray  # residual covariance (d, d)
    X: np.ndarray
    Y: np.ndarray
    lag_table: list[dict] = field(default_factory=list)

    def lag_matrices(self) -> list[np.ndarray]:
        d = self.Y.shape[1]
        return [self.coefs[1 + k * d: 1 + (k + 1) * d, :].T for k in range(self.p)]  # A_k[effect, cause]

    def spectral_radius(self) -> float:
        d = self.Y.shape[1]
        A = self.lag_matrices()
        comp = np.zeros((d * self.p, d * self.p))
        comp[:d, :] = np.hstack(A)
        if self.p > 1:
            comp[d:, :-d] = np.eye(d * (self.p - 1))
        return float(np.max(np.abs(np.linalg.eigvals(comp))))


def fit_var(Y: np.ndarray, p: int, start: int | None = None) -> VARFit:
    X, Yt = lag_design(Y, p, start)
    coefs, *_ = np.linalg.lstsq(X, Yt, rcond=None)
    resid = Yt - X @ coefs
    sigma = resid.T @ resid / max(len(resid), 1)
    return VARFit(p=p, coefs=coefs, resid=resid, sigma=np.atleast_2d(sigma), X=X, Y=Yt)


def select_var_lag(Y: np.ndarray, max_lag: int, criterion: str = "bic") -> tuple[int, list[dict]]:
    """Lag order minimising AIC or BIC over 1..max_lag on a common estimation sample."""
    T, d = Y.shape
    table = []
    for p in range(1, max_lag + 1):
        f = fit_var(Y, p, start=max_lag)
        n = len(f.resid)
        sign, logdet = np.linalg.slogdet(f.sigma + 1e-12 * np.eye(d))
        k = d * (1 + d * p)
        aic = logdet + 2 * k / n
        bicv = logdet + np.log(n) * k / n
        table.append({"lag": p, "aic": float(aic), "bic": float(bicv)})
    best = min(table, key=lambda r: r[criterion])
    return int(best["lag"]), table


@dataclass
class GrangerResult:
    cause: int
    effect: int
    lag: int
    f_stat: float
    p_value: float
    df_num: int
    df_den: int
    coef_sum: float
    coef_sum_se: float
    dominant_lag: int
    lag_coefs: list[float]
    delta_r2: float


def granger_test(Y: np.ndarray, cause: int, effect: int, p: int) -> GrangerResult:
    """F-test that lags 1..p of ``cause`` add nothing to the full VAR(p) equation of ``effect``."""
    d = Y.shape[1]
    X, Yt = lag_design(Y, p)
    y = Yt[:, effect]
    full = ols(X, y)
    drop = [col_index(cause, lag, d) for lag in range(1, p + 1)]
    keep = [c for c in range(X.shape[1]) if c not in drop]
    restr = ols(X[:, keep], y)
    n, k = X.shape
    df_den = n - k
    if df_den <= 0:
        return GrangerResult(cause, effect, p, 0.0, 1.0, p, max(df_den, 0), 0.0, float("inf"), 1, [], 0.0)
    f = ((restr.rss - full.rss) / p) / (full.rss / df_den) if full.rss > 0 else 0.0
    pv = float(stats.f.sf(max(f, 0.0), p, df_den))
    lag_coefs = [float(full.coef[c]) for c in drop]
    ones = np.zeros(k)
    ones[drop] = 1.0
    sum_se = float(np.sqrt(max(ones @ full.cov @ ones, 0.0)))
    dom = int(np.argmax(np.abs(lag_coefs))) + 1
    tss = float(np.sum((y - y.mean()) ** 2)) or 1.0
    return GrangerResult(cause, effect, p, float(f), pv, p, df_den, float(sum(lag_coefs)), sum_se, dom, lag_coefs,
                         float((restr.rss - full.rss) / tss))


def adf_statistic(x: np.ndarray, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic (constant, no trend). Compare with about -2.86 (5%, MacKinnon)."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    n = len(dx) - lags
    if n < 10:
        return float("nan")
    cols = [np.ones(n), x[lags:-1]]
    for k in range(1, lags + 1):
        cols.append(dx[lags - k: len(dx) - k])
    X = np.column_stack(cols)
    fit = ols(X, dx[lags:])
    return float(fit.coef[1] / fit.se[1]) if fit.se[1] > 0 else float("nan")


ADF_CRIT_5PCT = -2.86


# ---------------------------------------------------------------------------- information estimators


def _jitter(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a = np.asarray(a, float)
    s = np.std(a, axis=0)
    s = np.where(s > 0, s, 1.0)
    return (a - a.mean(axis=0)) / s + 1e-10 * rng.standard_normal(a.shape)


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 3, rng: np.random.Generator | None = None) -> float:
    """Kraskov-Stögbauer-Grassberger estimator (algorithm 1) of I(X;Y) in nats. x, y: (n,) or (n, d)."""
    rng = rng or np.random.default_rng(0)
    x = _jitter(np.asarray(x, float).reshape(len(x), -1), rng)
    y = _jitter(np.asarray(y, float).reshape(len(y), -1), rng)
    n = len(x)
    xy = np.hstack([x, y])
    eps = cKDTree(xy).query(xy, k=k + 1, p=np.inf)[0][:, -1]
    r = np.nextafter(eps, 0)
    nx = cKDTree(x).query_ball_point(x, r, p=np.inf, return_length=True) - 1
    ny = cKDTree(y).query_ball_point(y, r, p=np.inf, return_length=True) - 1
    mi = special.digamma(k) + special.digamma(n) - np.mean(special.digamma(nx + 1) + special.digamma(ny + 1))
    return float(max(mi, 0.0))


def entropy_discrete(*cols: np.ndarray) -> float:
    """Plug-in joint entropy (nats) of one or more discrete columns (integer codes)."""
    if len(cols) == 1:
        _, counts = np.unique(cols[0], return_counts=True)
    else:
        _, counts = np.unique(np.column_stack(cols), axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)))


def mi_discrete(x: np.ndarray, y: np.ndarray) -> float:
    return max(entropy_discrete(x) + entropy_discrete(y) - entropy_discrete(x, y), 0.0)


def quantile_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency discretisation into integer codes 0..n_bins-1."""
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(qs, x, side="right").astype(int)


def transfer_entropy_binned(x: np.ndarray, y: np.ndarray, *, k: int = 1, lag: int = 1, n_bins: int = 3) -> float:
    """Binned transfer entropy TE_{X->Y} = I(Y_t ; X_{t-lag} | Y_{t-1..t-k}) in nats (plug-in)."""
    xb = quantile_bins(np.asarray(x, float), n_bins)
    yb = quantile_bins(np.asarray(y, float), n_bins)
    start = max(k, lag)
    yt = yb[start:]
    xp = xb[start - lag: len(xb) - lag]
    yp = [yb[start - j: len(yb) - j] for j in range(1, k + 1)]
    # I(Yt; Xp | Yp) = H(Yt,Yp) + H(Xp,Yp) - H(Yt,Xp,Yp) - H(Yp)
    return float(entropy_discrete(yt, *yp) + entropy_discrete(xp, *yp) - entropy_discrete(yt, xp, *yp) - entropy_discrete(*yp))


def permutation_pvalue(observed: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def ordered_time(frame, time_variable: str | None):
    """Return the frame sorted by its time column (copy), or the frame itself when no time column."""
    if time_variable:
        return frame.sort_values(time_variable, kind="mergesort")
    return frame
