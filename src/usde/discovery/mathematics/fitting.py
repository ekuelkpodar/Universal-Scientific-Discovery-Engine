"""Shared fitting utilities for equation-type modules: parametric templates and sparse libraries."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import curve_fit

from usde.expressions.safe import complexity, parse_expression, round_constants
from usde.validation.metrics import bic, gaussian_loglik, r2, rmse

# One-variable templates. Parameters a..d are fitted; x is the input.
TEMPLATES_1D: dict[str, str] = {
    "constant": "a",
    "linear": "a*x + b",
    "quadratic": "a*x**2 + b*x + c",
    "cubic": "a*x**3 + b*x**2 + c*x + d",
    "power": "a*x**b",
    "exponential": "a*exp(b*x)",
    "exponential_offset": "a*exp(b*x) + c",
    "logarithmic": "a*log(x) + b",
    "sine": "a*sin(b*x + c)",
    "sine_offset": "a*sin(b*x + c) + d",
    "damped_sine": "a*exp(b*x)*sin(c*x + d)",
    "logistic": "a/(1 + exp(-b*(x - c)))",
    "inverse": "a/x + b",
    "rational": "a*x/(b + x)",
    "gaussian": "a*exp(-(x - b)**2/c)",
    "sqrt": "a*sqrt(x) + b",
}
PARAMS = ("a", "b", "c", "d")


@dataclass
class Candidate:
    name: str
    expr: sp.Expr  # with fitted constants substituted
    n_params: int
    train_rmse: float
    test_rmse: float
    test_r2: float
    extrapolation_rmse: float | None
    bic: float
    complexity: int
    params: dict[str, float] = field(default_factory=dict)
    param_se: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expression": sp.sstr(round_constants(self.expr, 6)),
            "latex": sp.latex(round_constants(self.expr, 4)),
            "n_params": self.n_params,
            "train_rmse": self.train_rmse,
            "test_rmse": self.test_rmse,
            "test_r2": self.test_r2,
            "extrapolation_rmse": self.extrapolation_rmse,
            "bic": self.bic,
            "complexity": self.complexity,
            "params": self.params,
            "param_se": self.param_se,
        }


def _template_fn(template: str, var: str = "x"):
    expr = parse_expression(template, [var, *PARAMS])
    params = [p for p in PARAMS if sp.Symbol(p, real=True) in expr.free_symbols]
    syms = [sp.Symbol(var, real=True)] + [sp.Symbol(p, real=True) for p in params]
    f = sp.lambdify(syms, expr, "numpy")
    return expr, params, f


def fit_template(
    name: str,
    template: str,
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    var: str,
    rng: np.random.Generator,
    n_starts: int = 8,
    extrap: tuple[np.ndarray, np.ndarray] | None = None,
) -> Candidate | None:
    expr, params, f = _template_fn(template)
    if ("log" in template or "sqrt" in template or "x**b" in template) and np.any(x[train] <= 0):
        return None
    if template.startswith("a/x") and np.any(np.abs(x) < 1e-12):
        return None
    k = len(params)
    best = None
    ys = float(np.std(y[train]) or 1.0)
    xs = float(np.std(x[train]) or 1.0)
    for i in range(n_starts):
        p0 = np.ones(k) if i == 0 else rng.normal(0, 1, k) * np.array([ys if p == "a" else 1 / xs if p == "b" else 1.0 for p in params])
        if name in ("logistic",) and i < 3:
            p0 = np.array([np.max(y[train]), 1.0 / xs, float(np.median(x[train]))])
        if name in ("sine", "sine_offset", "damped_sine") and i < 4:
            # frequency guess from the dominant FFT peak (uniform-sampling assumption, only a start value)
            order = np.argsort(x[train])
            xx, yy = x[train][order], y[train][order]
            if len(xx) > 8:
                spec = np.abs(np.fft.rfft(yy - yy.mean()))
                freqs = np.fft.rfftfreq(len(xx), d=float(np.median(np.diff(xx)) or 1.0))
                w = 2 * np.pi * freqs[1 + int(np.argmax(spec[1:]))] if len(spec) > 1 else 1.0
                base = {"a": ys * 1.4, "b": w, "c": rng.uniform(0, np.pi), "d": float(yy.mean())}
                if name == "damped_sine":
                    base = {"a": ys * 2, "b": -0.1, "c": w, "d": rng.uniform(0, np.pi)}
                p0 = np.array([base[p] for p in params])
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                popt, pcov = curve_fit(lambda xx, *p: f(xx, *p) * np.ones_like(xx), x[train], y[train], p0=p0, maxfev=4000)
            pred = f(x[train], *popt) * np.ones_like(x[train])
            if not np.all(np.isfinite(pred)):
                continue
            err = rmse(y[train], pred)
            if best is None or err < best[0]:
                best = (err, popt, pcov)
        except (RuntimeError, ValueError, TypeError, OverflowError, ZeroDivisionError):
            continue
    if best is None:
        return None
    err, popt, pcov = best
    with np.errstate(all="ignore"):
        yt = f(x[test], *popt) * np.ones_like(x[test])
        ytr = f(x[train], *popt) * np.ones_like(x[train])
    if not np.all(np.isfinite(yt)):
        return None
    fitted = expr.subs({sp.Symbol(p, real=True): float(v) for p, v in zip(params, popt, strict=True)})
    fitted = fitted.subs(sp.Symbol("x", real=True), sp.Symbol(var, real=True))
    se = np.sqrt(np.clip(np.diag(pcov), 0, np.inf)) if pcov is not None and np.all(np.isfinite(pcov)) else np.full(k, np.nan)
    ext = None
    if extrap is not None:
        etr, ete = extrap
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                pe, _ = curve_fit(lambda xx, *p: f(xx, *p) * np.ones_like(xx), x[etr], y[etr], p0=popt, maxfev=4000)
            pred_e = f(x[ete], *pe) * np.ones_like(x[ete])
            ext = rmse(y[ete], pred_e) if np.all(np.isfinite(pred_e)) else float("inf")
        except (RuntimeError, ValueError, TypeError, OverflowError):
            ext = float("inf")
    return Candidate(
        name=name,
        expr=fitted,
        n_params=k,
        train_rmse=rmse(y[train], ytr),
        test_rmse=rmse(y[test], yt),
        test_r2=r2(y[test], yt),
        extrapolation_rmse=ext,
        bic=bic(gaussian_loglik(y[train], ytr), k + 1, len(train)),
        complexity=complexity(round_constants(fitted, 4)),
        params={p: float(v) for p, v in zip(params, popt, strict=True)},
        param_se={p: float(s) for p, s in zip(params, se, strict=True)},
    )


# ---------------------------------------------------------------------- sparse libraries
def build_library(
    X: np.ndarray, names: list[str], degree: int = 3, include: tuple[str, ...] = ("poly",)
) -> tuple[np.ndarray, list[sp.Expr]]:
    """Candidate feature library Θ(X) with matching SymPy terms."""
    syms = [sp.Symbol(n, real=True) for n in names]
    cols: list[np.ndarray] = [np.ones(X.shape[0])]
    terms: list[sp.Expr] = [sp.Integer(1)]
    if "poly" in include:
        for d in range(1, degree + 1):
            for combo in itertools.combinations_with_replacement(range(X.shape[1]), d):
                cols.append(np.prod(X[:, combo], axis=1))
                terms.append(sp.Mul(*[syms[i] for i in combo]))
    if "trig" in include:
        for i, s in enumerate(syms):
            cols += [np.sin(X[:, i]), np.cos(X[:, i])]
            terms += [sp.sin(s), sp.cos(s)]
    if "exp" in include:
        for i, s in enumerate(syms):
            if np.max(np.abs(X[:, i])) < 50:
                cols.append(np.exp(X[:, i]))
                terms.append(sp.exp(s))
    if "log" in include:
        for i, s in enumerate(syms):
            if np.all(X[:, i] > 0):
                cols.append(np.log(X[:, i]))
                terms.append(sp.log(s))
    if "inverse" in include:
        for i, s in enumerate(syms):
            if np.all(np.abs(X[:, i]) > 1e-8):
                cols.append(1.0 / X[:, i])
                terms.append(1 / s)
    return np.column_stack(cols), terms


def stlsq(theta: np.ndarray, y: np.ndarray, threshold: float, ridge: float = 1e-8, max_iter: int = 25) -> np.ndarray:
    """Sequentially thresholded least squares (Brunton, Proctor & Kutz 2016) on column-normalised Θ."""
    norms = np.linalg.norm(theta, axis=0)
    norms[norms == 0] = 1.0
    A = theta / norms
    k = A.shape[1]

    def solve(mask: np.ndarray) -> np.ndarray:
        c = np.zeros(k)
        if mask.any():
            As = A[:, mask]
            c[mask] = np.linalg.solve(As.T @ As + ridge * np.eye(mask.sum()), As.T @ y)
        return c

    mask = np.ones(k, bool)
    c = solve(mask)
    for _ in range(max_iter):
        new = np.abs(c) * 1.0 >= threshold * np.max(np.abs(c) + 1e-300)
        if np.array_equal(new, mask):
            break
        mask = new
        c = solve(mask)
    return c / norms


def sparse_path(theta: np.ndarray, y: np.ndarray, thresholds: np.ndarray | None = None) -> list[np.ndarray]:
    """Coefficient vectors along a path of relative thresholds (distinct supports only)."""
    if thresholds is None:
        thresholds = np.concatenate([[0.0], np.logspace(-4, -0.05, 40)])
    seen: set[tuple[int, ...]] = set()
    out = []
    for th in thresholds:
        c = stlsq(theta, y, th)
        sup = tuple(np.flatnonzero(np.abs(c) > 0))
        if sup and sup not in seen:
            seen.add(sup)
            out.append(c)
    return out
