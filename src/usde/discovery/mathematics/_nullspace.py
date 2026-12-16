"""Private helpers shared by the implicit-equation, invariant and conservation modules.

* :func:`smallest_singular` - smallest singular value / right singular vector of a matrix whose
  columns are already scaled to unit RMS (so the value is a dimensionless relative residual).
* :func:`sparse_null_vector` - backward elimination of library terms: repeatedly drop the term
  whose removal increases the smallest singular value least, while it stays below a tolerance.
* :func:`propagated_noise_sd` - first-order (delta-method) propagation of independent measurement
  noise through a symbolic expression.
* :func:`rref_basis` - reduced row-echelon form of a set of null vectors (readable sparse basis).
* :func:`resolve_noise` - measurement standard deviations from configuration or the descriptor.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any

import numpy as np
import sympy as sp


def smallest_singular(A: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(sigma_min / sqrt(n), right singular vector, all singular values / sqrt(n))."""
    n = A.shape[0]
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    s = s / np.sqrt(n)
    if A.shape[1] > A.shape[0]:  # wide matrix: exact null space exists
        return 0.0, vt[-1], np.concatenate([s, np.zeros(A.shape[1] - len(s))])
    return float(s[-1]), vt[-1], s


def sparse_null_vector(
    A: np.ndarray,
    *,
    tol_factor: float = 3.0,
    abs_tol: float = 1e-9,
    min_terms: int = 2,
    max_terms_eval: int = 60,
    step_ratio: float = 2.0,
    max_sigma: float = 0.05,
    exhaustive_slack: float = 1.25,
    max_combinations: int = 2000,
) -> dict[str, Any]:
    """Sparse approximate null vector of ``A`` (columns scaled to unit RMS) by backward elimination.

    A term is dropped while the residual stays below ``tol_factor × sigma_full`` *or* the drop raises the
    residual by less than ``step_ratio`` (gradual increase = the term was only fitting noise) and the residual
    stays below ``max_sigma``. Removing a term the relation needs produces a jump, which stops elimination.

    Returns ``support`` (column indices), ``vector`` (unit-norm coefficients on the support),
    ``sigma`` (relative residual on the support), ``sigma_full`` and the elimination ``path``.
    """
    k = A.shape[1]
    sigma_full, v_full, svals = smallest_singular(A)
    threshold = max(tol_factor * sigma_full, abs_tol)
    support = list(range(k))
    sigma, vec = sigma_full, v_full
    path = [{"n_terms": k, "sigma": sigma_full}]
    if k > max_terms_eval:
        raise ValueError(f"library of {k} terms is too large for elimination (max {max_terms_eval})")
    while len(support) > min_terms:
        best = None
        for j in support:
            cols = [c for c in support if c != j]
            s, v, _ = smallest_singular(A[:, cols])
            if best is None or s < best[0]:
                best = (s, v, cols)
        assert best is not None
        gradual = best[0] <= step_ratio * max(sigma, abs_tol) and best[0] <= max_sigma
        if best[0] > threshold and not gradual:
            break
        sigma, vec, support = best[0], best[1], best[2]
        path.append({"n_terms": len(support), "sigma": sigma})
    # Greedy elimination can drop a needed term early when noise makes several terms near-collinear.
    # Check every smaller support exhaustively (bounded combinatorics) and take the sparsest one whose
    # residual is comparable to (within ``exhaustive_slack`` of) the greedy result.
    search = "greedy"
    target = max(sigma * exhaustive_slack, abs_tol)
    for m in range(min_terms, len(support)):
        if comb(k, m) > max_combinations:
            break
        found = None
        for cols in combinations(range(k), m):
            s_, v_, _ = smallest_singular(A[:, list(cols)])
            if s_ <= target and (found is None or s_ < found[0]):
                found = (s_, v_, list(cols))
        if found is not None:
            sigma, vec, support = found
            search = "exhaustive"
            path.append({"n_terms": m, "sigma": sigma, "search": "exhaustive"})
            break
    return {
        "search": search,
        "support": support,
        "vector": vec,
        "sigma": float(sigma),
        "sigma_full": float(sigma_full),
        "threshold": float(threshold),
        "singular_values": svals.tolist(),
        "path": path,
    }


def propagated_noise_sd(expr: sp.Expr, names: list[str], X: np.ndarray, noise_sd: dict[str, float]) -> np.ndarray | None:
    """Pointwise standard deviation of expr(X) induced by independent noise in each variable."""
    if not noise_sd:
        return None
    var = np.zeros(X.shape[0])
    syms = [sp.Symbol(n, real=True) for n in names]
    for name, s in zip(names, syms, strict=True):
        sd = noise_sd.get(name)
        if sd is None or not np.isfinite(sd) or sd <= 0:
            continue
        d = sp.diff(expr, s)
        if d == 0:
            continue
        f = sp.lambdify(syms, d, "numpy")
        with np.errstate(all="ignore"):
            g = np.asarray(f(*[X[:, i] for i in range(X.shape[1])]), dtype=float) * np.ones(X.shape[0])
        var += (g * sd) ** 2
    return np.sqrt(var)


def rref_basis(W: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Rows of the reduced row-echelon form of W (k x p): a sparse basis of the same row space."""
    M = np.array(W, dtype=float, copy=True)
    rows, cols = M.shape
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[piv, c]) < tol:
            continue
        M[[r, piv]] = M[[piv, r]]
        M[r] = M[r] / M[r, c]
        for i in range(rows):
            if i != r:
                M[i] = M[i] - M[i, c] * M[r]
        r += 1
    M[np.abs(M) < tol] = 0.0
    return M[:r]


def resolve_noise(request: Any, ctx: Any, columns: list[str]) -> tuple[dict[str, float], str]:
    """Measurement SDs from ``configuration['noise']`` or the dataset descriptor; empty if unknown."""
    cfg = request.configuration.get("noise")
    out: dict[str, float] = {}
    if isinstance(cfg, dict):
        for c in columns:
            if c in cfg:
                out[c] = float(cfg[c])
        if out:
            return out, "configuration['noise']"
    elif isinstance(cfg, int | float) and not isinstance(cfg, bool):
        return {c: float(cfg) for c in columns}, "configuration['noise'] (same for all columns)"
    desc = ctx.descriptor(request.dataset_id)
    if desc is not None:
        for f in getattr(desc, "features", []):
            if f.name in columns and f.measurement_uncertainty:
                out[f.name] = float(f.measurement_uncertainty)
        if out:
            return out, "dataset descriptor measurement_uncertainty"
    return {}, "unknown"

