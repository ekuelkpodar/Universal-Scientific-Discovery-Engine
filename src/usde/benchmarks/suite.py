"""Benchmark suite: synthetic problems with known ground truth.

Separation of concerns (enforced by structure):

* ``generate(seed, noise) -> (frame, truth)`` builds data *and* the ground truth;
* the runner passes only ``frame`` and the public ``request`` to the module — the module never
  sees ``truth``;
* ``score(result, truth) -> dict`` compares the module's claims with the truth afterwards.

Negative benchmarks (``negative=True``) contain no structure of the claimed kind; they pass only
when the module does *not* report a supported discovery. Every benchmark runs at one or more noise
levels and seeds; the runner reports per-cell pass/fail and aggregate rates.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import solve_ivp

from usde.core.contracts import ClaimType, DiscoveryResult

SUPPORTED = {"statistically_supported", "model_supported", "mechanistically_plausible", "causally_supported_under_assumptions",
             "independently_validated", "reproduced"}


@dataclass
class Benchmark:
    id: str
    category: str
    description: str
    module: str
    generate: Callable[[int, float], tuple[pd.DataFrame, dict[str, Any]]]
    score: Callable[[DiscoveryResult, dict[str, Any]], dict[str, Any]]
    request: dict[str, Any] = field(default_factory=dict)
    noise_levels: tuple[float, ...] = (0.0, 0.05)
    negative: bool = False
    slow: bool = False

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "category": self.category, "description": self.description, "module": self.module,
                "algorithm": self.request.get("algorithm"), "noise_levels": list(self.noise_levels), "negative": self.negative,
                "slow": self.slow}


# ---------------------------------------------------------------------- scoring helpers
def _supported(res: DiscoveryResult, types: set[ClaimType] | None = None) -> list:
    return [c for c in res.claims if c.epistemic_status.value in SUPPORTED and (types is None or c.claim_type in types)]


def _expr_matches(expr_text: str | None, truth_fn: Callable[..., np.ndarray], domain: dict[str, tuple[float, float]],
                  rtol: float = 0.05) -> tuple[bool, float]:
    """Numerical equivalence of a claimed expression with the truth on a dense grid of the domain."""
    if not expr_text:
        return False, float("inf")
    from usde.expressions.safe import parse_expression, to_callable

    try:
        e = parse_expression(expr_text)
    except Exception:  # noqa: BLE001
        return False, float("inf")
    names = list(domain)
    if not {str(s) for s in e.free_symbols} <= set(names):
        return False, float("inf")
    rng = np.random.default_rng(123)
    pts = {k: rng.uniform(lo, hi, 400) for k, (lo, hi) in domain.items()}
    f = to_callable(e, names)
    with np.errstate(all="ignore"):
        pred = np.asarray(f(*[pts[k] for k in names]), float) * np.ones(400)
        true = np.asarray(truth_fn(**pts), float)
    err = float(np.sqrt(np.mean((pred - true) ** 2)) / (np.std(true) + 1e-12))
    return err < rtol, err


def _negative(res: DiscoveryResult, types: set[ClaimType] | None = None, allow: int = 0) -> dict[str, Any]:
    sup = _supported(res, types)
    return {"passed": res.status.value in ("inconclusive", "succeeded") and len(sup) <= allow,
            "false_discoveries": len(sup), "status": res.status.value}


def _edges(res: DiscoveryResult) -> set[tuple[str, str]]:
    out = set()
    for c in res.claims:
        d = c.data or {}
        if c.claim_type == ClaimType.CAUSAL and d.get("source") and d.get("target"):
            out.add((d["source"], d["target"]))
    return out


# ---------------------------------------------------------------------- generators
def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def g_sr(fn: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, n: int = 200):
    def gen(seed: int, noise: float):
        r = _rng(seed)
        x = r.uniform(lo, hi, n)
        y = fn(x)
        y = y + noise * np.std(y) * r.normal(size=n)
        return pd.DataFrame({"x": x, "y": y}), {"fn": lambda x: fn(x), "domain": {"x": (lo, hi)}}
    return gen


def s_sr(res: DiscoveryResult, truth: dict) -> dict:
    sel = [c for c in res.claims if c.expression and (c.data or {}).get("selected")] or [c for c in res.claims if c.expression]
    if not sel:
        return {"passed": False, "reason": "no equation claimed", "status": res.status.value}
    expr = sel[0].expression
    # the claim's expression is the right-hand side for the target
    ok, err = _expr_matches(expr, truth["fn"], truth["domain"], truth.get("rtol", 0.1))
    return {"passed": ok, "normalised_rmse_vs_truth": err, "expression": expr}


def g_sr_multi(seed: int, noise: float):
    r = _rng(seed)
    x1, x2 = r.uniform(-2, 2, 300), r.uniform(-2, 2, 300)
    y = 2 * x1 + 0.5 * x1 * x2 - x2**2
    y = y + noise * np.std(y) * r.normal(size=300)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}), {"fn": lambda x1, x2: 2 * x1 + 0.5 * x1 * x2 - x2**2,
                                                         "domain": {"x1": (-2, 2), "x2": (-2, 2)}}


def g_noise_xy(seed: int, noise: float):
    r = _rng(seed)
    return pd.DataFrame({"x": r.uniform(-3, 3, 200), "y": r.normal(size=200)}), {}


def _ode_frame(f, y0, t, names, seed, noise):
    sol = solve_ivp(f, (t[0], t[-1]), y0, t_eval=t, rtol=1e-10, atol=1e-12)
    Y = sol.y.T
    r = _rng(seed)
    Y = Y + noise * Y.std(0) * r.normal(size=Y.shape)
    return pd.DataFrame(np.column_stack([t, Y]), columns=["t", *names])


def g_ode_logistic(seed, noise):
    df = _ode_frame(lambda t, y: [0.6 * y[0] * (1 - y[0] / 10)], [0.3], np.linspace(0, 25, 400), ["P"], seed, noise)
    return df, {"rhs": {"P": lambda P: 0.6 * P - 0.06 * P**2}, "domain": {"P": (0.3, 10)}, "n_terms": {"P": 2}}


def g_ode_oscillator(seed, noise):
    df = _ode_frame(lambda t, y: [y[1], -4 * y[0]], [1.0, 0.0], np.linspace(0, 10, 1000), ["x", "v"], seed, noise)
    return df, {"rhs": {"x": lambda x, v: v, "v": lambda x, v: -4 * x}, "domain": {"x": (-1, 1), "v": (-2, 2)},
                "n_terms": {"x": 1, "v": 1}}


def g_ode_lorenz(seed, noise):
    def f(t, s):
        x, y, z = s
        return [10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z]
    df = _ode_frame(f, [-8.0, 7.0, 27.0], np.linspace(0, 10, 5000), ["x", "y", "z"], seed, noise)
    return df, {"rhs": {"x": lambda x, y, z: 10 * (y - x), "y": lambda x, y, z: x * (28 - z) - y,
                        "z": lambda x, y, z: x * y - 8 / 3 * z}, "domain": {"x": (-15, 15), "y": (-20, 20), "z": (5, 40)},
                "n_terms": {"x": 2, "y": 3, "z": 2}}


def g_ode_lotka_volterra(seed, noise):
    def f(t, s):
        x, y = s
        return [1.0 * x - 0.1 * x * y, 0.075 * x * y - 1.5 * y]
    df = _ode_frame(f, [10.0, 5.0], np.linspace(0, 40, 800), ["x", "y"], seed, noise)
    return df, {"rhs": {"x": lambda x, y: 1.0 * x - 0.1 * x * y, "y": lambda x, y: 0.075 * x * y - 1.5 * y},
                "domain": {"x": (3, 40), "y": (2, 23)}, "n_terms": {"x": 2, "y": 2}}


def s_ode(res: DiscoveryResult, truth: dict) -> dict:
    """Value agreement on the domain; with ``n_terms`` in the truth the recovered sparsity must match as well."""
    found, errs = {}, {}
    n_terms = truth.get("n_terms") or {}
    for c in res.claims:
        if c.claim_type != ClaimType.DIFFERENTIAL_EQUATION or not c.expression:
            continue
        lhs = (c.data or {}).get("equation_for") or (c.data or {}).get("state") or (c.data or {}).get("lhs")
        if lhs in truth["rhs"]:
            ok, err = _expr_matches(c.expression, truth["rhs"][lhs], truth["domain"], 0.05)
            if lhs in n_terms:
                ok = ok and len(sp.Add.make_args(sp.sympify(c.expression))) == n_terms[lhs]
            found[lhs], errs[lhs] = ok, err
    passed = bool(found) and set(found) == set(truth["rhs"]) and all(found.values())
    return {"passed": passed, "per_state_ok": found, "normalised_rmse": errs, "status": res.status.value}


def g_heat(seed, noise):
    D, L, nx, nt = 0.2, 1.0, 64, 200
    x = np.linspace(0, L, nx, endpoint=False)
    t = np.linspace(0, 0.5, nt)
    u = np.zeros((nt, nx))
    for k in range(1, 4):
        u += np.exp(-D * (2 * np.pi * k) ** 2 * t)[:, None] * np.sin(2 * np.pi * k * x)[None, :] / k
    r = _rng(seed)
    u = u + noise * u.std() * r.normal(size=u.shape)
    T, X = np.meshgrid(t, x, indexing="ij")
    return pd.DataFrame({"t": T.ravel(), "x": X.ravel(), "u": u.ravel()}), {"D": D}


def s_heat(res: DiscoveryResult, truth: dict) -> dict:
    for c in res.claims:
        terms = (c.data or {}).get("terms") or {}
        if not terms:
            continue
        ks = {k.replace(" ", ""): v for k, v in terms.items()}
        uxx = next((v for k, v in ks.items() if k in ("u_xx", "uxx", "u_{xx}")), None)
        others = [abs(v) for k, v in ks.items() if k not in ("u_xx", "uxx", "u_{xx}")]
        if uxx is not None:
            rel = abs(uxx - truth["D"]) / truth["D"]
            return {"passed": rel < 0.1 and all(o < 0.05 * abs(uxx) for o in others), "D_hat": uxx, "rel_error": rel,
                    "extra_terms": len(others)}
    return {"passed": False, "reason": "no u_xx term found", "status": res.status.value}


def g_random_walk(seed, noise):
    r = _rng(seed)
    t = np.arange(400.0)
    return pd.DataFrame({"t": t, "a": np.cumsum(r.normal(size=400)), "b": np.cumsum(r.normal(size=400))}), {}


def g_sir_conservation(seed, noise):
    def f(t, s):
        S, I, R = s
        return [-0.3 * S * I / 1000, 0.3 * S * I / 1000 - 0.1 * I, 0.1 * I]
    df = _ode_frame(f, [990, 10, 0], np.linspace(0, 160, 400), ["S", "I", "R"], seed, noise)
    return df, {"weights": {"S": 1, "I": 1, "R": 1}}


def s_conservation(res: DiscoveryResult, truth: dict) -> dict:
    for c in res.claims:
        w = (c.data or {}).get("weights")
        if c.claim_type == ClaimType.CONSERVATION and w:
            v = np.array([w.get(k, 0.0) for k in truth["weights"]], float)
            t = np.array(list(truth["weights"].values()), float)
            cos = abs(v @ t) / (np.linalg.norm(v) * np.linalg.norm(t) + 1e-12)
            return {"passed": cos > 0.99, "cosine": float(cos), "weights": w}
    return {"passed": False, "reason": "no conservation law", "status": res.status.value}


def g_energy(seed, noise):
    r = _rng(seed)
    t = np.linspace(0, 10, 1000)
    x, v = np.cos(2 * t), -2 * np.sin(2 * t)
    x = x + noise * r.normal(size=t.size)
    v = v + noise * 2 * r.normal(size=t.size)
    return pd.DataFrame({"t": t, "x": x, "v": v}), {"ratio_v2_over_x2": 0.25}


def s_energy(res: DiscoveryResult, truth: dict) -> dict:
    for c in res.claims:
        co = (c.data or {}).get("coefficients") or {}
        if c.claim_type == ClaimType.INVARIANT and "x**2" in co and "v**2" in co and co["x**2"]:
            ratio = co["v**2"] / co["x**2"]
            extra = [k for k, val in co.items() if k not in ("x**2", "v**2") and abs(val) > 0.05 * abs(co["x**2"])]
            return {"passed": abs(ratio - truth["ratio_v2_over_x2"]) < 0.03 and not extra, "ratio": ratio, "extra_terms": extra}
    return {"passed": False, "reason": "no x²/v² invariant found", "status": res.status.value}


def g_allometric(seed, noise):
    r = _rng(seed)
    m = np.exp(r.uniform(0, np.log(1000), 300))
    b = 3 * m**0.75 * np.exp((noise + 0.01) * r.normal(size=300))
    return pd.DataFrame({"m": m, "b": b}), {"exponent": 0.75}


def s_allometric(res: DiscoveryResult, truth: dict) -> dict:
    e = res.metrics.get("exponent")
    if e is None:
        return {"passed": False, "status": res.status.value}
    return {"passed": abs(e - truth["exponent"]) < 0.03 and bool(_supported(res)), "exponent": e}


def g_powerlaw_tail(seed, noise):
    r = _rng(seed)
    return pd.DataFrame({"s": (1 - r.uniform(size=4000)) ** (-1 / 1.5)}), {"alpha": 2.5}


def s_powerlaw_tail(res: DiscoveryResult, truth: dict) -> dict:
    a = res.metrics.get("alpha") or next(((c.data or {}).get("alpha") for c in res.claims if (c.data or {}).get("alpha")), None)
    if a is None:
        return {"passed": False, "status": res.status.value, "metrics": list(res.metrics)}
    return {"passed": abs(a - truth["alpha"]) < 0.15, "alpha": a}


def g_collider(seed, noise):
    r = _rng(seed)
    n = 2000
    x, z = r.normal(size=n), r.normal(size=n)
    y = x + z + 0.5 * r.normal(size=n)
    w = y + 0.5 * r.normal(size=n)
    return pd.DataFrame({"x": x, "z": z, "y": y, "w": w}), {"edges": {("x", "y"), ("z", "y"), ("y", "w")}}


def s_edges(res: DiscoveryResult, truth: dict) -> dict:
    est = _edges(res)
    t = truth["edges"]
    tp = len(est & t)
    shd = len(est - t) + len(t - est)
    return {"passed": shd == 0, "shd": shd, "precision": tp / len(est) if est else 0.0, "recall": tp / len(t),
            "estimated": sorted(map(list, est))}


def g_granger(seed, noise):
    r = _rng(seed)
    n = 800
    x, y = r.normal(size=n), np.zeros(n)
    for k in range(1, n):
        y[k] = 0.6 * x[k - 1] + 0.3 * y[k - 1] + 0.5 * r.normal()
    return pd.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}), {"edges": {("x", "y")}}


def g_independent(seed, noise):
    r = _rng(seed)
    return pd.DataFrame(r.normal(size=(1000, 4)), columns=["a", "b", "c", "d"]), {}


def g_assoc(seed, noise):
    r = _rng(seed)
    cols = {f"n{i}": r.normal(size=300) for i in range(12)}
    cols["a"] = r.normal(size=300)
    cols["b"] = cols["a"] + r.normal(size=300)
    cols["c"] = r.normal(size=300)
    cols["d"] = -0.5 * cols["c"] + r.normal(size=300)
    return pd.DataFrame(cols), {"pairs": {frozenset(("a", "b")), frozenset(("c", "d"))}}


def s_assoc(res: DiscoveryResult, truth: dict) -> dict:
    found = {frozenset(c.variables[:2]) for c in _supported(res, {ClaimType.STATISTICAL_ASSOCIATION}) if len(c.variables) >= 2}
    fp = len(found - truth["pairs"])
    return {"passed": truth["pairs"] <= found and fp <= 1, "recall": len(found & truth["pairs"]) / 2, "false_positives": fp}


def g_blobs(seed, noise):
    r = _rng(seed)
    X = np.vstack([r.normal(c, 0.6 + noise, (120, 2)) for c in [(0, 0), (5, 5), (0, 6)]])
    return pd.DataFrame(X, columns=["a", "b"]), {"k": 3}


def s_blobs(res: DiscoveryResult, truth: dict) -> dict:
    k = next(((c.data or {}).get("k") for c in _supported(res, {ClaimType.PATTERN})), None)
    return {"passed": k == truth["k"], "k": k}


def g_unimodal(seed, noise):
    r = _rng(seed)
    return pd.DataFrame(r.normal(size=(360, 2)), columns=["a", "b"]), {}


def g_regime(seed, noise):
    r = _rng(seed)
    y = np.r_[r.normal(0, 1, 500), r.normal(2.0, 1, 500)]
    return pd.DataFrame({"t": np.arange(1000.0), "y": y}), {"change_point": 500}


def s_regime(res: DiscoveryResult, truth: dict) -> dict:
    cps = res.metrics.get("change_points") or []
    ok = len(cps) == 1 and abs(cps[0] - truth["change_point"]) <= 25
    return {"passed": ok and bool(_supported(res)), "change_points": cps}


def g_stationary(seed, noise):
    r = _rng(seed)
    return pd.DataFrame({"t": np.arange(1000.0), "y": r.normal(size=1000)}), {}


def g_anomaly(seed, noise):
    r = _rng(seed)
    X = r.normal(size=(1000, 3))
    idx = r.choice(1000, 10, replace=False)
    X[idx] += 7
    return pd.DataFrame(X, columns=["p", "q", "r"]), {"indices": set(map(int, idx))}


def s_anomaly(res: DiscoveryResult, truth: dict) -> dict:
    flagged = set(map(int, res.metrics.get("flagged_indices") or []))
    tp = len(flagged & truth["indices"])
    prec = tp / len(flagged) if flagged else 0.0
    rec = tp / len(truth["indices"])
    return {"passed": rec >= 0.9 and prec >= 0.5, "precision": prec, "recall": rec, "n_flagged": len(flagged)}


def g_period(seed, noise):
    r = _rng(seed)
    t = np.arange(1000.0)
    return pd.DataFrame({"t": t, "y": np.sin(2 * np.pi * t / 50) + (0.3 + noise * 5) * r.normal(size=t.size)}), {"period": 50}


def s_period(res: DiscoveryResult, truth: dict) -> dict:
    periods = [(c.data or {}).get("period") for c in _supported(res) if (c.data or {}).get("period")]
    ok = any(abs(p - truth["period"]) / truth["period"] < 0.05 for p in periods)
    return {"passed": ok and len(periods) <= 2, "periods": periods}


def g_white(seed, noise):
    r = _rng(seed)
    return pd.DataFrame({"t": np.arange(1000.0), "y": r.normal(size=1000)}), {}


def g_latent(seed, noise):
    r = _rng(seed)
    F = r.normal(size=(600, 3))
    L = np.linalg.qr(r.normal(size=(12, 3)))[0].T * 3
    return pd.DataFrame(F @ L + (0.3 + noise) * r.normal(size=(600, 12)), columns=[f"v{i}" for i in range(12)]), {"k": 3}


def s_latent(res: DiscoveryResult, truth: dict) -> dict:
    k = res.metrics.get("n_components")
    return {"passed": k == truth["k"], "n_components": k}


def g_chain_net(seed, noise):
    r = _rng(seed)
    x1 = r.normal(size=800)
    x2 = x1 + 0.5 * r.normal(size=800)
    x3 = x2 + 0.5 * r.normal(size=800)
    x4 = r.normal(size=800)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4}), {"edges": {frozenset(("x1", "x2")), frozenset(("x2", "x3"))}}


def s_undirected(res: DiscoveryResult, truth: dict) -> dict:
    est = {frozenset((e["source"], e["target"])) for e in (res.metrics.get("edges") or []) if isinstance(e, dict)}
    return {"passed": est == truth["edges"], "edges": sorted(map(sorted, est))}


def g_nonlinear_dep(seed, noise):
    r = _rng(seed)
    x = r.normal(size=800)
    return pd.DataFrame({"x": x, "y": x**2 + (0.1 + noise) * r.normal(size=800), "z": r.normal(size=800)}), \
        {"pairs": {frozenset(("x", "y"))}}


def s_dep(res: DiscoveryResult, truth: dict) -> dict:
    found = {frozenset(((c.data or {}).get("x"), (c.data or {}).get("y"))) for c in _supported(res, {ClaimType.DEPENDENCY})}
    return {"passed": found == truth["pairs"], "found": sorted(map(sorted, found))}


def g_dmd(seed, noise):
    th, rho = 0.2, 0.99
    A = rho * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Z = np.zeros((300, 2))
    Z[0] = [1, 0]
    for k in range(1, 300):
        Z[k] = A @ Z[k - 1]
    r = _rng(seed)
    Z = Z + noise * 0.05 * r.normal(size=Z.shape)
    return pd.DataFrame({"t": np.arange(300.0), "u": Z[:, 0], "w": Z[:, 1]}), {"angular_frequency": th, "growth_rate": np.log(rho)}


def s_dmd(res: DiscoveryResult, truth: dict) -> dict:
    for c in res.claims:
        d = c.data or {}
        if d.get("angular_frequency") is not None:
            ok = abs(abs(d["angular_frequency"]) - truth["angular_frequency"]) < 0.01 and abs(d["growth_rate"] - truth["growth_rate"]) < 0.01
            return {"passed": ok, "omega": d["angular_frequency"], "growth": d["growth_rate"]}
    return {"passed": False, "status": res.status.value}


def g_implicit(seed, noise):
    r = _rng(seed)
    p, v = r.uniform(1, 5, 300), r.uniform(1, 5, 300)
    T = p * v / 2 * (1 + noise * 0.2 * r.normal(size=300))
    return pd.DataFrame({"p": p, "v": v, "T": T}), {"coefficients": {"T": -2.0, "p*v": 1.0}}


def s_implicit(res: DiscoveryResult, truth: dict) -> dict:
    for c in _supported(res, {ClaimType.EQUATION}):
        co = (c.data or {}).get("coefficients") or {}
        if "T" in co and "p*v" in co and co["p*v"]:
            ratio = co["T"] / co["p*v"]
            extra = [k for k in co if k not in ("T", "p*v") and abs(co[k]) > 0.05 * abs(co["p*v"])]
            return {"passed": abs(ratio + 2) < 0.1 and not extra, "ratio": ratio, "extra": extra}
    return {"passed": False, "status": res.status.value}


def g_feedback(seed, noise):
    r = _rng(seed)
    n = 1500
    a, b = np.zeros(n), np.zeros(n)
    for k in range(1, n):
        a[k] = 0.5 * a[k - 1] - 0.4 * b[k - 1] + r.normal()
        b[k] = 0.5 * b[k - 1] + 0.4 * a[k - 1] + r.normal()
    return pd.DataFrame({"t": np.arange(n, dtype=float), "a": a, "b": b}), {"loop": "balancing"}


def s_feedback(res: DiscoveryResult, truth: dict) -> dict:
    kinds = [str((c.data or {}).get("polarity") or (c.data or {}).get("type") or c.statement).lower() for c in _supported(res)]
    return {"passed": any(truth["loop"] in k for k in kinds), "loops": kinds}


def g_model_noise(seed, noise):
    r = _rng(seed)
    return pd.DataFrame(r.normal(size=(200, 5)), columns=["a", "b", "c", "d", "y"]), {}


def g_backdoor(seed, noise):
    r = _rng(seed)
    n = 3000
    c = r.normal(size=n)
    t = 0.8 * c + r.normal(size=n)
    y = 2.0 * t + 1.5 * c + r.normal(size=n)
    return pd.DataFrame({"c": c, "t": t, "y": y}), {"ate": 2.0}


def s_backdoor(res: DiscoveryResult, truth: dict) -> dict:
    ate = res.metrics.get("ate")
    if ate is None:
        ate = next(((c.data or {}).get("ate") for c in res.claims if (c.data or {}).get("ate") is not None), None)
    if isinstance(ate, dict):
        ate = ate.get("estimate")
    if ate is None:
        return {"passed": False, "status": res.status.value, "metrics": list(res.metrics)[:20]}
    return {"passed": abs(ate - truth["ate"]) < 0.15, "ate": ate}


# --- parameters, Bayesian selection, topology, spatial
def g_param_decay(seed, noise):
    rng = _rng(seed)
    x = np.linspace(0, 5, 150)
    y = 3.0 * np.exp(-1.2 * x) + 0.5
    y = y + (noise + 0.01) * rng.standard_normal(len(x))
    return pd.DataFrame({"x": x, "y": y}), {"params": {"a": 3.0, "b": 1.2, "c": 0.5}}


def s_params(res: DiscoveryResult, truth: dict) -> dict:
    est, covered = {}, {}
    for c in res.claims:
        d = c.data or {}
        name = (c.statement.split(" = ")[0] or "").strip()
        if c.claim_type == ClaimType.PARAMETER and name in truth["params"]:
            ivs = [u for u in c.uncertainty if u.lower is not None and u.upper is not None]
            lo, hi = (ivs[0].lower, ivs[0].upper) if ivs else (None, None)
            est[name] = d.get("estimate")
            # 95% intervals should cover the truth; also require 5% relative accuracy of the point estimate
            covered[name] = (lo is not None and hi is not None and lo <= truth["params"][name] <= hi) or \
                abs(d.get("estimate", np.inf) - truth["params"][name]) <= 0.05 * abs(truth["params"][name])
    passed = set(covered) == set(truth["params"]) and all(covered.values())
    return {"passed": passed, "estimates": est, "covered_or_close": covered}


def g_bayes_select(seed, noise):
    rng = _rng(seed)
    X = rng.standard_normal((200, 4))
    y = 2 * X[:, 0] - X[:, 1] + (0.5 + noise * 10) * rng.standard_normal(200)
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "x4": X[:, 3], "y": y}), {"relevant": ["x1", "x2"]}


def s_bayes_select(res: DiscoveryResult, truth: dict) -> dict:
    best = None
    for c in res.claims:
        if c.claim_type == ClaimType.MODEL_SELECTION:
            best = (c.data or {}).get("best_model", {}).get("features")
    return {"passed": best is not None and sorted(best) == sorted(truth["relevant"]), "best_model": best}


def g_clusters_topology(seed, noise):
    rng = _rng(seed)
    centres = [(0, 0), (5, 0), (0, 5)]
    P = np.vstack([rng.normal(c, 0.3 + noise * 4, (60, 2)) for c in centres])
    return pd.DataFrame(P, columns=["a", "b"]), {"components": 3}


def s_topology(res: DiscoveryResult, truth: dict) -> dict:
    n = res.metrics.get("n_persistent_components")
    return {"passed": n == truth["components"], "components": n}


def g_gauss_cloud(seed, noise):
    rng = _rng(seed)
    return pd.DataFrame(rng.multivariate_normal([0, 0], [[4, 1.5], [1.5, 1]], 300), columns=["a", "b"]), {}


def g_spatial_field(seed, noise):
    rng = _rng(seed)
    xy = rng.uniform(0, 10, (300, 2))
    z = np.sin(xy[:, 0] / 2) + np.cos(xy[:, 1] / 2) + (0.2 + noise * 4) * rng.standard_normal(300)
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "z": z}), {"sign": 1}


def g_spatial_random(seed, noise):
    rng = _rng(seed)
    xy = rng.uniform(0, 10, (300, 2))
    return pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "z": rng.standard_normal(300)}), {}


def s_spatial(res: DiscoveryResult, truth: dict) -> dict:
    sup = _supported(res, {ClaimType.PATTERN})
    i = res.metrics.get("morans_i")
    return {"passed": bool(sup) and i is not None and np.sign(i) == truth["sign"], "morans_i": i}


# --- dynamics classification, scaling exponents, phase transitions (modules 25, 27, 28)
def g_lorenz_long(seed, noise):
    from usde.simulation.registry import get_model

    rng = _rng(seed)
    x0 = [float(v) for v in rng.uniform(-10, 10, 2)] + [float(rng.uniform(10, 30))]
    d = get_model("lorenz").simulate(initial={"x": x0[0], "y": x0[1], "z": x0[2]}, t_max=70, n_points=3501)
    d = d[d.t >= 10].reset_index(drop=True)
    d["x"] = d["x"] + noise * d["x"].std() * rng.standard_normal(len(d))
    return d, {"lyapunov": 0.906}


def s_chaos(res: DiscoveryResult, truth: dict) -> dict:
    lam = res.metrics.get("largest_lyapunov")
    ok = res.status.value == "succeeded" and "chao" in res.summary.lower() and lam is not None and lam > 0
    return {"passed": ok, "largest_lyapunov": lam, "truth": truth["lyapunov"]}


def g_ar1_noise(seed, noise):
    rng = _rng(seed)
    x = np.zeros(2000)
    for i in range(1, 2000):
        x[i] = 0.9 * x[i - 1] + rng.normal()
    return pd.DataFrame({"t": np.arange(2000.0), "x": x}), {}


def s_status_inconclusive(res: DiscoveryResult, truth: dict) -> dict:
    return {"passed": res.status.value == "inconclusive", "status": res.status.value}


def g_brownian(seed, noise):
    rng = _rng(seed)
    return pd.DataFrame({"x": np.cumsum(rng.normal(size=2048))}), {"alpha": 1.5}


def g_white_dfa(seed, noise):
    rng = _rng(seed)
    return pd.DataFrame({"x": rng.normal(size=2048)}), {"alpha": 0.5}


def s_dfa(res: DiscoveryResult, truth: dict) -> dict:
    a = res.metrics.get("dfa_alpha")
    return {"passed": a is not None and abs(a - truth["alpha"]) <= 0.15 and res.status.value == "succeeded", "dfa_alpha": a}


def g_step_not_transition(seed, noise):
    rng = _rng(seed)
    T = np.linspace(0, 1, 200)
    return pd.DataFrame({"x": T, "y": (T > 0.5) + rng.normal(0, 0.1, len(T))}), {}


def s_not_transition(res: DiscoveryResult, truth: dict) -> dict:
    v = res.metrics.get("verdict")
    return {"passed": v != "transition_supported", "verdict": v}


def _neg(types: set[ClaimType] | None = None, allow: int = 0):
    return lambda res, truth: _negative(res, types, allow)


# ---------------------------------------------------------------------- registry
BENCHMARKS: list[Benchmark] = [
    # symbolic regression and equations
    Benchmark("sr_quadratic", "equations", "y = 2.5x² − 1", "symbolic_regression", g_sr(lambda x: 2.5 * x**2 - 1, -3, 3), s_sr,
              {"target_variables": ["y"], "feature_variables": ["x"], "algorithm": "template_search"}),
    Benchmark("sr_sine", "equations", "y = 3 sin(1.5x + 0.3)", "symbolic_regression", g_sr(lambda x: 3 * np.sin(1.5 * x + 0.3), -4, 4), s_sr,
              {"target_variables": ["y"], "feature_variables": ["x"], "algorithm": "template_search"}),
    Benchmark("sr_kepler", "equations", "Kepler's third law T = a^1.5", "symbolic_regression", g_sr(lambda x: x**1.5, 0.3, 30), s_sr,
              {"target_variables": ["y"], "feature_variables": ["x"], "algorithm": "template_search"}),
    Benchmark("sr_exp_decay", "equations", "y = 5 exp(−0.7x)", "symbolic_regression", g_sr(lambda x: 5 * np.exp(-0.7 * x), 0, 6), s_sr,
              {"target_variables": ["y"], "feature_variables": ["x"], "algorithm": "template_search"}),
    Benchmark("sr_multivariate", "equations", "y = 2x₁ + 0.5x₁x₂ − x₂²", "symbolic_regression", g_sr_multi, s_sr,
              {"target_variables": ["y"], "feature_variables": ["x1", "x2"], "algorithm": "sparse_library"}),
    Benchmark("neg_sr_noise", "negative", "y independent of x", "symbolic_regression", g_noise_xy, _neg({ClaimType.EQUATION}),
              {"target_variables": ["y"], "feature_variables": ["x"], "algorithm": "template_search"}, negative=True),
    Benchmark("implicit_ideal_gas", "equations", "implicit pv = 2T", "equation_discovery", g_implicit, s_implicit,
              {"algorithm": "implicit_nullspace"}),
    # differential equations
    Benchmark("ode_logistic", "dynamics", "logistic growth dP/dt = 0.6P(1 − P/10)", "differential_equation_discovery", g_ode_logistic,
              s_ode, {"time_variable": "t", "target_variables": ["P"], "algorithm": "sindy"}, noise_levels=(0.0, 0.01)),
    Benchmark("ode_oscillator", "dynamics", "harmonic oscillator ẍ = −4x", "differential_equation_discovery", g_ode_oscillator, s_ode,
              {"time_variable": "t", "target_variables": ["x", "v"], "algorithm": "sindy"}, noise_levels=(0.0, 0.01)),
    Benchmark("ode_lotka_volterra", "dynamics", "Lotka–Volterra predator–prey (sparse 2-term right-hand sides)",
              "differential_equation_discovery", g_ode_lotka_volterra, s_ode,
              {"time_variable": "t", "target_variables": ["x", "y"], "algorithm": "sindy"}, noise_levels=(0.0, 0.01)),
    Benchmark("ode_lorenz", "dynamics", "Lorenz system", "differential_equation_discovery", g_ode_lorenz, s_ode,
              {"time_variable": "t", "target_variables": ["x", "y", "z"], "algorithm": "sindy"}, noise_levels=(0.0, 0.005), slow=True),
    Benchmark("pde_heat", "dynamics", "heat equation u_t = 0.2 u_xx", "differential_equation_discovery", g_heat, s_heat,
              {"algorithm": "pde_find", "configuration": {"time_column": "t", "space_column": "x", "field": "u"}},
              noise_levels=(0.0,)),
    Benchmark("neg_ode_random_walk", "negative", "independent random walks have no ODE", "differential_equation_discovery",
              g_random_walk, _neg({ClaimType.DIFFERENTIAL_EQUATION}), {"time_variable": "t", "target_variables": ["a", "b"],
                                                                       "algorithm": "sindy"}, negative=True),
    # invariants, conservation, scaling
    Benchmark("conservation_sir", "invariants", "S + I + R conserved", "conservation_law_discovery", g_sir_conservation, s_conservation,
              {"algorithm": "linear_conservation", "time_variable": "t"}, noise_levels=(0.0, 0.001)),
    Benchmark("invariant_energy", "invariants", "x² + v²/4 conserved", "invariant_discovery", g_energy, s_energy,
              {"time_variable": "t"}, noise_levels=(0.0, 0.01)),
    Benchmark("scaling_allometric", "scaling", "b = 3 m^0.75", "scaling_law_discovery", g_allometric, s_allometric,
              {"algorithm": "allometric", "target_variables": ["b"], "feature_variables": ["m"]}),
    Benchmark("scaling_powerlaw_tail", "scaling", "Pareto tail α = 2.5", "scaling_law_discovery", g_powerlaw_tail, s_powerlaw_tail,
              {"algorithm": "power_law_distribution", "target_variables": ["s"]}, noise_levels=(0.0,)),
    # causality and dependence
    Benchmark("causal_collider_pc", "causality", "x → y ← z, y → w", "causal_discovery", g_collider, s_edges, {"algorithm": "pc"},
              noise_levels=(0.0,)),
    Benchmark("causal_granger", "causality", "lagged x → y", "causal_discovery", g_granger, s_edges,
              {"algorithm": "granger", "time_variable": "t"}, noise_levels=(0.0,)),
    Benchmark("neg_causal_independent", "negative", "independent variables", "causal_discovery", g_independent,
              _neg({ClaimType.CAUSAL}), {"algorithm": "pc"}, noise_levels=(0.0,), negative=True),
    Benchmark("backdoor_ate", "causality", "ATE = 2 with confounder c", "counterfactual_inference", g_backdoor, s_backdoor,
              {"algorithm": "backdoor_ate", "target_variables": ["y"],
               "configuration": {"edges": ["c->t", "c->y", "t->y"], "treatment": "t"}},
              noise_levels=(0.0,)),
    Benchmark("dependency_nonlinear", "dependence", "y = x² + noise (Pearson ≈ 0)", "dependency_discovery", g_nonlinear_dep, s_dep,
              {"algorithm": "mutual_information"}, noise_levels=(0.0,)),
    Benchmark("stat_associations_fdr", "statistics", "2 true pairs among 16 variables", "statistical_discovery", g_assoc, s_assoc,
              {"algorithm": "association_tests"}, noise_levels=(0.0,)),
    Benchmark("neg_stat_noise", "negative", "16 independent noise variables", "statistical_discovery", g_independent,
              _neg({ClaimType.STATISTICAL_ASSOCIATION}, allow=1), {"algorithm": "association_tests"}, noise_levels=(0.0,), negative=True),
    Benchmark("network_partial_corr", "networks", "chain x1–x2–x3 (no x1–x3)", "network_discovery", g_chain_net, s_undirected,
              {"algorithm": "partial_correlation_network"}, noise_levels=(0.0,)),
    Benchmark("feedback_balancing", "dynamics", "two-variable balancing loop", "feedback_loop_discovery", g_feedback, s_feedback,
              {"algorithm": "var_granger_loops", "time_variable": "t"}, noise_levels=(0.0,)),
    Benchmark("sysid_dmd", "dynamics", "linear rotation-decay system", "system_identification", g_dmd, s_dmd,
              {"algorithm": "dmd", "time_variable": "t"}),
    # patterns, regimes, anomalies
    Benchmark("clusters_three", "patterns", "three Gaussian blobs", "pattern_discovery", g_blobs, s_blobs, {"algorithm": "clustering"}),
    Benchmark("neg_clusters_unimodal", "negative", "single Gaussian (no clusters)", "pattern_discovery", g_unimodal,
              _neg({ClaimType.PATTERN}), {"algorithm": "clustering"}, noise_levels=(0.0,), negative=True),
    Benchmark("regime_mean_shift", "regimes", "mean shift at t = 500", "regime_discovery", g_regime, s_regime,
              {"algorithm": "change_point_segmentation", "time_variable": "t"}, noise_levels=(0.0,)),
    Benchmark("neg_regime_stationary", "negative", "stationary white noise", "regime_discovery", g_stationary,
              _neg({ClaimType.REGIME}), {"algorithm": "change_point_segmentation", "time_variable": "t"}, noise_levels=(0.0,),
              negative=True),
    Benchmark("anomaly_injected", "anomalies", "10 injected outliers in 1000 rows", "anomaly_discovery", g_anomaly, s_anomaly, {},
              noise_levels=(0.0,)),
    Benchmark("periodicity_50", "patterns", "period-50 sinusoid in noise", "temporal_discovery", g_period, s_period,
              {"algorithm": "periodicity", "time_variable": "t"}),
    Benchmark("neg_periodicity_white", "negative", "white noise has no period", "temporal_discovery", g_white,
              _neg({ClaimType.PATTERN}), {"algorithm": "periodicity", "time_variable": "t"}, noise_levels=(0.0,), negative=True),
    Benchmark("param_exp_decay", "parameters", "y = a·exp(−b·x) + c with a=3, b=1.2, c=0.5", "parameter_discovery",
              g_param_decay, s_params, {"algorithm": "expression_fit", "target_variables": ["y"], "feature_variables": ["x"],
                                        "configuration": {"expression": "a*exp(-b*x) + c", "n_boot": 50, "mcmc_steps": 800}}),
    Benchmark("bayes_variable_selection", "statistics", "y depends on x1, x2 only (x3, x4 irrelevant)", "bayesian_inference",
              g_bayes_select, s_bayes_select, {"algorithm": "conjugate_linear", "target_variables": ["y"],
                                               "feature_variables": ["x1", "x2", "x3", "x4"]}),
    Benchmark("topology_three_components", "structure", "three separated point clouds", "topological_discovery",
              g_clusters_topology, s_topology, {"algorithm": "persistent_homology_h0"}),
    Benchmark("neg_topology_gaussian", "negative", "one correlated Gaussian cloud has one component", "topological_discovery",
              g_gauss_cloud, _neg({ClaimType.STRUCTURE}), {"algorithm": "persistent_homology_h0"}, noise_levels=(0.0,),
              negative=True),
    Benchmark("spatial_autocorrelation", "structure", "smooth spatial field (positive Moran's I)", "spatial_discovery",
              g_spatial_field, s_spatial, {"algorithm": "morans_i", "target_variables": ["z"],
                                          "configuration": {"coordinates": ["x", "y"]}}),
    Benchmark("neg_spatial_random", "negative", "spatially independent values", "spatial_discovery", g_spatial_random,
              _neg({ClaimType.PATTERN}), {"algorithm": "morans_i", "target_variables": ["z"],
                                          "configuration": {"coordinates": ["x", "y"]}}, noise_levels=(0.0,), negative=True),
    Benchmark("dynamics_lorenz_chaos", "dynamics", "Lorenz x(t) is chaotic (λ₁ ≈ 0.906)", "dynamical_systems_discovery",
              g_lorenz_long, s_chaos, {"target_variables": ["x"], "time_variable": "t"}, noise_levels=(0.0,), slow=True),
    Benchmark("neg_dynamics_ar1", "negative", "AR(1) noise is not deterministic chaos", "dynamical_systems_discovery",
              g_ar1_noise, s_status_inconclusive, {"target_variables": ["x"], "time_variable": "t"}, noise_levels=(0.0,),
              negative=True),
    Benchmark("dfa_brownian", "scaling", "Brownian motion has DFA exponent 1.5", "multiscale_discovery", g_brownian, s_dfa,
              {"target_variables": ["x"], "algorithm": "dfa"}, noise_levels=(0.0,)),
    Benchmark("neg_dfa_white", "negative", "white noise has no long-range correlation (α = 0.5)", "multiscale_discovery",
              g_white_dfa, s_status_inconclusive, {"target_variables": ["x"], "algorithm": "dfa"}, noise_levels=(0.0,),
              negative=True),
    Benchmark("neg_phase_step", "negative", "a plain step is a change point, not a phase transition",
              "phase_transition_discovery", g_step_not_transition, s_not_transition,
              {"target_variables": ["y"], "feature_variables": ["x"]}, noise_levels=(0.0,), negative=True),
    Benchmark("latent_three_factors", "patterns", "3 latent factors behind 12 variables", "latent_structure_discovery", g_latent,
              s_latent, {"algorithm": "pca_parallel"}),
    Benchmark("neg_model_search_noise", "negative", "target unpredictable from features", "automated_model_discovery", g_model_noise,
              _neg({ClaimType.PREDICTIVE, ClaimType.MODEL_SELECTION}), {"target_variables": ["y"], "algorithm": "model_search"},
              noise_levels=(0.0,), negative=True, slow=True),
]

BY_ID = {b.id: b for b in BENCHMARKS}


def list_benchmarks() -> list[dict[str, Any]]:
    return [b.describe() for b in BENCHMARKS]
