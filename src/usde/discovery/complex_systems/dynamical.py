"""Module 25: Dynamical Systems Discovery Engine.

Algorithms
----------
``classify_dynamics``      Classifies a scalar time series as converging to a fixed point, periodic
                           (limit cycle), chaotic, or undetermined. Chaos is only claimed when (a) the
                           largest Lyapunov exponent (Rosenstein) is positive, (b) the series is not
                           periodic (spectral concentration), and (c) a nonlinear-prediction
                           determinism statistic beats every phase-randomised surrogate (rank test,
                           p = 1/(n_surrogates+1)). Positive λ alone is never accepted, because noise
                           and linear stochastic processes also give positive Rosenstein slopes.
``lyapunov_rosenstein``    Largest Lyapunov exponent (Rosenstein et al. 1993) with the same surrogate
                           determinism check.
``embedding``              Time-delay embedding: delay from the first minimum of the average mutual
                           information (Fraser & Swinney 1986), dimension from false nearest
                           neighbours (Kennel et al. 1992).
``recurrence_quantification``  Recurrence rate, determinism (DET), laminarity (LAM), mean diagonal line
                           length and line-length entropy (Marwan et al. 2007); DET is compared with
                           phase-randomised surrogates at the same recurrence rate.
``fixed_points``           Fixed points of a user-supplied ODE system (safe expressions, parsed with
                           ``usde.expressions.safe``), found by multi-start root finding, with Jacobian
                           eigenvalues and linear-stability classification.

Assumptions: uniformly sampled, (approximately) stationary series long enough to cover the
attractor; one observed variable is a generic observable (Takens). Limitations: short or noisy
series bias Lyapunov estimates; phase-randomised surrogates test against linear Gaussian
processes only (amplitude distribution may differ); fixed-point search is local and can miss
roots outside the search box.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import fsolve
from scipy.spatial import cKDTree

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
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
from usde.expressions.safe import parse_expression, to_callable

REFS = {
    "rosenstein": "Rosenstein M.T., Collins J.J. & De Luca C.J. (1993) Physica D 65:117",
    "kennel": "Kennel M.B., Brown R. & Abarbanel H.D.I. (1992) Phys. Rev. A 45:3403",
    "fraser": "Fraser A.M. & Swinney H.L. (1986) Phys. Rev. A 33:1134",
    "theiler": "Theiler J. et al. (1992) Physica D 58:77",
    "marwan": "Marwan N., Romano M.C., Thiel M. & Kurths J. (2007) Phys. Rep. 438:237",
    "takens": "Takens F. (1981) Lecture Notes in Mathematics 898:366",
    "strogatz": "Strogatz S.H. (2015) Nonlinear Dynamics and Chaos, 2nd ed.",
}


# ---------------------------------------------------------------------- shared numerical helpers
def series_from_frame(request: DiscoveryRequest, frame, *, min_len: int = 50) -> tuple[np.ndarray, np.ndarray, str]:
    """(t, x, column) for the target variable (or the first numeric non-time column)."""
    tcol = request.time_variable
    if request.target_variables:
        col = request.target_variables[0]
    else:
        cands = [c for c in frame.select_dtypes("number").columns if c != tcol]
        if not cands:
            raise InputValidationError("no numeric column to analyse")
        col = cands[0]
    sub = frame[[c for c in (tcol, col) if c]].apply(lambda s: s.astype(float)).dropna()
    if tcol:
        sub = sub.sort_values(tcol)
    x = sub[col].to_numpy(float)
    t = sub[tcol].to_numpy(float) if tcol else np.arange(len(x), dtype=float)
    if len(x) < min_len:
        raise InputValidationError(f"need at least {min_len} observations of {col!r}, have {len(x)}")
    if np.std(x) == 0:
        raise InputValidationError(f"column {col!r} is constant")
    dts = np.diff(t)
    if np.any(dts <= 0):
        raise InputValidationError("time values must be strictly increasing")
    if np.std(dts) > 0.01 * np.mean(dts):
        raise InputValidationError("series must be uniformly sampled (resample first)")
    return t, x, col


def phase_randomised(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fourier-transform surrogate: same power spectrum, random phases (Theiler et al. 1992)."""
    n = len(x)
    f = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(f))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n) + x.mean()


def ami(x: np.ndarray, max_lag: int, bins: int = 16) -> np.ndarray:
    """Average mutual information I(x_t; x_{t+lag}) in nats for lags 0..max_lag (histogram estimator)."""
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    d = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    k = len(edges) - 1
    out = []
    for lag in range(max_lag + 1):
        a, b = d[: len(d) - lag], d[lag:]
        joint = np.bincount(a * k + b, minlength=k * k).reshape(k, k).astype(float)
        joint /= joint.sum()
        pa, pb = joint.sum(1), joint.sum(0)
        nz = joint > 0
        out.append(float(np.sum(joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz]))))
    return np.asarray(out)


def choose_delay(x: np.ndarray, max_lag: int | None = None) -> tuple[int, np.ndarray]:
    max_lag = max_lag or min(100, len(x) // 10)
    a = ami(x, max_lag)
    for i in range(1, len(a) - 1):
        if a[i] < a[i - 1] and a[i] <= a[i + 1]:
            return i, a
    below = np.flatnonzero(a < a[0] / np.e)
    return (int(below[0]) if below.size else max(1, max_lag // 4)), a


def embed(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    n = len(x) - (m - 1) * tau
    if n < 10:
        raise InputValidationError("series too short for the requested embedding")
    return np.stack([x[i * tau: i * tau + n] for i in range(m)], axis=1)


def fnn_fractions(x: np.ndarray, tau: int, max_dim: int = 8, rtol: float = 15.0, atol: float = 2.0) -> np.ndarray:
    """Fraction of false nearest neighbours for m = 1..max_dim (Kennel et al. 1992)."""
    sd = np.std(x)
    out = []
    for m in range(1, max_dim + 1):
        n = len(x) - m * tau
        if n < 20:
            break
        Y = embed(x, m, tau)[:n]
        tree = cKDTree(Y)
        dist, idx = tree.query(Y, k=2)
        d, j = dist[:, 1], idx[:, 1]
        extra = np.abs(x[np.arange(n) + m * tau] - x[j + m * tau])
        with np.errstate(divide="ignore", invalid="ignore"):
            false = (extra / np.maximum(d, 1e-12) > rtol) | (np.sqrt(d**2 + extra**2) / sd > atol)
        out.append(float(np.mean(false)))
    return np.asarray(out)


def choose_dimension(fnn: np.ndarray, threshold: float = 0.05) -> int:
    below = np.flatnonzero(fnn < threshold)
    return int(below[0] + 1) if below.size else int(np.argmin(fnn) + 1)


def mean_period(x: np.ndarray) -> float:
    """Mean period in samples from the power-weighted mean frequency."""
    f = np.fft.rfftfreq(len(x))
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    p[0] = 0
    mf = float(np.sum(f * p) / np.sum(p)) if p.sum() > 0 else 0.0
    return 1.0 / mf if mf > 0 else float(len(x))


def rosenstein(x: np.ndarray, m: int, tau: int, *, min_tsep: int, n_steps: int, max_points: int = 2500) -> np.ndarray:
    """Mean log divergence <ln d_j(i)> of initially nearest neighbours versus step i."""
    Y = embed(x, m, tau)[:max_points]
    n = len(Y)
    usable = n - n_steps
    if usable < 20:
        raise InputValidationError("series too short for the Lyapunov estimate")
    tree = cKDTree(Y[:usable])
    k = min(usable, 2 * min_tsep + 2)
    dist, idx = tree.query(Y[:usable], k=k)
    nn = np.full(usable, -1)
    for i in range(usable):
        for dd, j in zip(dist[i], idx[i], strict=True):
            if abs(j - i) > min_tsep and dd > 0:
                nn[i] = j
                break
    ok = np.flatnonzero(nn >= 0)
    if ok.size < 10:
        raise InputValidationError("too few valid nearest neighbours for the Lyapunov estimate")
    curve = np.empty(n_steps)
    for s in range(n_steps):
        d = np.linalg.norm(Y[ok + s] - Y[nn[ok] + s], axis=1)
        d = d[d > 0]
        curve[s] = np.mean(np.log(d)) if d.size else np.nan
    return curve


def fit_divergence(curve: np.ndarray, dt: float) -> tuple[float, int]:
    """Slope of the initial linear region (until 60% of the rise to saturation)."""
    c = curve[np.isfinite(curve)]
    if len(c) < 4:
        return float("nan"), 0
    rise = c.max() - c[0]
    k = int(np.argmax(c >= c[0] + 0.6 * rise)) if rise > 0 else len(c) - 1
    k = max(k, 3)
    s = np.arange(k + 1)
    slope = np.polyfit(s, c[: k + 1], 1)[0]
    return float(slope / dt), k


def prediction_error(x: np.ndarray, m: int, tau: int, horizon: int = 1, min_tsep: int = 10) -> float:
    """Normalised error of a nearest-neighbour (method of analogues) forecast, out of sample."""
    Y = embed(x, m, tau)
    n = len(Y) - horizon
    half = n // 2
    target = x[(m - 1) * tau + horizon:][:n]
    tree = cKDTree(Y[:half])
    _, j = tree.query(Y[half:n], k=1)
    pred = target[j]
    err = target[half:n] - pred
    return float(np.sqrt(np.mean(err**2)) / np.std(x))


def periodicity_index(x: np.ndarray, n_harmonics: int = 6, half_width: int = 2) -> tuple[float, float]:
    """Fraction of spectral power within ±half_width bins of the dominant peak and its harmonics."""
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    p[0] = 0
    k0 = int(np.argmax(p))
    if k0 == 0 or p.sum() == 0:
        return 0.0, 0.0
    mask = np.zeros(len(p), bool)
    for h in range(1, n_harmonics + 1):
        c = h * k0
        if c - half_width >= len(p):
            break
        mask[max(c - half_width, 1): c + half_width + 1] = True
    return float(p[mask].sum() / p.sum()), float(k0 / len(x))


def run_lengths(b: np.ndarray) -> np.ndarray:
    if b.size == 0:
        return np.zeros(0, int)
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def rqa(Y: np.ndarray, *, rr_target: float | None = 0.05, radius: float | None = None, lmin: int = 2,
        theiler: int = 1) -> dict[str, float]:
    D = np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    n = len(Y)
    iu = np.triu_indices(n, k=theiler + 1)
    if radius is None:
        radius = float(np.quantile(D[iu], rr_target))
    R = D <= radius
    diag_lens = []
    for k in range(theiler + 1, n):
        diag_lens.append(run_lengths(np.diagonal(R, k)))
    dl = np.concatenate(diag_lens) if diag_lens else np.zeros(0, int)
    total = dl.sum()
    det = float(dl[dl >= lmin].sum() / total) if total > 0 else 0.0
    lmean = float(dl[dl >= lmin].mean()) if np.any(dl >= lmin) else 0.0
    if np.any(dl >= lmin):
        _, counts = np.unique(dl[dl >= lmin], return_counts=True)
        pr = counts / counts.sum()
        entr = float(-np.sum(pr * np.log(pr)))
    else:
        entr = 0.0
    Rv = R.copy()
    for k in range(-theiler, theiler + 1):
        idx = np.arange(max(0, -k), min(n, n - k))
        Rv[idx, idx + k] = False
    vl = np.concatenate([run_lengths(Rv[:, j]) for j in range(n)])
    lam = float(vl[vl >= lmin].sum() / vl.sum()) if vl.sum() > 0 else 0.0
    rr = float(R[iu].mean())
    return {"RR": rr, "DET": det, "LAM": lam, "L_mean": lmean, "ENTR": entr, "radius": radius}


# ---------------------------------------------------------------------- module
class DynamicalSystemsDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="dynamical_systems_discovery",
        number=25,
        name="Dynamical Systems Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Characterises dynamics from time series (embedding, Lyapunov exponent, recurrence quantification, "
                    "fixed point / limit cycle / chaos classification with surrogate tests) and analyses fixed points "
                    "and linear stability of supplied ODE systems.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "equations"],
        algorithms=[
            algo("classify_dynamics", "Dynamics classification",
                 "Fixed point / limit cycle / chaos / undetermined from convergence, spectral concentration, Rosenstein λ "
                 "and a surrogate determinism test.",
                 references=[REFS["rosenstein"], REFS["theiler"], REFS["kennel"]],
                 parameters={"n_surrogates": {"type": "int", "default": 19}, "max_points": {"type": "int", "default": 2500}},
                 limitations=["needs several hundred points covering many cycles", "strong observational noise masks chaos"]),
            algo("lyapunov_rosenstein", "Largest Lyapunov exponent (Rosenstein)",
                 "Mean log divergence of nearest neighbours in delay space; slope of the initial linear region.",
                 references=[REFS["rosenstein"]],
                 parameters={"embedding_dimension": {"type": "int", "default": "FNN"}, "delay": {"type": "int", "default": "AMI"},
                             "n_steps": {"type": "int", "default": "2 mean periods"}},
                 limitations=["linear-region choice is heuristic", "positive values also occur for noise; see surrogate test"]),
            algo("embedding", "Delay embedding (AMI + FNN)", "Delay from the first AMI minimum, dimension from false nearest neighbours.",
                 references=[REFS["fraser"], REFS["kennel"], REFS["takens"]],
                 limitations=["FNN fraction never vanishes for noisy data"]),
            algo("recurrence_quantification", "Recurrence quantification analysis", "RR, DET, LAM, mean line length, entropy with surrogate DET comparison.",
                 references=[REFS["marwan"]], parameters={"recurrence_rate": {"type": "float", "default": 0.05},
                                                          "max_points": {"type": "int", "default": 1000}},
                 limitations=["O(N²) memory; series are subsampled to max_points"]),
            algo("fixed_points", "Fixed points and linear stability of an ODE system",
                 "Multi-start root finding of f(x)=0 for safe ODE expressions; Jacobian eigenvalues classify stability.",
                 references=[REFS["strogatz"]],
                 parameters={"equations": {"type": "dict[str,str]", "description": "state variable -> right-hand side"},
                             "parameters": {"type": "dict[str,float]"}, "search_box": {"type": "dict[str,[lo,hi]]"},
                             "n_starts": {"type": "int", "default": 200}},
                 limitations=["roots outside the search box can be missed", "non-hyperbolic points need nonlinear analysis"]),
        ],
        input_schema={"target_variables": "one numeric series (time-series algorithms)", "time_variable": "uniform time column (optional)",
                      "configuration.equations": "fixed_points: {var: expression}"},
        output_claim_types=[ClaimType.DYNAMICAL, ClaimType.STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="phase-randomised surrogate rank tests for determinism, recurrence structure and chaos; "
                               "spectral periodicity index; convergence test for fixed points; Jacobian eigenvalues for stability",
        limitations=["univariate reconstruction assumes a generic observable",
                     "classification is descriptive; a chaotic classification is a statistical statement about the data",
                     "non-stationarity (drifting parameters) invalidates all invariants"],
        references=list(REFS.values()),
        resources=ResourceRequirements(typical_runtime_s=5),
        visualizations=["divergence_curve", "recurrence_plot", "ami_fnn"],
    )

    # ------------------------------------------------------------------ helpers
    def _setup(self, request, frame, ctx):
        t, x, col = series_from_frame(request, frame, min_len=100)
        max_points = config_get(request, "max_points", 2500, lo=200, hi=20000)
        if len(x) > max_points:
            result_note = f"series truncated to the first {max_points} points"
            t, x = t[:max_points], x[:max_points]
        else:
            result_note = None
        dt = float(np.mean(np.diff(t)))
        tau = request.configuration.get("delay")
        ami_curve = None
        if tau is None:
            tau, ami_curve = choose_delay(x)
        tau = int(tau)
        if tau < 1:
            raise InputValidationError("delay must be >= 1")
        m = request.configuration.get("embedding_dimension")
        fnn = None
        if m is None:
            fnn = fnn_fractions(x, tau, max_dim=8)
            m = choose_dimension(fnn)
        m = int(m)
        if not 1 <= m <= 20:
            raise InputValidationError("embedding_dimension must be in [1, 20]")
        return {"t": t, "x": x, "col": col, "dt": dt, "tau": tau, "m": max(m, 2), "ami": ami_curve, "fnn": fnn, "note": result_note}

    def _lyapunov(self, s, request) -> dict[str, Any]:
        x, m, tau, dt = s["x"], s["m"], s["tau"], s["dt"]
        P = mean_period(x)
        min_tsep = int(max(tau, min(P, len(x) / 20)))
        n_steps = int(config_get(request, "n_steps", int(min(max(2 * P, 20), len(x) / 5)), lo=5, hi=5000))
        curve = rosenstein(x, m, tau, min_tsep=min_tsep, n_steps=n_steps)
        lam, k = fit_divergence(curve, dt)
        return {"lambda": lam, "curve": curve, "fit_steps": k, "mean_period_samples": P, "min_tsep": min_tsep}

    def _determinism(self, s, request, ctx) -> dict[str, Any]:
        n_s = config_get(request, "n_surrogates", 19, lo=5, hi=199)
        rng = np.random.default_rng(request.random_seed)
        x, m, tau = s["x"], s["m"], s["tau"]
        e0 = prediction_error(x, m, tau)
        es = []
        for i in range(n_s):
            ctx.report(0.4 + 0.5 * i / n_s, "surrogates")
            es.append(prediction_error(phase_randomised(x, rng), m, tau))
        es = np.asarray(es)
        p = float((1 + np.sum(es <= e0)) / (n_s + 1))
        return {"npe": e0, "surrogate_npe": es, "p_value": p, "significant": bool(p <= 1.0 / (n_s + 1) + 1e-12),
                "n_surrogates": n_s}

    @staticmethod
    def _converges(x: np.ndarray) -> dict[str, float]:
        n = len(x)
        tail = x[int(0.8 * n):]
        ratio = float(np.std(tail) / np.std(x))
        drift = float(abs(tail[-1] - tail[0]) / np.std(x))
        return {"tail_sd_ratio": ratio, "tail_drift": drift, "converged": bool(ratio < 0.02 and drift < 0.05),
                "limit": float(tail.mean())}

    # ------------------------------------------------------------------ algorithms
    def _algo_classify_dynamics(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        s = self._setup(request, frame, ctx)
        x, col = s["x"], s["col"]
        if s["note"]:
            result.warnings.append(s["note"])
        conv = self._converges(x)
        result.metrics["convergence"] = conv
        if conv["converged"]:
            result.summary = f"{col} converges to a steady state ≈ {conv['limit']:.4g}."
            result.claims.append(ScientificClaim(
                statement=f"The trajectory of {col} converges to a stable fixed point near {conv['limit']:.4g}.",
                claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.OBSERVED, variables=[col],
                assumptions=["the observed transient is representative of the system's dynamics", "no unobserved slow drift"],
                supporting_evidence=[Evidence(kind="convergence_test",
                                              description=f"sd of last 20% / overall sd = {conv['tail_sd_ratio']:.3g}",
                                              statistic=conv)],
                limitations=["only the observed basin of attraction is characterised", "other attractors may exist"],
                falsification_criteria=["sustained oscillation or drift on longer records"],
                data={"classification": "fixed_point", **conv},
            ))
            return
        ctx.report(0.1, "embedding")
        pidx, f0 = periodicity_index(x)
        lyap = self._lyapunov(s, request)
        ctx.report(0.4, "surrogate determinism test")
        det = self._determinism(s, request, ctx)
        lam = lyap["lambda"]
        period_time = s["dt"] / f0 if f0 > 0 else float("nan")
        lam_per_cycle = lam * period_time if np.isfinite(period_time) else float("nan")
        periodic = pidx >= 0.8
        chaotic = (not periodic) and lam > 0 and det["significant"] and lam_per_cycle > 0.05
        result.metrics.update(
            embedding_delay=s["tau"], embedding_dimension=s["m"], periodicity_index=pidx, dominant_period=period_time,
            largest_lyapunov=lam, lyapunov_per_cycle=lam_per_cycle, prediction_error=det["npe"],
            surrogate_prediction_error_min=float(det["surrogate_npe"].min()), determinism_p_value=det["p_value"],
        )
        result.visualizations.append({"type": "line", "title": "Rosenstein divergence curve",
                                      "x": (np.arange(len(lyap["curve"])) * s["dt"]).tolist(), "y": lyap["curve"].tolist(),
                                      "x_label": "time", "y_label": "<ln divergence>"})
        result.visualizations.append({"type": "bar", "title": "Prediction error: data vs surrogates",
                                      "x": ["data", *[f"s{i}" for i in range(len(det["surrogate_npe"]))]],
                                      "y": [det["npe"], *det["surrogate_npe"].tolist()], "x_label": "series", "y_label": "NRMSE"})
        ev_det = Evidence(kind="surrogate_test", supports=det["significant"],
                          description=f"nearest-neighbour prediction error {det['npe']:.3g} vs {det['n_surrogates']} phase-randomised "
                                      f"surrogates (min {det['surrogate_npe'].min():.3g}); rank p = {det['p_value']:.3f}",
                          statistic={"p_value": det["p_value"], "npe": det["npe"]})
        assumptions = ["stationary dynamics", "uniform sampling", "the observable generically reconstructs the attractor (Takens)"]
        if periodic:
            result.summary = f"{col} is periodic (periodicity index {pidx:.2f}, period ≈ {period_time:.4g})."
            result.claims.append(ScientificClaim(
                statement=f"{col} follows a periodic orbit (limit cycle) with period ≈ {period_time:.4g} time units.",
                claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.OBSERVED, variables=[col], assumptions=assumptions,
                supporting_evidence=[Evidence(kind="spectral_concentration",
                                              description=f"{100 * pidx:.1f}% of spectral power at the fundamental and its harmonics",
                                              statistic={"periodicity_index": pidx}), ev_det],
                limitations=["a limit cycle cannot be distinguished from a neutrally stable (conservative) orbit without perturbation data",
                             "quasi-periodicity with incommensurate frequencies lowers the index"],
                falsification_criteria=["broad-band spectrum or exponential divergence on longer records"],
                data={"classification": "limit_cycle", "period": period_time, "periodicity_index": pidx, "largest_lyapunov": lam},
            ))
            return
        if chaotic:
            result.summary = f"{col} shows deterministic chaos: λ_max ≈ {lam:.3g} per time unit, determinism p = {det['p_value']:.3f}."
            result.claims.append(ScientificClaim(
                statement=f"{col} is consistent with low-dimensional deterministic chaos (largest Lyapunov exponent ≈ {lam:.3g}).",
                claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
                assumptions=assumptions,
                supporting_evidence=[ev_det, Evidence(kind="lyapunov_exponent", description=f"Rosenstein slope {lam:.4g} per time unit "
                                                       f"({lam_per_cycle:.3g} per mean cycle)", statistic={"lambda": lam})],
                contradictory_evidence=[],
                limitations=["Lyapunov estimate depends on the chosen linear region and embedding",
                             "surrogates test only against linear Gaussian processes (possibly rescaled)"],
                alternatives=["nonlinear stochastic process", "high-dimensional noise-driven dynamics"],
                falsification_criteria=["determinism not better than surrogates on new data", "λ ≤ 0 with longer records"],
                uncertainty=[UncertaintyEstimate(quantity="largest Lyapunov exponent", kind=UncertaintyKind.NUMERICAL, value=lam,
                                                 method="Rosenstein (1993) linear fit of the mean log divergence over the initial rise",
                                                 interpretation="point estimate; sensitive to embedding and fit range (no formal CI)")],
                data={"classification": "chaotic", "largest_lyapunov": lam, "embedding": [s["m"], s["tau"]],
                      "determinism_p_value": det["p_value"]},
            ))
            return
        result.status = RunStatus.INCONCLUSIVE
        reasons = []
        if not det["significant"]:
            reasons.append("prediction is not better than for linear stochastic surrogates")
        if lam <= 0:
            reasons.append("no positive Lyapunov exponent")
        result.summary = f"No fixed point, periodic orbit or chaos supported for {col} ({'; '.join(reasons) or 'weak evidence'})."
        result.claims.append(ScientificClaim(
            statement=f"No low-dimensional deterministic dynamics (fixed point, limit cycle or chaos) could be established for {col}.",
            claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[col],
            assumptions=assumptions, contradictory_evidence=[ev_det],
            limitations=["consistent with a linear stochastic process, but high-dimensional or noisy chaos is not excluded"],
            data={"classification": "undetermined", "largest_lyapunov": lam, "reasons": reasons},
        ))

    def _algo_lyapunov_rosenstein(self, request, frame, ctx, result) -> None:
        s = self._setup(request, frame, ctx)
        lyap = self._lyapunov(s, request)
        det = self._determinism(s, request, ctx)
        lam = lyap["lambda"]
        col = s["col"]
        result.metrics.update(largest_lyapunov=lam, embedding_delay=s["tau"], embedding_dimension=s["m"],
                              fit_steps=lyap["fit_steps"], determinism_p_value=det["p_value"])
        result.visualizations.append({"type": "line", "title": "Rosenstein divergence curve",
                                      "x": (np.arange(len(lyap["curve"])) * s["dt"]).tolist(), "y": lyap["curve"].tolist(),
                                      "x_label": "time", "y_label": "<ln divergence>"})
        ok = lam > 0 and det["significant"]
        if not ok:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"Rosenstein slope {lam:.3g}, but positive exponential divergence is not supported "
                              f"(determinism p = {det['p_value']:.3f}).")
            result.warnings.append("a positive Rosenstein slope alone does not indicate chaos (noise gives positive slopes)")
            return
        result.summary = f"Largest Lyapunov exponent ≈ {lam:.3g} per time unit (deterministic vs surrogates, p = {det['p_value']:.3f})."
        result.claims.append(ScientificClaim(
            statement=f"The largest Lyapunov exponent of {col} is ≈ {lam:.3g} per time unit (sensitive dependence on initial conditions).",
            claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[col],
            assumptions=["stationary deterministic dynamics", "adequate embedding (AMI delay, FNN dimension)"],
            supporting_evidence=[Evidence(kind="surrogate_test", description=f"determinism p = {det['p_value']:.3f}",
                                          statistic={"p_value": det["p_value"]})],
            limitations=["linear-region selection heuristic", "finite-sample bias"],
            falsification_criteria=["λ ≤ 0 on longer, cleaner records"],
            uncertainty=[UncertaintyEstimate(quantity="largest Lyapunov exponent", kind=UncertaintyKind.NUMERICAL, value=lam,
                                             method="Rosenstein (1993) slope of mean log divergence",
                                             interpretation="point estimate without formal confidence interval")],
            data={"largest_lyapunov": lam, "divergence_curve": lyap["curve"].tolist()},
        ))

    def _algo_embedding(self, request, frame, ctx, result) -> None:
        s = self._setup(request, frame, ctx)
        fnn = s["fnn"] if s["fnn"] is not None else fnn_fractions(s["x"], s["tau"])
        result.metrics.update(delay=s["tau"], dimension=s["m"], fnn_fractions=fnn.tolist(),
                              ami=None if s["ami"] is None else s["ami"].tolist())
        result.visualizations.append({"type": "line", "title": "False nearest neighbours", "x": list(range(1, len(fnn) + 1)),
                                      "y": fnn.tolist(), "x_label": "embedding dimension", "y_label": "FNN fraction"})
        if s["ami"] is not None:
            result.visualizations.append({"type": "line", "title": "Average mutual information", "x": list(range(len(s["ami"]))),
                                          "y": s["ami"].tolist(), "x_label": "lag", "y_label": "AMI (nats)"})
        if fnn.min() >= 0.05:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"False nearest neighbours never fall below 5% (min {fnn.min():.2f}); no low-dimensional embedding found."
            return
        result.summary = f"Delay τ = {s['tau']} samples, embedding dimension m = {s['m']}."
        result.claims.append(ScientificClaim(
            statement=f"{s['col']} admits a delay embedding with m = {s['m']} and τ = {s['tau']} samples (FNN < 5%).",
            claim_type=ClaimType.STRUCTURE, epistemic_status=EpistemicStatus.OBSERVED, variables=[s["col"]],
            assumptions=["deterministic, stationary dynamics", "generic observable (Takens)"],
            supporting_evidence=[Evidence(kind="false_nearest_neighbours", description=f"FNN fraction at m={s['m']}: {fnn[s['m'] - 1]:.3f}",
                                          statistic={"fnn": fnn.tolist()})],
            limitations=["FNN thresholds (Rtol=15, Atol=2) are conventional", "noise inflates the required dimension"],
            falsification_criteria=["FNN fraction does not drop on longer records"],
            data={"delay": s["tau"], "dimension": s["m"]},
        ))

    def _algo_recurrence_quantification(self, request, frame, ctx, result) -> None:
        s = self._setup(request, frame, ctx)
        rr = config_get(request, "recurrence_rate", 0.05, lo=0.005, hi=0.5)
        mp = config_get(request, "max_points", 1000, lo=100, hi=3000)
        x = s["x"][: mp + (s["m"] - 1) * s["tau"]]
        Y = embed(x, s["m"], s["tau"])
        q = rqa(Y, rr_target=rr)
        n_s = config_get(request, "n_surrogates", 19, lo=5, hi=199)
        rng = np.random.default_rng(request.random_seed)
        dets = []
        for i in range(n_s):
            ctx.report(0.2 + 0.7 * i / n_s, "surrogate RQA")
            dets.append(rqa(embed(phase_randomised(x, rng), s["m"], s["tau"]), rr_target=rr)["DET"])
        dets = np.asarray(dets)
        p = float((1 + np.sum(dets >= q["DET"])) / (n_s + 1))
        result.metrics.update(**q, surrogate_DET_mean=float(dets.mean()), surrogate_DET_max=float(dets.max()), p_value=p,
                              embedding=[s["m"], s["tau"]])
        n = len(Y)
        step = max(1, n // 150)
        sub = Y[::step]
        Rs = (np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1)) <= q["radius"]).astype(int)
        result.visualizations.append({"type": "heatmap", "title": "Recurrence plot (subsampled)", "z": Rs.tolist(),
                                      "x": list(range(len(sub))), "y": list(range(len(sub)))})
        sig = p <= 1.0 / (n_s + 1) + 1e-12
        if not sig:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"DET = {q['DET']:.3f} is not higher than in phase-randomised surrogates (p = {p:.2f})."
            return
        result.summary = f"Recurrence structure: DET = {q['DET']:.3f}, LAM = {q['LAM']:.3f} (surrogate DET max {dets.max():.3f})."
        result.claims.append(ScientificClaim(
            statement=f"{s['col']} has more deterministic recurrence structure (DET = {q['DET']:.3f}) than linear stochastic surrogates.",
            claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[s["col"]],
            assumptions=["stationarity", f"recurrence threshold fixed at {100 * rr:.1f}% recurrence rate"],
            supporting_evidence=[Evidence(kind="surrogate_test", description=f"DET rank p = {p:.3f} against {n_s} surrogates",
                                          statistic={"p_value": p, "DET": q["DET"]})],
            limitations=["RQA measures depend on threshold, embedding and minimal line length"],
            falsification_criteria=["DET within the surrogate range on new data"],
            data=q,
        ))

    def _algo_fixed_points(self, request, frame, ctx, result) -> None:
        eqs = request.configuration.get("equations")
        if not isinstance(eqs, dict) or not eqs:
            raise InputValidationError("fixed_points needs configuration.equations = {state_variable: right-hand side}")
        vars_ = [str(v) for v in eqs]
        params = request.configuration.get("parameters") or {}
        if not isinstance(params, dict):
            raise InputValidationError("configuration.parameters must be a mapping name -> number")
        names = [*vars_, *map(str, params)]
        exprs = []
        for v in vars_:
            e = parse_expression(str(eqs[v]), names, allow_new_symbols=False)
            e = e.subs({sp.Symbol(k, real=True): sp.Float(float(val)) for k, val in params.items()})
            exprs.append(e)
        syms = [sp.Symbol(v, real=True) for v in vars_]
        J = sp.Matrix(exprs).jacobian(syms)
        f = [to_callable(e, vars_) for e in exprs]
        jf = [[to_callable(J[i, j], vars_) for j in range(len(vars_))] for i in range(len(vars_))]
        box = request.configuration.get("search_box") or {}
        lo, hi = [], []
        for v in vars_:
            if v in box:
                a, b = map(float, box[v])
            elif v in frame.columns:
                col = frame[v].astype(float)
                span = float(col.max() - col.min()) or 1.0
                a, b = float(col.min()) - 0.5 * span, float(col.max()) + 0.5 * span
            else:
                a, b = -10.0, 10.0
            if not a < b:
                raise InputValidationError(f"search box for {v!r} must have lo < hi")
            lo.append(a)
            hi.append(b)
        lo, hi = np.array(lo), np.array(hi)
        n_starts = config_get(request, "n_starts", 200, lo=1, hi=5000)
        rng = np.random.default_rng(request.random_seed)
        starts = lo + rng.random((n_starts, len(vars_))) * (hi - lo)

        def F(z):
            return np.array([float(fi(*[np.asarray(zz) for zz in z])) for fi in f])

        def Jac(z):
            return np.array([[float(jf[i][j](*[np.asarray(zz) for zz in z])) for j in range(len(vars_))] for i in range(len(vars_))])

        roots: list[np.ndarray] = []
        scale = np.maximum(np.abs(hi - lo), 1e-9)
        for k, z0 in enumerate(starts):
            if k % 20 == 0:
                ctx.report(k / n_starts, "root finding")
            with np.errstate(all="ignore"):
                try:
                    z, info, ier, _ = fsolve(F, z0, fprime=Jac, full_output=True)
                except Exception:  # noqa: BLE001 - a failed start is just skipped
                    continue
            if ier != 1 or not np.all(np.isfinite(z)) or np.max(np.abs(F(z))) > 1e-8:
                continue
            if any(np.all(np.abs(z - r) <= 1e-6 * scale + 1e-9) for r in roots):
                continue
            roots.append(z)
        if not roots:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No fixed point found in the search box."
            result.claims.append(ScientificClaim(
                statement="No fixed point of the supplied system was found in the search box.", claim_type=ClaimType.NULL_RESULT,
                epistemic_status=EpistemicStatus.UNRESOLVED, assumptions=["search box covers the region of interest"],
                limitations=["multi-start root finding is not exhaustive"], data={"search_box": [lo.tolist(), hi.tolist()]}))
            return
        table = []
        for r in roots:
            ev = np.linalg.eigvals(Jac(r))
            cls = self._classify_eigs(ev)
            table.append({"point": dict(zip(vars_, map(float, r), strict=True)), "eigenvalues_real": ev.real.tolist(),
                          "eigenvalues_imag": ev.imag.tolist(), "classification": cls})
            result.claims.append(ScientificClaim(
                statement=f"Fixed point at ({', '.join(f'{v}={float(c):.4g}' for v, c in zip(vars_, r, strict=True))}) is {cls}.",
                claim_type=ClaimType.DYNAMICAL, epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=vars_,
                expression="; ".join(f"d{v}/dt = {sp.sstr(e)}" for v, e in zip(vars_, exprs, strict=True)),
                assumptions=["the supplied ODE system is the model of interest", "linearisation is valid (hyperbolic point)"
                             if "non-hyperbolic" not in cls else "linearisation is inconclusive at non-hyperbolic points"],
                supporting_evidence=[Evidence(kind="jacobian_eigenvalues", description=f"eigenvalues {np.round(ev, 5).tolist()}",
                                              statistic={"real": ev.real.tolist(), "imag": ev.imag.tolist()})],
                limitations=["local (linear) stability only; basins of attraction are not computed"],
                falsification_criteria=["trajectories started near the point behave differently from the predicted stability"],
                data=table[-1],
            ))
        result.metrics["fixed_points"] = table
        result.summary = f"{len(roots)} fixed point(s): " + "; ".join(t["classification"] for t in table)

    @staticmethod
    def _classify_eigs(ev: np.ndarray, tol: float = 1e-9) -> str:
        re, im = ev.real, ev.imag
        if np.any(np.abs(re) <= tol):
            return "non-hyperbolic (centre or degenerate; linear analysis inconclusive)"
        osc = np.any(np.abs(im) > tol)
        if np.all(re < 0):
            return "a stable focus (spiral sink)" if osc else "a stable node (sink)"
        if np.all(re > 0):
            return "an unstable focus (spiral source)" if osc else "an unstable node (source)"
        return "a saddle (unstable)"
