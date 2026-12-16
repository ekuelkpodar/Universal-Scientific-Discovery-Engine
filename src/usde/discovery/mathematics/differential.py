"""Module 11: Differential Equation Discovery Engine.

Algorithms
----------
``sindy``      Sparse Identification of Nonlinear Dynamics (Brunton, Proctor & Kutz 2016):
               dx/dt = Θ(x) Ξ with sequentially thresholded least squares. Derivatives are
               estimated numerically (Savitzky–Golay by default). The threshold is selected on
               held-out *derivative* error with a parsimony tolerance; the selected model is then
               checked by *integrating* it and comparing trajectories on a held-out time block.
               Ensemble SINDy (bootstrap over rows) gives term inclusion probabilities.
               Noise sensitivity is reported by re-running the selection on the data with extra
               noise added (fraction of the estimated noise level).
``weak_sindy`` Integral (weak) formulation: integrates both sides over sliding windows with
               compactly supported test functions, which avoids differentiating noisy data.
``pde_find``   PDE-FIND style discovery u_t = Θ(u, u_x, u_xx, ...) ξ for scalar fields sampled on a
               regular (t, x) grid (Rudy et al. 2017). Expects long format (t, x, u).
``pysindy``    PySINDy backend (optional).

Uncertainty from numerical differentiation is not negligible: claims report the differentiation
method and the noise sensitivity of the selected term set.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import solve_ivp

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
from usde.expressions.safe import round_constants
from usde.inference.derivatives import derivative, noise_level, smooth
from usde.validation.metrics import r2, rmse

from .fitting import stlsq


def _library(X: np.ndarray, names: list[str], degree: int, trig: bool) -> tuple[np.ndarray, list[sp.Expr]]:
    syms = [sp.Symbol(n, real=True) for n in names]
    cols = [np.ones(len(X))]
    terms: list[sp.Expr] = [sp.Integer(1)]
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(X.shape[1]), d):
            cols.append(np.prod(X[:, combo], axis=1))
            terms.append(sp.Mul(*[syms[i] for i in combo]))
    if trig:
        for i, s in enumerate(syms):
            cols += [np.sin(X[:, i]), np.cos(X[:, i])]
            terms += [sp.sin(s), sp.cos(s)]
    return np.column_stack(cols), terms


def _fit_support(theta: np.ndarray, dx: np.ndarray, support: np.ndarray) -> np.ndarray:
    c = np.zeros(theta.shape[1])
    if support.any():
        c[support] = np.linalg.lstsq(theta[:, support], dx, rcond=None)[0]
    return c


def _select_threshold(theta, dx, tr, te, tol: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Scan thresholds; choose the sparsest model whose held-out derivative error is within (1+tol) of the best."""
    path = []
    seen = set()
    for th in np.concatenate([[0.0], np.logspace(-3.5, -0.1, 45)]):
        c = stlsq(theta[tr], dx[tr], th)
        sup = tuple(np.flatnonzero(np.abs(c) > 0))
        if not sup or sup in seen:
            continue
        seen.add(sup)
        cr = _fit_support(theta[tr], dx[tr], np.abs(c) > 0)
        err = rmse(dx[te], theta[te] @ cr)
        path.append({"threshold": float(th), "support": list(sup), "n_terms": len(sup), "heldout_rmse": err, "coef": cr})
    if not path:
        return np.zeros(theta.shape[1]), []
    best = min(p["heldout_rmse"] for p in path)
    # parsimony: accept models within a relative tolerance of the best held-out error, or within an
    # absolute tolerance of 1% of the derivative spread (numerical differentiation bias otherwise rewards
    # spurious small terms on noise-free data)
    slack = max(best * tol, 0.01 * float(np.std(dx[te])))
    ok = [p for p in path if p["heldout_rmse"] <= best + slack + 1e-12]
    chosen = min(ok, key=lambda p: (p["n_terms"], p["heldout_rmse"]))
    return chosen["coef"], path


class DifferentialEquationDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="differential_equation_discovery",
        number=11,
        name="Differential Equation Discovery Engine",
        category="mathematical_and_physical_law",
        description="Recovers candidate governing ODEs/PDEs from trajectories with sparse regression (SINDy, weak SINDy, PDE-FIND), validated by forward integration on held-out time.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "trajectory", "spatiotemporal", "field"],
        algorithms=[
            algo("sindy", "SINDy (STLSQ)", "Sparse regression of numerical derivatives on a polynomial(/trig) library.",
                 references=["Brunton, Proctor & Kutz (2016) PNAS 113:3932"],
                 parameters={"degree": {"type": "int", "default": 2}, "trig": {"type": "bool", "default": False},
                             "differentiation": {"type": "str", "default": "savgol", "choices": ["savgol", "finite_difference"]},
                             "tolerance": {"type": "float", "default": 0.05}, "ensemble": {"type": "int", "default": 30}},
                 limitations=["needs reasonably dense, smooth sampling", "library must contain the true terms",
                              "single trajectory may not excite all dynamics (identifiability)"]),
            algo("weak_sindy", "Weak-form SINDy", "Integral formulation with polynomial bump test functions; robust to measurement noise.",
                 ModuleStatus.EXPERIMENTAL, references=["Messenger & Bortz (2021) Multiscale Model. Simul. 19:1474"],
                 limitations=["uniform sampling assumed", "polynomial library only"]),
            algo("pde_find", "PDE-FIND", "Sparse regression of u_t on spatial derivatives and their products on a regular grid.",
                 ModuleStatus.EXPERIMENTAL, references=["Rudy, Brunton, Proctor & Kutz (2017) Sci. Adv. 3:e1602614"],
                 parameters={"max_derivative": {"type": "int", "default": 3}, "poly_order": {"type": "int", "default": 2}},
                 limitations=["regular grid, one spatial dimension, scalar field", "finite differences amplify noise"]),
            algo("pysindy", "PySINDy backend", "Delegates to the PySINDy library.", ModuleStatus.EXPERIMENTAL, requires=["pysindy"]),
        ],
        input_schema={"time_variable": "required for ODE algorithms", "target_variables": "state columns (default: all numeric except time)"},
        output_claim_types=[ClaimType.DIFFERENTIAL_EQUATION, ClaimType.NULL_RESULT],
        validation_methodology="threshold chosen on held-out derivative error; forward integration on a held-out final time block; ensemble inclusion probabilities; noise-injection sensitivity",
        limitations=["a recovered ODE is a candidate dynamical description; equivalent dynamics may admit other forms",
                     "chaotic systems diverge in forward integration even for the correct model; judged on short horizons"],
        references=["Brunton, Proctor & Kutz (2016) PNAS", "Rudy et al. (2017) Sci. Adv."],
        resources=ResourceRequirements(typical_runtime_s=5),
        visualizations=["trajectory_comparison", "coefficient_heatmap", "sparsity_path"],
    )

    # ------------------------------------------------------------------ common
    def _states(self, request: DiscoveryRequest, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        tcol = request.time_variable or next((c for c in frame.columns if c.lower() in ("t", "time")), None)
        if tcol is None:
            raise InputValidationError("ODE discovery needs a time column (set time_variable)")
        names = request.target_variables or [c for c in frame.select_dtypes("number").columns if c != tcol]
        if not names:
            raise InputValidationError("no state columns")
        sub = frame[[tcol, *names]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(tcol)
        if len(sub) < 30:
            raise InputValidationError("need at least 30 time points")
        t = sub[tcol].to_numpy(float)
        if np.any(np.diff(t) <= 0):
            raise InputValidationError("time values must be strictly increasing (duplicate time stamps?)")
        return t, sub[names].to_numpy(float), names

    def _equations(self, coef: np.ndarray, terms: list[sp.Expr]) -> sp.Expr:
        return sp.Add(*[sp.Float(c) * terms[k] for k, c in enumerate(coef) if c != 0]) if np.any(coef) else sp.Integer(0)

    def _simulate(self, exprs: list[sp.Expr], names: list[str], x0: np.ndarray, t: np.ndarray) -> np.ndarray | None:
        syms = [sp.Symbol(n, real=True) for n in names]
        f = sp.lambdify([syms], exprs, "numpy")

        def rhs(_t, x):
            return np.asarray(f(x), dtype=float).ravel() * np.ones(len(names))

        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, rtol=1e-7, atol=1e-9, method="LSODA")
        if not sol.success or sol.y.shape[1] != len(t):
            return None
        return sol.y.T

    def _report(self, request, ctx, result, t, X, names, coef_matrix, terms, path_info, method, extra_ev=None) -> None:
        n = len(t)
        exprs = [self._equations(coef_matrix[:, j], terms) for j in range(len(names))]
        # forward-integration validation on the last 25% of the time series from the true state there
        k0 = int(n * 0.75)
        sim = self._simulate(exprs, names, X[k0], t[k0:])
        span = np.ptp(X, axis=0) + 1e-12
        if sim is not None:
            # compare over a short horizon too (chaotic systems)
            h = max(5, (n - k0) // 4)
            nrmse_full = float(np.mean(np.sqrt(np.mean((sim - X[k0:]) ** 2, axis=0)) / span))
            nrmse_short = float(np.mean(np.sqrt(np.mean((sim[:h] - X[k0:k0 + h]) ** 2, axis=0)) / span))
            result.visualizations.append({
                "type": "line", "title": "Held-out block: observed vs integrated model", "x": t[k0:].tolist(),
                "series": {**{f"{nm} observed": X[k0:, j].tolist() for j, nm in enumerate(names)},
                           **{f"{nm} model": sim[:, j].tolist() for j, nm in enumerate(names)}},
                "x_label": "t", "y_label": "state",
            })
        else:
            nrmse_full = nrmse_short = float("inf")
        # persistence baseline: "the state stays where it is" over the same held-out block
        h = max(5, (n - k0) // 4)
        pers = np.repeat(X[k0:k0 + 1], n - k0, axis=0)
        pers_full = float(np.mean(np.sqrt(np.mean((pers - X[k0:]) ** 2, axis=0)) / span))
        pers_short = float(np.mean(np.sqrt(np.mean((pers[:h] - X[k0:k0 + h]) ** 2, axis=0)) / span))
        skill_full = 1 - nrmse_full / pers_full if pers_full > 0 else 0.0
        skill_short = 1 - nrmse_short / pers_short if pers_short > 0 else 0.0
        # the same comparison over the whole record, integrating from the first observed state (transients)
        sim0 = self._simulate(exprs, names, X[0], t)
        skill_whole = 0.0
        if sim0 is not None:
            hw = max(5, n // 4)
            p0 = np.repeat(X[:1], n, axis=0)
            m_w = float(np.mean(np.sqrt(np.mean((sim0[:hw] - X[:hw]) ** 2, axis=0)) / span))
            p_w = float(np.mean(np.sqrt(np.mean((p0[:hw] - X[:hw]) ** 2, axis=0)) / span))
            m_a = float(np.mean(np.sqrt(np.mean((sim0 - X) ** 2, axis=0)) / span))
            p_a = float(np.mean(np.sqrt(np.mean((p0 - X) ** 2, axis=0)) / span))
            skill_whole = max(1 - m_w / p_w if p_w > 0 else 0.0, 1 - m_a / p_a if p_a > 0 else 0.0)
        skill_short = max(skill_short, skill_whole)
        result.metrics.update(persistence_nrmse=pers_full, persistence_short_horizon_nrmse=pers_short,
                              skill_vs_persistence=skill_full, short_horizon_skill_vs_persistence=skill_short,
                              whole_record_skill_vs_persistence=skill_whole)
        result.metrics.update(heldout_integration_nrmse=nrmse_full, heldout_short_horizon_nrmse=nrmse_short,
                              n_terms=int(np.count_nonzero(coef_matrix)), library=[str(s) for s in terms],
                              coefficients={nm: {str(terms[k]): float(coef_matrix[k, j]) for k in np.flatnonzero(coef_matrix[:, j])}
                                            for j, nm in enumerate(names)}, differentiation=method)
        result.visualizations.append({
            "type": "heatmap", "title": "Coefficient matrix Ξ", "z": coef_matrix.T.round(6).tolist(),
            "x": [str(s) for s in terms], "y": [f"d{nm}/dt" for nm in names],
        })
        if path_info:
            result.visualizations.append({
                "type": "scatter", "title": "Sparsity path (held-out derivative error)",
                "x": [p["n_terms"] for p in path_info], "y": [p["heldout_rmse"] for p in path_info],
                "x_label": "number of terms (all equations)", "y_label": "held-out RMSE of derivatives",
            })
        accurate = nrmse_short < 0.1 or nrmse_full < 0.1
        # must also beat "nothing changes" clearly; otherwise slow drifts (random walks) look predictable
        skillful = max(skill_short, skill_full) > 0.5 or max(nrmse_short, nrmse_full) < 1e-3
        ok = accurate and skillful
        if not np.any(coef_matrix) or not ok:
            result.status = RunStatus.INCONCLUSIVE
            why = "" if accurate else " "
            if accurate and not skillful:
                why = (f" The integrated model is no better than a persistence forecast (skill {max(skill_short, skill_full):.2f}),"
                       " so the apparent fit reflects slow drift, not identified dynamics.")
            result.summary = (f"No sparse ODE reproduces the held-out block convincingly (short-horizon NRMSE={nrmse_short:.3g}).{why} "
                              "Possible causes: missing library terms, unobserved states, too much noise, or no deterministic dynamics.")
            result.claims.append(ScientificClaim(
                statement=f"No supported ODE model for {', '.join(names)} within the searched library.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                assumptions=["autonomous ODE in the observed variables"],
                limitations=["unobserved variables or non-library terms can make true dynamics unrecoverable"],
            ))
            return
        incl = result.metrics.get("inclusion_probability", {})
        sens = result.metrics.get("noise_sensitivity", {})
        for j, nm in enumerate(names):
            expr = round_constants(exprs[j], 4)
            ev = [Evidence(kind="held_out_integration",
                           description=f"integrated system matches held-out final 25% of time: NRMSE={nrmse_full:.3g} (short horizon {nrmse_short:.3g})",
                           statistic={"nrmse": nrmse_full, "nrmse_short": nrmse_short}),
                  Evidence(kind="null_model", description=f"skill vs persistence forecast {max(skill_short, skill_full):.2f}",
                           statistic={"skill_full": skill_full, "skill_short": skill_short})]
            ev += list(extra_ev or [])
            contra = []
            if sens and not sens.get("same_support", True):
                contra.append(Evidence(kind="noise_sensitivity", supports=False,
                                       description=f"term set changed when noise was added ({sens.get('added_noise_fraction')} × estimated noise)"))
            unc = []
            for k in np.flatnonzero(coef_matrix[:, j]):
                key = f"{nm}:{terms[k]}"
                if key in incl:
                    unc.append(UncertaintyEstimate(
                        quantity=f"inclusion of term {terms[k]} in d{nm}/dt", kind=UncertaintyKind.MODEL_STRUCTURE,
                        value=incl[key], method="ensemble SINDy: fraction of bootstrap resamples (rows) selecting the term",
                        interpretation="stability of term selection under resampling, not a posterior probability"))
            result.claims.append(ScientificClaim(
                statement=f"d{nm}/dt ≈ {sp.sstr(expr)}",
                claim_type=ClaimType.DIFFERENTIAL_EQUATION,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if not contra else EpistemicStatus.PROPOSED,
                variables=names, expression=sp.sstr(exprs[j]),
                latex=rf"\frac{{d{sp.latex(sp.Symbol(nm))}}}{{dt}} = {sp.latex(expr)}",
                assumptions=["autonomous first-order ODE in the observed variables", "dynamics are sparse in the chosen library",
                             f"derivatives estimated by {method}", "the observed trajectory explores the relevant state space"],
                supporting_evidence=ev, contradictory_evidence=contra,
                limitations=["validated on one held-out time block of the same trajectory",
                             f"state range: {', '.join(f'{n_}∈[{X[:, i].min():.3g},{X[:, i].max():.3g}]' for i, n_ in enumerate(names))}"],
                falsification_criteria=["trajectories from new initial conditions deviate from integrated predictions",
                                        "term set changes under modest resampling or noise"],
                uncertainty=unc,
                data={"equation_for": nm, "terms": {str(terms[k]): float(coef_matrix[k, j]) for k in np.flatnonzero(coef_matrix[:, j])}},
            ))
        result.summary = "; ".join(c.statement for c in result.claims)

    # ------------------------------------------------------------------ algorithms
    def _algo_sindy(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        t, X, names = self._states(request, frame)
        degree = config_get(request, "degree", 2, lo=1, hi=5)
        trig = config_get(request, "trig", False)
        method = request.configuration.get("differentiation", "savgol")
        if method not in ("savgol", "finite_difference"):
            raise InputValidationError("differentiation must be savgol or finite_difference")
        tol = config_get(request, "tolerance", 0.05, lo=0.0, hi=1.0)
        n_ens = config_get(request, "ensemble", 30, lo=0, hi=500)
        dX = derivative(X, t, method)
        Xs = smooth(X) if method == "savgol" else X
        theta, terms = _library(Xs, names, degree, trig)
        if theta.shape[1] * len(names) > 2000:
            raise InputValidationError("library too large; reduce degree or number of states")
        n = len(t)
        rng = np.random.default_rng(request.random_seed)
        # held-out rows for threshold choice: interleaved blocks (keeps temporal correlation out of the test)
        blocks = np.array_split(np.arange(int(n * 0.75)), 10)
        te = np.concatenate(blocks[1::3])
        tr = np.setdiff1d(np.arange(int(n * 0.75)), te)
        coef = np.zeros((theta.shape[1], len(names)))
        path_all = []
        for j in range(len(names)):
            ctx.report(0.1 + 0.4 * j / len(names), f"sparse regression for d{names[j]}/dt")
            c, path = _select_threshold(theta, dX[:, j], tr, te, tol)
            coef[:, j] = c
            path_all += [{k: v for k, v in p.items() if k != "coef"} | {"equation": names[j]} for p in path]
        # ensemble inclusion probabilities
        incl: dict[str, float] = {}
        if n_ens:
            counts = np.zeros_like(coef)
            fit_rows = np.arange(int(n * 0.75))
            for b in range(n_ens):
                ctx.report(0.5 + 0.3 * b / n_ens, "ensemble")
                idx = rng.choice(fit_rows, size=len(fit_rows), replace=True)
                for j in range(len(names)):
                    th = self._threshold_of(coef[:, j], theta[fit_rows], dX[fit_rows, j])
                    c = stlsq(theta[idx], dX[idx, j], th)
                    counts[:, j] += np.abs(c) > 0
            probs = counts / n_ens
            for j, nm in enumerate(names):
                for k in range(len(terms)):
                    if coef[k, j] != 0 or probs[k, j] > 0.2:
                        incl[f"{nm}:{terms[k]}"] = float(probs[k, j])
        result.metrics["inclusion_probability"] = incl
        # noise sensitivity
        sigma = noise_level(X)
        add = 0.5
        Xn = X + rng.normal(0, 1, X.shape) * np.maximum(sigma, 1e-3 * np.std(X, axis=0)) * add
        dXn = derivative(Xn, t, method)
        thn, _ = _library(smooth(Xn) if method == "savgol" else Xn, names, degree, trig)
        same = True
        for j in range(len(names)):
            cn, _ = _select_threshold(thn, dXn[:, j], tr, te, tol)
            same &= bool(np.array_equal(cn != 0, coef[:, j] != 0))
        result.metrics["noise_sensitivity"] = {"estimated_noise_sd": sigma.tolist(), "added_noise_fraction": add, "same_support": same}
        result.metrics["sparsity_path"] = path_all[:200]
        if np.any(sigma / (np.std(X, axis=0) + 1e-12) > 0.05):
            result.warnings.append("estimated measurement noise exceeds 5% of signal spread: derivative estimates are uncertain; consider weak_sindy")
        ctx.report(0.9, "forward integration check")
        ens_ev = [Evidence(kind="resampling_stability", description="ensemble term-inclusion probabilities in metrics.inclusion_probability")] if incl else []
        self._report(request, ctx, result, t, X, names, coef, terms, path_all, f"{method} differentiation", ens_ev)

    @staticmethod
    def _threshold_of(c: np.ndarray, theta: np.ndarray, dx: np.ndarray) -> float:
        """Relative threshold that reproduces support c on normalised coefficients (used for ensembles)."""
        norms = np.linalg.norm(theta, axis=0)
        norms[norms == 0] = 1
        cn = np.abs(c * norms)
        if not np.any(cn):
            return 0.5
        kept = cn[cn > 0]
        return float(0.9 * kept.min() / cn.max())

    def _algo_weak_sindy(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        t, X, names = self._states(request, frame)
        dt = np.diff(t)
        if not np.allclose(dt, dt[0], rtol=1e-3):
            raise InputValidationError("weak_sindy requires uniform sampling")
        dt = float(dt[0])
        degree = config_get(request, "degree", 2, lo=1, hi=4)
        m = config_get(request, "window", max(9, len(t) // 25), lo=5, hi=len(t) // 3)
        theta, terms = _library(X, names, degree, False)
        # test functions phi(s) = (s(1-s))^p on each window; integrate by parts: ∫ phi x' = -∫ phi' x
        s = np.linspace(0, 1, m)
        p = 4
        phi = (s * (1 - s)) ** p
        dphi = p * (s * (1 - s)) ** (p - 1) * (1 - 2 * s) / ((m - 1) * dt)
        w = np.full(m, dt)
        w[[0, -1]] = dt / 2  # trapezoid
        starts = np.arange(0, len(t) - m, max(1, m // 3))
        G = np.array([[np.sum(w * phi * theta[s0:s0 + m, k]) for k in range(theta.shape[1])] for s0 in starts])
        B = np.array([[-np.sum(w * dphi * X[s0:s0 + m, j]) for j in range(len(names))] for s0 in starts])
        cut = int(len(starts) * 0.75)
        rng_te = np.arange(cut // 4, cut, 4)
        rng_tr = np.setdiff1d(np.arange(cut), rng_te)
        coef = np.zeros((theta.shape[1], len(names)))
        for j in range(len(names)):
            coef[:, j], _ = _select_threshold(G, B[:, j], rng_tr, rng_te, config_get(request, "tolerance", 0.05, lo=0, hi=1))
        result.metrics["n_test_functions"] = len(starts)
        self._report(request, ctx, result, t, X, names, coef, terms, [], "weak form (no pointwise differentiation)")

    def _algo_pde_find(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cfg = request.configuration
        tcol = request.time_variable or cfg.get("t_column", "t")
        xcol = cfg.get("x_column", "x")
        ucol = (request.target_variables or [cfg.get("u_column", "u")])[0]
        for c in (tcol, xcol, ucol):
            if c not in frame.columns:
                raise InputValidationError(f"pde_find needs long-format columns t, x, u; missing {c!r}")
        grid = frame.pivot_table(index=tcol, columns=xcol, values=ucol, aggfunc="mean").sort_index().sort_index(axis=1)
        if grid.isna().any().any():
            raise InputValidationError("pde_find requires a complete regular (t, x) grid")
        U = grid.to_numpy(float)
        t = grid.index.to_numpy(float)
        x = grid.columns.to_numpy(float)
        if U.shape[0] < 10 or U.shape[1] < 10:
            raise InputValidationError("grid too small (need ≥10 time and ≥10 space points)")
        if not (np.allclose(np.diff(x), x[1] - x[0], rtol=1e-3) and np.allclose(np.diff(t), t[1] - t[0], rtol=1e-3)):
            raise InputValidationError("pde_find requires uniform t and x grids")
        max_d = config_get(request, "max_derivative", 3, lo=1, hi=4)
        order = config_get(request, "poly_order", 2, lo=0, hi=3)
        Ut = np.gradient(U, t, axis=0, edge_order=2)
        ders = [U]
        for _ in range(max_d):
            ders.append(np.gradient(ders[-1], x, axis=1, edge_order=2))
        # trim boundaries where derivative estimates are worst
        b = max_d + 2
        sl = (slice(2, -2), slice(b, -b))
        u = sp.Symbol("u", real=True)
        dsyms = [u] + [sp.Symbol("u_" + "x" * k, real=True) for k in range(1, max_d + 1)]
        cols, terms = [], []
        for pu in range(order + 1):
            for k in range(max_d + 1):
                if k == 0:
                    if pu == 0:
                        cols.append(np.ones_like(U[sl]).ravel())
                        terms.append(sp.Integer(1))
                    continue
                cols.append((U[sl] ** pu * ders[k][sl]).ravel())
                terms.append(u**pu * dsyms[k])
            if pu > 0:
                cols.append((U[sl] ** pu).ravel())
                terms.append(u**pu)
        theta = np.column_stack(cols)
        y = Ut[sl].ravel()
        nt = U[sl].shape[0]
        rows_per_t = U[sl].shape[1]
        cut = int(nt * 0.75) * rows_per_t
        tr = np.arange(0, cut)
        te = np.arange(cut, len(y))
        c, path = _select_threshold(theta, y, tr, te, config_get(request, "tolerance", 0.05, lo=0, hi=1))
        pred = theta[te] @ c
        heldout_r2 = r2(y[te], pred)
        expr = round_constants(sp.Add(*[sp.Float(c[k]) * terms[k] for k in np.flatnonzero(c)]), 4) if np.any(c) else sp.Integer(0)
        result.metrics.update(heldout_r2_ut=heldout_r2, library=[str(s) for s in terms],
                              coefficients={str(terms[k]): float(c[k]) for k in np.flatnonzero(c)}, grid_shape=list(U.shape))
        result.visualizations.append({"type": "heatmap", "title": "Observed field u(t, x)", "z": U[:: max(1, U.shape[0] // 100), :: max(1, U.shape[1] // 100)].tolist(),
                                      "x": x[:: max(1, U.shape[1] // 100)].tolist(), "y": t[:: max(1, U.shape[0] // 100)].tolist()})
        if heldout_r2 < 0.9 or not np.any(c):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No sparse PDE explains u_t on held-out times (R²={heldout_r2:.3f})."
            return
        result.summary = f"u_t ≈ {sp.sstr(expr)}"
        result.claims.append(ScientificClaim(
            statement=f"u_t ≈ {sp.sstr(expr)}", claim_type=ClaimType.DIFFERENTIAL_EQUATION,
            epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=[ucol, tcol, xcol], expression=sp.sstr(expr),
            latex=rf"u_t = {sp.latex(expr)}",
            assumptions=["scalar field on a uniform 1-D grid", "PDE is sparse in the library of u, its x-derivatives and their products",
                         "finite-difference derivatives are accurate (low noise)"],
            supporting_evidence=[Evidence(kind="held_out_validation", description=f"R² of predicted u_t on final 25% of times = {heldout_r2:.4f}",
                                          statistic={"r2": heldout_r2})],
            limitations=["boundary points trimmed", "noisy fields require smoothing or weak formulations (not implemented for PDEs)"],
            falsification_criteria=["solutions from other initial conditions disagree with integration of the PDE"],
            data={"terms": {str(terms[k]): float(c[k]) for k in np.flatnonzero(c)}},
        ))

    def _algo_pysindy(self, request, frame, ctx, result) -> None:  # pragma: no cover - optional dependency
        import pysindy as ps

        t, X, names = self._states(request, frame)
        model = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=config_get(request, "degree", 2, lo=1, hi=5)),
                         optimizer=ps.STLSQ(threshold=float(request.configuration.get("threshold", 0.1))))
        model.fit(X, t=t, feature_names=names)
        coef = np.asarray(model.coefficients()).T
        syms = [sp.Symbol(n, real=True) for n in names]
        terms = [sp.sympify(f.replace(" ", "*").replace("^", "**"), locals={n: s for n, s in zip(names, syms, strict=True)})
                 for f in model.get_feature_names()]
        self._report(request, ctx, result, t, X, names, coef, terms, [], "pysindy finite differences")
