"""Module 21: System Identification Engine.

Algorithms
----------
``dmd``   Exact dynamic mode decomposition (Tu et al. 2014) of uniformly sampled states, with optional
          time-delay (Hankel) embedding for scalar or under-observed series. Rank by the Gavish–Donoho
          optimal hard threshold when the snapshot matrix has ≥10 rows (otherwise all numerically non-zero
          directions), or a fixed rank. Discrete eigenvalues λ are converted to continuous
          rates ω = ln(λ)/Δt: growth/decay rate Re ω and frequency Im ω / 2π. Reports in-sample
          reconstruction error, a held-out forecast from the end of the training window against
          persistence and mean baselines, and split-half refits as an eigenvalue uncertainty.
``arx``   ARX(na, nb) models y_t = c + Σ a_i y_{t−i} + Σ_j Σ_k b_jk u_j,{t−nk−k+1} + e_t by least squares on
          the first ``train_fraction`` of the record, orders chosen by AIC on a common sample, coefficient
          standard errors, and held-out one-step-ahead and free-run (simulation) predictions compared with
          persistence and mean baselines. na = nb = 0 (no dynamics) is always a candidate.
``edmd``  EXPERIMENTAL Koopman approximation: extended DMD on polynomial observables of the state
          (Williams, Kevrekidis & Rowley 2015). Koopman eigenvalues and a held-out forecast of the states
          (read out from the degree-1 observables). Library truncation makes eigenvalues approximate.
``subspace_era``  PLANNED: linear state-space identification by subspace methods / ERA (not implemented).

Assumptions and limitations: (approximately) uniform sampling; linear (or lifted-linear) time-invariant
dynamics over the record; DMD eigenvalues are biased by measurement noise (no total-least-squares
correction); identified models are predictive descriptions, not causal proofs.
"""

from __future__ import annotations

import itertools

import numpy as np
import sympy as sp
from scipy import stats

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
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.discovery.mathematics.fitting import build_library
from usde.validation.metrics import aic, gaussian_loglik, rmse


def _gd_omega(beta: float) -> float:
    """Gavish & Donoho (2014) approximation of ω(β) for an unknown noise level."""
    return 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43


def _hankel(X: np.ndarray, d: int) -> np.ndarray:
    """(p·d) × (n−d+1) delay-embedded snapshot matrix; column k holds x_k … x_{k+d−1}."""
    n, p = X.shape
    return np.vstack([X[i: n - d + 1 + i].T for i in range(d)])


def exact_dmd(H: np.ndarray, rank: int | str) -> dict:
    X1, X2 = H[:, :-1], H[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    if rank == "auto" and min(X1.shape) >= 10:
        beta = min(X1.shape) / max(X1.shape)
        tau = _gd_omega(beta) * np.median(s)
        r = int(np.sum(s > tau))
    elif rank == "auto":  # too few rows for a noise-threshold estimate: keep all numerically non-zero directions
        r = int(np.sum(s > s[0] * 1e-10)) if s.size and s[0] > 0 else 0
    else:
        r = int(rank)
    r = max(0, min(r, len(s)))
    if r == 0:
        return {"rank": 0, "singular_values": s}
    Ur, sr, Vr = U[:, :r], s[:r], Vh[:r].conj().T
    At = Ur.conj().T @ X2 @ Vr / sr
    lam, W = np.linalg.eig(At)
    Phi = X2 @ Vr / sr @ W
    b = np.linalg.lstsq(Phi, H[:, 0].astype(complex), rcond=None)[0]
    return {"rank": r, "eigenvalues": lam, "modes": Phi, "amplitudes": b, "singular_values": s, "Atilde": At}


def dmd_predict(d: dict, x0: np.ndarray, steps: int) -> np.ndarray:
    b = np.linalg.lstsq(d["modes"], x0.astype(complex), rcond=None)[0]
    k = np.arange(steps)
    return np.real(d["modes"] @ (b[:, None] * d["eigenvalues"][:, None] ** k[None, :]))


class SystemIdentification(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="system_identification",
        number=21,
        name="System Identification Engine",
        category="causal_and_mechanistic",
        description="Identifies linear dynamical models from time series: DMD modes (growth rates, frequencies), ARX input–output models and EDMD Koopman approximations.",
        status=ModuleStatus.PARTIAL,
        modalities=["time_series"],
        algorithms=[
            algo("dmd", "Exact dynamic mode decomposition", "SVD-based exact DMD with optional delay embedding and Gavish–Donoho rank selection.",
                 references=["Schmid (2010) J. Fluid Mech. 656:5", "Tu et al. (2014) J. Comput. Dyn. 1:391",
                             "Gavish & Donoho (2014) IEEE Trans. Inf. Theory 60:5040"],
                 parameters={"rank": {"type": "int | 'auto'", "default": "auto"}, "delays": {"type": "int", "default": "auto (1 if ≥2 states)"},
                             "train_fraction": {"type": "float", "default": 0.7}},
                 limitations=["noise biases eigenvalues towards stronger damping", "needs uniform sampling"]),
            algo("arx", "ARX least squares with AIC order selection", "ARX(na, nb) with AIC order choice, held-out one-step and free-run validation.",
                 references=["Ljung (1999) System Identification: Theory for the User, 2nd ed."],
                 parameters={"max_na": {"type": "int", "default": 4}, "max_nb": {"type": "int", "default": 4},
                             "delay": {"type": "int", "default": 1}, "train_fraction": {"type": "float", "default": 0.7}},
                 limitations=["equation-error model: biased when noise is coloured (no ARMAX/OE)", "linear, time-invariant"]),
            algo("edmd", "Extended DMD (Koopman, polynomial observables)", "Least-squares Koopman matrix on polynomial observables.",
                 ModuleStatus.EXPERIMENTAL,
                 references=["Williams, Kevrekidis & Rowley (2015) J. Nonlinear Sci. 25:1307"],
                 parameters={"degree": {"type": "int", "default": 2}, "trajectory": {"type": "str"}, "train_fraction": {"type": "float", "default": 0.7}},
                 limitations=["library truncation gives spurious eigenvalues", "no regularisation or dictionary learning"]),
            algo("subspace_era", "Subspace identification / ERA", "Linear state-space models via N4SID/ERA.", ModuleStatus.PLANNED,
                 references=["Juang & Pappa (1985) J. Guid. Control Dyn. 8:620"], limitations=["not implemented"]),
        ],
        input_schema={"dmd/edmd": "state columns (feature_variables) and time_variable", "arx": "target_variables=[y], optional input columns, time_variable recommended"},
        output_claim_types=[ClaimType.DYNAMICAL, ClaimType.NULL_RESULT],
        validation_methodology="held-out forecasts against persistence and mean baselines, AIC order selection, split-half eigenvalue stability",
        limitations=["identified dynamics are descriptive/predictive; they do not establish causal mechanisms",
                     "nonstationary records violate time invariance"],
        references=["Brunton & Kutz (2019) Data-Driven Science and Engineering, Cambridge University Press"],
        resources=ResourceRequirements(typical_runtime_s=1),
        visualizations=["eigenvalues_complex_plane", "forecast_vs_observed"],
    )

    # ------------------------------------------------------------------ helpers
    def _states(self, request: DiscoveryRequest, frame, *, need_uniform: bool = True) -> tuple[np.ndarray, list[str], float, np.ndarray]:
        if not request.time_variable:
            raise InputValidationError("system identification needs time_variable")
        tcol = request.time_variable
        cols = request.feature_variables or [str(c) for c in frame.select_dtypes("number").columns
                                             if c != tcol and c != request.configuration.get("trajectory")]
        if not cols:
            raise InputValidationError("no state columns")
        M, _ = numeric_matrix(frame, [tcol, *cols], min_rows=20)
        M = M[np.argsort(M[:, 0], kind="stable")]
        t, X = M[:, 0], M[:, 1:]
        dts = np.diff(t)
        dt = float(np.median(dts))
        if dt <= 0:
            raise InputValidationError("time values must increase")
        if need_uniform and np.max(np.abs(dts - dt)) > 0.01 * dt:
            raise InputValidationError("DMD needs uniformly sampled data (time steps differ by more than 1%)")
        return X, cols, dt, t

    # ------------------------------------------------------------------ DMD
    def _algo_dmd(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, cols, dt, t = self._states(request, frame)
        n, p = X.shape
        delays = request.configuration.get("delays", "auto")
        if delays == "auto":
            delays = 1 if p >= 2 else int(min(max(2, n // 10), 50))
        delays = int(delays)
        if delays < 1 or delays > n // 3:
            raise InputValidationError(f"delays must be between 1 and {n // 3}")
        rank = request.configuration.get("rank", "auto")
        if rank != "auto" and (not isinstance(rank, int) or rank < 1):
            raise InputValidationError("rank must be 'auto' or a positive integer")
        frac = config_get(request, "train_fraction", 0.7, lo=0.3, hi=0.95)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        H = _hankel(X, delays)
        N = H.shape[1]
        n_tr = int(frac * N)
        if n_tr < 10 or N - n_tr < 5:
            raise InputValidationError("record too short for a train/test split")
        d = exact_dmd(H[:, :n_tr], rank)
        result.metrics.update(delays=delays, dt=dt, rank=d["rank"], singular_values=d["singular_values"][:50].tolist(), n_snapshots=N)
        if d["rank"] == 0:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No singular value exceeds the Gavish–Donoho noise threshold: no coherent linear dynamics."
            result.claims.append(ScientificClaim(statement=f"No coherent linear dynamics detected in {', '.join(cols)}.", claim_type=ClaimType.NULL_RESULT,
                                                 epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                                                 assumptions=["noise is white and the threshold applies"], limitations=["weak dynamics may be hidden in noise"]))
            return
        lam = d["eigenvalues"]
        omega = np.log(lam.astype(complex)) / dt
        rec = dmd_predict(d, H[:, 0], n_tr)
        rec_err = float(np.linalg.norm(rec - H[:, :n_tr]) / np.linalg.norm(H[:, :n_tr]))
        steps = N - n_tr + 1
        fc = dmd_predict(d, H[:, n_tr - 1], steps)[:, 1:]
        obs = H[:, n_tr:]
        # compare on the original (first-delay block) coordinates
        e_dmd = rmse(fc[:p].T / sd, obs[:p].T / sd)
        e_pers = rmse(np.repeat(H[:p, n_tr - 1:n_tr], obs.shape[1], axis=1).T / sd, obs[:p].T / sd)
        e_mean = rmse(np.repeat(H[:p, :n_tr].mean(axis=1, keepdims=True), obs.shape[1], axis=1).T / sd, obs[:p].T / sd)
        baseline = min(e_pers, e_mean)
        skill = 1 - e_dmd / baseline if baseline > 0 else float("-inf")
        # split-half stability of eigenvalues
        half = n_tr // 2
        spread = np.full(len(lam), np.nan)
        try:
            dh = [exact_dmd(H[:, :half], d["rank"]), exact_dmd(H[:, half:n_tr], d["rank"])]
            om_h = [np.log(x["eigenvalues"].astype(complex)) / dt for x in dh if x["rank"] > 0]
            for i, o in enumerate(omega):
                spread[i] = max(np.min(np.abs(oh - o)) for oh in om_h) if om_h else np.nan
        except np.linalg.LinAlgError:
            pass
        b = d["amplitudes"]
        energy = np.abs(b) * np.linalg.norm(d["modes"], axis=0)
        rel_energy = energy / energy.sum() if energy.sum() > 0 else energy
        modes = []
        for i in np.argsort(-rel_energy):
            modes.append({"eigenvalue": [float(lam[i].real), float(lam[i].imag)], "growth_rate": float(omega[i].real),
                          "frequency": float(omega[i].imag / (2 * np.pi)), "angular_frequency": float(omega[i].imag),
                          "relative_amplitude": float(rel_energy[i]), "split_half_spread": float(spread[i])})
        result.metrics.update(modes=modes, reconstruction_rel_error=rec_err, forecast_rmse=e_dmd, persistence_rmse=e_pers,
                              mean_rmse=e_mean, forecast_skill=skill)
        result.visualizations.append({"type": "scatter", "title": "DMD eigenvalues (unit circle = neutral stability)",
                                      "x": [m["eigenvalue"][0] for m in modes], "y": [m["eigenvalue"][1] for m in modes],
                                      "x_label": "Re λ", "y_label": "Im λ"})
        tt = t[n_tr: n_tr + obs.shape[1]] if delays == 1 else t[delays - 1 + n_tr: delays - 1 + n_tr + obs.shape[1]]
        result.visualizations.append({"type": "line", "title": f"Held-out forecast of {cols[0]}", "x": tt[:5000].tolist(),
                                      "y": obs[0, :5000].tolist(), "y_model": fc[0, :5000].tolist(), "x_label": request.time_variable, "y_label": cols[0]})
        if skill <= 0.2:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"DMD forecast does not beat simple baselines on held-out data (skill {skill:.2f})."
            result.claims.append(ScientificClaim(
                statement=f"No predictive linear modal description of {', '.join(cols)} (held-out forecast skill {skill:.2f} vs persistence/mean).",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                assumptions=["linear time-invariant dynamics would be forecastable"], limitations=["nonlinear dynamics may still exist"]))
            return
        strong = skill > 0.5 and rec_err < 0.1
        seen = set()
        for m in modes:
            if m["relative_amplitude"] < 0.02:
                continue
            key = (round(m["growth_rate"], 6), round(abs(m["frequency"]), 6))
            if key in seen:
                continue
            seen.add(key)
            f_abs = abs(m["frequency"])
            kind = "oscillatory" if f_abs > 1e-9 else "non-oscillatory"
            g = m["growth_rate"]
            beh = "decaying" if g < 0 else "growing"
            stmt = (f"{kind} {beh} mode: frequency {f_abs:.4g} cycles per time unit (ω = {2 * np.pi * f_abs:.4g} rad), "
                    f"{'damping' if g < 0 else 'growth'} rate {abs(g):.4g} per time unit")
            unc = []
            if np.isfinite(m["split_half_spread"]):
                unc.append(UncertaintyEstimate(quantity="continuous eigenvalue", kind=UncertaintyKind.SAMPLING, value=abs(g),
                                               method="distance to the nearest eigenvalue refitted on each half of the training window",
                                               interpretation="stability of the mode across the record; large values suggest nonstationarity or noise",
                                               details={"split_half_spread": m["split_half_spread"]}))
            result.claims.append(ScientificClaim(
                statement=stmt, claim_type=ClaimType.DYNAMICAL,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if strong else EpistemicStatus.PROPOSED, variables=cols,
                assumptions=["linear time-invariant dynamics over the record", "uniform sampling", "measurement noise small relative to signal"],
                supporting_evidence=[
                    Evidence(kind="held_out_validation", description=f"forecast RMSE {e_dmd:.3g} vs persistence {e_pers:.3g} and mean {e_mean:.3g} (standardised units)",
                             statistic={"skill": skill}),
                    Evidence(kind="reconstruction", description=f"relative in-sample reconstruction error {rec_err:.3g}", statistic={"rel_error": rec_err})],
                limitations=["DMD eigenvalues are biased by noise", "modes describe, not explain, the dynamics"],
                falsification_criteria=["new data whose spectrum lacks this frequency", "forecast skill collapses on new records"],
                uncertainty=unc, data=m,
            ))
        result.summary = f"DMD rank {d['rank']}: {len(result.claims)} dominant mode(s); held-out forecast skill {skill:.2f}."

    # ------------------------------------------------------------------ ARX
    def _algo_arx(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        if len(request.target_variables) != 1:
            raise InputValidationError("arx needs exactly one target variable (the output y)")
        yname = request.target_variables[0]
        unames = [c for c in request.feature_variables if c != yname]
        cols = [yname, *unames]
        if request.time_variable:
            M, _ = numeric_matrix(frame, [request.time_variable, *cols], min_rows=30)
            M = M[np.argsort(M[:, 0], kind="stable")][:, 1:]
        else:
            M, _ = numeric_matrix(frame, cols, min_rows=30)
            result.warnings.append("no time_variable: row order is taken as time order")
        y, U = M[:, 0], M[:, 1:]
        n = len(y)
        max_na = config_get(request, "max_na", 4, lo=0, hi=30)
        max_nb = config_get(request, "max_nb", 4 if unames else 0, lo=0, hi=30) if unames else 0
        nk = config_get(request, "delay", 1, lo=0, hi=50)
        frac = config_get(request, "train_fraction", 0.7, lo=0.3, hi=0.95)
        start = max(max_na, max_nb + nk - 1 if max_nb else 0, 1)
        n_tr = int(frac * n)
        if n_tr - start < 10 * (1 + max_na + max_nb * len(unames)):
            raise InputValidationError("record too short for the requested maximum orders")

        def design(na: int, nb: int, idx: np.ndarray, ysrc: np.ndarray) -> np.ndarray:
            colsd = [np.ones(len(idx))]
            colsd += [ysrc[idx - i] for i in range(1, na + 1)]
            for j in range(U.shape[1]):
                colsd += [U[idx - nk - k, j] for k in range(nb)]
            return np.column_stack(colsd)

        idx_tr = np.arange(start, n_tr)
        cands = []
        for na, nb in itertools.product(range(max_na + 1), range(max_nb + 1)):
            A = design(na, nb, idx_tr, y)
            coef, *_ = np.linalg.lstsq(A, y[idx_tr], rcond=None)
            ll = gaussian_loglik(y[idx_tr], A @ coef)
            cands.append({"na": na, "nb": nb, "aic": aic(ll, A.shape[1] + 1), "coef": coef})
        best = min(cands, key=lambda c: c["aic"])
        na, nb, coef = best["na"], best["nb"], best["coef"]
        A = design(na, nb, idx_tr, y)
        res = y[idx_tr] - A @ coef
        dof = len(idx_tr) - A.shape[1]
        s2 = float(res @ res) / dof
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(A.T @ A)))
        tcrit = float(stats.t.ppf(0.975, dof))
        pvals = 2 * stats.t.sf(np.abs(coef / np.where(se > 0, se, np.inf)), dof)
        names = ["c"] + [f"a{i}" for i in range(1, na + 1)] + [f"b_{u}_{k + nk}" for u in unames for k in range(nb)]
        # held-out one-step and free run
        idx_te = np.arange(max(n_tr, start), n)
        one = design(na, nb, idx_te, y) @ coef
        ysim = y.copy()
        for i in idx_te:
            ysim[i] = float((design(na, nb, np.array([i]), ysim) @ coef)[0])
        free = ysim[idx_te]
        yt = y[idx_te]
        e1, efr = rmse(yt, one), rmse(yt, free)
        e_mean, e_pers = rmse(yt, np.full(len(yt), y[:n_tr].mean())), rmse(yt, y[idx_te - 1])
        r2_1 = 1 - e1**2 / e_mean**2 if e_mean > 0 else float("nan")
        terms = [f"{coef[0]:.4g}"] + [f"{coef[i]:+.4g}·{yname}[t-{i}]" for i in range(1, na + 1)]
        off = 1 + na
        for j, u in enumerate(unames):
            for k in range(nb):
                terms.append(f"{coef[off + j * nb + k]:+.4g}·{u}[t-{k + nk}]")
        eq = f"{yname}[t] = " + " ".join(terms)
        result.metrics.update(selected_order={"na": na, "nb": nb, "delay": nk}, aic_table=[{k: v for k, v in c.items() if k != "coef"} for c in cands],
                              coefficients=dict(zip(names, coef.tolist(), strict=True)), standard_errors=dict(zip(names, se.tolist(), strict=True)),
                              p_values=dict(zip(names, pvals.tolist(), strict=True)), heldout_one_step_rmse=e1, heldout_free_run_rmse=efr,
                              heldout_mean_rmse=e_mean, heldout_persistence_rmse=e_pers, heldout_one_step_r2=r2_1, equation=eq)
        result.visualizations.append({"type": "line", "title": f"Held-out {yname}: observed, one-step and free-run", "x": idx_te[:5000].tolist(),
                                      "y": yt[:5000].tolist(), "y_model": one[:5000].tolist(), "y_free_run": free[:5000].tolist(),
                                      "x_label": "sample", "y_label": yname})
        if (na == 0 and nb == 0) or not np.isfinite(r2_1) or r2_1 < 0.05 or e1 >= min(e_mean, e_pers):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No predictive ARX dynamics: selected ARX({na},{nb}), held-out one-step R² = {r2_1:.3f}."
            result.claims.append(ScientificClaim(
                statement=f"{yname} shows no linear dynamics predictable from its past{' or ' + ', '.join(unames) if unames else ''} beyond simple baselines.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                assumptions=["linear time-invariant model class"], limitations=["nonlinear or longer-lag dynamics are not tested"]))
            return
        strong = r2_1 > 0.5 and efr < e_mean
        result.summary = f"Selected ARX({na},{nb}) by AIC: {eq} (held-out one-step R² = {r2_1:.3f})."
        result.claims.append(ScientificClaim(
            statement=f"ARX({na},{nb}) model: {eq}", claim_type=ClaimType.DYNAMICAL,
            epistemic_status=EpistemicStatus.MODEL_SUPPORTED if strong else EpistemicStatus.PROPOSED, variables=cols, expression=eq,
            assumptions=["linear time-invariant dynamics", "white equation error", "inputs are not driven by the output (open loop)"],
            supporting_evidence=[Evidence(kind="held_out_validation", description=(
                f"one-step RMSE {e1:.3g}, free-run RMSE {efr:.3g}; baselines: mean {e_mean:.3g}, persistence {e_pers:.3g}"),
                statistic={"one_step_r2": r2_1, "one_step_rmse": e1, "free_run_rmse": efr}),
                Evidence(kind="model_selection", description=f"AIC over {len(cands)} orders (na ≤ {max_na}, nb ≤ {max_nb})",
                         statistic={"aic": best["aic"]})],
            contradictory_evidence=([] if efr < e_mean else [Evidence(kind="held_out_validation", supports=False,
                                                                       description=f"free-run RMSE {efr:.3g} not better than the mean {e_mean:.3g}")]),
            limitations=["input coefficients describe predictive dependence; causal reading needs open-loop excitation",
                         "equation-error estimates are biased under coloured noise"],
            falsification_criteria=["held-out residual autocorrelation", "parameter drift on new records"],
            uncertainty=[UncertaintyEstimate(quantity=nm, kind=UncertaintyKind.PARAMETER, value=float(c), lower=float(c - tcrit * s),
                                             upper=float(c + tcrit * s), level=0.95, method="OLS standard errors on the training window",
                                             interpretation="valid under white Gaussian equation error")
                         for nm, c, s in zip(names, coef, se, strict=True)],
            data={"order": {"na": na, "nb": nb, "delay": nk}, "coefficients": dict(zip(names, coef.tolist(), strict=True))},
        ))

    # ------------------------------------------------------------------ EDMD
    def _algo_edmd(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        traj = request.configuration.get("trajectory")
        if traj is not None and traj not in frame.columns:
            raise InputValidationError(f"trajectory column {traj!r} not in dataset")
        degree = config_get(request, "degree", 2, lo=1, hi=4)
        frac = config_get(request, "train_fraction", 0.7, lo=0.3, hi=0.95)
        groups = [frame] if traj is None else [g for _, g in frame.groupby(traj, sort=True)]
        pairs_x, pairs_y, series = [], [], []
        cols: list[str] = []
        dt = None
        for g in groups:
            X, cols, dt_g, _ = self._states(request, g)
            dt = dt_g if dt is None else dt
            series.append(X)
        lib0, terms = build_library(series[0], cols, degree=degree)
        k = lib0.shape[1]
        n_total = sum(len(s) for s in series)
        if n_total < 3 * k:
            raise InputValidationError(f"need at least {3 * k} samples for a degree-{degree} library")
        lin_idx = [terms.index(sp.Symbol(c, real=True)) for c in cols]
        test_series = []
        for X in series:
            n_tr = int(frac * len(X)) if traj is None else len(X)
            Psi = build_library(X[:n_tr], cols, degree=degree)[0]
            pairs_x.append(Psi[:-1])
            pairs_y.append(Psi[1:])
            if traj is None:
                test_series.append(X[n_tr - 1:])
        if traj is not None:  # hold out the last trajectory
            pairs_x, pairs_y = pairs_x[:-1] or pairs_x, pairs_y[:-1] or pairs_y
            test_series = [series[-1]]
        P1, P2 = np.vstack(pairs_x), np.vstack(pairs_y)
        K = np.linalg.lstsq(P1, P2, rcond=None)[0]  # Psi(x_{t+1}) ≈ Psi(x_t) K
        lam = np.linalg.eigvals(K)
        order = np.argsort(-np.abs(lam))
        lam = lam[order]
        errs, base = [], []
        for Xt in test_series:
            psi = build_library(Xt[:1], cols, degree=degree)[0]
            pred = [Xt[0]]
            for _ in range(len(Xt) - 1):
                psi = psi @ K
                pred.append(psi[0, lin_idx])
            pred_arr = np.array(pred)
            errs.append(rmse(pred_arr[1:], Xt[1:]))
            base.append(min(rmse(np.repeat(Xt[:1], len(Xt) - 1, 0), Xt[1:]), rmse(np.zeros_like(Xt[1:]) + Xt.mean(0), Xt[1:])))
        e, b = float(np.mean(errs)), float(np.mean(base))
        skill = 1 - e / b if b > 0 else float("-inf")
        resid = float(np.linalg.norm(P2 - P1 @ K) / np.linalg.norm(P2))
        ev = [{"eigenvalue": [float(z.real), float(z.imag)], "modulus": float(abs(z)),
               "growth_rate": float(np.log(abs(z)) / dt) if abs(z) > 0 else None,
               "frequency": float(np.angle(z) / (2 * np.pi * dt))} for z in lam]
        result.metrics.update(library=[str(t_) for t_ in terms], koopman_eigenvalues=ev, lifted_residual=resid,
                              forecast_rmse=e, baseline_rmse=b, forecast_skill=skill, dt=dt)
        result.visualizations.append({"type": "scatter", "title": "EDMD Koopman eigenvalues", "x": [z["eigenvalue"][0] for z in ev],
                                      "y": [z["eigenvalue"][1] for z in ev], "x_label": "Re λ", "y_label": "Im λ"})
        result.warnings.append("EDMD is experimental: eigenvalues of a truncated polynomial dictionary can be spurious")
        if skill <= 0.2:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"EDMD forecast does not beat baselines (skill {skill:.2f})."
            result.claims.append(ScientificClaim(statement=f"No Koopman-linear description of {', '.join(cols)} with degree-{degree} observables.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                                                 assumptions=["polynomial observables span an invariant subspace"],
                                                 limitations=["other dictionaries may succeed"]))
            return
        lam_str = ", ".join(f"{z.real:.4g}{z.imag:+.3g}j" if abs(z.imag) > 1e-9 else f"{z.real:.4g}" for z in lam[:8])
        result.summary = f"EDMD (degree {degree}): leading Koopman eigenvalues {lam_str}; held-out forecast skill {skill:.2f}."
        result.claims.append(ScientificClaim(
            statement=f"Approximate Koopman eigenvalues (per sample): {lam_str}", claim_type=ClaimType.DYNAMICAL,
            epistemic_status=EpistemicStatus.PROPOSED, variables=cols,
            assumptions=["the polynomial dictionary approximately spans a Koopman-invariant subspace", "autonomous dynamics"],
            supporting_evidence=[Evidence(kind="held_out_validation", description=f"multi-step forecast RMSE {e:.3g} vs baseline {b:.3g}",
                                          statistic={"skill": skill}),
                                 Evidence(kind="fit", description=f"relative lifted one-step residual {resid:.3g}", statistic={"residual": resid})],
            limitations=["experimental: dictionary truncation produces spurious eigenvalues", "no uncertainty quantification"],
            falsification_criteria=["eigenvalues change substantially with the dictionary degree"],
            data={"eigenvalues": ev[:20]},
        ))
