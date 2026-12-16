"""Modules 12 and 13: Invariant Discovery and Conservation Law Discovery.

Module 12 - ``invariant_discovery``
-----------------------------------
``library_invariant``  Searches for a (nonlinear) quantity I(x) = Σ c_k φ_k(x) that stays constant along
                       each trajectory. The library Φ holds polynomials of the state up to ``degree``
                       (optionally log / trig terms, no constant). Columns are centred per trajectory
                       (column ``configuration['trajectory']``; one trajectory if absent) and scaled by
                       their within-trajectory SD, so the smallest singular value σ/√n of the matrix is the
                       SD of the best invariant relative to the typical SD of its terms. The vector is
                       sparsified by backward elimination. Null model: each state variable is shuffled in
                       time independently within its trajectory (destroying the joint relation, keeping
                       marginals and within-variable collinearity), and the full-library residual of the
                       shuffled data gives the reference distribution. When measurement noise is known or
                       can be estimated (second differences on time-ordered data), the variation of I is
                       compared with noise propagated through I: "constant within noise" vs "approximately
                       conserved" are reported separately.

Module 13 - ``conservation_law_discovery``
------------------------------------------
``linear_conservation``  Linear conservation laws w·x(t) = const among extensive quantities (e.g.
                       S + I + R = N). States are centred per trajectory, whitened by the measurement noise
                       SD (configuration, descriptor or a robust second-difference estimate) and decomposed
                       by SVD. A direction is "exactly conserved within noise" when its variance is
                       compatible with noise alone (χ² test), and "approximately conserved" when its SD is
                       below ``rel_tol`` of the SD of the contributing quantities. A readable sparse basis
                       is reported in reduced row-echelon form. With a time column each conserved quantity
                       also gets a drift test (pooled slope of w·x on t): a significant trend signals a net
                       source or sink.
``flux_balance``       Local balance d/dt(w·x) = Σ u_k F_k for a user-chosen quantity (``weights``) and
                       candidate flux / source columns (``flux_variables``): derivative by Savitzky-Golay,
                       OLS with CIs and an F-test against the closed-system model dQ/dt = 0.

Limitations: only quantities linear in the library terms are found; derivative-based balances are noise
sensitive; correlations created by the sampling design can masquerade as invariants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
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
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.inference.derivatives import derivative, noise_level

from ._nullspace import propagated_noise_sd, resolve_noise, rref_basis, smallest_singular, sparse_null_vector
from .fitting import build_library


def _fmt(v: float) -> sp.Expr:
    r = round(v)
    if r != 0 and abs(v - r) <= 0.003 * abs(r):
        return sp.Integer(r)
    return sp.Float(float(f"{v:.4g}"))


def _state_frame(
    request: DiscoveryRequest, frame, *, exclude_extra: list[str]
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray | None, np.ndarray]:
    """States sorted by (trajectory, time), names, group labels, time (or None) and source row positions."""
    traj = request.configuration.get("trajectory")
    if traj is not None and traj not in frame.columns:
        raise InputValidationError(f"trajectory column {traj!r} not in dataset")
    tcol = request.time_variable
    skip = {c for c in [traj, tcol, *exclude_extra] if c}
    cols = list(dict.fromkeys([*request.feature_variables, *request.target_variables])) or [
        str(c) for c in frame.select_dtypes("number").columns if c not in skip]
    if len(cols) < 2:
        raise InputValidationError("need at least two state variables")
    use = list(dict.fromkeys([*cols, *([tcol] if tcol else []), *exclude_extra]))
    sub = frame[use].apply(pd.to_numeric, errors="coerce")
    keep = sub.notna().all(axis=1).to_numpy().copy()
    if traj:
        keep &= frame[traj].notna().to_numpy()
    if keep.sum() < 10:
        raise InputValidationError(f"need at least 10 complete rows, have {int(keep.sum())}")
    rows = np.flatnonzero(keep)
    X = sub[cols].to_numpy(float)[rows]
    groups = frame[traj].to_numpy()[rows] if traj else np.zeros(len(rows), int)
    t = sub[tcol].to_numpy(float)[rows] if tcol else None
    order = np.lexsort((t, groups)) if t is not None else np.argsort(groups, kind="stable")
    return X[order], cols, groups[order], (t[order] if t is not None else None), rows[order]


def _center_by_group(A: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.empty_like(A)
    for g in np.unique(groups):
        m = groups == g
        out[m] = A[m] - A[m].mean(axis=0)
    return out


def _estimate_noise(X: np.ndarray, groups: np.ndarray, names: list[str]) -> dict[str, float]:
    parts = [noise_level(X[groups == g]) for g in np.unique(groups) if np.sum(groups == g) >= 8]
    if not parts:
        return {}
    sd = np.median(np.vstack(parts), axis=0)
    return {n: float(s) for n, s in zip(names, sd, strict=True) if s > 0}


class InvariantDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="invariant_discovery",
        number=12,
        name="Invariant Discovery Engine",
        category="mathematical_and_physical_law",
        description="Finds nonlinear quantities I(x) that stay constant along trajectories (first integrals), e.g. energy-like quantities.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "trajectory", "simulation"],
        algorithms=[
            algo(
                "library_invariant", "Sparse library first-integral search",
                "Smallest within-trajectory variance direction of a standardised polynomial/log library, sparsified by "
                "backward elimination, tested against independent time-shuffles of each variable.",
                references=["Liu & Tegmark (2021) Phys. Rev. Lett. 126:180604 (AI Poincaré)",
                            "Kaheman, Kutz & Brunton (2020) Proc. R. Soc. A 476:20200279"],
                parameters={
                    "degree": {"type": "int", "default": 2}, "include": {"type": "list[str]", "default": ["poly"]},
                    "trajectory": {"type": "str", "description": "column identifying separate trajectories"},
                    "tol_factor": {"type": "float", "default": 3.0}, "n_null": {"type": "int", "default": 19},
                    "max_ratio": {"type": "float", "default": 0.2},
                    "noise": {"type": "float | dict[str,float]", "description": "measurement SD (optional)"},
                },
                limitations=["invariants must be linear in the library terms", "one (sparsest) invariant reported"],
            ),
        ],
        input_schema={"feature_variables": "state columns (default: all numeric except time/trajectory)",
                      "time_variable": "optional (used for noise estimation)", "configuration.trajectory": "optional group column"},
        output_claim_types=[ClaimType.INVARIANT, ClaimType.NULL_RESULT],
        validation_methodology="independent time-shuffle null per variable, comparison with propagated measurement noise, per-trajectory centring",
        limitations=["an invariant over the sampled region may fail elsewhere", "noise-free simulations make exactness trivially easy to assess, real data less so"],
        references=["Liu & Tegmark (2021) Phys. Rev. Lett. 126:180604"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["invariant_vs_time", "singular_value_spectrum"],
    )

    def _algo_library_invariant(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, groups, t, _ = _state_frame(request, frame, exclude_extra=[])
        n, p = X.shape
        degree = config_get(request, "degree", 2, lo=1, hi=4)
        include = tuple(request.configuration.get("include") or ["poly"])
        if set(include) - {"poly", "trig", "log", "exp", "inverse"}:
            raise InputValidationError("include must be a subset of poly, trig, log, exp, inverse")
        if "log" in include and np.any(X <= 0):
            raise InputValidationError("log terms need strictly positive states")
        tol_factor = config_get(request, "tol_factor", 3.0, lo=1.0, hi=100.0)
        n_null = config_get(request, "n_null", 19, lo=5, hi=500)
        max_ratio = config_get(request, "max_ratio", 0.2, lo=0.0, hi=1.0)

        def lib(Xm: np.ndarray) -> tuple[np.ndarray, list[sp.Expr]]:
            th, tm = build_library(Xm, names, degree=degree, include=include)
            return th[:, 1:], tm[1:]

        theta, terms = lib(X)
        k = theta.shape[1]
        if k > 60 or n < 3 * k:
            raise InputValidationError(f"library of {k} terms needs ≤60 terms and ≥{3 * k} rows (have {n})")
        Tc = _center_by_group(theta, groups)
        sd = Tc.std(axis=0)
        const_cols = [str(terms[j]) for j in range(k) if sd[j] <= 1e-12 * (np.abs(theta[:, j]).max() + 1e-300)]
        if const_cols:
            raise InputValidationError(f"terms {const_cols} are constant within trajectories; remove constant variables")
        A = Tc / sd
        sol = sparse_null_vector(A, tol_factor=tol_factor)
        support = sol["support"]
        v = np.zeros(k)
        v[support] = sol["vector"]
        coef = v / sd
        lead = max(support, key=lambda j: abs(v[j]))
        coef = coef / coef[lead]
        expr = sp.Add(*[sp.Float(coef[j]) * terms[j] for j in support])
        pretty = sp.Add(*[_fmt(coef[j]) * terms[j] for j in support])
        vars_in = sorted({str(s) for j in support for s in terms[j].free_symbols})
        rng = np.random.default_rng(request.random_seed)
        null = []
        for b in range(n_null):
            ctx.report(0.1 + 0.7 * b / n_null, "time-shuffle null")
            Xs = X.copy()
            for g in np.unique(groups):
                m = np.flatnonzero(groups == g)
                for j in range(p):
                    Xs[m, j] = X[rng.permutation(m), j]
            ths, _ = lib(Xs)
            Ac = _center_by_group(ths, groups)
            s_ = Ac.std(axis=0)
            s_[s_ == 0] = 1.0
            null.append(smallest_singular(Ac / s_)[0])
        null_arr = np.asarray(null)
        null_med = float(np.median(null_arr))
        p_null = float((1 + np.sum(null_arr <= sol["sigma"])) / (1 + len(null_arr)))
        ratio = sol["sigma"] / null_med if null_med > 0 else float("inf")
        inv = theta @ coef
        # noise
        noise, noise_src = resolve_noise(request, ctx, names)
        if not noise and t is not None:
            noise, noise_src = _estimate_noise(X, groups, names), "robust second-difference estimate (assumes smooth signal)"
        nsd = propagated_noise_sd(expr, names, X, noise)
        inv_c = _center_by_group(inv[:, None], groups)[:, 0]
        within_sd = float(inv_c.std())
        exp_sd = float(np.sqrt(np.mean(nsd**2))) if nsd is not None else None
        noise_ratio = within_sd / exp_sd if exp_sd and exp_sd > 0 else None
        result.metrics.update(
            library_terms=[str(x) for x in terms], relative_variation=sol["sigma"], null_median=null_med, null_p_value=p_null,
            ratio_to_null=ratio, invariant_within_sd=within_sd, expected_noise_sd=exp_sd, noise_ratio=noise_ratio,
            noise_source=noise_src, elimination_path=sol["path"], n_trajectories=int(len(np.unique(groups))),
        )
        xs = t if t is not None else np.arange(n)
        result.visualizations.append({"type": "line", "title": "Candidate invariant along the data", "x": xs[:5000].tolist(),
                                      "y": inv[:5000].tolist(), "x_label": request.time_variable or "row", "y_label": "I(x)"})
        result.visualizations.append({"type": "bar", "title": "Relative within-trajectory variation (singular values)",
                                      "x": list(range(1, len(sol["singular_values"]) + 1)), "y": sol["singular_values"],
                                      "x_label": "index", "y_label": "σ/√n"})
        if len(vars_in) < 2 or p_null > 0.05 or ratio > max_ratio:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = (f"No invariant found: best relative variation {sol['sigma']:.3g} vs time-shuffle null median "
                              f"{null_med:.3g} (p = {p_null:.3f}).")
            result.claims.append(ScientificClaim(
                statement=f"No quantity in the degree-{degree} {list(include)} library of {', '.join(names)} is conserved along trajectories.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=["an invariant would be linear in the library terms"],
                limitations=["invariants outside the library are not tested"],
            ))
            return
        exact = noise_ratio is not None and noise_ratio <= 2.0
        if noise_ratio is None:
            regime = (f"approximately constant: its within-trajectory SD is {sol['sigma']:.2%} of the SD of its terms "
                      "(noise level unknown, exactness not assessed)")
        elif exact:
            regime = f"constant within measurement noise (SD / propagated noise SD = {noise_ratio:.2f})"
        else:
            regime = (f"an approximate invariant: within-trajectory SD is {sol['sigma']:.2%} of its terms' SD but "
                      f"{noise_ratio:.1f}× the propagated noise SD")
        ev = [Evidence(kind="null_model", description=(
            f"relative variation {sol['sigma']:.3g} vs median {null_med:.3g} of {len(null_arr)} independent time-shuffles (p = {p_null:.3f})"),
            statistic={"sigma": sol["sigma"], "null_median": null_med, "p_value": p_null})]
        contra = []
        if noise_ratio is not None:
            (ev if exact else contra).append(Evidence(kind="noise_comparison", supports=exact,
                                                      description=f"invariant SD / propagated noise SD = {noise_ratio:.3g}",
                                                      statistic={"noise_ratio": noise_ratio}))
        if len(np.unique(groups)) == 1:
            result.warnings.append("single trajectory: an invariant cannot be distinguished from a constraint that holds on this one orbit only")
        result.summary = f"I = {sp.sstr(pretty)} is {regime}."
        result.claims.append(ScientificClaim(
            statement=f"I = {sp.sstr(pretty)} is {regime}",
            claim_type=ClaimType.INVARIANT,
            epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED if exact or noise_ratio is None else EpistemicStatus.PROPOSED,
            variables=vars_in, expression=sp.sstr(expr), latex=f"I = {sp.latex(pretty)}",
            assumptions=["the invariant is linear in the library terms", "trajectories are sampled densely enough",
                         "measurement noise is independent across variables (for the noise comparison)"],
            supporting_evidence=ev, contradictory_evidence=contra,
            limitations=["defined up to scale and additive constant", "holds only over the sampled region of state space"],
            alternatives=["any function of I is also invariant"],
            falsification_criteria=["a new trajectory along which I varies beyond the noise level"],
            uncertainty=[UncertaintyEstimate(
                quantity="relative within-trajectory variation of I", kind=UncertaintyKind.MODEL_STRUCTURE, value=sol["sigma"],
                method="smallest singular value / √n of the per-trajectory centred, SD-scaled library",
                interpretation="SD of I relative to the SD of its constituent terms; 0 = exact invariant")],
            data={"coefficients": {str(terms[j]): float(coef[j]) for j in support}, "relative_variation": sol["sigma"],
                  "noise_ratio": noise_ratio, "exact_within_noise": exact if noise_ratio is not None else None,
                  "per_trajectory_value": {str(g): float(inv[groups == g].mean()) for g in np.unique(groups)[:50]}},
        ))


class ConservationLawDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="conservation_law_discovery",
        number=13,
        name="Conservation Law Discovery Engine",
        category="mathematical_and_physical_law",
        description="Finds linear conservation laws w·x = const among extensive quantities and tests local balances with sources/sinks.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "trajectory", "simulation"],
        algorithms=[
            algo(
                "linear_conservation", "Noise-whitened SVD conservation search",
                "SVD of per-trajectory-centred, noise-whitened states; χ² test against noise; RREF sparse basis; drift test for sources/sinks.",
                references=["Golub & Van Loan (2013) Matrix Computations, 4th ed."],
                parameters={"rel_tol": {"type": "float", "default": 0.05, "description": "max relative SD for an approximate law"},
                            "alpha": {"type": "float", "default": 0.01}, "noise": {"type": "float | dict[str,float]"},
                            "trajectory": {"type": "str"}},
                limitations=["linear laws only", "noise estimated from second differences assumes smooth, densely sampled series"],
            ),
            algo(
                "flux_balance", "Local balance with source/flux terms", "d/dt(w·x) regressed on flux columns; F-test against dQ/dt = 0.",
                ModuleStatus.EXPERIMENTAL,
                parameters={"weights": {"type": "dict[str,float]", "default": "all ones"}, "flux_variables": {"type": "list[str]"}},
                limitations=["numerical differentiation amplifies noise", "flux columns must be supplied by the user"],
            ),
        ],
        input_schema={"feature_variables": "extensive state columns", "time_variable": "recommended", "configuration.trajectory": "optional"},
        output_claim_types=[ClaimType.CONSERVATION, ClaimType.NULL_RESULT],
        validation_methodology="χ² comparison with measurement noise, relative-variation threshold, drift (source/sink) t-test, F-test for flux terms",
        limitations=["conservation within the sampled period does not imply conservation elsewhere",
                     "collinear states caused by the sampling design look like conservation laws"],
        references=["Noether (1918) Nachr. Ges. Wiss. Göttingen 235"],
        resources=ResourceRequirements(typical_runtime_s=1),
        visualizations=["conserved_quantity_vs_time", "singular_value_spectrum"],
    )

    def _algo_linear_conservation(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, groups, t, _ = _state_frame(request, frame, exclude_extra=[])
        n, p = X.shape
        rel_tol = config_get(request, "rel_tol", 0.05, lo=0.0, hi=0.5)
        alpha = config_get(request, "alpha", 0.01, lo=1e-6, hi=0.5)
        noise, noise_src = resolve_noise(request, ctx, names)
        if len(noise) < p and t is not None:
            est = _estimate_noise(X, groups, names)
            noise = {**est, **noise}
            noise_src = "robust second-difference estimate (assumes smooth signal)" if noise_src == "unknown" else noise_src
        Xc = _center_by_group(X, groups)
        col_sd = Xc.std(axis=0)
        if np.any(col_sd == 0):
            raise InputValidationError("a state variable is constant within trajectories; remove it")
        have_noise = len(noise) == p and all(noise[c] > 0 for c in names)
        scale = np.array([noise[c] for c in names]) if have_noise else col_sd
        dof = n - len(np.unique(groups))
        _, s, vt = np.linalg.svd(Xc / scale, full_matrices=False)
        laws = []
        for i in range(len(s) - 1, -1, -1):
            w = vt[i] / scale  # raw-coordinate weights
            q = Xc @ w
            q_sd = float(q.std())
            rel = q_sd / float(np.sqrt(np.sum((w * col_sd) ** 2)))
            chi2 = float(s[i] ** 2)  # Σ (q / noise_sd_of_q)² with unit-variance whitened noise
            p_chi = float(stats.chi2.sf(chi2, dof)) if have_noise else None
            exact = bool(have_noise and p_chi is not None and p_chi > alpha)
            if not (exact or rel < rel_tol):
                break
            laws.append({"w": w, "rel": rel, "chi2_per_dof": chi2 / dof, "p_chi2": p_chi, "exact": exact, "sd": q_sd})
        sv = (s / np.sqrt(n)).tolist()
        result.metrics.update(singular_values_whitened=sv, noise_sd=noise, noise_source=noise_src, n_conserved=len(laws),
                              whitening="measurement noise" if have_noise else "column SD (noise unknown)")
        result.visualizations.append({"type": "bar", "title": "Singular values of centred states (whitened)", "x": list(range(1, p + 1)),
                                      "y": sv, "x_label": "direction", "y_label": "σ/√n"})
        if not laws:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No linear combination of {', '.join(names)} is conserved (smallest relative SD above {rel_tol})."
            result.claims.append(ScientificClaim(
                statement=f"No linear conservation law among {', '.join(names)} was found.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=["a conservation law would be linear in the states"], limitations=["nonlinear invariants are not tested here"]))
            return
        W = np.array([law["w"] for law in laws])
        basis = rref_basis(W, tol=1e-6 * np.abs(W).max())
        for b_i, wb in enumerate(basis):
            wb = wb / wb[np.argmax(np.abs(wb))] if np.abs(wb).max() > 0 else wb
            wb[np.abs(wb) < 1e-3] = 0.0
            q = X @ wb
            qc = _center_by_group(q[:, None], groups)[:, 0]
            q_sd = float(qc.std())
            rel = q_sd / float(np.sqrt(np.sum((wb * col_sd) ** 2)))
            nsd = float(np.sqrt(np.sum((wb * scale) ** 2))) if have_noise else None
            chi2_dof = float(np.sum(qc**2) / nsd**2 / dof) if nsd else None
            p_chi = float(stats.chi2.sf(chi2_dof * dof, dof)) if chi2_dof is not None else None
            exact = bool(p_chi is not None and p_chi > alpha)
            expr = sp.Add(*[_fmt(c) * sp.Symbol(nm, real=True) for c, nm in zip(wb, names, strict=True) if c != 0])
            drift = None
            if t is not None:
                tc = _center_by_group(t[:, None], groups)[:, 0]
                if np.sum(tc**2) > 0:
                    slope = float(np.sum(tc * qc) / np.sum(tc**2))
                    res = qc - slope * tc
                    se = float(np.sqrt(np.sum(res**2) / max(dof - 1, 1) / np.sum(tc**2)))
                    p_drift = float(2 * stats.t.sf(abs(slope / se), max(dof - 1, 1))) if se > 0 else 0.0
                    drift = {"slope": slope, "se": se, "p_value": p_drift,
                             "change_over_record": float(slope * (np.ptp(t)))}
            vars_in = [nm for c, nm in zip(wb, names, strict=True) if c != 0]
            has_source = bool(drift and drift["p_value"] < alpha and abs(drift["change_over_record"]) > 3 * (nsd or q_sd))
            if exact:
                regime = "exactly conserved within measurement noise"
            elif has_source:
                regime = (f"not conserved: it drifts at {drift['slope']:.3g} per time unit (p = {drift['p_value']:.2g}), "
                          "indicating a net source or sink")
            else:
                why = (f"χ²/dof = {chi2_dof:.2f} exceeds noise" if chi2_dof is not None else "noise level unknown")
                regime = f"approximately conserved (relative SD {rel:.2%}; {why})"
            ev = [Evidence(kind="variance_ratio", description=f"SD of {sp.sstr(expr)} is {rel:.3%} of the SD of its terms",
                           statistic={"relative_sd": rel})]
            contra = []
            if chi2_dof is not None:
                (ev if exact else contra).append(Evidence(kind="noise_comparison", supports=exact,
                                                          description=f"χ²/dof = {chi2_dof:.3g} against propagated noise (p = {p_chi:.3g})",
                                                          statistic={"chi2_per_dof": chi2_dof, "p_value": p_chi}))
            if drift is not None:
                (contra if has_source else ev).append(Evidence(
                    kind="drift_test", supports=not has_source,
                    description=f"pooled linear trend {drift['slope']:.3g} ± {drift['se']:.2g} per time unit (p = {drift['p_value']:.3g})",
                    statistic=drift))
            status = (EpistemicStatus.STATISTICALLY_SUPPORTED if exact else
                      EpistemicStatus.CONTRADICTED if has_source else EpistemicStatus.PROPOSED)
            result.claims.append(ScientificClaim(
                statement=f"{sp.sstr(expr)} is {regime}",
                claim_type=ClaimType.CONSERVATION, epistemic_status=status, variables=vars_in,
                expression=sp.sstr(expr), latex=sp.latex(expr) + r" = \mathrm{const}",
                assumptions=["the quantities are measured with independent noise", "the conserved quantity is linear in the states",
                             "each trajectory is a closed system unless a source is detected"],
                supporting_evidence=ev, contradictory_evidence=contra,
                limitations=["basis of the conserved subspace is not unique when several laws exist",
                             "noise level from second differences can be biased for rough signals"],
                falsification_criteria=["new trajectories where the quantity changes beyond measurement noise"],
                uncertainty=[UncertaintyEstimate(
                    quantity="relative SD of the conserved quantity", kind=UncertaintyKind.MEASUREMENT, value=rel,
                    method="SD of w·x after per-trajectory centring divided by sqrt(Σ w_j² SD_j²)",
                    interpretation="0 = perfectly constant; compare with the noise χ² for exactness")],
                data={"weights": {nm: float(c) for nm, c in zip(names, wb, strict=True)}, "relative_sd": rel,
                      "chi2_per_dof": chi2_dof, "p_chi2": p_chi, "exact_within_noise": exact, "drift": drift,
                      "has_source_or_sink": has_source, "basis_index": b_i},
            ))
            if b_i == 0:
                result.visualizations.append({"type": "line", "title": f"{sp.sstr(expr)} along the data",
                                              "x": (t if t is not None else np.arange(n))[:5000].tolist(), "y": q[:5000].tolist(),
                                              "x_label": request.time_variable or "row", "y_label": sp.sstr(expr)})
        n_ok = sum(c.epistemic_status != EpistemicStatus.CONTRADICTED for c in result.claims)
        result.summary = f"{len(basis)} candidate conservation law(s); {n_ok} conserved (exactly or approximately)."
        if n_ok == 0:
            result.status = RunStatus.INCONCLUSIVE

    def _algo_flux_balance(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        if not request.time_variable:
            raise InputValidationError("flux_balance needs time_variable")
        fluxes = list(request.configuration.get("flux_variables") or [])
        for c in fluxes:
            if c not in frame.columns:
                raise InputValidationError(f"flux column {c!r} not in dataset")
        X, names, groups, t, rows = _state_frame(request, frame, exclude_extra=fluxes)
        weights = request.configuration.get("weights") or {c: 1.0 for c in names}
        if set(weights) - set(names):
            raise InputValidationError(f"weights refer to unknown states {sorted(set(weights) - set(names))}")
        w = np.array([float(weights.get(c, 0.0)) for c in names])
        F = frame[fluxes].apply(pd.to_numeric, errors="coerce").to_numpy(float)[rows] if fluxes else None
        q = X @ w
        dq, Fs, ts = [], [], []
        for g in np.unique(groups):
            m = groups == g
            if m.sum() < 8:
                continue
            dq.append(derivative(q[m], t[m]))
            ts.append(t[m])
            if F is not None:
                Fs.append(F[m])
        if not dq:
            raise InputValidationError("each trajectory needs at least 8 time points")
        y = np.concatenate(dq)
        n = len(y)
        rss0 = float(np.sum(y**2))
        qname = sp.sstr(sp.Add(*[_fmt(c) * sp.Symbol(nm, real=True) for c, nm in zip(w, names, strict=True) if c != 0]))
        result.metrics.update(quantity=qname, mean_dq_dt=float(y.mean()), rms_dq_dt=float(np.sqrt(np.mean(y**2))))
        if F is None:
            se = float(y.std(ddof=1) / np.sqrt(n))
            pv = float(2 * stats.t.sf(abs(y.mean() / se), n - 1)) if se > 0 else 0.0
            result.metrics.update(p_value_nonzero_mean=pv)
            result.warnings.append("no flux_variables given: only tests whether the mean rate of change is zero (autocorrelated derivative samples make this p-value optimistic)")
            closed = pv > 0.05
            result.claims.append(ScientificClaim(
                statement=(f"d/dt({qname}) has mean {y.mean():.3g} (p = {pv:.2g}): " +
                           ("no detectable net source or sink" if closed else "net source/sink detected")),
                claim_type=ClaimType.CONSERVATION, epistemic_status=EpistemicStatus.PROPOSED, variables=names,
                assumptions=["derivative samples are approximately independent"],
                limitations=["Savitzky-Golay derivatives are biased near the ends and for fast dynamics"],
                data={"mean_rate": float(y.mean()), "p_value": pv}))
            return
        Fall = np.concatenate(Fs)
        beta, *_ = np.linalg.lstsq(Fall, y, rcond=None)
        res = y - Fall @ beta
        rss1 = float(np.sum(res**2))
        k = Fall.shape[1]
        sigma2 = rss1 / max(n - k, 1)
        cov = sigma2 * np.linalg.pinv(Fall.T @ Fall)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        fstat = ((rss0 - rss1) / k) / (rss1 / max(n - k, 1)) if rss1 > 0 else float("inf")
        p_f = float(stats.f.sf(fstat, k, max(n - k, 1)))
        r2 = 1 - rss1 / rss0 if rss0 > 0 else float("nan")
        tcrit = float(stats.t.ppf(0.975, max(n - k, 1)))
        result.metrics.update(flux_coefficients={f: float(b) for f, b in zip(fluxes, beta, strict=True)},
                              flux_se={f: float(s_) for f, s_ in zip(fluxes, se, strict=True)}, f_statistic=fstat, p_value=p_f, r2=r2)
        result.visualizations.append({"type": "scatter", "title": f"d/dt({qname}) vs flux model", "x": (Fall @ beta)[:5000].tolist(),
                                      "y": y[:5000].tolist(), "x_label": "Σ u_k F_k", "y_label": f"d/dt({qname})"})
        if p_f > 0.01 or r2 < 0.5:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"The flux terms do not explain d/dt({qname}) (R² = {r2:.2f}, F-test p = {p_f:.2g})."
            result.claims.append(ScientificClaim(
                statement=f"No supported balance law d/dt({qname}) = Σ u·F with fluxes {fluxes}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[*names, *fluxes],
                assumptions=["linear flux model"], limitations=["derivative noise can mask weak fluxes"]))
            return
        rhs = " + ".join(f"({b:.4g})·{f}" for b, f in zip(beta, fluxes, strict=True))
        result.summary = f"Balance law d/dt({qname}) ≈ {rhs} (R² = {r2:.3f})."
        result.claims.append(ScientificClaim(
            statement=f"Local balance: d/dt({qname}) ≈ {rhs}; {qname} is not conserved but changes through the given source/flux terms",
            claim_type=ClaimType.CONSERVATION, epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=[*names, *fluxes],
            assumptions=["linear dependence of the net rate on the flux columns", "smooth, densely sampled trajectories"],
            supporting_evidence=[Evidence(kind="statistical_test", description=f"F-test vs closed system dQ/dt = 0: F = {fstat:.3g}, p = {p_f:.2g}",
                                          statistic={"F": fstat, "p_value": p_f, "r2": r2})],
            limitations=["derivative-based; autocorrelated residuals make standard errors optimistic", "an association, not a mechanism"],
            falsification_criteria=["held-out trajectories where the fitted balance fails"],
            uncertainty=[UncertaintyEstimate(quantity=f"flux coefficient of {f}", kind=UncertaintyKind.PARAMETER, value=float(b),
                                             lower=float(b - tcrit * s_), upper=float(b + tcrit * s_), level=0.95,
                                             method="OLS standard errors (independent residuals assumed)",
                                             interpretation="approximate 95% interval; optimistic under residual autocorrelation")
                         for f, b, s_ in zip(fluxes, beta, se, strict=True)],
            data={"coefficients": {f: float(b) for f, b in zip(fluxes, beta, strict=True)}, "r2": r2},
        ))
