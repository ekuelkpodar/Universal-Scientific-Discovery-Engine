"""Module 26: Emergence Discovery Engine.

Quantifies collective (macro-level) order that is not present in the components and tests it
against null models in which the components are made independent.

Algorithms
----------
``kuramoto_synchrony``     Phase-synchrony order parameter r(t) = |mean_j exp(i θ_j(t))| over phase
                           columns. Null: each oscillator's phase series is rotated by an independent
                           uniform random offset (destroys cross-oscillator alignment, keeps each
                           oscillator's own dynamics); r̄ must exceed the null 95th percentile.
``polarisation``           Velocity alignment φ(t) = |Σ v_i/|v_i|| / N for agent data (long format:
                           time, agent, vx, vy). Null: each agent's heading series is rotated by an
                           independent uniform random angle.
``macro_predictability``   Does a macro variable predict its own future as well as the full micro
                           state does? Ridge-regularised linear one-step prediction R² (temporal hold-out)
                           of the macro variable from (a) its own past and (b) all micro variables.
                           A macro variable that is (nearly) self-sufficient is a candidate emergent
                           description (informational closure; cf. Rosas et al. 2020).
``multi_information``      Total correlation TC = Σ H(X_i) − H(X) under a Gaussian approximation
                           (−½ log det of the correlation matrix) with a column-wise permutation null.

Epistemic ceiling: emergence claims are at most OBSERVED (order parameter above an independence
null) or MODEL_SUPPORTED (predictive closure). They describe statistical/collective structure,
never a causal "downward" mechanism.
"""

from __future__ import annotations

import numpy as np

from usde.core.contracts import (
    ClaimType,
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
from usde.validation.metrics import r2

REFS = [
    "Kuramoto Y. (1984) Chemical Oscillations, Waves, and Turbulence",
    "Vicsek T. et al. (1995) Phys. Rev. Lett. 75:1226",
    "Rosas F.E. et al. (2020) PLoS Comput. Biol. 16:e1008289",
    "Watanabe S. (1960) IBM J. Res. Dev. 4:66",
    "Tononi G., Sporns O. & Edelman G.M. (1994) PNAS 91:5033",
]

_LIMITS = ["an order parameter above an independence null shows collective organisation, not its mechanism",
           "finite-size fluctuations scale as 1/sqrt(N)"]


def _order(phases: np.ndarray) -> np.ndarray:
    return np.abs(np.exp(1j * phases).mean(axis=1))


def _rotation_null(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each unit's angle series rotated by an independent uniform offset: keeps every unit's own
    dynamics, destroys cross-unit alignment (valid under rotational symmetry of the units)."""
    return arr + rng.uniform(0, 2 * np.pi, arr.shape[1])[None, :]


def _ridge_fit_predict(Xtr, ytr, Xte, lam: float = 1e-3):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return B @ w + ym


class EmergenceDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="emergence_discovery",
        number=26,
        name="Emergence Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Detects collective order (synchrony, alignment, multi-information) and macro-level predictive closure, "
                    "always against independence null models.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series", "agent_based", "multivariate"],
        algorithms=[
            algo("kuramoto_synchrony", "Phase synchrony order parameter", "Kuramoto r(t) with an independent-rotation null.",
                 references=[REFS[0]], parameters={"phase_columns": {"type": "list[str]", "default": "columns starting with 'theta'"},
                                                   "n_null": {"type": "int", "default": 99}}),
            algo("polarisation", "Velocity polarisation", "Vicsek polarisation φ(t) with a per-agent random-rotation null.",
                 references=[REFS[1]], parameters={"agent_column": {"default": "agent"}, "vx": {"default": "vx"}, "vy": {"default": "vy"},
                                                   "n_null": {"type": "int", "default": 99}}),
            algo("macro_predictability", "Macro-variable predictive closure",
                 "Linear one-step prediction R² of a macro variable from itself vs from all micro variables (temporal hold-out).",
                 references=[REFS[2]], parameters={"lags": {"type": "int", "default": 1}, "tolerance": {"type": "float", "default": 0.05}},
                 limitations=["linear predictors only", "needs micro variables in feature_variables"]),
            algo("multi_information", "Multi-information (total correlation)",
                 "Gaussian total correlation with a column-permutation null.",
                 references=[REFS[3], REFS[4]], parameters={"n_null": {"type": "int", "default": 199}},
                 limitations=["Gaussian approximation misses nonlinear dependence", "pairwise and higher-order dependence are not separated"]),
        ],
        input_schema={"feature_variables": "micro variables / phase columns", "target_variables": "macro variable (macro_predictability)",
                      "time_variable": "time column (optional; long format for polarisation)"},
        output_claim_types=[ClaimType.EMERGENCE, ClaimType.NULL_RESULT],
        validation_methodology="independence null models (independent random rotations, permutations); temporal hold-out for predictive closure",
        limitations=["emergence is reported descriptively (OBSERVED / MODEL_SUPPORTED); no causal claim about macro-to-micro influence",
                     "null models preserve marginal dynamics but not every confound (e.g. common external drive)"],
        references=REFS,
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["order_parameter", "null_distribution"],
    )

    # ------------------------------------------------------------------ helpers
    def _null_claim(self, result, statement, data):
        result.status = RunStatus.INCONCLUSIVE
        result.claims.append(ScientificClaim(
            statement=statement, claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
            assumptions=["the null model represents independent components"],
            limitations=["weak or transient collective order can be missed"], data=data))

    def _order_claim(self, result, name, observed, null, variables, extra, n_units):
        q95 = float(np.quantile(null, 0.95))
        p = float((1 + np.sum(null >= observed)) / (len(null) + 1))
        result.metrics.update({f"{name}_mean": observed, f"{name}_null_q95": q95, "p_value": p, "n_units": n_units,
                               "finite_size_baseline": 1 / np.sqrt(n_units)})
        result.visualizations.append({"type": "bar", "title": f"{name}: observed vs null", "x": ["observed", "null mean", "null q95"],
                                      "y": [observed, float(null.mean()), q95], "x_label": "", "y_label": name})
        if observed <= q95 or observed < 2 / np.sqrt(n_units):
            result.summary = f"Mean {name} {observed:.3f} is not above the independence null (q95 {q95:.3f})."
            self._null_claim(result, f"No collective {name} beyond independent units was detected.", {"observed": observed, "null_q95": q95})
            return
        result.summary = f"Collective order: mean {name} = {observed:.3f} vs independence null q95 = {q95:.3f} (p = {p:.3f})."
        result.claims.append(ScientificClaim(
            statement=f"The {n_units} units show collective {name} (mean {observed:.3f}) well above independent units "
                      f"(null 95% quantile {q95:.3f}).",
            claim_type=ClaimType.EMERGENCE, epistemic_status=EpistemicStatus.OBSERVED, variables=variables,
            assumptions=["the rotation null keeps each unit's own dynamics and removes cross-unit alignment (rotational symmetry)", "stationary observation window"],
            supporting_evidence=[Evidence(kind="null_model", description=f"{len(null)} independent-rotation surrogates, rank p = {p:.3f}",
                                          statistic={"p_value": p, "null_q95": q95, "observed": observed})],
            limitations=_LIMITS, alternatives=["common external forcing aligning the units"],
            falsification_criteria=["order parameter falls to the 1/sqrt(N) baseline in replicate observations"],
            uncertainty=[UncertaintyEstimate(quantity=f"time-averaged {name}", kind=UncertaintyKind.SAMPLING, value=observed,
                                             lower=extra.get("lower"), upper=extra.get("upper"), level=0.95,
                                             method="moving-block bootstrap of the order-parameter time series (block = 10% of length)",
                                             interpretation="sampling variability of the time average; not a model parameter")],
            data={"order_parameter": name, "mean": observed, "null_q95": q95, **extra},
        ))

    @staticmethod
    def _block_ci(series: np.ndarray, seed: int) -> dict[str, float]:
        from usde.uncertainty.bootstrap import bootstrap_ci

        n = len(series)
        ci = bootstrap_ci(lambda idx: float(series[idx].mean()), n, n_boot=200, seed=seed, block=max(2, n // 10))
        return {"lower": float(ci["lower"]), "upper": float(ci["upper"])}

    # ------------------------------------------------------------------ algorithms
    def _algo_kuramoto_synchrony(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cols = request.configuration.get("phase_columns") or request.feature_variables or [
            c for c in frame.columns if str(c).startswith("theta")]
        if len(cols) < 2:
            raise InputValidationError("need at least two phase columns (feature_variables or names starting with 'theta')")
        th, cols = numeric_matrix(frame.sort_values(request.time_variable) if request.time_variable else frame, cols, min_rows=20)
        discard = config_get(request, "discard_fraction", 0.2, lo=0.0, hi=0.9)
        th = th[int(discard * len(th)):]
        r = _order(th)
        rng = np.random.default_rng(request.random_seed)
        n_null = config_get(request, "n_null", 99, lo=19, hi=2000)
        null = np.array([_order(_rotation_null(th, rng)).mean() for _ in range(n_null)])
        t = np.arange(len(r))
        result.visualizations.append({"type": "line", "title": "Kuramoto order parameter r(t)", "x": t.tolist()[:5000],
                                      "y": r.tolist()[:5000], "x_label": "sample", "y_label": "r"})
        self._order_claim(result, "phase synchrony r", float(r.mean()), null, cols, self._block_ci(r, request.random_seed), th.shape[1])

    def _algo_polarisation(self, request, frame, ctx, result) -> None:
        c = request.configuration
        agent, vx, vy = c.get("agent_column", "agent"), c.get("vx", "vx"), c.get("vy", "vy")
        tcol = request.time_variable or "t"
        for col in (agent, vx, vy, tcol):
            if col not in frame.columns:
                raise InputValidationError(f"polarisation needs long-format columns time, agent, vx, vy; missing {col!r}")
        wide_x = frame.pivot_table(index=tcol, columns=agent, values=vx)
        wide_y = frame.pivot_table(index=tcol, columns=agent, values=vy)
        if wide_x.isna().any().any():
            raise InputValidationError("every agent must be observed at every time")
        ang = np.arctan2(wide_y.to_numpy(float), wide_x.to_numpy(float))
        if ang.shape[0] < 10 or ang.shape[1] < 2:
            raise InputValidationError("need at least 10 time points and 2 agents")
        discard = config_get(request, "discard_fraction", 0.2, lo=0.0, hi=0.9)
        ang = ang[int(discard * len(ang)):]
        phi = _order(ang)
        rng = np.random.default_rng(request.random_seed)
        n_null = config_get(request, "n_null", 99, lo=19, hi=2000)
        null = np.array([_order(_rotation_null(ang, rng)).mean() for _ in range(n_null)])
        result.visualizations.append({"type": "line", "title": "Polarisation φ(t)", "x": list(range(len(phi)))[:5000],
                                      "y": phi.tolist()[:5000], "x_label": "time index", "y_label": "φ"})
        self._order_claim(result, "polarisation φ", float(phi.mean()), null, [vx, vy], self._block_ci(phi, request.random_seed),
                          ang.shape[1])

    def _algo_macro_predictability(self, request, frame, ctx, result) -> None:
        if len(request.target_variables) != 1 or not request.feature_variables:
            raise InputValidationError("macro_predictability needs one macro target variable and micro feature_variables")
        macro = request.target_variables[0]
        micro = [f for f in request.feature_variables if f != macro]
        df = frame.sort_values(request.time_variable) if request.time_variable else frame
        M, _ = numeric_matrix(df, [macro, *micro], min_rows=40)
        lags = config_get(request, "lags", 1, lo=1, hi=10)
        y = M[lags:, 0]
        X_macro = np.column_stack([M[lags - k - 1: len(M) - k - 1, 0] for k in range(lags)])
        X_micro = np.column_stack([M[lags - k - 1: len(M) - k - 1, 1:] for k in range(lags)])
        n = len(y)
        cut = int(0.7 * n)
        pm = _ridge_fit_predict(X_macro[:cut], y[:cut], X_macro[cut:])
        pu = _ridge_fit_predict(X_micro[:cut], y[:cut], X_micro[cut:])
        pb = _ridge_fit_predict(np.column_stack([X_macro, X_micro])[:cut], y[:cut], np.column_stack([X_macro, X_micro])[cut:])
        r_macro, r_micro, r_both = r2(y[cut:], pm), r2(y[cut:], pu), r2(y[cut:], pb)
        tol = config_get(request, "tolerance", 0.05, lo=0.0, hi=1.0)
        result.metrics.update(r2_macro_self=r_macro, r2_micro=r_micro, r2_macro_plus_micro=r_both, n_micro=len(micro),
                              gain_from_micro=r_both - r_macro)
        result.visualizations.append({"type": "bar", "title": "Held-out one-step R² of the macro variable",
                                      "x": ["macro past", "micro past", "both"], "y": [r_macro, r_micro, r_both],
                                      "x_label": "predictors", "y_label": "R²"})
        if not np.isfinite(r_macro) or r_macro < 0.5 or (r_both - r_macro) > tol:
            result.summary = (f"Macro variable is not self-sufficient: R² own past {r_macro:.3f}, with micro {r_both:.3f}.")
            self._null_claim(result, f"{macro} does not show predictive closure with respect to the micro variables.",
                             result.metrics.copy())
            return
        result.summary = (f"{macro} predicts its own future (R² = {r_macro:.3f}) about as well as with all {len(micro)} micro "
                          f"variables added (R² = {r_both:.3f}).")
        result.claims.append(ScientificClaim(
            statement=f"{macro} behaves as a self-contained macro-level description: adding {len(micro)} micro variables improves "
                      f"held-out one-step prediction by only {r_both - r_macro:.3f} R².",
            claim_type=ClaimType.EMERGENCE, epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=[macro, *micro],
            assumptions=["linear one-step predictors are adequate", "temporal hold-out comes from the same regime"],
            supporting_evidence=[Evidence(kind="held_out_validation",
                                          description=f"R² macro-only {r_macro:.3f}, micro-only {r_micro:.3f}, both {r_both:.3f}",
                                          statistic=result.metrics.copy())],
            limitations=["predictive closure under linear models; nonlinear micro information could still help",
                         "not a claim of downward causation"],
            alternatives=["the macro variable is a slow mode that dominates all micro variables (trivial closure)"],
            falsification_criteria=["nonlinear micro-level predictors substantially beat the macro-only model on new data"],
            data=result.metrics.copy(),
        ))

    def _algo_multi_information(self, request, frame, ctx, result) -> None:
        cols = request.feature_variables or None
        X, names = numeric_matrix(frame, cols, min_rows=30)
        if X.shape[1] < 2:
            raise InputValidationError("multi-information needs at least two variables")
        if np.any(X.std(0) == 0):
            raise InputValidationError("constant columns are not allowed")

        def tc(A):
            C = np.corrcoef(A, rowvar=False)
            sign, logdet = np.linalg.slogdet(C + 1e-10 * np.eye(len(C)))
            return float(-0.5 * logdet)

        obs = tc(X)
        rng = np.random.default_rng(request.random_seed)
        n_null = config_get(request, "n_null", 199, lo=19, hi=5000)
        null = []
        for k in range(n_null):
            if k % 50 == 0:
                ctx.report(k / n_null, "permutation null")
            null.append(tc(np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])))
        null = np.asarray(null)
        p = float((1 + np.sum(null >= obs)) / (n_null + 1))
        result.metrics.update(total_correlation_nats=obs, null_mean=float(null.mean()), null_q95=float(np.quantile(null, 0.95)),
                              p_value=p, n_variables=X.shape[1], n_samples=X.shape[0])
        if p > 0.05:
            result.summary = f"Total correlation {obs:.4f} nats is compatible with independent variables (p = {p:.3f})."
            self._null_claim(result, "No collective dependence beyond independent variables was detected.", result.metrics.copy())
            return
        result.summary = f"Total correlation {obs:.3f} nats among {X.shape[1]} variables (permutation p = {p:.3f})."
        result.claims.append(ScientificClaim(
            statement=f"The {X.shape[1]} variables share {obs:.3f} nats of multi-information (total correlation), far above independence.",
            claim_type=ClaimType.EMERGENCE, epistemic_status=EpistemicStatus.OBSERVED, variables=names,
            assumptions=["Gaussian approximation of the joint distribution", "exchangeable (i.i.d.) samples for the permutation null"],
            supporting_evidence=[Evidence(kind="permutation_test", description=f"{n_null} column-wise permutations, p = {p:.3f}",
                                          statistic={"p_value": p})],
            limitations=["total correlation includes pairwise correlations; it does not by itself show synergistic (higher-order) structure",
                         "autocorrelated samples make the permutation p-value optimistic"],
            falsification_criteria=["total correlation compatible with the null on independent data"],
            data=result.metrics.copy(),
        ))
