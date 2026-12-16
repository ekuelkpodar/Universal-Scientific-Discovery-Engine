"""Module 18: Mechanism Discovery Engine.

Algorithm
---------
``ode_mechanism_comparison``  Competing mechanistic ODE models from the simulation registry are fitted
    to observed time series and compared.

    * Each candidate names a registry model, which of its state variables are observed in which
      data columns, which parameters (and optionally initial conditions) are free, and optional
      bounds. Unobserved initial states use the model defaults (or ``initial``).
    * Parameters are fitted by multi-start bounded nonlinear least squares *through*
      ``SimulationModel.simulate`` (log-transformed when the bounds are positive), on the first
      ``1 - holdout_fraction`` of the record. Residuals are scaled per observed column. Initial
      values of observed states are fitted too by default (the first observation is noisy).
    * Models are compared by AIC and BIC (Gaussian errors with one variance per observed column;
      parameters + variances counted) and by the normalised RMSE of the forecast of the held-out
      tail (the tail is never used for fitting).
    * Equifinality: when several mechanisms are within ΔAIC ≤ 2.5 of the best (Burnham & Anderson's
      "substantial support" band of 2, plus slack because a useless extra parameter in a nested model
      costs exactly 2) *and* forecast the tail
      about equally well (within ``equifinality_tolerance``), the data cannot discriminate between
      them; this is reported explicitly (status UNRESOLVED) instead of naming a winner.

Assumptions: additive Gaussian observation error, deterministic dynamics, correct mapping from
model states to observed columns. Limitations: local optimisation can miss the global optimum;
a better-fitting mechanism is only supported relative to the candidates offered; no causal
identification beyond the assumed model structures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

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
    USDEError,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.simulation.registry import get_model
from usde.validation.metrics import aic, akaike_weights, bic, gaussian_loglik

REFS = [
    "Burnham K.P. & Anderson D.R. (2002) Model Selection and Multimodel Inference, 2nd ed.",
    "Beven K. (2006) J. Hydrol. 320:18 (equifinality)",
    "Raue A. et al. (2009) Bioinformatics 25:1923 (structural and practical identifiability)",
]


class _Candidate:
    def __init__(self, spec: dict[str, Any], frame_cols: list[str]) -> None:
        if not isinstance(spec, dict) or "model_id" not in spec:
            raise InputValidationError("each candidate needs a 'model_id'")
        self.model = get_model(spec["model_id"])
        if "t_eval" not in self.model.options_doc:
            raise InputValidationError(f"model {spec['model_id']!r} is not an ODE model with t_eval support")
        self.label = str(spec.get("label") or spec["model_id"])
        obs = spec.get("observed") or {}
        if not obs:
            raise InputValidationError(f"candidate {self.label!r} needs 'observed': {{state_variable: column}}")
        for sv, c in obs.items():
            if c not in frame_cols:
                raise InputValidationError(f"column {c!r} (candidate {self.label!r}) not in dataset")
        self.observed: dict[str, str] = {str(k): str(v) for k, v in obs.items()}
        fit = spec.get("fit") or [p for p in self.model.parameters if not self.model.parameters[p].integer]
        unknown = [p for p in fit if p not in self.model.parameters]
        if unknown:
            raise InputValidationError(f"candidate {self.label!r}: unknown parameters {unknown}")
        self.fit_params = list(fit)
        self.fixed = dict(spec.get("fixed") or {})
        self.initial = dict(spec.get("initial") or {})
        if "fit_initial" in spec:
            self.fit_initial = list(spec.get("fit_initial") or [])
        else:  # default: observed states start at a fitted value (the first observation is noisy)
            self.fit_initial = [s for s in self.observed if s in self.model.initial_conditions and s not in self.initial]
        bad = [s for s in self.fit_initial if s not in self.model.initial_conditions]
        if bad:
            raise InputValidationError(f"candidate {self.label!r}: unknown initial states {bad}")
        bounds = spec.get("bounds") or {}
        self.lo, self.hi, self.log = [], [], []
        for p in self.fit_params:
            ps = self.model.parameters[p]
            lo, hi = map(float, bounds.get(p, (ps.min, ps.max)))
            lo, hi = max(lo, ps.min), min(hi, ps.max)
            if not lo < hi:
                raise InputValidationError(f"candidate {self.label!r}: empty bounds for {p}")
            self.lo.append(lo)
            self.hi.append(hi)
            self.log.append(lo > 0)
        self._init_cols = {s: self.observed.get(s) for s in self.fit_initial}
        self._pending_initial_bounds = [bounds.get(s) for s in self.fit_initial]
        self.names = [*self.fit_params, *[f"{s}(0)" for s in self.fit_initial]]

    def set_initial_bounds(self, data: dict[str, np.ndarray]) -> list[float]:
        """Bounds and starting values of fitted initial states from the observed column (log scale if positive)."""
        starts = []
        for s, b in zip(self.fit_initial, self._pending_initial_bounds, strict=True):
            col = self._init_cols.get(s)
            y = data.get(col) if col else None
            if b is not None:
                lo, hi = map(float, b)
            elif y is not None and np.all(y > 0):
                lo, hi = float(y.min()) / 100, float(y.max()) * 10
            elif y is not None:
                rg = float(y.max() - y.min()) or 1.0
                lo, hi = float(y.min()) - rg, float(y.max()) + rg
            else:
                lo, hi = -1e3, 1e3
            if not lo < hi:
                raise InputValidationError(f"candidate {self.label!r}: empty bounds for initial state {s}")
            self.lo.append(lo)
            self.hi.append(hi)
            self.log.append(lo > 0)
            starts.append(float(np.clip(y[0], lo, hi)) if y is not None else 0.5 * (lo + hi))
        return starts

    def to_internal(self, v: np.ndarray) -> np.ndarray:
        return np.array([np.log(x) if lg else x for x, lg in zip(v, self.log, strict=True)])

    def to_external(self, z: np.ndarray) -> np.ndarray:
        return np.array([np.exp(x) if lg else x for x, lg in zip(z, self.log, strict=True)])

    def bounds_internal(self) -> tuple[np.ndarray, np.ndarray]:
        return self.to_internal(np.array(self.lo)), self.to_internal(np.array(self.hi))

    def simulate(self, v: np.ndarray, t_rel: np.ndarray, y0_obs: dict[str, float]) -> pd.DataFrame:
        params = {**self.fixed, **dict(zip(self.fit_params, v[: len(self.fit_params)], strict=True))}
        init = {**{s: y0_obs[c] for s, c in self.observed.items() if s in self.model.initial_conditions}, **self.initial}
        for s, val in zip(self.fit_initial, v[len(self.fit_params):], strict=True):
            init[s] = val
        te = t_rel if t_rel[0] > 0 else t_rel.copy()
        return self.model.simulate(params, init, t_max=float(te[-1]), t_eval=te, rtol=1e-6, atol=1e-9, method="LSODA")


class MechanismDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="mechanism_discovery",
        number=18,
        name="Mechanism Discovery Engine",
        category="causal_and_mechanistic",
        description="Compares competing mechanistic ODE models (simulation registry) fitted to observed time series using AIC/BIC "
                    "and held-out tail forecasts, and reports equifinality when the data cannot discriminate.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["time_series"],
        algorithms=[
            algo("ode_mechanism_comparison", "Mechanistic ODE model comparison",
                 "Least-squares fits through the simulator, AIC/BIC, held-out tail forecast, equifinality detection.",
                 references=REFS,
                 parameters={"candidates": {"type": "list[dict]", "description": "model_id, observed {state: column}, fit, fixed, bounds, "
                                                                                 "initial, fit_initial, label"},
                             "holdout_fraction": {"type": "float", "default": 0.2}, "n_starts": {"type": "int", "default": 4},
                             "equifinality_tolerance": {"type": "float", "default": 0.1},
                             "equifinality_delta_aic": {"type": "float", "default": 2.5}},
                 limitations=["local optimisation with a few random starts", "Gaussian errors with constant variance per column"]),
        ],
        input_schema={"time_variable": "time column (required)", "configuration.candidates": "list of candidate mechanisms"},
        output_claim_types=[ClaimType.MECHANISM, ClaimType.MODEL_SELECTION, ClaimType.NULL_RESULT],
        validation_methodology="information criteria on the training window plus out-of-sample forecast of the held-out tail; "
                               "equifinality check; parameter standard errors from the Jacobian",
        limitations=["support is relative to the offered candidates only", "a well-fitting mechanism is not thereby causally established",
                     "practical non-identifiability is common; see parameter correlations"],
        references=REFS,
        resources=ResourceRequirements(typical_runtime_s=10),
        visualizations=["fits_and_forecast", "model_comparison"],
    )

    def validate_input(self, request, frame) -> None:
        super().validate_input(request, frame)
        if not request.time_variable:
            raise InputValidationError("mechanism discovery needs time_variable")
        cands = request.configuration.get("candidates")
        if not isinstance(cands, list) or len(cands) < 2:
            raise InputValidationError("configuration.candidates must list at least two competing mechanisms")

    def _algo_ode_mechanism_comparison(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cands = [_Candidate(c, list(frame.columns)) for c in request.configuration["candidates"]]
        labels = [c.label for c in cands]
        if len(set(labels)) != len(labels):
            raise InputValidationError("candidate labels must be unique")
        cols = sorted(set(cands[0].observed.values()))
        if any(sorted(set(c.observed.values())) != cols for c in cands):
            raise InputValidationError("all candidates must be fitted to the same observed columns (for comparable likelihoods)")
        tcol = request.time_variable
        df = frame[[tcol, *cols]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(tcol)
        if len(df) < 12:
            raise InputValidationError("need at least 12 complete time points")
        t = df[tcol].to_numpy(float)
        if np.any(np.diff(t) <= 0):
            raise InputValidationError("time values must be strictly increasing")
        Y = df[cols].to_numpy(float)
        t_rel = t - t[0]
        hf = config_get(request, "holdout_fraction", 0.2, lo=0.0, hi=0.5)
        n_tr = len(t) - int(round(hf * len(t))) if hf > 0 else len(t)
        if n_tr < 8:
            raise InputValidationError("training window too short")
        scale = Y[:n_tr].std(axis=0)
        scale[scale == 0] = 1.0
        y0 = dict(zip(cols, Y[0], strict=True))
        n_starts = config_get(request, "n_starts", 4, lo=1, hi=50)
        rng = np.random.default_rng(request.random_seed)
        fits = []
        for ci, c in enumerate(cands):
            init_starts = c.set_initial_bounds({col: Y[:n_tr, cols.index(col)] for col in cols})
            lo, hi = c.bounds_internal()
            col_of = c.observed

            def resid(z, c=c, col_of=col_of):
                try:
                    sim = c.simulate(c.to_external(z), t_rel[:n_tr], y0)
                except (USDEError, ValueError, FloatingPointError):
                    return np.full(n_tr * len(cols), 1e3)
                out = []
                for s, col in col_of.items():
                    j = cols.index(col)
                    out.append((sim[s].to_numpy() - Y[:n_tr, j]) / scale[j])
                r = np.concatenate(out)
                return np.where(np.isfinite(r), r, 1e3)

            best = None
            defaults = np.array([c.model.parameters[p].default for p in c.fit_params] + init_starts)
            for k in range(n_starts):
                ctx.report((ci + k / n_starts) / len(cands), f"fitting {c.label}")
                if k == 0:
                    z0 = np.clip(c.to_internal(np.clip(defaults, c.lo, c.hi)), lo, hi)
                else:
                    z0 = lo + rng.random(len(lo)) * (hi - lo)
                    # keep huge linear ranges reasonable
                    z0 = np.where(np.isfinite(z0), z0, 0.0)
                z0 = np.clip(z0, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
                try:
                    f = least_squares(resid, z0, bounds=(lo, hi), max_nfev=300)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if best is None or f.cost < best.cost:
                    best = f
            if best is None:
                continue
            v = c.to_external(best.x)
            try:
                full = c.simulate(v, t_rel, y0)
            except USDEError:
                continue
            ll, rmse_tail, r2s = 0.0, [], []
            pred_cols = {}
            for s, col in c.observed.items():
                j = cols.index(col)
                pred = full[s].to_numpy()
                pred_cols[col] = pred
                ll += gaussian_loglik(Y[:n_tr, j], pred[:n_tr])
                ss = np.sum((Y[:n_tr, j] - pred[:n_tr]) ** 2)
                r2s.append(1 - ss / max(np.sum((Y[:n_tr, j] - Y[:n_tr, j].mean()) ** 2), 1e-300))
                if n_tr < len(t):
                    rmse_tail.append(np.sqrt(np.mean((Y[n_tr:, j] - pred[n_tr:]) ** 2)) / scale[j])
            k_par = len(c.names) + len(cols)
            J = best.jac
            try:
                cov = np.linalg.inv(J.T @ J) * (2 * best.cost / max(len(best.fun) - len(c.names), 1))
                se = np.sqrt(np.clip(np.diag(cov), 0, None))
                sd = np.sqrt(np.diag(cov))
                corr = cov / np.outer(sd, sd)
            except np.linalg.LinAlgError:
                se, corr = np.full(len(c.names), np.nan), np.full((len(c.names), len(c.names)), np.nan)
            fits.append({"label": c.label, "model_id": c.model.id, "params": dict(zip(c.names, map(float, v), strict=True)),
                         "aic": aic(ll, k_par), "bic": bic(ll, k_par, n_tr * len(cols)), "train_r2": float(np.mean(r2s)),
                         "tail_nrmse": float(np.mean(rmse_tail)) if rmse_tail else None, "se_internal": se.tolist(),
                         "log_scale": c.log, "corr": np.nan_to_num(corr).round(4).tolist(), "pred": pred_cols,
                         "formulation": c.model.formulation, "assumptions": c.model.assumptions})
        if not fits:
            raise InputValidationError("no candidate mechanism could be fitted")
        w = akaike_weights([f["aic"] for f in fits])
        for f, wi in zip(fits, w, strict=True):
            f["akaike_weight"] = wi
        fits.sort(key=lambda f: f["aic"])
        best = fits[0]
        tol = config_get(request, "equifinality_tolerance", 0.1, lo=0.0, hi=10.0)
        d_aic = config_get(request, "equifinality_delta_aic", 2.5, lo=0.0, hi=20.0)
        equi = [f for f in fits if f["aic"] - best["aic"] <= d_aic and (
            f["tail_nrmse"] is None or best["tail_nrmse"] is None or f["tail_nrmse"] <= best["tail_nrmse"] * (1 + tol) + 0.02)]
        result.metrics["models"] = [{k: v for k, v in f.items() if k not in ("pred", "assumptions")} for f in fits]
        result.metrics.update(best=best["label"], equifinal_set=[f["label"] for f in equi], n_train=n_tr, n_holdout=len(t) - n_tr)
        for col in cols:
            result.visualizations.append({"type": "line", "title": f"{col}: data and fitted mechanisms (tail held out after t={t[n_tr - 1]:.4g})",
                                          "x": t.tolist(), "y": df[col].tolist(),
                                          "series": {f["label"]: f["pred"][col].tolist() for f in fits}, "x_label": tcol, "y_label": col})
            break
        result.visualizations.append({"type": "bar", "title": "ΔAIC", "x": [f["label"] for f in fits],
                                      "y": [f["aic"] - best["aic"] for f in fits], "x_label": "mechanism", "y_label": "ΔAIC"})
        if best["train_r2"] < 0.5:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No candidate mechanism fits the data (best training R² = {best['train_r2']:.2f})."
            result.claims.append(ScientificClaim(
                statement="None of the candidate mechanisms describes the observed dynamics.", claim_type=ClaimType.NULL_RESULT,
                epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                assumptions=["the candidate set is the set of hypotheses under consideration"],
                limitations=["the true mechanism may be outside the candidate set"], data={"best_train_r2": best["train_r2"]}))
            return
        ev = [Evidence(kind="model_comparison", description=f"ΔAIC to next: {fits[1]['aic'] - best['aic']:.2f}; Akaike weight {best['akaike_weight']:.3f}",
                       statistic={f["label"]: {"aic": f["aic"], "bic": f["bic"]} for f in fits})]
        if best["tail_nrmse"] is not None:
            ev.append(Evidence(kind="held_out_validation",
                               description=f"held-out tail NRMSE: " + ", ".join(f"{f['label']} {f['tail_nrmse']:.3f}" for f in fits),
                               supports=best["tail_nrmse"] <= min(f["tail_nrmse"] for f in fits) * (1 + tol) + 0.02,
                               statistic={f["label"]: f["tail_nrmse"] for f in fits}))
        unc = []
        for (name, val), s, lg in zip(best["params"].items(), best["se_internal"], best["log_scale"], strict=False):
            if np.isfinite(s):
                lo_, hi_ = (val * np.exp(-1.96 * s), val * np.exp(1.96 * s)) if lg else (val - 1.96 * s, val + 1.96 * s)
                unc.append(UncertaintyEstimate(quantity=name, kind=UncertaintyKind.PARAMETER, value=val, lower=float(lo_), upper=float(hi_),
                                               level=0.95, method="asymptotic least-squares covariance (Jacobian), Wald interval in the fitted scale",
                                               interpretation="conditional on this mechanism being correct"))
        if len(equi) > 1:
            names = [f["label"] for f in equi]
            result.warnings.append(f"equifinality: {', '.join(names)} fit and forecast equally well")
            result.summary = f"Equifinality: the data cannot discriminate between {', '.join(names)} (ΔAIC ≤ {d_aic}, similar tail forecasts)."
            result.claims.append(ScientificClaim(
                statement=f"The observed dynamics are equally consistent with the mechanisms {', '.join(names)}; the data do not discriminate.",
                claim_type=ClaimType.MECHANISM, epistemic_status=EpistemicStatus.UNRESOLVED, variables=cols,
                assumptions=["Gaussian observation errors", "candidate models are correctly specified up to parameters"],
                supporting_evidence=ev, limitations=["more informative data (longer record, other variables, perturbations) are needed"],
                alternatives=names,
                falsification_criteria=["an experiment or longer record where the candidates' predictions diverge"],
                data={"equifinal_set": names, "models": result.metrics["models"]},
            ))
            return
        status = EpistemicStatus.MODEL_SUPPORTED if (best["train_r2"] > 0.9 and (len(ev) < 2 or ev[1].supports)) else EpistemicStatus.PROPOSED
        result.summary = (f"{best['label']} is the best-supported mechanism (Akaike weight {best['akaike_weight']:.3f}, training R² "
                          f"{best['train_r2']:.3f}" + (f", tail NRMSE {best['tail_nrmse']:.3f}" if best["tail_nrmse"] is not None else "") + ").")
        result.claims.append(ScientificClaim(
            statement=f"Among the candidates, the mechanism {best['label']} ({best['model_id']}) best explains and forecasts the data.",
            claim_type=ClaimType.MECHANISM, epistemic_status=status, variables=cols, latex=best["formulation"],
            assumptions=["the true mechanism is among (or close to) the candidates", "Gaussian, independent observation errors",
                         *best["assumptions"]],
            supporting_evidence=ev,
            contradictory_evidence=[] if len(ev) < 2 or ev[1].supports else [ev[1]],
            limitations=["relative support only", "not a causal identification beyond the assumed model structure"],
            alternatives=[f["label"] for f in fits[1:]],
            falsification_criteria=["held-out or future data outside the model's forecast", "a new candidate with lower AIC and better forecast"],
            validity_domain={request.time_variable: [float(t[0]), float(t[-1])]}, uncertainty=unc,
            data={"best": {k: v for k, v in best.items() if k != "pred"}},
        ))
