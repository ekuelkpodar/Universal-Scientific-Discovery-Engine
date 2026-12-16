"""Module 16: Parameter Discovery Engine.

Algorithms
----------
``expression_fit``  Parameters of a user-supplied model y = f(x; θ) given as a safe expression
                    (``configuration['expression']``, e.g. ``"a*exp(b*x)"`` or ``"y = a*exp(b*x)"``).
                    Symbols that are data columns are inputs; all other symbols are parameters.
``ode_fit``         Parameters (and, by default, initial conditions) of an ODE model given as right-hand
                    sides (``configuration['ode'] = {"x": "r*x*(1-x/K)"}``) for state columns observed at
                    the times in ``time_variable``; the model is integrated with ``scipy.integrate.solve_ivp``
                    (RK45 by default; blow-ups and runaway step counts are treated as failed evaluations) and fitted to all states jointly (residuals scaled by each state's SD).

Both use multi-start bounded nonlinear least squares (``scipy.optimize.least_squares``) and report:

* covariance-based standard errors and t intervals (s²(JᵀJ)⁻¹, local linearisation);
* residual-bootstrap percentile intervals (refits on ŷ + resampled residuals);
* a random-walk Metropolis posterior (flat prior within bounds, σ integrated out with the Jeffreys
  prior so the log posterior is −n/2·ln SSR), several over-dispersed chains, acceptance rates and the
  Gelman–Rubin R-hat;
* the parameter correlation matrix;
* identifiability diagnostics: condition number of JᵀJ in relative (log-parameter) units, the sloppiest
  parameter combination, and profile likelihoods over ±50% of each estimate (a profile whose deviance
  stays below χ²₁(0.95) = 3.84 on a side is flagged as flat → practically non-identifiable).

Assumptions and limitations: independent Gaussian errors with constant variance (per state for ODEs);
the model structure is assumed correct, so intervals do not include structural uncertainty; a single
trajectory for ODE fits; multi-start does not guarantee the global optimum.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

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
from usde.expressions.safe import parse_expression

CHI2_95 = float(stats.chi2.ppf(0.95, 1))
_BIG = 1e6


@dataclass
class Problem:
    names: list[str]
    predict: Callable[[np.ndarray], np.ndarray]
    y: np.ndarray
    w: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    x0: np.ndarray
    description: str
    group: np.ndarray | None = None  # observation -> output index (several observed states)

    def residual(self, theta: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        yy = self.y if y is None else y
        with np.errstate(all="ignore"):
            pred = self.predict(theta)
        r = (pred - yy) * self.w
        return np.where(np.isfinite(r), r, _BIG)


def _clip(theta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    return np.clip(theta, lo + 1e-9 * span, hi - 1e-9 * span)


def _lsq(prob: Problem, x0: np.ndarray, y: np.ndarray | None = None, fixed: dict[int, float] | None = None):
    free = [i for i in range(len(x0)) if not fixed or i not in fixed]

    def full(z: np.ndarray) -> np.ndarray:
        th = np.array(x0, float)
        th[free] = z
        for i, v in (fixed or {}).items():
            th[i] = v
        return th

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        r = least_squares(lambda z: prob.residual(full(z), y), _clip(np.asarray(x0, float)[free], prob.lower[free], prob.upper[free]),
                          bounds=(prob.lower[free], prob.upper[free]), x_scale="jac", max_nfev=2000)
    return full(r.x), r


def _starts(prob: Problem, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    out = [prob.x0.copy()]
    for _ in range(n - 1):
        th = prob.x0.copy()
        for i in range(len(th)):
            lo, hi = prob.lower[i], prob.upper[i]
            if np.isfinite(lo) and np.isfinite(hi):
                th[i] = np.exp(rng.uniform(np.log(lo), np.log(hi))) if lo > 0 and hi / lo > 100 else rng.uniform(lo, hi)
            else:
                th[i] = prob.x0[i] * np.exp(rng.normal(0, 1)) if prob.x0[i] != 0 else rng.normal(0, 1)
        out.append(_clip(th, prob.lower, prob.upper))
    return out


def _metropolis(prob: Problem, theta: np.ndarray, cov: np.ndarray, se: np.ndarray, n_chains: int, n_steps: int,
                rng: np.random.Generator, report: Callable[[float], None]) -> dict:
    p = len(theta)

    def logpost(th: np.ndarray) -> float:
        if np.any(th <= prob.lower) or np.any(th >= prob.upper):
            return -np.inf
        ssr = float(np.sum(prob.residual(th) ** 2))
        return -0.5 * len(prob.y) * np.log(max(ssr, 1e-300))

    prop = cov * (2.38**2 / p)
    ok = np.all(np.isfinite(prop)) and np.all(np.linalg.eigvalsh((prop + prop.T) / 2) > 0)
    if not ok:
        prop = np.diag((0.05 * np.abs(theta) + 1e-3) ** 2)
    L = np.linalg.cholesky((prop + prop.T) / 2 + 1e-12 * np.eye(p) * np.max(np.abs(np.diag(prop))))
    chains, acc = [], []
    disp = np.where(np.isfinite(se) & (se > 0), se, 0.05 * np.abs(theta) + 1e-3)
    for c in range(n_chains):
        cur = _clip(theta + (rng.normal(0, 1, p) * 2 * disp if c > 0 else 0), prob.lower, prob.upper)
        lp = logpost(cur)
        tries = 0
        while not np.isfinite(lp) and tries < 20:
            cur = _clip(theta + rng.normal(0, 1, p) * disp, prob.lower, prob.upper)
            lp = logpost(cur)
            tries += 1
        samples = np.empty((n_steps, p))
        a = 0
        for s in range(n_steps):
            prop_th = cur + L @ rng.normal(0, 1, p)
            lp2 = logpost(prop_th)
            if np.log(rng.uniform()) < lp2 - lp:
                cur, lp = prop_th, lp2
                a += 1
            samples[s] = cur
            if s % 200 == 0:
                report((c + s / n_steps) / n_chains)
        chains.append(samples[n_steps // 2:])
        acc.append(a / n_steps)
    C = np.stack(chains)  # (m, n, p)
    m, n_, _ = C.shape
    means = C.mean(axis=1)
    B = n_ * means.var(axis=0, ddof=1) if m > 1 else np.zeros(p)
    W = C.var(axis=1, ddof=1).mean(axis=0)
    with np.errstate(all="ignore"):
        rhat = np.sqrt(((n_ - 1) / n_ * W + B / n_) / W) if m > 1 else np.full(p, np.nan)
    flat = C.reshape(-1, p)
    return {"samples": flat, "acceptance": acc, "rhat": rhat, "median": np.median(flat, axis=0),
            "lower": np.quantile(flat, 0.025, axis=0), "upper": np.quantile(flat, 0.975, axis=0)}


def analyse(prob: Problem, request: DiscoveryRequest, ctx: ExecutionContext, result: DiscoveryResult, *, n_starts: int,
            n_boot: int, n_chains: int, n_steps: int, cond_max: float) -> None:
    rng = np.random.default_rng(request.random_seed)
    p = len(prob.names)
    n = len(prob.y)
    if n <= p + 1:
        raise InputValidationError(f"{n} observations cannot determine {p} parameters")
    best = None
    for i, s in enumerate(_starts(prob, n_starts, rng)):
        ctx.report(0.25 * i / n_starts, "multi-start least squares")
        th, r = _lsq(prob, s)
        if best is None or r.cost < best[1].cost:
            best = (th, r)
    assert best is not None
    theta, r = best
    resid = prob.residual(theta)
    ssr = float(np.sum(resid**2))
    dof = n - p
    s2 = ssr / dof
    J = r.jac
    if J.shape[1] != p:
        J = np.asarray(J)
    JtJ = J.T @ J
    cov = s2 * np.linalg.pinv(JtJ)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tcrit = float(stats.t.ppf(0.975, dof))
    with np.errstate(all="ignore"):
        corr = cov / np.outer(se, se)
    # identifiability in relative units
    scale = np.where(np.abs(theta) > 1e-12, np.abs(theta), 1.0)
    Js = J * scale
    sv = np.linalg.svd(Js, compute_uv=False)
    cond = float((sv[0] / sv[-1]) ** 2) if sv[-1] > 0 else float("inf")
    _, evecs = np.linalg.eigh(Js.T @ Js)
    sloppy = evecs[:, 0]
    # profile likelihood (Gaussian profile deviance n·ln(SSR_i/SSR_min))
    profiles = {}
    for i, name in enumerate(prob.names):
        ctx.report(0.25 + 0.2 * i / p, f"profile {name}")
        grid = []
        for d in (-0.5, -0.25, -0.1, 0.1, 0.25, 0.5):
            v = theta[i] * (1 + d) if theta[i] != 0 else d * max(se[i] if np.isfinite(se[i]) else 1.0, 1e-3) * 10
            if v <= prob.lower[i] or v >= prob.upper[i]:
                continue
            th_i, _ = _lsq(prob, theta, fixed={i: v}) if p > 1 else (np.array([v]), None)
            dev = float(n * np.log(max(np.sum(prob.residual(th_i) ** 2), 1e-300) / max(ssr, 1e-300)))
            grid.append({"value": float(v), "relative_change": d, "deviance": dev})
        lo_side = [g["deviance"] for g in grid if g["relative_change"] < 0]
        hi_side = [g["deviance"] for g in grid if g["relative_change"] > 0]
        flat = bool((lo_side and max(lo_side) < CHI2_95) or (hi_side and max(hi_side) < CHI2_95))
        profiles[name] = {"grid": grid, "flat": flat}
    # residual bootstrap
    ctx.report(0.45, "residual bootstrap")
    yhat = prob.predict(theta)
    raw_res = (prob.y - yhat)
    boots = []
    for b in range(n_boot):
        if b % 10 == 0:
            ctx.report(0.45 + 0.25 * b / max(n_boot, 1), "residual bootstrap")
        ystar = yhat + rng.choice(raw_res, n, replace=True)
        th_b, rb = _lsq(prob, theta, y=ystar)
        if rb.success:
            boots.append(th_b)
    B = np.array(boots) if boots else np.empty((0, p))
    # MCMC
    ctx.report(0.7, "Metropolis sampling")
    mc = _metropolis(prob, theta, cov, se, n_chains, n_steps, rng, lambda f: ctx.report(0.7 + 0.25 * f, "Metropolis sampling"))
    rel_sloppy = np.abs(sloppy)
    non_ident = []
    for i, name in enumerate(prob.names):
        reasons = []
        if profiles[name]["flat"]:
            reasons.append("flat profile likelihood within ±50%")
        if cond > cond_max and rel_sloppy[i] > 0.3:
            reasons.append(f"loads on the sloppy direction (condition number {cond:.2g})")
        if not np.isfinite(se[i]) or (theta[i] != 0 and se[i] / abs(theta[i]) > 10):
            reasons.append("relative standard error > 10")
        if reasons:
            non_ident.append((name, reasons))
    ni_names = [nm for nm, _ in non_ident]
    yv = prob.y
    grp = prob.group if prob.group is not None else np.zeros(n, int)
    centred = yv - np.array([yv[grp == g].mean() for g in range(int(grp.max()) + 1)])[grp]
    r2 = 1.0 - float(np.sum((yv - yhat) ** 2 * prob.w**2)) / float(np.sum(centred**2 * prob.w**2))
    result.metrics.update(
        estimates=dict(zip(prob.names, theta.tolist(), strict=True)), standard_errors=dict(zip(prob.names, se.tolist(), strict=True)),
        correlation=np.nan_to_num(corr).tolist(), parameter_names=prob.names, ssr=ssr, n_observations=n, r2_weighted=r2,
        condition_number_relative=cond, sloppy_direction=dict(zip(prob.names, sloppy.tolist(), strict=True)),
        profiles=profiles, bootstrap_successful=int(len(B)), mcmc_acceptance=mc["acceptance"], mcmc_rhat=dict(zip(prob.names, mc["rhat"].tolist(), strict=True)),
        non_identifiable=[{"parameter": nm, "reasons": rs} for nm, rs in non_ident], identifiable=not non_ident, model=prob.description,
    )
    result.visualizations.append({"type": "heatmap", "title": "Parameter correlation matrix", "z": np.nan_to_num(corr).tolist(),
                                  "x": prob.names, "y": prob.names})
    for name in prob.names[:2]:
        g = profiles[name]["grid"]
        result.visualizations.append({"type": "line", "title": f"Profile likelihood of {name}", "x": [q["value"] for q in g],
                                      "y": [q["deviance"] for q in g], "x_label": name, "y_label": "Δ deviance (3.84 = 95%)"})
    rhat_bad = [nm for nm, rh in zip(prob.names, mc["rhat"], strict=True) if np.isfinite(rh) and rh > 1.1]
    if rhat_bad:
        result.warnings.append(f"MCMC R-hat > 1.1 for {rhat_bad}: posterior not converged (often a symptom of non-identifiability)")
    if non_ident:
        result.warnings.append("non-identifiable parameters: " + "; ".join(f"{nm} ({', '.join(rs)})" for nm, rs in non_ident))
        comb = " ".join(f"{c:+.2f}·ln({nm})" for nm, c in zip(prob.names, sloppy, strict=True) if abs(c) > 0.1)
        result.warnings.append(f"the data constrain combinations orthogonal to the sloppy direction {comb}")
    if r2 < 0.5:
        result.warnings.append(f"poor fit (weighted R² = {r2:.2f}): the model structure may be wrong; intervals are then meaningless")
    for i, name in enumerate(prob.names):
        ident = name not in ni_names
        unc = [UncertaintyEstimate(quantity=name, kind=UncertaintyKind.PARAMETER, value=float(theta[i]), lower=float(theta[i] - tcrit * se[i]),
                                   upper=float(theta[i] + tcrit * se[i]), level=0.95,
                                   method="asymptotic covariance s²(JᵀJ)⁻¹ with t quantile (local linearisation)",
                                   interpretation=("approximate 95% confidence interval assuming the model is correct and errors are Gaussian"
                                                   if ident else "NOT meaningful: the parameter is non-identifiable and the pseudo-inverse "
                                                   "covariance ignores the unconstrained direction"))]
        if len(B) >= 10:
            unc.append(UncertaintyEstimate(quantity=name, kind=UncertaintyKind.SAMPLING, value=float(theta[i]),
                                           lower=float(np.quantile(B[:, i], 0.025)), upper=float(np.quantile(B[:, i], 0.975)), level=0.95,
                                           method=f"residual bootstrap, {len(B)} refits, percentile interval",
                                           interpretation="sampling variability under exchangeable residuals"))
        unc.append(UncertaintyEstimate(quantity=name, kind=UncertaintyKind.EPISTEMIC, value=float(mc["median"][i]),
                                       lower=float(mc["lower"][i]), upper=float(mc["upper"][i]), level=0.95,
                                       method=f"random-walk Metropolis, {n_chains} chains × {n_steps} steps (half burn-in), flat prior within bounds",
                                       interpretation=f"posterior 95% credible interval; R-hat = {mc['rhat'][i]:.3f}",
                                       details={"rhat": float(mc["rhat"][i]), "acceptance": mc["acceptance"]}))
        ev = [Evidence(kind="profile_likelihood", supports=not profiles[name]["flat"],
                       description=("profile deviance exceeds 3.84 within ±50% on both sides" if not profiles[name]["flat"]
                                    else "profile likelihood flat within ±50% on at least one side"),
                       statistic={"grid": profiles[name]["grid"]})]
        status = (EpistemicStatus.UNRESOLVED if not ident else
                  EpistemicStatus.MODEL_SUPPORTED if r2 >= 0.9 and not rhat_bad else EpistemicStatus.PROPOSED)
        stmt = (f"{name} = {theta[i]:.5g} (95% CI [{theta[i] - tcrit * se[i]:.4g}, {theta[i] + tcrit * se[i]:.4g}]) in {prob.description}"
                if ident else f"{name} is not identifiable from these data in {prob.description} (best fit {theta[i]:.4g})")
        result.claims.append(ScientificClaim(
            statement=stmt, claim_type=ClaimType.PARAMETER, epistemic_status=status, variables=[name],
            assumptions=["the model structure is correct", "independent Gaussian errors with constant variance",
                         "the global optimum was found by multi-start least squares"],
            supporting_evidence=[e for e in ev if e.supports], contradictory_evidence=[e for e in ev if not e.supports],
            limitations=["intervals ignore model-structure uncertainty", "correlated parameters: see the correlation matrix"],
            falsification_criteria=["independent data giving an estimate outside the interval", "systematic residual structure"],
            uncertainty=unc,
            data={"estimate": float(theta[i]), "se": float(se[i]), "identifiable": ident, "profile_flat": profiles[name]["flat"],
                  "rhat": float(mc["rhat"][i])},
        ))
    if len(ni_names) == p:
        result.status = RunStatus.INCONCLUSIVE
        result.summary = f"No parameter of {prob.description} is identifiable from these data (condition number {cond:.2g})."
    else:
        result.summary = (f"Fitted {prob.description}: " + ", ".join(f"{nm} = {v:.4g}" for nm, v in zip(prob.names, theta, strict=True))
                          + (f"; non-identifiable: {ni_names}" if ni_names else "") + f" (weighted R² = {r2:.3f}).")


def _bounds_init(request: DiscoveryRequest, names: list[str], defaults: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    init = request.configuration.get("initial") or {}
    bnds = request.configuration.get("bounds") or {}
    for k in [*init, *bnds]:
        if k not in names:
            raise InputValidationError(f"initial/bounds name {k!r} is not a parameter; parameters: {names}")
    lo = np.full(len(names), -np.inf)
    hi = np.full(len(names), np.inf)
    x0 = np.array([float(init.get(nm, defaults.get(nm, 1.0))) for nm in names])
    for i, nm in enumerate(names):
        if nm in bnds:
            b = bnds[nm]
            try:
                lo[i] = -np.inf if b[0] is None else float(b[0])
                hi[i] = np.inf if b[1] is None else float(b[1])
            except (TypeError, ValueError, IndexError):
                raise InputValidationError(f"bounds for {nm!r} must be [low, high]") from None
            if lo[i] >= hi[i]:
                raise InputValidationError(f"bounds for {nm!r}: low must be < high")
    for i in range(len(x0)):
        if x0[i] <= lo[i] or x0[i] >= hi[i]:
            x0[i] = (lo[i] + hi[i]) / 2 if np.isfinite(lo[i]) and np.isfinite(hi[i]) else lo[i] + 1.0 if np.isfinite(lo[i]) else hi[i] - 1.0
    return x0, lo, hi


class ParameterDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="parameter_discovery",
        number=16,
        name="Parameter Discovery Engine",
        category="mathematical_and_physical_law",
        description="Estimates parameters of user-specified algebraic or ODE models with frequentist, bootstrap and Bayesian uncertainty and identifiability diagnostics.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("expression_fit", "Nonlinear least squares for y = f(x; θ)",
                 "Multi-start bounded least squares, covariance/bootstrap/MCMC intervals, profile likelihood identifiability.",
                 references=["Bates & Watts (1988) Nonlinear Regression Analysis and Its Applications",
                             "Raue et al. (2009) Bioinformatics 25:1923 (profile-likelihood identifiability)",
                             "Gelman & Rubin (1992) Stat. Sci. 7:457"],
                 parameters={"expression": {"type": "str", "required": True}, "initial": {"type": "dict[str,float]"},
                             "bounds": {"type": "dict[str,[lo,hi]]"}, "n_starts": {"type": "int", "default": 10},
                             "n_boot": {"type": "int", "default": 100}, "mcmc_chains": {"type": "int", "default": 4},
                             "mcmc_steps": {"type": "int", "default": 2000}, "cond_max": {"type": "float", "default": 1e8}},
                 limitations=["Gaussian, homoscedastic errors assumed", "model structure taken as given"]),
            algo("ode_fit", "ODE parameter estimation",
                 "solve_ivp (RK45 by default) + least squares on observed states, initial conditions estimated, same diagnostics as expression_fit.",
                 references=["Raue et al. (2009) Bioinformatics 25:1923", "Gutenkunst et al. (2007) PLoS Comput. Biol. 3:e189"],
                 parameters={"ode": {"type": "dict[str,str]", "required": True}, "fit_initial": {"type": "bool", "default": True},
                             "initial": {"type": "dict[str,float]"}, "bounds": {"type": "dict[str,[lo,hi]]"},
                             "n_starts": {"type": "int", "default": 6}, "n_boot": {"type": "int", "default": 30},
                             "mcmc_steps": {"type": "int", "default": 600},
                             "solver": {"type": "str", "default": "RK45", "description": "solve_ivp method (Radau/BDF/LSODA for stiff systems)"}},
                 limitations=["single trajectory", "all states in the ODE must be observed", "stiff or chaotic systems may fail to fit"]),
        ],
        input_schema={"expression_fit": "configuration.expression; target_variables=[y] unless the expression has 'y = ...'",
                      "ode_fit": "configuration.ode {state: rhs}; time_variable; state columns"},
        output_claim_types=[ClaimType.PARAMETER],
        validation_methodology="profile likelihood, condition number of the Fisher information, bootstrap vs asymptotic vs posterior intervals, MCMC R-hat",
        limitations=["parameter values are conditional on the assumed model", "non-identifiable parameters are reported but not interpreted"],
        references=["Raue et al. (2009) Bioinformatics 25:1923"],
        resources=ResourceRequirements(typical_runtime_s=10),
        visualizations=["correlation_heatmap", "profile_likelihood"],
    )

    def _common(self, request) -> dict:
        return {"cond_max": config_get(request, "cond_max", 1e8, lo=10.0, hi=1e16),
                "n_chains": config_get(request, "mcmc_chains", 4, lo=2, hi=16)}

    def _algo_expression_fit(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        text = request.configuration.get("expression")
        if not isinstance(text, str) or not text.strip():
            raise InputValidationError("configuration['expression'] is required, e.g. 'a*exp(b*x)'")
        cols = [str(c) for c in frame.columns]
        target = request.target_variables[0] if request.target_variables else None
        if "=" in text:
            lhs, _, text = text.partition("=")
            lhs = lhs.strip()
            if lhs not in cols:
                raise InputValidationError(f"left-hand side {lhs!r} must be a data column")
            target = lhs
        if target is None:
            raise InputValidationError("give target_variables=[y] or write the expression as 'y = f(x)'")
        expr = parse_expression(text, cols)
        syms = sorted(expr.free_symbols, key=str)
        data_vars = [str(s) for s in syms if str(s) in cols]
        params = [str(s) for s in syms if str(s) not in cols]
        if target in data_vars:
            raise InputValidationError("the target cannot appear on the right-hand side")
        if not params:
            raise InputValidationError("the expression has no free parameters (all symbols are data columns)")
        M, _ = numeric_matrix(frame, [*data_vars, target], min_rows=len(params) + 2)
        Xd, y = M[:, :-1], M[:, -1]
        f = sp.lambdify([sp.Symbol(v, real=True) for v in [*data_vars, *params]], expr, "numpy")

        def predict(th: np.ndarray) -> np.ndarray:
            return np.asarray(f(*[Xd[:, j] for j in range(Xd.shape[1])], *th), float) * np.ones(len(y))

        x0, lo, hi = _bounds_init(request, params, {})
        prob = Problem(params, predict, y, np.ones(len(y)), lo, hi, x0, f"{target} = {sp.sstr(expr)}")
        analyse(prob, request, ctx, result, n_starts=config_get(request, "n_starts", 10, lo=1, hi=100),
                n_boot=config_get(request, "n_boot", 100, lo=0, hi=5000), n_steps=config_get(request, "mcmc_steps", 2000, lo=100, hi=100000),
                **self._common(request))
        result.metrics["input_variables"] = data_vars

    def _algo_ode_fit(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        ode = request.configuration.get("ode")
        if not isinstance(ode, dict) or not ode:
            raise InputValidationError("configuration['ode'] must map state columns to right-hand sides, e.g. {'x': 'r*x*(1-x/K)'}")
        tname = request.time_variable
        if not tname:
            raise InputValidationError("ode_fit needs time_variable")
        states = [str(s) for s in ode]
        for s in states:
            if s not in frame.columns:
                raise InputValidationError(f"state {s!r} is not a column; every state in the ODE must be observed")
        rhs = [parse_expression(str(ode[s]), [*states, tname]) for s in states]
        params = sorted({str(z) for e in rhs for z in e.free_symbols} - set(states) - {tname})
        if not params:
            raise InputValidationError("the ODE has no free parameters")
        M, _ = numeric_matrix(frame, [tname, *states], min_rows=len(params) + 3)
        M = M[np.argsort(M[:, 0], kind="stable")]
        t, Y = M[:, 0], M[:, 1:]
        ut, inv = np.unique(t, return_inverse=True)
        fit_ic = bool(request.configuration.get("fit_initial", True))
        ic_names = [f"{s}_0" for s in states] if fit_ic else []
        clash = set(ic_names) & set(params)
        if clash:
            raise InputValidationError(f"parameter names {sorted(clash)} clash with initial-condition names")
        y0_obs = np.array([Y[t == ut[0], j].mean() for j in range(len(states))])
        fr = sp.lambdify([sp.Symbol(tname, real=True), *[sp.Symbol(s, real=True) for s in states], *[sp.Symbol(p_, real=True) for p_ in params]],
                         rhs, "numpy")
        n_p = len(params)
        scale = Y.std(axis=0)
        scale[scale == 0] = 1.0

        method = request.configuration.get("solver", "RK45")
        if method not in ("RK45", "DOP853", "Radau", "BDF", "LSODA"):
            raise InputValidationError("solver must be RK45, DOP853, Radau, BDF or LSODA")
        limit = 1e3 * (float(np.abs(Y).max()) + 1.0)
        max_evals = 20000

        class _TooMuchWork(Exception):
            pass

        def blow_up(tt: float, yy: np.ndarray) -> float:
            return limit - float(np.max(np.abs(yy)))

        blow_up.terminal = True  # type: ignore[attr-defined]

        def predict(th: np.ndarray) -> np.ndarray:
            pv = th[:n_p]
            y0 = th[n_p:] if fit_ic else y0_obs
            count = [0]

            def rhs_fn(tt: float, yy: np.ndarray) -> np.ndarray:
                count[0] += 1
                if count[0] > max_evals:
                    raise _TooMuchWork
                return np.asarray(fr(tt, *yy, *pv), float)

            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    sol = solve_ivp(rhs_fn, (ut[0], ut[-1]), y0, t_eval=ut, method=method, rtol=1e-6, atol=1e-9, events=blow_up)
            except (_TooMuchWork, ValueError, ZeroDivisionError, OverflowError, np.linalg.LinAlgError):
                return np.full(Y.size, np.nan)
            if sol.status != 0 or sol.y.shape[1] != len(ut):
                return np.full(Y.size, np.nan)
            return sol.y.T[inv].ravel()

        x0p, lo_p, hi_p = _bounds_init(request, [*params, *ic_names], {nm: float(v) for nm, v in zip(ic_names, y0_obs, strict=True)})
        w = np.tile(1.0 / scale, len(t))
        prob = Problem([*params, *ic_names], predict, Y.ravel(), w, lo_p, hi_p, x0p,
                       "ODE " + "; ".join(f"d{s}/d{tname} = {sp.sstr(e)}" for s, e in zip(states, rhs, strict=True)),
                       group=np.tile(np.arange(len(states)), len(t)))
        analyse(prob, request, ctx, result, n_starts=config_get(request, "n_starts", 6, lo=1, hi=100),
                n_boot=config_get(request, "n_boot", 30, lo=0, hi=2000), n_steps=config_get(request, "mcmc_steps", 600, lo=100, hi=50000),
                **self._common(request))
        th = np.array(list(result.metrics["estimates"].values()))
        fitted = predict(th).reshape(len(t), len(states))
        result.visualizations.append({"type": "line", "title": f"Observed vs fitted {states[0]}", "x": t[:5000].tolist(),
                                      "y": Y[:5000, 0].tolist(), "y_model": fitted[:5000, 0].tolist(), "x_label": tname, "y_label": states[0]})
