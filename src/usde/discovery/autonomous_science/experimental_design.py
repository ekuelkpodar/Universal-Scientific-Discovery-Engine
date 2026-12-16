"""Module 35: Experimental Design Engine.

Proposes *where to measure next*. Designs are proposals only: they are never executed by USDE.
Interventions on real-world infrastructure, healthcare or physical experiments require explicit
human approval (``requires_human_approval``) before anyone acts on them.

``space_filling``   Latin hypercube (scipy.stats.qmc, optimised) or scrambled Sobol designs inside
                    the bounds given in configuration (or the observed range of the data).
``factorial``       Full / fractional two-level factorial with centre points.
``d_optimal``       Greedy Fedorov-style exchange on a candidate grid maximising log det(XᵀX) for a
                    linear or quadratic model.
``active_learning`` Gaussian-process surrogate fitted to the dataset; proposes points with maximal
                    posterior SD (uncertainty sampling) or expected improvement, with a batch
                    "kriging believer" heuristic. Reports the expected variance reduction.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import norm, qmc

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
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix


def _bounds(request: DiscoveryRequest, frame) -> tuple[list[str], np.ndarray]:
    cfg = request.configuration.get("bounds")
    if cfg:
        if not isinstance(cfg, dict) or not cfg:
            raise InputValidationError("configuration.bounds must map factor -> [low, high]")
        names = list(cfg)
        b = np.array([[float(cfg[k][0]), float(cfg[k][1])] for k in names])
    else:
        names = request.feature_variables or [c for c in frame.select_dtypes("number").columns
                                               if c not in request.target_variables]
        if not names:
            raise InputValidationError("give configuration.bounds or numeric feature_variables")
        M, names = numeric_matrix(frame, names, min_rows=2)
        b = np.column_stack([M.min(0), M.max(0)])
    if np.any(b[:, 1] <= b[:, 0]):
        raise InputValidationError("each bound needs low < high")
    if len(names) > 30:
        raise InputValidationError("at most 30 factors")
    return names, b


def _scale(u: np.ndarray, b: np.ndarray) -> np.ndarray:
    return b[:, 0] + u * (b[:, 1] - b[:, 0])


def _model_matrix(U: np.ndarray, model: str) -> np.ndarray:
    cols = [np.ones(len(U))] + [U[:, i] for i in range(U.shape[1])]
    if model == "quadratic":
        d = U.shape[1]
        cols += [U[:, i] * U[:, j] for i in range(d) for j in range(i, d)]
    return np.column_stack(cols)


def _logdet(X: np.ndarray) -> float:
    s, v = np.linalg.slogdet(X.T @ X + 1e-9 * np.eye(X.shape[1]))
    return float(v) if s > 0 else -np.inf


class ExperimentalDesign(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="experimental_design",
        number=35,
        name="Experimental Design Engine",
        category="autonomous_scientific_intelligence",
        description="Proposes informative experiments: space-filling, factorial, D-optimal and GP-based active-learning designs.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular"],
        algorithms=[
            algo("space_filling", "Space-filling design", "Optimised Latin hypercube or scrambled Sobol sequence.",
                 parameters={"n_points": {"type": "int", "default": 20}, "method": {"type": "str", "default": "lhs", "enum": ["lhs", "sobol"]},
                             "bounds": {"type": "dict[str, [low, high]]", "default": "observed range"}},
                 references=["McKay, Beckman & Conover (1979) Technometrics 21:239", "Sobol' (1967)"]),
            algo("factorial", "Two-level factorial", "Full or half-fraction two-level factorial plus centre points.",
                 parameters={"fraction": {"type": "str", "default": "full", "enum": ["full", "half"]}, "center_points": {"type": "int", "default": 3}},
                 references=["Box, Hunter & Hunter (2005) Statistics for Experimenters"]),
            algo("d_optimal", "D-optimal design", "Greedy exchange maximising log det(XᵀX) for a linear or quadratic model.",
                 parameters={"n_points": {"type": "int", "default": 12}, "model": {"type": "str", "default": "quadratic"}},
                 references=["Fedorov (1972) Theory of Optimal Experiments"]),
            algo("active_learning", "GP active learning", "Gaussian-process surrogate on observed data; uncertainty sampling or expected improvement.",
                 parameters={"n_points": {"type": "int", "default": 5}, "acquisition": {"type": "str", "default": "uncertainty",
                                                                                         "enum": ["uncertainty", "expected_improvement"]},
                             "goal": {"type": "str", "default": "minimize"}},
                 references=["Rasmussen & Williams (2006) Gaussian Processes for Machine Learning", "Jones et al. (1998) J. Global Optim. 13:455"]),
        ],
        input_schema={"configuration.bounds": "factor -> [low, high] (else observed range of feature_variables)",
                      "target_variables": "response (active_learning only)"},
        output_claim_types=[ClaimType.EXPERIMENT_DESIGN],
        validation_methodology="Design quality metrics (discrepancy, min distance, D-efficiency, expected variance reduction) reported; designs are proposals, not results",
        limitations=["continuous factors only (categorical factors planned)", "no constraints between factors beyond box bounds",
                     "designs are never executed by USDE; physical / clinical / infrastructure experiments need human approval"],
        references=["Atkinson, Donev & Tobias (2007) Optimum Experimental Designs, with SAS"],
        requires_human_approval=True,
    )

    def _claim(self, result: DiscoveryResult, names: list[str], pts: np.ndarray, statement: str, rationale: str,
               metrics: dict, extra_assumptions: list[str] | None = None) -> None:
        design = [{n: float(v) for n, v in zip(names, row, strict=True)} for row in pts]
        result.metrics.update(n_points=len(design), **metrics)
        result.claims.append(ScientificClaim(
            statement=statement, claim_type=ClaimType.EXPERIMENT_DESIGN, epistemic_status=EpistemicStatus.PROPOSED,
            variables=names, assumptions=["factors can be set independently within the bounds", *(extra_assumptions or [])],
            supporting_evidence=[Evidence(kind="design_metric", description=rationale, statistic=metrics)],
            limitations=["a design is a proposal; it does not produce evidence until executed",
                         "requires human approval before execution in real-world, clinical or physical settings"],
            data={"design": design, "requires_human_approval": True},
        ))
        result.summary = statement
        result.visualizations.append({"type": "scatter_matrix", "title": "Proposed design points", "columns": names,
                                      "points": [list(map(float, p)) for p in pts[:500]]})

    def _algo_space_filling(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        names, b = _bounds(request, frame)
        n = config_get(request, "n_points", 20, lo=2, hi=10000)
        method = request.configuration.get("method", "lhs")
        d = len(names)
        if method == "sobol":
            m = int(np.ceil(np.log2(n)))
            u = qmc.Sobol(d, scramble=True, seed=request.random_seed).random_base2(m)[:n]
        elif method == "lhs":
            u = qmc.LatinHypercube(d, optimization="random-cd" if d > 1 else None, seed=request.random_seed).random(n)
        else:
            raise InputValidationError("method must be 'lhs' or 'sobol'")
        disc = float(qmc.discrepancy(u)) if n > 1 else float("nan")
        mind = float(min(np.linalg.norm(a - c) for a, c in itertools.combinations(u, 2))) if 1 < n <= 2000 else None
        self._claim(result, names, _scale(u, b), f"{method.upper()} space-filling design of {n} runs over {d} factor(s).",
                    "Centred L2 discrepancy (lower is more uniform) and minimum pairwise distance in the unit cube.",
                    {"centered_l2_discrepancy": disc, "min_pairwise_distance_unit": mind, "method": method})

    def _algo_factorial(self, request, frame, ctx, result) -> None:
        names, b = _bounds(request, frame)
        d = len(names)
        if d > 12:
            raise InputValidationError("factorial designs limited to 12 factors")
        frac = request.configuration.get("fraction", "full")
        cp = config_get(request, "center_points", 3, lo=0, hi=50)
        if frac == "half" and d >= 3:
            base = np.array(list(itertools.product([-1, 1], repeat=d - 1)), dtype=float)
            coded = np.column_stack([base, np.prod(base, axis=1)])  # generator: last = product of others
            resolution = d
        elif frac in ("full", "half"):
            coded = np.array(list(itertools.product([-1, 1], repeat=d)), dtype=float)
            resolution = None
        else:
            raise InputValidationError("fraction must be 'full' or 'half'")
        coded = np.vstack([coded, np.zeros((cp, d))])
        pts = _scale((coded + 1) / 2, b)
        self._claim(result, names, pts, f"Two-level {frac} factorial in {d} factor(s): {len(pts)} runs ({cp} centre points).",
                    "Orthogonal two-level design; centre points allow a curvature test and pure-error estimate.",
                    {"fraction": frac, "resolution": resolution, "center_points": cp},
                    ["effects are approximately linear between levels (checked by centre points)"])

    def _algo_d_optimal(self, request, frame, ctx, result) -> None:
        names, b = _bounds(request, frame)
        d = len(names)
        model = request.configuration.get("model", "quadratic")
        if model not in ("linear", "quadratic"):
            raise InputValidationError("model must be 'linear' or 'quadratic'")
        p = 1 + d + (d * (d + 1) // 2 if model == "quadratic" else 0)
        n = config_get(request, "n_points", max(12, p + 2), lo=p, hi=2000)
        levels = 5 if d <= 3 else 3
        if levels ** d > 20000:
            cand = qmc.LatinHypercube(d, seed=request.random_seed).random(4000) * 2 - 1
        else:
            cand = np.array(list(itertools.product(np.linspace(-1, 1, levels), repeat=d)))
        Xc = _model_matrix(cand, model)
        rng = np.random.default_rng(request.random_seed)
        idx = list(rng.choice(len(cand), size=n, replace=len(cand) < n))
        best = _logdet(Xc[idx])
        for sweep in range(20):
            ctx.report(sweep / 20, f"exchange sweep {sweep + 1}")
            improved = False
            for i in range(n):
                cur = idx[i]
                trial_best, arg = best, cur
                for j in rng.choice(len(cand), size=min(len(cand), 400), replace=False):
                    idx[i] = j
                    v = _logdet(Xc[idx])
                    if v > trial_best + 1e-9:
                        trial_best, arg = v, j
                idx[i] = arg
                if arg != cur:
                    best, improved = trial_best, True
            if not improved:
                break
        d_eff = float(np.exp(best / p) / n) if np.isfinite(best) else 0.0
        pts = _scale((cand[idx] + 1) / 2, b)
        self._claim(result, names, pts, f"D-optimal design ({model} model, {p} parameters) with {n} runs over {d} factor(s).",
                    "Greedy Fedorov exchange on a candidate set; log det(XᵀX) in coded units and D-efficiency per run.",
                    {"model": model, "n_parameters": p, "log_det_information": best, "d_efficiency_per_run": d_eff},
                    [f"a {model} model in the coded factors is adequate"])

    def _algo_active_learning(self, request, frame, ctx, result) -> None:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        if len(request.target_variables) != 1:
            raise InputValidationError("active_learning needs one target variable (the response)")
        names, b = _bounds(request, frame)
        target = request.target_variables[0]
        M, _ = numeric_matrix(frame, [*names, target], min_rows=5)
        X = (M[:, :-1] - b[:, 0]) / (b[:, 1] - b[:, 0])
        y = M[:, -1]
        mu_y, sd_y = y.mean(), y.std() or 1.0
        yz = (y - mu_y) / sd_y
        n_new = config_get(request, "n_points", 5, lo=1, hi=200)
        acq = request.configuration.get("acquisition", "uncertainty")
        goal = request.configuration.get("goal", "minimize")
        if acq not in ("uncertainty", "expected_improvement") or goal not in ("minimize", "maximize"):
            raise InputValidationError("acquisition ∈ {uncertainty, expected_improvement}; goal ∈ {minimize, maximize}")
        from scipy.optimize import minimize

        def bounded_lbfgs(obj_func, initial_theta, bounds):
            res = minimize(obj_func, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60})
            return res.x, res.fun

        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=np.full(len(names), 0.3), length_scale_bounds=(1e-2, 1e2)) \
            + WhiteKernel(1e-2, (1e-6, 1e1))
        gp = GaussianProcessRegressor(kernel, optimizer=bounded_lbfgs, normalize_y=False, n_restarts_optimizer=0,
                                      random_state=request.random_seed)
        if len(X) > 1000:
            sel = np.random.default_rng(request.random_seed).choice(len(X), 1000, replace=False)
            X, yz = X[sel], yz[sel]
        gp.fit(X, yz)
        noise = float(getattr(gp.kernel_, "k2", None).noise_level) if hasattr(gp.kernel_, "k2") else 0.0

        def latent_sd(model, pts):
            _, s = model.predict(pts, return_std=True)
            return np.sqrt(np.maximum(s ** 2 - noise, 0.0))

        cand = qmc.Sobol(len(names), scramble=True, seed=request.random_seed).random_base2(10)
        chosen = []
        Xa, ya = X.copy(), yz.copy()
        g = gp
        for k in range(n_new):
            ctx.report(k / n_new, f"selecting point {k + 1}")
            m = g.predict(cand)
            s = latent_sd(g, cand)
            if acq == "uncertainty":
                score = s
            else:
                sign = 1 if goal == "minimize" else -1
                best = (ya * sign).min()
                imp = best - sign * m
                z = imp / np.maximum(s, 1e-12)
                score = imp * norm.cdf(z) + s * norm.pdf(z)
            j = int(np.argmax(score))
            chosen.append(cand[j])
            Xa = np.vstack([Xa, cand[j]])
            ya = np.append(ya, m[j])  # kriging believer
            g = GaussianProcessRegressor(gp.kernel_, optimizer=None).fit(Xa, ya)
            cand = np.delete(cand, j, axis=0)
        all_pts = qmc.Sobol(len(names), scramble=True, seed=request.random_seed).random_base2(10)
        v0, v1 = np.mean(latent_sd(gp, all_pts) ** 2), np.mean(latent_sd(g, all_pts) ** 2)
        red = float(1 - v1 / v0) if v0 > 0 else 0.0
        pts = _scale(np.array(chosen), b)
        self._claim(result, names, pts,
                    f"{n_new} next measurement(s) for {target} by GP {acq.replace('_', ' ')} "
                    f"(expected mean posterior-variance reduction ≈ {red:.0%}).",
                    "Expected reduction of mean latent (noise-free) GP posterior variance over the domain, under the fitted kernel.",
                    {"acquisition": acq, "goal": goal, "kernel": str(gp.kernel_), "expected_variance_reduction": red,
                     "noise_variance_standardised": noise,
                     "n_training": int(len(X))},
                    ["the GP kernel describes the response surface", "measurement noise is homoscedastic"])
