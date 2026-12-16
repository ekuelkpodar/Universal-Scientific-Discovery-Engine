"""Module 14: Symmetry Discovery Engine.

Algorithm
---------
``invariance_tests``  Fits a flexible surrogate y = f(X) (standardised polynomial ridge regression of degree
                      ``degree``, RBF kernel ridge with cross-validated hyper-parameters and gradient boosting;
                      the one with the lowest held-out RMSE is kept) and
                      tests how its predictions change under candidate transformations of the inputs:

                      * translation of each input, and joint translation of all inputs (dependence on
                        differences only);
                      * reflection x_i → c_i − (x_i − c_i) about the centre c (origin by default): symmetric
                        (even) and antisymmetric (odd) responses;
                      * permutation (exchange) of each input pair: symmetric and antisymmetric;
                      * rotation in each input pair about the centre by several angles;
                      * global scaling X → λX: estimates the homogeneity degree k in f(λX) = λ^k f(X)
                        (k = 0 is scale invariance).

                      Only transformed points that stay inside the bounding box of the training inputs are
                      used (no extrapolation). The RMS prediction change Δ is compared with the surrogate's
                      held-out RMSE ε (the noise floor): Δ ≤ ``tolerance``·ε → symmetry consistent with the
                      data; Δ ≥ ``break_factor``·ε → symmetry broken; in between → undetermined.

Assumptions and limitations
---------------------------
* Conclusions are about the surrogate model; a poor surrogate (held-out R² < ``min_r2``) makes the run
  inconclusive.
* Rotation and permutation only make physical sense between inputs with the same units.
* Symmetries are tested only on the sampled domain and for the listed transformation families.
"""

from __future__ import annotations

import itertools

import numpy as np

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
from usde.validation.metrics import r2, rmse
from usde.validation.splits import holdout_indices


def _fit_surrogate(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, degree: int, seed: int, choice: str):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    models = {}
    if choice in ("auto", "poly_ridge"):
        models["poly_ridge"] = make_pipeline(StandardScaler(), PolynomialFeatures(degree), StandardScaler(),
                                             RidgeCV(alphas=np.logspace(-8, 2, 21)))
    if choice in ("auto", "kernel_ridge") and len(tr) <= 3000:
        grid = {"kernelridge__alpha": np.logspace(-6, 0, 4), "kernelridge__gamma": np.logspace(-2, 1, 5)}
        models["kernel_ridge"] = GridSearchCV(make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")), grid, cv=3,
                                              scoring="neg_mean_squared_error")
    if choice in ("auto", "gradient_boosting"):
        models["gradient_boosting"] = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                                subsample=0.8, random_state=seed)
    scores = {}
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        scores[name] = rmse(y[te], m.predict(X[te]))
    best = min(scores, key=scores.get)
    return models[best], best, scores


class SymmetryDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="symmetry_discovery",
        number=14,
        name="Symmetry Discovery Engine",
        category="mathematical_and_physical_law",
        description="Tests a fitted response surface for translation, reflection, permutation, rotation and scaling symmetries relative to its held-out error.",
        status=ModuleStatus.EXPERIMENTAL,
        modalities=["tabular", "simulation"],
        algorithms=[
            algo(
                "invariance_tests", "Surrogate invariance tests",
                "Prediction change of a held-out-validated surrogate under candidate transformations, compared with its held-out RMSE.",
                ModuleStatus.EXPERIMENTAL,
                references=["Udrescu & Tegmark (2020) Sci. Adv. 6:eaay2631 (AI Feynman symmetry tests)"],
                parameters={
                    "model": {"type": "str", "default": "auto", "description": "auto, poly_ridge, kernel_ridge, gradient_boosting"},
                    "degree": {"type": "int", "default": 4}, "tolerance": {"type": "float", "default": 1.0},
                    "break_factor": {"type": "float", "default": 3.0}, "min_r2": {"type": "float", "default": 0.7},
                    "center": {"type": "str | list[float]", "default": "origin", "description": "origin, mean or explicit point"},
                    "scale_factor": {"type": "float", "default": 1.25},
                },
                limitations=["verdicts depend on surrogate accuracy", "only transformations within the sampled domain are tested",
                             "Δ ≤ ε is consistency with symmetry, not proof"],
            ),
        ],
        input_schema={"target_variables": "exactly one numeric response", "feature_variables": "2-8 numeric inputs"},
        output_claim_types=[ClaimType.SYMMETRY, ClaimType.NULL_RESULT],
        validation_methodology="held-out RMSE of the surrogate as the noise floor; transformed points restricted to the training domain",
        limitations=["surrogate-based: a symmetry of the model may not be a symmetry of nature",
                     "few samples near domain edges reduce the number of usable transformed points"],
        references=["Udrescu & Tegmark (2020) Sci. Adv. 6:eaay2631"],
        resources=ResourceRequirements(typical_runtime_s=4),
        visualizations=["symmetry_test_bar"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if len(request.target_variables) != 1:
            raise InputValidationError("symmetry discovery needs exactly one target variable")

    def _algo_invariance_tests(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        from threadpoolctl import threadpool_limits

        # small dense problems: multi-threaded BLAS only adds contention
        with threadpool_limits(limits=1):
            self._invariance_tests(request, frame, ctx, result)

    def _invariance_tests(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        target = request.target_variables[0]
        feats = request.feature_variables or [c for c in frame.select_dtypes("number").columns if c != target]
        if not 1 <= len(feats) <= 8:
            raise InputValidationError("give between 1 and 8 numeric feature variables")
        M, cols = numeric_matrix(frame, [*feats, target], min_rows=40)
        X, y, feats = M[:, :-1], M[:, -1], cols[:-1]
        n, p = X.shape
        degree = config_get(request, "degree", 4, lo=1, hi=6)
        tol = config_get(request, "tolerance", 1.0, lo=0.1, hi=10.0)
        brk = config_get(request, "break_factor", 3.0, lo=1.0, hi=100.0)
        min_r2 = config_get(request, "min_r2", 0.7, lo=0.0, hi=1.0)
        lam = config_get(request, "scale_factor", 1.25, lo=1.01, hi=3.0)
        choice = request.configuration.get("model", "auto")
        if choice not in ("auto", "poly_ridge", "kernel_ridge", "gradient_boosting"):
            raise InputValidationError("model must be auto, poly_ridge, kernel_ridge or gradient_boosting")
        center_cfg = request.configuration.get("center", "origin")
        if center_cfg == "origin":
            c0 = np.zeros(p)
        elif center_cfg == "mean":
            c0 = X.mean(axis=0)
        else:
            try:
                c0 = np.asarray(center_cfg, float).reshape(p)
            except (ValueError, TypeError):
                raise InputValidationError("center must be 'origin', 'mean' or a list with one value per feature") from None
        tr, te = holdout_indices(n, 0.25, seed=request.random_seed)
        ctx.report(0.1, "fitting surrogate")
        model, model_name, scores = _fit_surrogate(X, y, tr, te, degree, request.random_seed, choice)
        eps = scores[model_name]
        test_r2 = r2(y[te], model.predict(X[te]))
        lo, hi = X[tr].min(axis=0), X[tr].max(axis=0)
        span = hi - lo
        sd = X.std(axis=0)
        P = X[te]
        fP = model.predict(P)
        result.metrics.update(surrogate=model_name, surrogate_heldout_rmse=scores, noise_floor=eps, surrogate_heldout_r2=test_r2,
                              n_test_points=int(len(te)))
        if not np.isfinite(test_r2) or test_r2 < min_r2:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"Surrogate model too inaccurate to test symmetries (held-out R² = {test_r2:.3f} < {min_r2})."
            result.claims.append(ScientificClaim(
                statement=f"No symmetry assessment possible: {target} is not predictable from {', '.join(feats)} (held-out R² = {test_r2:.3f}).",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[target, *feats],
                assumptions=["the surrogate families can represent the response"], limitations=["a better model might reveal structure"]))
            return

        def inside(Q: np.ndarray) -> np.ndarray:
            margin = 1e-9 * (span + 1)
            return np.all((Q >= lo - margin) & (Q <= hi + margin), axis=1)

        tests: list[dict] = []

        def record(name: str, kind: str, Q: np.ndarray, sign: float = 1.0, vars_: list[str] | None = None, extra: dict | None = None) -> None:
            m = inside(Q)
            if m.sum() < max(10, 0.1 * len(P)):
                tests.append({"name": name, "kind": kind, "variables": vars_ or feats, "n_points": int(m.sum()), "verdict": "not_testable",
                              "delta": None, "ratio": None, **(extra or {})})
                return
            d = rmse(model.predict(Q[m]), sign * fP[m])
            ratio = d / eps if eps > 0 else float("inf")
            verdict = "symmetric" if ratio <= tol else "broken" if ratio >= brk else "undetermined"
            tests.append({"name": name, "kind": kind, "variables": vars_ or feats, "n_points": int(m.sum()), "delta": d,
                          "ratio": ratio, "verdict": verdict, "relative_change": d / float(np.std(y)), **(extra or {})})

        # translations
        for i, f in enumerate(feats):
            Q = P.copy()
            Q[:, i] += 0.25 * sd[i]
            record(f"translation of {f}", "translation", Q, vars_=[f], extra={"shift": float(0.25 * sd[i])})
        if p >= 2:
            Q = P + 0.25 * sd.mean()
            record("joint translation of all inputs", "joint_translation", Q, extra={"shift": float(0.25 * sd.mean())})
        ctx.report(0.4, "reflections and permutations")
        for i, f in enumerate(feats):
            Q = P.copy()
            Q[:, i] = 2 * c0[i] - Q[:, i]
            record(f"reflection of {f}", "reflection", Q, vars_=[f])
            record(f"reflection of {f} (antisymmetric)", "reflection_antisymmetric", Q, sign=-1.0, vars_=[f])
        for i, j in itertools.combinations(range(p), 2):
            Q = P.copy()
            Q[:, [i, j]] = Q[:, [j, i]]
            record(f"exchange {feats[i]} ↔ {feats[j]}", "permutation", Q, vars_=[feats[i], feats[j]])
            record(f"exchange {feats[i]} ↔ {feats[j]} (antisymmetric)", "permutation_antisymmetric", Q, sign=-1.0, vars_=[feats[i], feats[j]])
            sub = []
            for ang in (np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3):
                Q = P.copy()
                a, b = P[:, i] - c0[i], P[:, j] - c0[j]
                Q[:, i] = c0[i] + np.cos(ang) * a - np.sin(ang) * b
                Q[:, j] = c0[j] + np.sin(ang) * a + np.cos(ang) * b
                before = len(tests)
                record(f"rotation in ({feats[i]}, {feats[j]}) by {np.degrees(ang):.0f}°", "rotation", Q, vars_=[feats[i], feats[j]],
                       extra={"angle_deg": float(np.degrees(ang))})
                sub.append(tests.pop(before))
            testable = [s for s in sub if s["verdict"] != "not_testable"]
            if testable:
                worst = max(testable, key=lambda s: s["ratio"])
                tests.append({**worst, "name": f"rotation in ({feats[i]}, {feats[j]})", "angles": [s.get("angle_deg") for s in testable],
                              "per_angle_ratio": [s["ratio"] for s in testable]})
            else:
                tests.append({**sub[0], "name": f"rotation in ({feats[i]}, {feats[j]})"})
        ctx.report(0.7, "scaling")
        Q = c0 + lam * (P - c0)
        m = inside(Q)
        homog = None
        if m.sum() >= max(10, 0.1 * len(P)):
            fQ = model.predict(Q[m])
            ok = (np.abs(fP[m]) > 0.05 * np.std(y)) & (np.sign(fQ) == np.sign(fP[m]))
            if ok.sum() >= 10:
                k_est = float(np.median(np.log(np.abs(fQ[ok] / fP[m][ok])) / np.log(lam)))
                d = rmse(fQ, lam**k_est * fP[m])
                ratio = d / eps
                verdict = "symmetric" if ratio <= tol else "broken" if ratio >= brk else "undetermined"
                homog = {"name": f"homogeneity under X → {lam}·X", "kind": "scaling", "variables": feats, "n_points": int(m.sum()),
                         "degree": k_est, "delta": d, "ratio": ratio, "verdict": verdict}
                tests.append(homog)
        result.metrics["tests"] = tests
        testable = [t for t in tests if t["verdict"] != "not_testable"]
        result.visualizations.append({"type": "bar", "title": "Prediction change / held-out RMSE (≤ tolerance: symmetric)",
                                      "x": [t["name"] for t in testable], "y": [t["ratio"] for t in testable],
                                      "x_label": "transformation", "y_label": "Δ / ε"})
        found = [t for t in testable if t["verdict"] == "symmetric"]
        broken = [t["name"] for t in testable if t["verdict"] == "broken"]
        result.metrics["broken_symmetries"] = broken
        if not found:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No tested transformation leaves the response invariant ({len(broken)} broken)."
            result.claims.append(ScientificClaim(
                statement=f"{target} shows none of the tested symmetries (translation, reflection, exchange, rotation, scaling).",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[target, *feats],
                assumptions=["the surrogate is accurate on the sampled domain"], limitations=["untested transformation families remain open"]))
            return
        for t in found:
            if t["kind"] == "translation":
                desc = f"{target} is invariant under translation of {t['variables'][0]} (no detectable dependence on it)"
            elif t["kind"] == "joint_translation":
                desc = f"{target} is invariant under joint translation of all inputs (depends only on differences)"
            elif t["kind"] == "scaling":
                desc = (f"{target} is scale invariant" if abs(t["degree"]) < 0.05 else
                        f"{target} is homogeneous of degree {t['degree']:.3g} in ({', '.join(feats)})")
            elif t["kind"].endswith("antisymmetric"):
                desc = f"{target} is antisymmetric (changes sign) under {t['name'].replace(' (antisymmetric)', '')}"
            else:
                desc = f"{target} is symmetric under {t['name']}"
            strong = t["ratio"] <= 0.5 * tol and test_r2 > 0.9
            result.claims.append(ScientificClaim(
                statement=f"{desc} (prediction change {t['ratio']:.2f}× the held-out error)",
                claim_type=ClaimType.SYMMETRY,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if strong else EpistemicStatus.PROPOSED,
                variables=[target, *t["variables"]],
                assumptions=["the surrogate is accurate on the sampled domain", "transformed points lie inside the training domain",
                             "rotations/exchanges are between commensurable inputs"],
                supporting_evidence=[Evidence(kind="invariance_test", description=(
                    f"RMS prediction change {t['delta']:.3g} over {t['n_points']} held-out points vs surrogate held-out RMSE {eps:.3g}"),
                    statistic={"delta": t["delta"], "noise_floor": eps, "ratio": t["ratio"]})],
                limitations=["consistency with a symmetry within the model's resolution, not proof",
                             "tested only on the sampled domain and for the listed angles/shifts"],
                falsification_criteria=["new measurements at transformed inputs that differ by more than the noise"],
                uncertainty=[UncertaintyEstimate(
                    quantity="symmetry violation ratio Δ/ε", kind=UncertaintyKind.MODEL_STRUCTURE, value=t["ratio"],
                    method=f"RMS change of {model_name} predictions under the transformation divided by its held-out RMSE",
                    interpretation="≤1: violation not resolvable from noise; ≥3: symmetry broken")],
                data=t,
            ))
        result.summary = f"{len(found)} symmetr{'y' if len(found) == 1 else 'ies'} consistent with the data; {len(broken)} broken."
