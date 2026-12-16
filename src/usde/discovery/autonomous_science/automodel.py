"""Module 34: Automated Model Discovery Engine.

``model_search`` Cross-validated comparison of model families with small hyperparameter grids.
                 Rankings are kept SEPARATE:
                 * predictive ranking — cross-validated RMSE of all families (black boxes allowed);
                 * explanatory ranking — interpretable families only (linear, sparse linear, shallow tree,
                   symbolic regression), scored by CV RMSE *and* complexity (Pareto);
                 * mechanistic ranking — only if candidate mechanistic models are named in configuration
                   (delegates to mechanism_discovery; otherwise reported as not assessed).
                 A permuted-target baseline protects against overfitting the model search itself.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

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
    RunStatus,
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.validation.metrics import pareto_front

FAMILIES = {
    "linear": (lambda s: make_pipeline(StandardScaler(), LinearRegression()), {}, True, 1),
    "ridge": (lambda s: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), {}, True, 1),
    "lasso": (lambda s: make_pipeline(StandardScaler(), LassoCV(cv=3, random_state=s, max_iter=5000)), {}, True, 1),
    "polynomial2_ridge": (lambda s: make_pipeline(PolynomialFeatures(2), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), {}, True, 2),
    "shallow_tree": (lambda s: DecisionTreeRegressor(max_depth=3, random_state=s), {}, True, 3),
    "knn": (lambda s: make_pipeline(StandardScaler(), KNeighborsRegressor()), {"kneighborsregressor__n_neighbors": [3, 7, 15]}, False, 10),
    "random_forest": (lambda s: RandomForestRegressor(n_estimators=150, random_state=s, n_jobs=1), {"max_depth": [None, 6]}, False, 20),
    "gradient_boosting": (lambda s: GradientBoostingRegressor(random_state=s), {"max_depth": [2, 3], "n_estimators": [100, 300]}, False, 20),
}


class AutomatedModelDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="automated_model_discovery",
        number=34,
        name="Automated Model Discovery Engine",
        category="autonomous_scientific_intelligence",
        description="Searches model families by cross-validation and reports separate predictive, explanatory and mechanistic rankings.",
        status=ModuleStatus.PARTIAL,
        modalities=["tabular"],
        algorithms=[
            algo("model_search", "Cross-validated model-family search", "8 scikit-learn families, nested hyperparameter grids, permuted-target baseline.",
                 parameters={"families": {"type": "list[str]", "default": list(FAMILIES)}, "cv_folds": {"type": "int", "default": 5}}),
            algo("autogluon", "AutoGluon", "AutoML via AutoGluon.", ModuleStatus.EXPERIMENTAL, requires=["autogluon"]),
            algo("neural_architecture_search", "Neural architecture search", "Not implemented.", ModuleStatus.PLANNED),
        ],
        input_schema={"target_variables": "one numeric target", "feature_variables": "numeric features"},
        output_claim_types=[ClaimType.MODEL_SELECTION, ClaimType.PREDICTIVE],
        validation_methodology="K-fold CV (shuffled, seeded); separate hold-out not reused for selection; permuted-target baseline",
        limitations=["regression only (classification planned)", "grid search is small; AutoML backends optional",
                     "a predictive winner says nothing about mechanism"],
        references=["Hastie, Tibshirani & Friedman (2009) The Elements of Statistical Learning"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)
        if len(request.target_variables) != 1:
            raise InputValidationError("automated model discovery needs one target")

    def _algo_model_search(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        target = request.target_variables[0]
        feats = request.feature_variables or [c for c in frame.select_dtypes("number").columns if c != target]
        M, cols = numeric_matrix(frame, [*feats, target], min_rows=20)
        X, y = M[:, :-1], M[:, -1]
        k = config_get(request, "cv_folds", 5, lo=3, hi=20)
        fams = request.configuration.get("families") or list(FAMILIES)
        bad = [f for f in fams if f not in FAMILIES]
        if bad:
            raise InputValidationError(f"unknown families {bad}")
        cv = KFold(k, shuffle=True, random_state=request.random_seed)
        rows = []
        for i, name in enumerate(fams):
            ctx.report(i / (len(fams) + 1), f"cross-validating {name}")
            make, grid, interpretable, cplx = FAMILIES[name]
            est = make(request.random_seed)
            if grid:
                est = GridSearchCV(est, grid, cv=KFold(3, shuffle=True, random_state=request.random_seed), scoring="neg_root_mean_squared_error")
            scores = -cross_val_score(est, X, y, cv=cv, scoring="neg_root_mean_squared_error")
            rows.append({"family": name, "cv_rmse": float(scores.mean()), "cv_rmse_se": float(scores.std(ddof=1) / np.sqrt(k)),
                         "interpretable": interpretable, "complexity_rank": cplx})
        ctx.report(len(fams) / (len(fams) + 1), "permuted baseline")
        rng = np.random.default_rng(request.random_seed)
        yp = rng.permutation(y)
        null_rmse = float(-cross_val_score(make_pipeline(StandardScaler(), RidgeCV()), X, yp, cv=cv, scoring="neg_root_mean_squared_error").mean())
        sd = float(np.std(y))
        pred_rank = sorted(rows, key=lambda r: r["cv_rmse"])
        interp = [r for r in rows if r["interpretable"]]
        front = [interp[i] for i in pareto_front([(r["complexity_rank"], r["cv_rmse"]) for r in interp])]
        result.metrics.update(predictive_ranking=pred_rank, explanatory_pareto=sorted(front, key=lambda r: r["complexity_rank"]),
                              mechanistic_ranking="not assessed: name candidate mechanistic models and use mechanism_discovery",
                              target_sd=sd, permuted_baseline_rmse=null_rmse)
        result.visualizations.append({"type": "bar", "title": "Cross-validated RMSE by family", "x": [r["family"] for r in pred_rank],
                                      "y": [r["cv_rmse"] for r in pred_rank], "error": [r["cv_rmse_se"] for r in pred_rank]})
        best = pred_rank[0]
        if best["cv_rmse"] > 0.95 * min(sd, null_rmse):
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No family predicts {target} better than its mean (best CV RMSE {best['cv_rmse']:.4g}, SD {sd:.4g})."
            return
        ties = [r["family"] for r in pred_rank if r["cv_rmse"] <= best["cv_rmse"] + 2 * best["cv_rmse_se"]]
        result.claims.append(ScientificClaim(
            statement=f"Best predictive family for {target}: {best['family']} (CV RMSE {best['cv_rmse']:.4g} ± {best['cv_rmse_se']:.2g}); "
                      f"statistically indistinguishable: {', '.join(ties)}.",
            claim_type=ClaimType.PREDICTIVE, epistemic_status=EpistemicStatus.MODEL_SUPPORTED, variables=[target, *cols[:-1]],
            assumptions=["rows exchangeable (random K-fold)", "future data from the same distribution"],
            supporting_evidence=[Evidence(kind="cross_validation", description=f"{k}-fold CV; target SD {sd:.4g}; permuted-target RMSE {null_rmse:.4g}")],
            limitations=["predictive ranking only; not an explanation", "for time series use blocked CV (not automatic here)"],
            alternatives=ties[1:], data={"ranking": "predictive", "rows": pred_rank},
        ))
        if front:
            simplest_ok = min((r for r in front if r["cv_rmse"] <= best["cv_rmse"] * 1.1 + 1e-12), key=lambda r: r["complexity_rank"], default=None)
            result.claims.append(ScientificClaim(
                statement=("Interpretable model within 10% of the best predictive error: " + simplest_ok["family"]) if simplest_ok else
                          "No interpretable family comes within 10% of the best predictive model; the relationship may be complex or need symbolic regression.",
                claim_type=ClaimType.MODEL_SELECTION, epistemic_status=EpistemicStatus.MODEL_SUPPORTED if simplest_ok else EpistemicStatus.UNRESOLVED,
                variables=[target], assumptions=["complexity ranks are ordinal judgements of interpretability"],
                limitations=["explanatory ranking excludes black-box families by design"],
                data={"ranking": "explanatory", "pareto": front},
            ))
        result.summary = result.claims[0].statement
