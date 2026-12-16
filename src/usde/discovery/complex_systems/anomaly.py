"""Module 32: Anomaly Discovery Engine.

Algorithms
----------
``consensus``           Runs isolation forest, local outlier factor and robust covariance and flags
                        rows flagged by at least ``min_votes`` (default 2) of them.
``isolation_forest``    sklearn IsolationForest scores. Threshold calibrated against a Gaussian
                        reference: the (1 - alpha) quantile of scores of points drawn from a normal
                        distribution with the robust (MCD) location and scatter of the data.
``local_outlier_factor``  LOF (novelty mode for scoring the reference) with the same Gaussian-reference
                        threshold.
``robust_covariance``   Minimum covariance determinant (reweighted) location/scatter; squared robust
                        Mahalanobis distances compared with the chi-square (1 - alpha) quantile.
``rolling_robust_z``    Time series: residual from a centred rolling median, scaled by 1.4826 x MAD
                        of the residuals; points with |z| above a threshold (default 4) are flagged.

Anomalies are *candidates for investigation*: unusual relative to the bulk of the data under the
method's model. They are reported with claim type ANOMALY and status OBSERVED; they are not
declared errors nor discoveries.

Assumptions and limitations
---------------------------
Calibrated false-positive rates hold only when the bulk of the data is approximately Gaussian
(robust covariance, Gaussian reference) or the series residual is approximately symmetric with
light tails (rolling z). Heavy-tailed or multimodal data inflate flags. Masking can occur when
anomalies form a dense group (more than about half the MCD breakdown point).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    ResourceRequirements,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.discovery.patterns._common import cap, claim, data_matrix, ev, inconclusive, series, viz

_LIMITS = ["an anomaly is a candidate for investigation, not an error and not a discovery",
           "flags depend on the method's notion of normality"]


def _mcd(X: np.ndarray, seed: int) -> MinCovDet:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MinCovDet(random_state=seed).fit(X)


class AnomalyDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="anomaly_discovery",
        number=32,
        name="Anomaly Discovery Engine",
        category="complex_systems_and_dynamics",
        description="Flags observations or time points that are unusual relative to the bulk of the data, using several "
                    "detectors with calibrated thresholds and a consensus vote.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("consensus", "Consensus of detectors", "Rows flagged by >= min_votes of isolation forest, LOF and robust "
                 "covariance.", parameters={"min_votes": {"type": "int", "default": 2}, "alpha": {"type": "float", "default": 0.001}},
                 limitations=["needs n > 5 d for the robust covariance"]),
            algo("isolation_forest", "Isolation forest", "Tree-isolation scores with a Gaussian-reference threshold.",
                 references=["Liu, Ting & Zhou (2008) IEEE ICDM"],
                 parameters={"alpha": {"type": "float", "default": 0.001}, "n_estimators": {"type": "int", "default": 200}}),
            algo("local_outlier_factor", "Local outlier factor", "Density-ratio scores with a Gaussian-reference threshold.",
                 references=["Breunig et al. (2000) ACM SIGMOD"],
                 parameters={"alpha": {"type": "float", "default": 0.001}, "n_neighbors": {"type": "int", "default": 20}}),
            algo("robust_covariance", "Robust Mahalanobis distance (MCD)", "Chi-square threshold on squared robust distances.",
                 references=["Rousseeuw & Van Driessen (1999) Technometrics 41:212", "Hardin & Rocke (2005) JCGS 14:928"],
                 parameters={"alpha": {"type": "float", "default": 0.001}},
                 limitations=["chi-square cut-off is approximate for reweighted MCD in small samples"]),
            algo("rolling_robust_z", "Rolling robust z-score", "Rolling-median residuals scaled by the MAD.",
                 references=["Hampel (1974) JASA 69:383", "Leys et al. (2013) J. Exp. Soc. Psychol. 49:764"],
                 parameters={"window": {"type": "int", "default": 21}, "threshold": {"type": "float", "default": 4.0}},
                 limitations=["level shifts produce flags at their edges", "global MAD assumes constant noise scale"]),
        ],
        input_schema={"feature_variables": "numeric columns (default all numeric)", "target_variables": "series for rolling_robust_z",
                      "time_variable": "ordering column for rolling_robust_z"},
        output_claim_types=[ClaimType.ANOMALY, ClaimType.NULL_RESULT],
        validation_methodology="thresholds calibrated to a nominal false-positive rate under a Gaussian bulk; agreement "
                               "between detectors; injected-anomaly recovery tests",
        limitations=_LIMITS,
        references=["Chandola, Banerjee & Kumar (2009) ACM Comput. Surv. 41:15"],
        resources=ResourceRequirements(typical_runtime_s=3),
        visualizations=["score_distribution", "flagged_points"],
    )

    # ------------------------------------------------------------------ detectors
    def _prepare(self, request: DiscoveryRequest, frame: pd.DataFrame) -> tuple[np.ndarray, list[str], MinCovDet]:
        X, names = data_matrix(request, frame, min_rows=30, max_rows=200000)
        n, d = X.shape
        if n <= 5 * d:
            raise InputValidationError(f"need more than 5*d rows (n={n}, d={d}) for robust estimation")
        mcd = _mcd(X, request.random_seed)
        if np.linalg.cond(mcd.covariance_) > 1e12:
            raise InputValidationError("robust covariance is singular: remove collinear or constant columns")
        return X, names, mcd

    def _reference(self, X: np.ndarray, mcd: MinCovDet, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed + 101)
        m = max(len(X), 10000)
        return rng.multivariate_normal(mcd.location_, mcd.covariance_, size=m, method="svd")

    def _iforest(self, X, mcd, request) -> tuple[np.ndarray, float]:
        alpha = config_get(request, "alpha", 0.001, lo=1e-6, hi=0.2)
        m = IsolationForest(n_estimators=config_get(request, "n_estimators", 200, lo=10, hi=5000),
                            random_state=request.random_seed).fit(X)
        s = -m.score_samples(X)
        thr = float(np.quantile(-m.score_samples(self._reference(X, mcd, request.random_seed)), 1 - alpha))
        return s, thr

    def _lof(self, X, mcd, request) -> tuple[np.ndarray, float]:
        alpha = config_get(request, "alpha", 0.001, lo=1e-6, hi=0.2)
        k = config_get(request, "n_neighbors", 20, lo=2, hi=len(X) - 1)
        m = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(X)
        s = -m.negative_outlier_factor_
        thr = float(np.quantile(-m.score_samples(self._reference(X, mcd, request.random_seed)), 1 - alpha))
        return s, thr

    def _robust(self, X, mcd, request, alpha: float | None = None) -> tuple[np.ndarray, float]:
        alpha = alpha if alpha is not None else config_get(request, "alpha", 0.001, lo=1e-9, hi=0.2)
        d2 = mcd.mahalanobis(X)
        return d2, float(stats.chi2.ppf(1 - alpha, X.shape[1]))

    # ------------------------------------------------------------------ algorithms
    def _algo_isolation_forest(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, mcd = self._prepare(request, frame)
        s, thr = self._iforest(X, mcd, request)
        self._report(result, names, s, s > thr, thr, "isolation forest", "score above the (1 - alpha) quantile of scores of a "
                     "Gaussian reference sample with the data's robust location and scatter",
                     config_get(request, "alpha", 0.001, lo=1e-6, hi=0.2))

    def _algo_local_outlier_factor(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, mcd = self._prepare(request, frame)
        s, thr = self._lof(X, mcd, request)
        self._report(result, names, s, s > thr, thr, "local outlier factor", "LOF above the (1 - alpha) quantile of a Gaussian "
                     "reference sample", config_get(request, "alpha", 0.001, lo=1e-6, hi=0.2))

    def _algo_robust_covariance(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, mcd = self._prepare(request, frame)
        d2, thr = self._robust(X, mcd, request)
        self._report(result, names, d2, d2 > thr, thr, "robust Mahalanobis distance (MCD)",
                     "squared robust distance above the chi-square (1 - alpha) quantile",
                     config_get(request, "alpha", 0.001, lo=1e-9, hi=0.2))

    def _algo_consensus(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names, mcd = self._prepare(request, frame)
        min_votes = config_get(request, "min_votes", 2, lo=1, hi=3)
        ctx.report(0.1, "isolation forest")
        s1, t1 = self._iforest(X, mcd, request)
        ctx.report(0.4, "local outlier factor")
        s2, t2 = self._lof(X, mcd, request)
        ctx.report(0.7, "robust covariance")
        s3, t3 = self._robust(X, mcd, request, alpha=config_get(request, "alpha", 0.001, lo=1e-9, hi=0.2))
        flags = np.column_stack([s1 > t1, s2 > t2, s3 > t3])
        votes = flags.sum(1)
        flagged = votes >= min_votes
        per = {"isolation_forest": int(flags[:, 0].sum()), "local_outlier_factor": int(flags[:, 1].sum()),
               "robust_covariance": int(flags[:, 2].sum())}
        result.metrics["flags_per_method"] = per
        both = flags.any(1)
        agreement = float(flagged.sum() / both.sum()) if both.any() else float("nan")
        result.metrics["agreement_fraction"] = agreement
        # rank by the robust distance (a common, interpretable scale), report votes
        self._report(result, names, s3, flagged, t3, f"consensus (>= {min_votes} of 3 detectors)",
                     f"flagged by at least {min_votes} of isolation forest, LOF and robust Mahalanobis distance",
                     config_get(request, "alpha", 0.001, lo=1e-9, hi=0.2), votes=votes)

    def _algo_rolling_robust_z(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=30)
        n = len(y)
        w = config_get(request, "window", 21, lo=3, hi=max(3, n // 2))
        thr = config_get(request, "threshold", 4.0, lo=1.0, hi=50.0)
        med = pd.Series(y).rolling(w, center=True, min_periods=max(3, w // 2)).median().to_numpy()
        resid = y - med
        mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))) * 1.4826)
        if mad <= 0:
            raise InputValidationError("MAD of residuals is zero (series locally constant); robust z undefined")
        z = resid / mad
        flagged = np.abs(z) > thr
        fpr = float(2 * stats.norm.sf(thr))
        result.metrics.update(window=w, mad_scale=mad, nominal_false_positive_rate=fpr, expected_false_positives=fpr * n)
        result.visualizations.append(viz("line", f"{name} with flagged points", np.arange(n), y, "time index", name,
                                         flagged=cap(np.flatnonzero(flagged)), rolling_median=cap(med)))
        self._report(result, [name], np.abs(z), flagged, thr, "rolling robust z-score",
                     f"|y - rolling median| / (1.4826 MAD) > {thr}", fpr, viz_scores=False)

    # ------------------------------------------------------------------ reporting
    def _report(self, result: DiscoveryResult, names: list[str], score: np.ndarray, flagged: np.ndarray, thr: float,
                method: str, rule: str, alpha: float, votes: np.ndarray | None = None, viz_scores: bool = True) -> None:
        n = len(score)
        idx = np.flatnonzero(flagged)
        idx = idx[np.argsort(-score[idx])]
        expected = alpha * n
        result.metrics.update(n=n, method=method, threshold=thr, n_flagged=int(len(idx)), flagged_fraction=len(idx) / n,
                              nominal_alpha=alpha, flagged_indices=cap(idx.tolist()))
        if viz_scores:
            result.visualizations.append(viz("scatter", f"{method} score by row", np.arange(n), score, "row", "score",
                                             threshold=thr, flagged=cap(idx)))
        if len(idx) == 0:
            inconclusive(result, f"No anomaly flagged by {method}.", f"No observation is anomalous under {method}.",
                         variables=names, assumptions=["the bulk of the data is approximately Gaussian / light-tailed"],
                         data={"threshold": thr})
            return
        excess = len(idx) > 2 * expected + 2
        if len(idx) > 0.1 * n:
            result.warnings.append(f"{len(idx)} rows ({100 * len(idx) / n:.1f}%) flagged: the bulk may be non-Gaussian or the "
                                   "data multimodal; treat flags with caution")
        items = [{"index": int(i), "score": float(score[i]), **({"votes": int(votes[i])} if votes is not None else {})}
                 for i in idx[:1000]]
        result.summary = (f"{len(idx)} candidate anomal{'y' if len(idx) == 1 else 'ies'} flagged by {method} "
                          f"(≈{expected:.1f} expected by chance at the nominal rate).")
        result.claims.append(claim(
            f"{len(idx)} observation(s) are anomalous relative to the bulk of {', '.join(names[:10])} under {method}; "
            f"they are candidates for investigation (top indices: {idx[:10].tolist()}).",
            ClaimType.ANOMALY, EpistemicStatus.OBSERVED, variables=names,
            assumptions=["the bulk of the data is approximately Gaussian / light-tailed", "rows are comparable observations"],
            limitations=[*_LIMITS, f"about {expected:.1f} false flags are expected at the nominal rate {alpha:g}"],
            falsification=["re-measurement shows the flagged values are typical", "the flags disappear under a better model "
                           "of the bulk (e.g. heavy tails, mixture)"],
            support=[ev("threshold_rule", f"{rule}; threshold {thr:.4g}", n_flagged=len(idx),
                        expected_by_chance=expected)],
            contra=[] if excess else [ev("null_model", f"number flagged ({len(idx)}) is not clearly above the ≈{expected:.1f} "
                                         "expected false positives", supports=False)],
            data={"anomalies": items, "threshold": thr, "method": method},
        ))
