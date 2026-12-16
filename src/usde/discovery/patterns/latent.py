"""Module 3: Latent Structure Discovery Engine.

Algorithms
----------
``pca_parallel``     PCA on standardised data; the number of components is chosen by Horn's
                     parallel analysis (observed eigenvalues versus the 95th percentile of
                     eigenvalues from column-permuted data).
``factor_analysis``  Maximum-likelihood factor analysis (sklearn) with varimax rotation; the
                     number of factors is chosen by 5-fold cross-validated log-likelihood and must
                     beat the independent-variables (diagonal Gaussian) model.
``ica``              FastICA on the parallel-analysis subspace; each component's non-Gaussianity
                     is tested (D'Agostino-Pearson omnibus) with Benjamini-Hochberg correction.
``nmf``              Non-negative matrix factorisation for non-negative data; rank chosen by
                     held-out (masked-entry) reconstruction error compared with a column-permuted
                     null.
``gaussian_hmm``     Gaussian hidden Markov model (diagonal covariances, Baum-Welch in numpy);
                     number of hidden states chosen by BIC.

Assumptions and limitations
---------------------------
Latent variables are statistical constructs: their existence and interpretation are not
established by a good fit. Factor loadings are identified only up to rotation; ICA components
only up to order, sign and scale; NMF is non-unique in general. Rows are treated as i.i.d.
except in ``gaussian_hmm`` (Markov dependence in row order).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import NMF, PCA, FactorAnalysis, FastICA
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold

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
from usde.validation.metrics import benjamini_hochberg

from ._common import cap, claim, data_matrix, ev, inconclusive, ordered_frame, standardize, viz
from ._hmm import dwell_times, select_hmm


def parallel_analysis(Z: np.ndarray, n_perm: int, seed: int, q: float = 0.95) -> tuple[np.ndarray, np.ndarray, int]:
    n = len(Z)
    obs = np.linalg.svd(Z / np.sqrt(n - 1), compute_uv=False) ** 2
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        Zp = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
        Zp = (Zp - Zp.mean(0)) / Zp.std(0, ddof=1)
        null.append(np.linalg.svd(Zp / np.sqrt(n - 1), compute_uv=False) ** 2)
    thr = np.quantile(np.asarray(null), q, axis=0)
    k = 0
    while k < len(obs) and obs[k] > thr[k]:
        k += 1
    return obs, thr, k


class LatentStructureDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="latent_structure_discovery",
        number=3,
        name="Latent Structure Discovery Engine",
        category="pattern_and_structure",
        description="Infers unobserved variables that explain observed covariation: principal components, common "
                    "factors, independent sources, non-negative parts and hidden Markov states.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("pca_parallel", "PCA with parallel analysis", "Components retained while eigenvalues exceed the 95th "
                 "percentile of eigenvalues from column-permuted data.",
                 references=["Horn (1965) Psychometrika 30:179", "Jolliffe (2002) Principal Component Analysis"],
                 parameters={"n_perm": {"type": "int", "default": 50}}),
            algo("factor_analysis", "Factor analysis (CV-selected)", "ML factor analysis with varimax rotation; number of "
                 "factors by 5-fold CV log-likelihood vs the diagonal-Gaussian model.",
                 references=["Lawley & Maxwell (1971) Factor Analysis as a Statistical Method", "Kaiser (1958) Psychometrika 23:187"],
                 parameters={"max_factors": {"type": "int", "default": 8}}),
            algo("ica", "Independent component analysis", "FastICA on the parallel-analysis subspace; non-Gaussianity tests "
                 "with BH correction.", ModuleStatus.EXPERIMENTAL,
                 references=["Hyvärinen & Oja (2000) Neural Networks 13:411", "D'Agostino & Pearson (1973) Biometrika 60:613"],
                 parameters={"n_components": {"type": "int", "default": "parallel analysis"}},
                 limitations=["at most one Gaussian source is identifiable", "order, sign and scale are arbitrary"]),
            algo("nmf", "Non-negative matrix factorisation", "NMF with rank chosen by masked-entry held-out error vs a "
                 "column-permuted null.", ModuleStatus.EXPERIMENTAL,
                 references=["Lee & Seung (1999) Nature 401:788"],
                 parameters={"max_rank": {"type": "int", "default": 8}},
                 limitations=["non-unique factorisation", "requires non-negative data"]),
            algo("gaussian_hmm", "Gaussian hidden Markov model", "Baum-Welch EM with diagonal Gaussian emissions; number of "
                 "states by BIC.", references=["Rabiner (1989) Proc. IEEE 77:257", "Schwarz (1978) Ann. Stat. 6:461"],
                 parameters={"max_states": {"type": "int", "default": 4}, "n_restarts": {"type": "int", "default": 3}},
                 limitations=["EM finds local optima", "diagonal covariances", "O(n K^2) Python loop; n <= 20000"]),
        ],
        input_schema={"feature_variables": "numeric columns (default all numeric)", "time_variable": "row order for gaussian_hmm"},
        output_claim_types=[ClaimType.LATENT_STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="permutation (parallel analysis) null, cross-validated likelihood, BIC, masked-entry hold-out",
        limitations=["latent variables are statistical constructs; interpretation requires domain knowledge"],
        references=["Bishop (2006) Pattern Recognition and Machine Learning"],
        resources=ResourceRequirements(typical_runtime_s=4),
        visualizations=["scree", "loadings_heatmap", "state_sequence"],
    )

    def _algo_pca_parallel(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                           result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=20, min_cols=2)
        Z = standardize(X)
        n_perm = config_get(request, "n_perm", 50, lo=10, hi=2000)
        obs, thr, k = parallel_analysis(Z, n_perm, request.random_seed)
        d = Z.shape[1]
        result.metrics.update(n=len(Z), d=d, eigenvalues=obs, parallel_threshold=thr, n_components=k,
                              explained_variance_ratio=obs / obs.sum())
        result.visualizations.append(viz("line", "Scree plot vs parallel-analysis threshold", np.arange(1, d + 1), obs,
                                         "component", "eigenvalue", threshold=cap(thr)))
        e = ev("null_model", f"{k} eigenvalue(s) exceed the 95th percentile of {n_perm} column-permuted datasets",
               supports=k > 0, eigenvalues=obs[:20], thresholds=thr[:20])
        if k == 0:
            inconclusive(result, "No principal component exceeds the parallel-analysis threshold.",
                         "No latent dimension explains more covariance than expected for independent variables.",
                         evidence=[e], variables=names, assumptions=["rows are i.i.d."])
            return
        pca = PCA(n_components=k).fit(Z)
        load = pca.components_.T * np.sqrt(pca.explained_variance_)
        result.visualizations.append({"type": "heatmap", "title": "PCA loadings (correlation scale)",
                                      "z": np.round(load, 4).tolist(), "x": [f"PC{i + 1}" for i in range(k)], "y": names})
        top = [[names[j] for j in np.argsort(-np.abs(load[:, i]))[:5]] for i in range(k)]
        result.summary = f"{k} latent component(s) retained by parallel analysis ({100 * obs[:k].sum() / d:.1f}% of variance)."
        result.claims.append(claim(
            f"{k} latent dimension(s) account for {100 * obs[:k].sum() / d:.1f}% of the standardised variance of "
            f"{len(names)} variables.",
            ClaimType.LATENT_STRUCTURE, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=names,
            assumptions=["rows are i.i.d.", "relationships are approximately linear"],
            limitations=["components are orthogonal by construction and need not correspond to physical factors",
                         "parallel analysis can under-retain weak components"],
            falsification=["fewer components exceed the permutation threshold in independent data"],
            support=[e], data={"n_components": k, "loadings": load, "top_variables": top, "eigenvalues": obs},
        ))

    def _algo_factor_analysis(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                              result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=30, min_cols=3)
        Z = standardize(X)
        d = Z.shape[1]
        kmax = min(config_get(request, "max_factors", 8, lo=1, hi=50), d - 1)
        folds = list(KFold(5, shuffle=True, random_state=request.random_seed).split(Z))
        diag_ll = []
        for tr, te in folds:
            mu, sd = Z[tr].mean(0), Z[tr].std(0)
            diag_ll.append(np.mean(stats.norm.logpdf(Z[te], mu, sd).sum(1)))
        base = float(np.mean(diag_ll))
        cv = {}
        for k in range(1, kmax + 1):
            ctx.report(k / (kmax + 1), f"{k} factors")
            sc = [FactorAnalysis(k, random_state=request.random_seed).fit(Z[tr]).score(Z[te]) for tr, te in folds]
            cv[k] = float(np.mean(sc))
        k_best = max(cv, key=cv.get)
        gain = cv[k_best] - base
        result.metrics.update(n=len(Z), d=d, cv_loglik_by_k=cv, cv_loglik_independent=base, n_factors=k_best,
                              gain_per_row=gain)
        result.visualizations.append(viz("line", "Cross-validated log-likelihood per row", [0, *cv], [base, *cv.values()],
                                         "number of factors", "held-out log-likelihood"))
        e = ev("held_out_validation", f"5-fold CV log-likelihood per row {cv[k_best]:.3f} with {k_best} factor(s) vs "
               f"{base:.3f} for independent variables", supports=gain > 0.01, cv=cv, independent=base)
        if gain <= 0.01:
            inconclusive(result, "No factor model beats the independent-variables model in held-out likelihood.",
                         "No common factors detected.", evidence=[e], variables=names, assumptions=["rows are i.i.d. Gaussian"])
            return
        fa = FactorAnalysis(k_best, rotation="varimax" if k_best > 1 else None, random_state=request.random_seed).fit(Z)
        load = fa.components_.T
        result.visualizations.append({"type": "heatmap", "title": "Factor loadings (varimax)", "z": np.round(load, 4).tolist(),
                                      "x": [f"F{i + 1}" for i in range(k_best)], "y": names})
        comm = (load**2).sum(1)
        result.summary = f"{k_best} common factor(s) (held-out log-likelihood gain {gain:.3f} per row)."
        result.claims.append(claim(
            f"{k_best} common factor(s) explain the covariation of {', '.join(names)}.",
            ClaimType.LATENT_STRUCTURE, EpistemicStatus.MODEL_SUPPORTED, variables=names,
            assumptions=["linear Gaussian factor model with independent unique variances", "rows are i.i.d."],
            limitations=["loadings are identified only up to rotation (varimax shown)",
                         "factors are statistical constructs; naming them is an interpretation"],
            falsification=["a model with fewer factors fits held-out data as well"],
            support=[e], data={"n_factors": k_best, "loadings": load, "communalities": comm,
                               "uniquenesses": fa.noise_variance_},
        ))

    def _algo_ica(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=50, min_cols=2)
        Z = standardize(X)
        k = request.configuration.get("n_components")
        if k is None:
            _, _, k = parallel_analysis(Z, 30, request.random_seed)
            k = max(k, 2) if Z.shape[1] >= 2 else 1
        k = int(k)
        if not 1 <= k <= Z.shape[1]:
            raise InputValidationError(f"n_components must be between 1 and {Z.shape[1]}")
        ica = FastICA(n_components=k, whiten="unit-variance", random_state=request.random_seed, max_iter=1000)
        S = ica.fit_transform(Z)
        pv = [float(stats.normaltest(S[:, i]).pvalue) for i in range(k)]
        kurt = [float(stats.kurtosis(S[:, i])) for i in range(k)]
        rej, q = benjamini_hochberg(pv, 0.05)
        result.metrics.update(n=len(Z), n_components=k, kurtosis=kurt, p_values=pv, q_values=q,
                              mixing=ica.mixing_)
        result.visualizations.append({"type": "heatmap", "title": "ICA mixing matrix", "z": np.round(ica.mixing_, 4).tolist(),
                                      "x": [f"IC{i + 1}" for i in range(k)], "y": names})
        if not rej.any():
            inconclusive(result, "No independent component is significantly non-Gaussian; ICA sources are not identifiable.",
                         "No non-Gaussian independent sources detected.", variables=names,
                         assumptions=["linear instantaneous mixing"])
            return
        idx = [i for i in range(k) if rej[i]]
        result.summary = f"{len(idx)} non-Gaussian independent component(s) of {k}."
        result.claims.append(claim(
            f"The data are consistent with a linear mixture containing {len(idx)} non-Gaussian independent source(s).",
            ClaimType.LATENT_STRUCTURE, EpistemicStatus.MODEL_SUPPORTED, variables=names,
            assumptions=["linear instantaneous mixing", "sources are mutually independent", "at most one Gaussian source"],
            limitations=["order, sign and scale of components are arbitrary", "FastICA can converge to local optima"],
            falsification=["components lose non-Gaussianity or change substantially on new data"],
            support=[ev("statistical_test", f"D'Agostino-Pearson normality rejected for components {idx} (BH q < 0.05)",
                        p_values=pv, q_values=q, kurtosis=kurt)],
            data={"non_gaussian_components": idx, "mixing": ica.mixing_, "sources_preview": S[:200]},
        ))

    def _algo_nmf(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = data_matrix(request, frame, min_rows=20, min_cols=3)
        if np.any(X < 0):
            raise InputValidationError("NMF requires non-negative data")
        rmax = min(config_get(request, "max_rank", 8, lo=1, hi=50), X.shape[1] - 1)
        rng = np.random.default_rng(request.random_seed)
        mask = rng.random(X.shape) < 0.1

        def heldout(M: np.ndarray, r: int) -> float:
            # masked entries are imputed with column means, then NMF is fitted iteratively (EM-style imputation)
            A = M.copy()
            A[mask] = np.broadcast_to(np.nanmean(np.where(mask, np.nan, M), axis=0), M.shape)[mask]
            for _ in range(5):
                m = NMF(n_components=r, init="nndsvda", max_iter=400, random_state=request.random_seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    W = m.fit_transform(A)
                R = W @ m.components_
                A[mask] = R[mask]
            return float(np.sqrt(np.mean((R[mask] - M[mask]) ** 2)))

        err = {}
        for r in range(1, rmax + 1):
            ctx.report(r / (rmax + 2), f"rank {r}")
            err[r] = heldout(X, r)
        r_best = min(err, key=err.get)
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        null_err = heldout(Xp, r_best)
        mean_err = float(np.sqrt(np.mean((X[mask] - np.broadcast_to(X.mean(0), X.shape)[mask]) ** 2)))
        result.metrics.update(heldout_rmse_by_rank=err, rank=r_best, null_heldout_rmse=null_err, column_mean_rmse=mean_err)
        result.visualizations.append(viz("line", "Held-out reconstruction error", list(err), list(err.values()), "rank", "RMSE"))
        improve = 1 - err[r_best] / null_err if null_err > 0 else 0.0
        e = ev("held_out_validation", f"masked-entry RMSE {err[r_best]:.4g} at rank {r_best} vs {null_err:.4g} on "
               "column-permuted data", supports=improve > 0.1, improvement=improve)
        if improve <= 0.1:
            inconclusive(result, "NMF does not reconstruct held-out entries better than on column-permuted data.",
                         "No non-negative parts structure detected.", evidence=[e], variables=names,
                         assumptions=["non-negative additive parts"])
            return
        m = NMF(n_components=r_best, init="nndsvda", max_iter=1000, random_state=request.random_seed)
        m.fit(X)
        result.summary = f"Non-negative rank {r_best} (held-out error {100 * improve:.0f}% below the permutation null)."
        result.claims.append(claim(
            f"The non-negative data are well described by {r_best} additive non-negative part(s).",
            ClaimType.LATENT_STRUCTURE, EpistemicStatus.MODEL_SUPPORTED, variables=names,
            assumptions=["data are additive combinations of non-negative parts", "entries are missing at random for the hold-out"],
            limitations=["NMF solutions are not unique", "rank selection by masked hold-out is approximate"],
            falsification=["a lower rank reconstructs new data as well"],
            support=[e], data={"rank": r_best, "components": m.components_},
        ))

    def _algo_gaussian_hmm(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                           result: DiscoveryResult) -> None:
        f = ordered_frame(request, frame)
        X, names = data_matrix(request, f, min_rows=50, max_rows=20000)
        kmax = config_get(request, "max_states", 4, lo=2, hi=8)
        Z = standardize(X)
        best, fits = select_hmm(Z, kmax, seed=request.random_seed,
                                n_restarts=config_get(request, "n_restarts", 3, lo=1, hi=20),
                                progress=lambda fr, m: ctx.report(fr, m))
        bics = {f_.n_states: f_.bic for f_ in fits}
        result.metrics.update(bic_by_states=bics, n_states=best.n_states, hmm=best.summary())
        result.visualizations.append(viz("line", "BIC by number of hidden states", list(bics), list(bics.values()),
                                         "states", "BIC"))
        if best.n_states == 1:
            inconclusive(result, "BIC prefers a single state: no hidden Markov structure.",
                         "No hidden discrete states detected.", variables=names,
                         assumptions=["Gaussian emissions", "first-order Markov dynamics"], data={"bic_by_states": bics})
            return
        result.visualizations.append(viz("line", "Decoded hidden state", np.arange(len(Z)), best.states, "index", "state"))
        means = best.means * X.std(0, ddof=1) + X.mean(0)
        result.summary = f"Hidden Markov model with {best.n_states} states selected by BIC."
        result.claims.append(claim(
            f"The sequence is described by {best.n_states} hidden states with distinct means/variances of "
            f"{', '.join(names)}.",
            ClaimType.LATENT_STRUCTURE, EpistemicStatus.MODEL_SUPPORTED, variables=names,
            assumptions=["first-order Markov hidden dynamics", "Gaussian emissions with diagonal covariance",
                         "rows are in time order"],
            limitations=["EM optimum is local", "non-Gaussian emissions can be fitted with spurious extra states"],
            falsification=["BIC prefers fewer states on new data", "decoded states do not persist (very short dwell times)"],
            support=[ev("model_selection", f"BIC by number of states: { {k: round(v, 1) for k, v in bics.items()} }",
                        bics=bics)],
            data={"n_states": best.n_states, "means": means, "transmat": best.transmat,
                  "states": cap(best.states), "mean_dwell_time": dwell_times(best.states)},
        ))
