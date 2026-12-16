"""Module 1: Pattern Discovery Engine.

Algorithms
----------
``clustering``         K-means over k = 2..k_max scored by silhouette, Gaussian-mixture BIC over
                       k = 1..k_max, bootstrap stability (adjusted Rand index), and a null model:
                       the best silhouette is compared with that obtained on samples from a single
                       Gaussian with the data's mean and covariance.
``motifs``             Time-series motif discovery with a z-normalised matrix profile (STOMP,
                       O(n^2), exclusion zone m/2). The best motif distance is compared with the
                       best motif distance in phase-randomised surrogates (same power spectrum),
                       so a motif must be more than what the autocorrelation already implies.
``spectral_peaks``     Periodogram peaks tested against a local (AR(1)-flattened) background with
                       exact F(2, 2k) p-values and Bonferroni correction over frequencies.
``association_rules``  Apriori itemset mining on boolean / categorical columns; rules A -> c are
                       tested with a one-sided Fisher exact test and Benjamini-Hochberg FDR;
                       non-productive rules (an antecedent item that does not raise P(c) given
                       the other items) are discarded.

Assumptions and limitations
---------------------------
Patterns are descriptive regularities of this dataset; they carry no causal meaning. Clustering
assumes roughly convex clusters in standardised space; a non-Gaussian single population (e.g. a
uniform square) can be split by k-means and the Gaussian null does not protect against that.
Motif and spectral analyses assume an evenly sampled series in time order.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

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
    UncertaintyEstimate,
    UncertaintyKind,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.validation.metrics import benjamini_hochberg

from ._clustering import bootstrap_stability, gmm_bic, kmeans_labels, null_best_silhouettes, silhouette_curve
from ._common import cap, claim, data_matrix, empirical_p, ev, inconclusive, series, standardize, viz
from ._timeseries import matrix_profile, periodogram_peaks, phase_randomize


class PatternDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="pattern_discovery",
        number=1,
        name="Pattern Discovery Engine",
        category="pattern_and_structure",
        description="Finds recurring regularities: clusters of observations, repeated motifs and periodicities in series, "
                    "and over-represented co-occurrences of categorical items, each checked against a null model.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series", "transactions"],
        algorithms=[
            algo("clustering", "Clustering with model selection",
                 "K-means silhouette over k, Gaussian-mixture BIC, bootstrap ARI stability, single-Gaussian null model.",
                 references=["Rousseeuw (1987) J. Comput. Appl. Math. 20:53", "Tibshirani, Walther & Hastie (2001) JRSS-B 63:411",
                             "Schwarz (1978) Ann. Stat. 6:461", "Hubert & Arabie (1985) J. Classification 2:193"],
                 parameters={"k_max": {"type": "int", "default": 8}, "n_null": {"type": "int", "default": 19},
                             "n_boot": {"type": "int", "default": 20}, "alpha": {"type": "float", "default": 0.05},
                             "standardize": {"type": "bool", "default": True}},
                 limitations=["k-means favours convex, similar-size clusters",
                              "a non-Gaussian unimodal population may be split; the Gaussian null does not exclude this"]),
            algo("motifs", "Matrix-profile motif discovery",
                 "z-normalised matrix profile (STOMP) with phase-randomised surrogate null for the top motif.",
                 references=["Yeh et al. (2016) IEEE ICDM (Matrix Profile I)", "Zhu et al. (2016) IEEE ICDM (STOMP)",
                             "Theiler et al. (1992) Physica D 58:77 (surrogate data)"],
                 parameters={"window": {"type": "int", "default": "n//20 clipped to [8, 200]"},
                             "n_surrogates": {"type": "int", "default": 19}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["O(n^2) time; limited to 5000 points", "one window length per run"]),
            algo("spectral_peaks", "Spectral peak detection",
                 "Periodogram ordinates versus a local AR(1)-flattened background, exact F tests, Bonferroni.",
                 references=["Schuster (1898) Terr. Magn. 3:13", "Percival & Walden (1993) Spectral Analysis for Physical Applications"],
                 parameters={"alpha": {"type": "float", "default": 0.01}, "sampling_rate": {"type": "float", "default": 1.0}},
                 limitations=["assumes even sampling", "periods longer than about n/3 cannot be resolved reliably"]),
            algo("association_rules", "Association rules (apriori + Fisher test)",
                 "Frequent itemsets by apriori; rules tested with one-sided Fisher exact tests and BH FDR.",
                 ModuleStatus.EXPERIMENTAL,
                 references=["Agrawal & Srikant (1994) VLDB", "Benjamini & Hochberg (1995) JRSS-B 57:289"],
                 parameters={"min_support": {"type": "float", "default": 0.05}, "min_confidence": {"type": "float", "default": 0.5},
                             "max_len": {"type": "int", "default": 3}, "alpha": {"type": "float", "default": 0.05}},
                 limitations=["single-item consequents only", "numeric columns must be 0/1 to be used as items",
                              "BH is applied over rules that passed the support and productivity filters"]),
        ],
        input_schema={"feature_variables": "numeric columns for clustering (default all numeric)",
                      "target_variables": "one series column for motifs / spectral_peaks",
                      "time_variable": "optional ordering column"},
        output_claim_types=[ClaimType.PATTERN, ClaimType.STATISTICAL_ASSOCIATION, ClaimType.NULL_RESULT],
        validation_methodology="single-Gaussian reference null for clustering, bootstrap ARI stability, phase-randomised "
                               "surrogates for motifs, exact F tests with Bonferroni for spectral peaks, Fisher tests with BH FDR "
                               "for rules",
        limitations=["patterns are descriptive; they imply neither mechanism nor causation"],
        references=["Hastie, Tibshirani & Friedman (2009) The Elements of Statistical Learning"],
        resources=ResourceRequirements(typical_runtime_s=5),
        visualizations=["cluster_scatter", "silhouette_curve", "matrix_profile", "periodogram"],
    )

    # ------------------------------------------------------------------ clustering
    def _algo_clustering(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                         result: DiscoveryResult) -> None:
        X, cols = data_matrix(request, frame, min_rows=20, max_rows=20000)
        Xs = standardize(X) if config_get(request, "standardize", True) else X
        n = len(Xs)
        k_max = config_get(request, "k_max", 8, lo=2, hi=30)
        k_max = min(k_max, max(2, n // 10))
        n_null = config_get(request, "n_null", 19, lo=5, hi=999)
        n_boot = config_get(request, "n_boot", 20, lo=5, hi=500)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        seed = request.random_seed
        fn = kmeans_labels(seed)
        ctx.report(0.05, "silhouette over k")
        sil, labels = silhouette_curve(Xs, k_max, fn, seed)
        k_sil = max(sil, key=lambda k: sil[k] if np.isfinite(sil[k]) else -np.inf)
        ctx.report(0.2, "Gaussian mixture BIC")
        bics = gmm_bic(Xs, k_max, seed)
        k_bic = min(bics, key=bics.get)
        null = null_best_silhouettes(Xs, k_max, fn, n_null, seed, progress=lambda f: ctx.report(0.3 + 0.4 * f, "null model"))
        p = empirical_p(sil[k_sil], null)
        ctx.report(0.75, "bootstrap stability")
        aris = bootstrap_stability(Xs, k_sil, labels[k_sil], n_boot, seed)
        lab = labels[k_sil]
        sizes = np.bincount(lab).tolist()
        result.metrics.update(n=n, variables=cols, k_silhouette=k_sil, k_bic=k_bic, silhouette_by_k=sil, bic_by_k=bics,
                              best_silhouette=sil[k_sil], null_silhouette_mean=float(null.mean()),
                              null_silhouette_q95=float(np.quantile(null, 0.95)), p_value=p,
                              stability_ari_mean=float(aris.mean()), stability_ari_q05=float(np.quantile(aris, 0.05)),
                              cluster_sizes=sizes)
        pcs = PCA(n_components=min(2, Xs.shape[1])).fit_transform(Xs)
        result.visualizations.append(viz("scatter", "Observations on the first two principal components",
                                         pcs[:, 0], pcs[:, 1] if pcs.shape[1] > 1 else np.zeros(n), "PC1", "PC2",
                                         groups=cap(lab)))
        result.visualizations.append(viz("line", "Silhouette by number of clusters", list(sil), list(sil.values()), "k",
                                         "silhouette", null_q95=float(np.quantile(null, 0.95))))
        null_ev = ev("null_model", f"best silhouette {sil[k_sil]:.3f} vs single-Gaussian reference (mean {null.mean():.3f}, "
                     f"95th pct {np.quantile(null, 0.95):.3f}); permutation-style p = {p:.3g}",
                     supports=p <= alpha, observed=sil[k_sil], null=null, p_value=p)
        if p > alpha or k_bic == 1:
            reason = []
            if p > alpha:
                reason.append(f"silhouette not above the single-Gaussian null (p={p:.3g})")
            if k_bic == 1:
                reason.append("Gaussian-mixture BIC prefers one component")
            inconclusive(result, "No cluster structure beyond a single Gaussian population: " + "; ".join(reason) + ".",
                         f"No evidence that the rows of {', '.join(cols)} form distinct clusters.",
                         assumptions=["clusters, if present, are compact in standardised space"],
                         evidence=[null_ev], variables=cols, data={"k_bic": k_bic, "k_silhouette": k_sil, "p_value": p})
            return
        support = [null_ev,
                   ev("model_selection", f"Gaussian-mixture BIC selects k={k_bic}", supports=True, bic_by_k=bics),
                   ev("stability", f"bootstrap ARI mean {aris.mean():.3f} over {len(aris)} resamples",
                      supports=aris.mean() >= 0.8, ari=aris)]
        contra = []
        if k_bic != k_sil:
            contra.append(ev("model_selection", f"BIC (k={k_bic}) and silhouette (k={k_sil}) disagree on the number of clusters",
                             supports=False))
        if aris.mean() < 0.8:
            contra.append(ev("stability", f"partition unstable under resampling (mean ARI {aris.mean():.3f})", supports=False))
        status = EpistemicStatus.STATISTICALLY_SUPPORTED if not contra else EpistemicStatus.OBSERVED
        centroids = np.array([X[lab == k].mean(axis=0) for k in range(k_sil)])
        result.summary = f"{k_sil} clusters (silhouette {sil[k_sil]:.3f}, null p={p:.3g}, stability ARI {aris.mean():.2f})."
        result.claims.append(claim(
            f"The observations form {k_sil} clusters in ({', '.join(cols)}) with sizes {sizes}.",
            ClaimType.PATTERN, status, variables=cols,
            assumptions=["rows are exchangeable observations from a mixture of populations",
                         "Euclidean distance on standardised variables is meaningful"],
            limitations=["k-means partitions are convex; elongated or nested clusters may be mis-split",
                         "cluster membership is descriptive and implies no mechanism"],
            falsification=["silhouette on new data from the same source not above the single-Gaussian null",
                           "bootstrap ARI falls below 0.5"],
            support=support, contra=contra,
            uncertainty=[UncertaintyEstimate(quantity="partition stability (ARI)", kind=UncertaintyKind.SAMPLING,
                                             value=float(aris.mean()), lower=float(np.quantile(aris, 0.025)),
                                             upper=float(np.quantile(aris, 0.975)), level=0.95,
                                             method=f"nonparametric bootstrap, {len(aris)} resamples, k-means refit and "
                                                    "ARI against the full-data partition",
                                             interpretation="how reproducible the partition is under resampling; 1 = identical")],
            alternatives=[f"k={k_bic} (Gaussian-mixture BIC)"] if k_bic != k_sil else [],
            data={"k": k_sil, "labels": cap(lab), "cluster_sizes": sizes, "centroids": centroids,
                  "silhouette": sil[k_sil], "p_value": p, "k_bic": k_bic},
        ))

    # ------------------------------------------------------------------ motifs
    def _algo_motifs(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                     result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=40)
        n = len(y)
        if n > 5000:
            raise InputValidationError("motifs supports at most 5000 points (O(n^2)); downsample or window the series")
        m = config_get(request, "window", int(np.clip(n // 20, 8, 200)), lo=4)
        if m > n // 4:
            raise InputValidationError(f"window {m} too long for a series of {n} points (max n/4 = {n // 4})")
        n_sur = config_get(request, "n_surrogates", 19, lo=5, hi=999)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        P, nn_index = matrix_profile(y, m, progress=lambda f: ctx.report(0.3 * f, "matrix profile"))
        i = int(np.argmin(P))
        j = int(nn_index[i])
        d = float(P[i])
        rng = np.random.default_rng(request.random_seed)
        null = []
        for r in range(n_sur):
            ctx.report(0.3 + 0.7 * r / n_sur, "surrogates")
            Ps, _ = matrix_profile(phase_randomize(y, rng), m)
            null.append(float(Ps.min()))
        null = np.asarray(null)
        p = empirical_p(d, null, greater=False)
        # further motifs: next minima outside the exclusion zones of previous ones
        motifs = []
        Pm = P.copy()
        for _ in range(3):
            a = int(np.argmin(Pm))
            if not np.isfinite(Pm[a]):
                break
            b = int(nn_index[a])
            motifs.append({"index_a": min(a, b), "index_b": max(a, b), "distance": float(P[a]),
                           "distance_normalised": float(P[a] / np.sqrt(2 * m))})
            for c in (a, b):
                Pm[max(0, c - m): c + m] = np.inf
        discord = int(np.argmax(np.where(np.isfinite(P), P, -np.inf)))
        result.metrics.update(n=n, window=m, motif_distance=d, null_min_distance_mean=float(null.mean()),
                              null_min_distance_q05=float(np.quantile(null, 0.05)), p_value=p, motifs=motifs,
                              top_discord_index=discord, top_discord_distance=float(P[discord]))
        result.visualizations.append(viz("line", "Matrix profile", np.arange(len(P)), P, "start index", "z-normalised distance"))
        a, b = sorted((i, j))
        result.visualizations.append(viz("line", "Top motif occurrences (z-normalised)", np.arange(m),
                                         (y[a:a + m] - y[a:a + m].mean()) / (y[a:a + m].std() + 1e-12), "offset", "value",
                                         y2=cap((y[b:b + m] - y[b:b + m].mean()) / (y[b:b + m].std() + 1e-12))))
        null_ev = ev("null_model", f"top motif distance {d:.3f} vs phase-randomised surrogates (mean {null.mean():.3f}); "
                     f"p = {p:.3g}", supports=p <= alpha, observed=d, null=null, p_value=p)
        if p > alpha:
            inconclusive(result, f"No motif closer than expected from the power spectrum alone (p={p:.3g}).",
                         f"No repeated motif of length {m} in {name} beyond what its autocorrelation implies.",
                         assumptions=["phase-randomised surrogates represent a linear Gaussian process with the same spectrum"],
                         evidence=[null_ev], variables=[name], data={"window": m, "p_value": p, "motifs": motifs})
            return
        result.summary = f"Motif of length {m} at indices {a} and {b} (distance {d:.3f}, surrogate p={p:.3g})."
        result.claims.append(claim(
            f"{name} contains a repeated motif of length {m} starting at indices {a} and {b}.",
            ClaimType.PATTERN, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name],
            assumptions=["the series is evenly sampled and in time order",
                         "shape similarity after z-normalisation is the relevant notion of repetition"],
            limitations=["a single window length was searched", "the surrogate test has resolution 1/(n_surrogates+1)",
                         "repetition does not identify the generating process"],
            falsification=["the motif does not recur in new data from the same process",
                           "surrogates with the same spectrum produce equally close pairs"],
            support=[null_ev], data={"window": m, "index_a": a, "index_b": b, "distance": d, "p_value": p,
                                     "motifs": motifs, "discord_index": discord},
            validity={"index_range": [0, n - 1]},
        ))

    # ------------------------------------------------------------------ spectral peaks
    def _algo_spectral_peaks(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                             result: DiscoveryResult) -> None:
        y, name = series(request, frame, min_len=32)
        fs = config_get(request, "sampling_rate", 1.0, lo=1e-12)
        alpha = config_get(request, "alpha", 0.01, lo=1e-9, hi=0.5)
        res = periodogram_peaks(y, fs=fs, alpha=alpha)
        add_periodogram(result, res, name)
        result.metrics.update(n=len(y), n_frequencies_tested=res["n_tests"], peaks=res["peaks"])
        if not res["peaks"]:
            inconclusive(result, "No spectral peak exceeds the local background after Bonferroni correction.",
                         f"No periodic component detected in {name}.",
                         assumptions=["even sampling", "locally smooth background spectrum"], variables=[name],
                         data={"n_tests": res["n_tests"], "alpha": alpha})
            return
        result.summary = "Periodic components at period(s) " + ", ".join(f"{pk['period']:.4g}" for pk in res["peaks"]) + "."
        for pk in res["peaks"]:
            result.claims.append(periodic_claim(name, pk, res["n_tests"], ClaimType.PATTERN))

    # ------------------------------------------------------------------ association rules
    def _algo_association_rules(self, request: DiscoveryRequest, frame: pd.DataFrame, ctx: ExecutionContext,
                                result: DiscoveryResult) -> None:
        items = _item_matrix(request, frame)
        n = len(items)
        if n < 20:
            raise InputValidationError("association rules need at least 20 rows")
        min_sup = config_get(request, "min_support", 0.05, lo=1e-4, hi=1.0)
        min_conf = config_get(request, "min_confidence", 0.5, lo=0.0, hi=1.0)
        max_len = config_get(request, "max_len", 3, lo=2, hi=5)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        M = items.to_numpy(dtype=bool)
        names = list(items.columns)
        owner = [c.split("=", 1)[0] for c in names]
        sup1 = M.mean(axis=0)
        frequent: dict[tuple[int, ...], np.ndarray] = {(i,): M[:, i] for i in range(M.shape[1]) if sup1[i] >= min_sup}
        level = dict(frequent)
        for size in range(2, max_len + 1):
            nxt: dict[tuple[int, ...], np.ndarray] = {}
            keys = sorted(level)
            singles = sorted(k[0] for k in frequent if len(k) == 1)
            for key in keys:
                for s in singles:
                    if s <= key[-1] or owner[s] in {owner[k] for k in key}:
                        continue
                    cand = (*key, s)
                    if any(tuple(sub) not in frequent for sub in combinations(cand, size - 1)):
                        continue
                    mask = level[key] & M[:, s]
                    if mask.mean() >= min_sup:
                        nxt[cand] = mask
            frequent.update(nxt)
            level = nxt
            if not nxt:
                break
        rules = []
        for key, mask in frequent.items():
            if len(key) < 2:
                continue
            for c in key:
                ante = tuple(k for k in key if k != c)
                amask = frequent[ante]
                a_n = int(amask.sum())
                both = int(mask.sum())
                c_n = int(M[:, c].sum())
                conf = both / a_n
                if conf < min_conf:
                    continue
                table = [[both, a_n - both], [c_n - both, n - a_n - (c_n - both)]]
                _, pv = stats.fisher_exact(table, alternative="greater")
                # productivity (Webb 2007): every antecedent item must raise P(c) given the other items
                productive = True
                for drop in ante if len(ante) > 1 else ():
                    sub = tuple(k for k in ante if k != drop)
                    smask = frequent[sub]
                    with_d = smask & M[:, drop]
                    without = smask & ~M[:, drop]
                    t2 = [[int((with_d & M[:, c]).sum()), int((with_d & ~M[:, c]).sum())],
                          [int((without & M[:, c]).sum()), int((without & ~M[:, c]).sum())]]
                    if stats.fisher_exact(t2, alternative="greater")[1] >= alpha:
                        productive = False
                        break
                if not productive:
                    continue
                rules.append({"antecedent": [names[k] for k in ante], "consequent": names[c], "support": both / n,
                              "confidence": conf, "lift": conf / (c_n / n), "p_value": float(pv)})
                if len(rules) >= 20000:
                    break
        result.metrics.update(n=n, n_items=len(names), n_frequent_itemsets=len(frequent), n_rules_tested=len(rules))
        if not rules:
            inconclusive(result, "No rule passed the support and confidence filters.",
                         "No association rule found.", assumptions=["rows are independent transactions"])
            return
        rej, q = benjamini_hochberg([r["p_value"] for r in rules], alpha)
        for r, qq, ok in zip(rules, q, rej, strict=True):
            r["q_value"] = float(qq)
            r["significant"] = bool(ok and r["lift"] > 1)
        sig = sorted([r for r in rules if r["significant"]], key=lambda r: (r["q_value"], -r["lift"]))
        result.metrics["rules"] = sorted(rules, key=lambda r: r["q_value"])[:200]
        result.visualizations.append(viz("scatter", "Rules: support vs lift", [r["support"] for r in rules],
                                         [r["lift"] for r in rules], "support", "lift"))
        if not sig:
            inconclusive(result, f"{len(rules)} rules tested; none significant at FDR {alpha}.",
                         "No over-represented co-occurrence of items.", assumptions=["rows are independent transactions"],
                         data={"n_rules_tested": len(rules)})
            return
        result.summary = f"{len(sig)} significant association rule(s) out of {len(rules)} tested (BH FDR {alpha})."
        for r in sig[:20]:
            result.claims.append(claim(
                f"{{{', '.join(r['antecedent'])}}} -> {r['consequent']} (confidence {r['confidence']:.2f}, lift {r['lift']:.2f}).",
                ClaimType.STATISTICAL_ASSOCIATION, EpistemicStatus.STATISTICALLY_SUPPORTED,
                variables=sorted({x.split('=', 1)[0] for x in [*r["antecedent"], r["consequent"]]}),
                assumptions=["rows are independent transactions from one population"],
                limitations=["co-occurrence is not causation", "rule direction is a presentation choice, not a dependence direction"],
                falsification=["lift not above 1 in independent data"],
                support=[ev("statistical_test", f"one-sided Fisher exact p={r['p_value']:.3g}, BH q={r['q_value']:.3g} over "
                            f"{len(rules)} rules", p_value=r["p_value"], q_value=r["q_value"])],
                data=r,
            ))


# ---------------------------------------------------------------------- shared with temporal_discovery
def add_periodogram(result: DiscoveryResult, res: dict[str, Any], name: str) -> None:
    f, P, bg = res["frequencies"], res["power"], res["background"]
    step = max(1, len(f) // 5000)
    result.visualizations.append(viz("line", f"Periodogram of {name}", f[::step], P[::step], "frequency", "power density",
                                     background=cap(bg[::step])))


def periodic_claim(name: str, pk: dict[str, Any], n_tests: int, claim_type: ClaimType):
    return claim(
        f"{name} has a periodic component with period ≈ {pk['period']:.4g} (frequency {pk['frequency']:.4g}).",
        claim_type, EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[name],
        assumptions=["even sampling in time order", "background spectrum varies smoothly around the peak"],
        limitations=["period resolution is limited to one frequency bin "
                     f"(≈ {pk['period_resolution'][0]:.4g} to {pk['period_resolution'][1]:.4g})",
                     "a peak can be a harmonic of another periodic component",
                     "periodicity is descriptive and does not identify its driver"],
        falsification=["the peak is absent from an independent stretch of the series"],
        support=[ev("statistical_test", f"periodogram ratio {pk['ratio']:.1f} over local background; F-test p={pk['p_value']:.3g}, "
                    f"Bonferroni over {n_tests} frequencies p={pk['p_bonferroni']:.3g}", **pk)],
        uncertainty=[UncertaintyEstimate(quantity="period", kind=UncertaintyKind.NUMERICAL, value=pk["period"],
                                         lower=pk["period_resolution"][0], upper=pk["period_resolution"][1],
                                         method="frequency-bin resolution of the periodogram (±1/n in frequency)",
                                         interpretation="range of periods indistinguishable at this record length; not a "
                                                        "statistical confidence interval")],
        data=pk,
    )


def _item_matrix(request: DiscoveryRequest, frame: pd.DataFrame) -> pd.DataFrame:
    cols = list(request.feature_variables) or list(request.target_variables) or list(frame.columns)
    max_levels = int(request.configuration.get("max_levels", 20))
    parts = {}
    for c in cols:
        s = frame[c]
        if c == request.time_variable:
            continue
        if s.dtype == bool:
            parts[str(c)] = s.fillna(False).astype(bool)
        elif pd.api.types.is_numeric_dtype(s):
            vals = set(pd.unique(s.dropna()))
            if vals <= {0, 1}:
                parts[str(c)] = s.fillna(0).astype(int).astype(bool)
        else:
            levels = s.dropna().astype(str).unique()
            if len(levels) > max_levels:
                continue
            for v in levels:
                parts[f"{c}={v}"] = s.astype(str) == v
    if len(parts) < 2:
        raise InputValidationError("association rules need at least two boolean, 0/1 or categorical columns")
    return pd.DataFrame(parts)
