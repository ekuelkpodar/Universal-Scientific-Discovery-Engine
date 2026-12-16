"""Module 24: Dependency Discovery Engine.

Algorithms
----------
``mutual_information``        Pairwise mutual information with the Kraskov-Stögbauer-Grassberger kNN estimator
                              (continuous pairs; scikit-learn's mutual_info_regression reported as a cross-check)
                              or the plug-in estimator (discrete pairs), permutation p-values and
                              Benjamini-Hochberg FDR. Detects nonlinear and non-monotone dependence (e.g. y = x²
                              with Pearson r ≈ 0).
``conditional_independence``  Tests X ⫫ Y | Z with (a) the Fisher-z partial-correlation test and (b) a
                              residualised permutation test: X and Y are regressed on a degree-2 polynomial of Z
                              and the KSG mutual information of the residuals is compared with permutations.
``transfer_entropy``          Binned (equal-frequency) transfer entropy TE(X→Y) = I(Y_t ; X_{t-lag} | Y_{t-1..t-k})
                              for all ordered pairs, with circular-shift surrogates (preserve each series'
                              autocorrelation) for significance, BH across pairs, bias-corrected (surrogate-mean
                              subtracted) effective TE.
``functional_dependency``     Approximate functional dependencies A → B between discrete columns: the g3 measure
                              (fraction of rows consistent with the most frequent B per A value), support counts,
                              and a permutation null that corrects the trivial determinism of high-cardinality A.

Assumptions and limitations
---------------------------
Dependence is not causation; transfer entropy measures directed predictive information, not mechanism.
MI estimators are biased in small samples (permutation nulls calibrate significance, not magnitude).
The residualised CI test assumes the Z-dependence is captured by a quadratic regression. Binned TE
depends on the number of bins and assumes stationarity.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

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
from usde.validation.metrics import benjamini_hochberg

from ._scm import _features
from ._stats import (
    fisher_z_test,
    ksg_mi,
    mi_discrete,
    ordered_time,
    permutation_pvalue,
    transfer_entropy_binned,
)

NOT_CAUSAL = "statistical dependence does not establish causation or mechanism"


def _is_discrete(s: pd.Series, max_unique: int = 20) -> bool:
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return True
    v = s.dropna()
    return bool(v.nunique() <= max_unique and np.all(np.equal(np.mod(v.to_numpy(float), 1), 0)))


class DependencyDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="dependency_discovery",
        number=24,
        name="Dependency Discovery Engine",
        category="causal_and_mechanistic",
        description="Detects general (nonlinear, conditional, directed-temporal and functional) dependencies with "
                    "information-theoretic estimators, permutation/surrogate nulls and FDR control.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("mutual_information", "Mutual information screen", "KSG kNN MI (continuous) or plug-in MI (discrete) with permutation "
                 "tests and BH-FDR.", references=["Kraskov, Stögbauer & Grassberger (2004) Phys. Rev. E 69:066138",
                                                  "Ross (2014) PLoS ONE 9:e87357"],
                 parameters={"k": {"type": "int", "default": 3}, "n_permutations": {"type": "int", "default": 99},
                             "alpha": {"type": "float", "default": 0.05}},
                 limitations=["pairwise only", "estimator bias at small n"]),
            algo("conditional_independence", "Conditional independence tests", "Fisher-z partial correlation and a residualised "
                 "permutation test with KSG MI.", references=["Fisher (1924) Metron 3:329", "Kraskov et al. (2004)"],
                 parameters={"tests": {"type": "list", "description": "[{x, y, given: [...]}]; default target pair given features"},
                             "n_permutations": {"type": "int", "default": 199}},
                 limitations=["Z-dependence modelled by a quadratic regression in the permutation test"]),
            algo("transfer_entropy", "Transfer entropy (binned)", "Plug-in TE on quantile-binned series with circular-shift surrogates.",
                 references=["Schreiber (2000) Phys. Rev. Lett. 85:461", "Bossomaier et al. (2016) An Introduction to Transfer Entropy, Springer"],
                 parameters={"lag": {"type": "int", "default": 1}, "history": {"type": "int", "default": 1},
                             "n_bins": {"type": "int", "default": 3}, "n_surrogates": {"type": "int", "default": 199}},
                 limitations=["coarse binning loses information", "pairwise TE cannot separate indirect or common-driver effects"]),
            algo("functional_dependency", "Functional dependency detection", "g3-based approximate FDs A → B between discrete columns "
                 "with support counts and a permutation null.", references=["Kivinen & Mannila (1995) Theor. Comput. Sci. 149:129",
                                                                            "Mandros, Boley & Vreeken (2017) KDD"],
                 parameters={"tolerance": {"type": "float", "default": 0.02}, "max_unique": {"type": "int", "default": 50},
                             "n_permutations": {"type": "int", "default": 99}},
                 limitations=["single-column left-hand sides only"]),
        ],
        input_schema={"target_variables": "focus variables (optional)", "feature_variables": "columns to screen",
                      "time_variable": "orders rows for transfer entropy"},
        output_claim_types=[ClaimType.DEPENDENCY, ClaimType.NULL_RESULT],
        validation_methodology="detection of y = x² dependence with Pearson ≈ 0, recovery of the driver direction by transfer entropy, "
                               "no findings on independent noise, exact FD recovery on synthetic categorical tables",
        limitations=["dependence is not causation", "permutation tests are computationally heavier for large n"],
        references=["Cover & Thomas (2006) Elements of Information Theory, 2nd ed."],
        resources=ResourceRequirements(typical_runtime_s=5),
        visualizations=["mi_heatmap", "te_network"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)

    def _cols(self, request, frame, numeric_only=True) -> list[str]:
        cols = list(dict.fromkeys([*request.target_variables, *request.feature_variables]))
        if not cols:
            cols = [c for c in (frame.select_dtypes("number").columns if numeric_only else frame.columns) if c != request.time_variable]
        if len(cols) < 2:
            raise InputValidationError("need at least two columns")
        if len(cols) > 40:
            raise InputValidationError("at most 40 columns; select feature_variables")
        return [str(c) for c in cols]

    # ------------------------------------------------------------------ MI
    def _algo_mutual_information(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cols = self._cols(request, frame, numeric_only=False)
        sub = frame[cols].dropna()
        n = len(sub)
        if n < 20:
            raise InputValidationError(f"need at least 20 complete rows, have {n}")
        k = config_get(request, "k", 3, lo=1, hi=20)
        n_perm = config_get(request, "n_permutations", 99, lo=19, hi=2000)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        rng = np.random.default_rng(request.random_seed)
        disc = {c: _is_discrete(sub[c]) for c in cols}
        enc = {c: (pd.factorize(sub[c])[0] if disc[c] else sub[c].to_numpy(float)) for c in cols}
        targets = [t for t in request.target_variables if t in cols]
        pairs = ([(t, c) for t in targets for c in cols if c != t and not (c in targets and cols.index(c) < cols.index(t))]
                 if targets else list(itertools.combinations(cols, 2)))
        rows = []
        for m, (a, b) in enumerate(pairs):
            ctx.report(0.9 * m / len(pairs), f"MI {a}~{b}")
            x, y = enc[a], enc[b]
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                continue
            if disc[a] or disc[b]:
                # put the continuous column (if any) first; the discrete one is permuted
                x, y = (y, x) if disc[a] and not disc[b] else (x, y)
            both_discrete = disc[a] and disc[b]
            est = "plug-in" if both_discrete else ("ksg" if not (disc[a] or disc[b]) else "ksg-mixed (discrete coded as jittered ordinal)")

            def fn(yy: np.ndarray, x: np.ndarray = x, both_discrete: bool = both_discrete) -> float:
                return mi_discrete(x, yy) if both_discrete else ksg_mi(x, yy, k, rng)

            obs = fn(y)
            null = np.array([fn(rng.permutation(y)) for _ in range(n_perm)])
            rec: dict[str, Any] = {"x": a, "y": b, "estimator": est, "mi_nats": obs, "null_mean": float(null.mean()),
                                   "null_q95": float(np.quantile(null, 0.95)), "p_value": permutation_pvalue(obs, null),
                                   "excess_mi": float(obs - null.mean())}
            if not disc[a] and not disc[b]:
                rec["pearson_r"] = float(np.corrcoef(x, y)[0, 1])
                rec["sklearn_mi"] = float(mutual_info_regression(x.reshape(-1, 1), y, n_neighbors=k, random_state=request.random_seed)[0])
                # MI of a bivariate Gaussian with this correlation: excess over it signals nonlinearity
                r = np.clip(rec["pearson_r"], -0.999999, 0.999999)
                rec["gaussian_mi_from_r"] = float(-0.5 * np.log(1 - r ** 2))
            rows.append(rec)
        if not rows:
            raise InputValidationError("no non-constant column pairs")
        rej, q = benjamini_hochberg([r["p_value"] for r in rows], alpha)
        for r, s, qq in zip(rows, rej, q, strict=True):
            r["q_value"], r["significant"] = float(qq), bool(s)
        result.metrics.update(n_samples=n, k=k, n_permutations=n_perm, alpha=alpha, pairs=rows,
                              min_attainable_p=1 / (n_perm + 1))
        result.warnings.append(f"{len(rows)} pairs tested with {n_perm} permutations each; BH-FDR at {alpha}")
        if 1 / (n_perm + 1) * len(rows) > alpha:
            result.warnings.append("too few permutations for the number of pairs: the smallest attainable p-value may not survive "
                                   "BH correction; increase n_permutations")
        result.visualizations.append({"type": "bar", "title": "Excess mutual information over permutation null",
                                      "x": [f"{r['x']}~{r['y']}" for r in rows][:200], "y": [r["excess_mi"] for r in rows][:200],
                                      "x_label": "pair", "y_label": "MI - null mean (nats)"})
        sig = [r for r in rows if r["significant"]]
        if not sig:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No dependence detected among {len(cols)} columns after FDR control."
            result.claims.append(ScientificClaim(statement=f"No pairwise dependence among {', '.join(cols)} survived BH-FDR at {alpha}.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 variables=cols, assumptions=["i.i.d. rows"],
                                                 limitations=["weak dependence may be missed at this sample size"]))
            return
        for r in sorted(sig, key=lambda r: -r["excess_mi"]):
            nonlinear = "pearson_r" in r and r["mi_nats"] > 2 * r["gaussian_mi_from_r"] + r["null_q95"]
            ev = [Evidence(kind="permutation_test", description=f"{r['estimator']} MI = {r['mi_nats']:.4f} nats vs permutation null "
                           f"mean {r['null_mean']:.4f} (95% {r['null_q95']:.4f}); p = {r['p_value']:.3g}, q = {r['q_value']:.3g}",
                           statistic={k2: r[k2] for k2 in ("mi_nats", "null_mean", "p_value", "q_value")})]
            if "sklearn_mi" in r:
                ev.append(Evidence(kind="estimator_cross_check", supports=r["sklearn_mi"] > r["null_q95"],
                                   description=f"scikit-learn mutual_info_regression = {r['sklearn_mi']:.4f} nats",
                                   statistic={"sklearn_mi": r["sklearn_mi"]}))
            contra = [e for e in ev if not e.supports]
            result.claims.append(ScientificClaim(
                statement=f"{r['x']} and {r['y']} are statistically dependent (MI = {r['mi_nats']:.3f} nats"
                          + (f"; Pearson r = {r['pearson_r']:.3f}, dependence is largely nonlinear" if nonlinear else "") + ").",
                claim_type=ClaimType.DEPENDENCY, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[r["x"], r["y"]],
                assumptions=["i.i.d. rows (permutation exchangeability)", "kNN estimator assumes continuous densities (ties jittered)"],
                supporting_evidence=[e for e in ev if e.supports], contradictory_evidence=contra,
                limitations=[NOT_CAUSAL, "MI magnitude is biased in small samples; significance is calibrated by permutation"],
                falsification_criteria=["dependence absent in an independent sample"],
                uncertainty=[UncertaintyEstimate(quantity=f"MI({r['x']};{r['y']})", kind=UncertaintyKind.SAMPLING, value=r["mi_nats"],
                                                 method=f"permutation null distribution ({n_perm} permutations)",
                                                 interpretation="value; the null 95% quantile is the level reachable without dependence",
                                                 details={"null_q95": r["null_q95"]})],
                data={**r, "nonlinear": bool(nonlinear)}))
        result.summary = f"{len(sig)} of {len(rows)} pairs dependent after BH-FDR at {alpha}."

    # ------------------------------------------------------------------ CI
    def _algo_conditional_independence(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        tests_cfg = request.configuration.get("tests")
        if tests_cfg is None:
            if len(request.target_variables) != 2:
                raise InputValidationError("give configuration 'tests' [{x, y, given}] or exactly two target_variables "
                                           "(conditioning set = feature_variables)")
            tests_cfg = [{"x": request.target_variables[0], "y": request.target_variables[1], "given": request.feature_variables}]
        if not isinstance(tests_cfg, list) or not tests_cfg:
            raise InputValidationError("'tests' must be a non-empty list")
        n_perm = config_get(request, "n_permutations", 199, lo=19, hi=5000)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        rng = np.random.default_rng(request.random_seed)
        out = []
        for m, t in enumerate(tests_cfg):
            ctx.report(m / len(tests_cfg), "CI tests")
            if not isinstance(t, dict) or "x" not in t or "y" not in t:
                raise InputValidationError(f"test {t!r} needs keys x and y (and optional given)")
            given = [str(g) for g in (t.get("given") or [])]
            cols = [str(t["x"]), str(t["y"]), *given]
            for c in cols:
                if c not in frame.columns:
                    raise InputValidationError(f"column {c!r} not in dataset")
            M, _ = numeric_matrix(frame, cols, min_rows=max(20, 3 * len(given) + 10))
            n = len(M)
            C = np.corrcoef(M, rowvar=False)
            r_pc, z, p_pc = fisher_z_test(C, n, 0, 1, list(range(2, 2 + len(given))))
            if given:
                F = _features(M[:, 2:], 2 if n > 10 * (1 + len(given)) ** 2 else 1)
                rx = M[:, 0] - F @ np.linalg.lstsq(F, M[:, 0], rcond=None)[0]
                ry = M[:, 1] - F @ np.linalg.lstsq(F, M[:, 1], rcond=None)[0]
            else:
                rx, ry = M[:, 0] - M[:, 0].mean(), M[:, 1] - M[:, 1].mean()
            obs = ksg_mi(rx, ry, 3, rng)
            null = np.array([ksg_mi(rx, rng.permutation(ry), 3, rng) for _ in range(n_perm)])
            p_perm = permutation_pvalue(obs, null)
            out.append({"x": cols[0], "y": cols[1], "given": given, "n": n, "partial_r": r_pc, "fisher_z": z, "p_partial_corr": p_pc,
                        "residual_mi": obs, "residual_mi_null_mean": float(null.mean()), "p_permutation": p_perm})
        # BH over all p-values (two per test)
        ps = [r["p_partial_corr"] for r in out] + [r["p_permutation"] for r in out]
        rej, q = benjamini_hochberg(ps, alpha)
        L = len(out)
        for i, r in enumerate(out):
            r["q_partial_corr"], r["q_permutation"] = float(q[i]), float(q[L + i])
            r["dependent"] = bool(rej[i] or rej[L + i])
        result.metrics.update(tests=out, alpha=alpha, n_permutations=n_perm)
        result.warnings.append("failing to reject conditional independence is not proof of independence (limited power)")
        if L > 1:
            result.warnings.append(f"{2 * L} p-values; BH-FDR at {alpha}")
        for r in out:
            g_txt = f" given {r['given']}" if r["given"] else ""
            ev = [Evidence(kind="statistical_test", supports=r["q_partial_corr"] <= alpha,
                           description=f"partial r = {r['partial_r']:.3f}, Fisher-z p = {r['p_partial_corr']:.3g} (q = {r['q_partial_corr']:.3g})",
                           statistic={"partial_r": r["partial_r"], "p_value": r["p_partial_corr"]}),
                  Evidence(kind="permutation_test", supports=r["q_permutation"] <= alpha,
                           description=f"residual KSG MI = {r['residual_mi']:.4f} vs null mean {r['residual_mi_null_mean']:.4f}, "
                                       f"p = {r['p_permutation']:.3g} (q = {r['q_permutation']:.3g})",
                           statistic={"residual_mi": r["residual_mi"], "p_value": r["p_permutation"]})]
            assumptions = ["i.i.d. rows", "Fisher-z: linear-Gaussian relations",
                           "permutation test: dependence on the conditioning set captured by a polynomial regression"]
            if r["dependent"]:
                result.claims.append(ScientificClaim(
                    statement=f"{r['x']} and {r['y']} are dependent{g_txt}.", claim_type=ClaimType.DEPENDENCY,
                    epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED, variables=[r["x"], r["y"], *r["given"]],
                    assumptions=assumptions, supporting_evidence=[e for e in ev if e.supports],
                    contradictory_evidence=[e for e in ev if not e.supports],
                    limitations=[NOT_CAUSAL, "residual dependence may reflect misspecified regression on the conditioning set"],
                    falsification_criteria=["independence after conditioning on an additional measured variable"], data=r))
            else:
                result.claims.append(ScientificClaim(
                    statement=f"No evidence against {r['x']} ⫫ {r['y']}{g_txt} (conditional independence not rejected).",
                    claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[r["x"], r["y"], *r["given"]],
                    assumptions=assumptions, contradictory_evidence=ev,
                    limitations=["absence of evidence is not evidence of absence"], data=r))
        dep = [r for r in out if r["dependent"]]
        if not dep:
            result.status = RunStatus.INCONCLUSIVE
        result.summary = f"{len(dep)} of {len(out)} tested pairs conditionally dependent; {len(out) - len(dep)} not rejected."

    # ------------------------------------------------------------------ TE
    def _algo_transfer_entropy(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        frame = ordered_time(frame, request.time_variable)
        cols = self._cols(request, frame)
        X, names = numeric_matrix(frame, cols, min_rows=50)
        T, d = X.shape
        lag = config_get(request, "lag", 1, lo=1, hi=max(1, T // 10))
        hist = config_get(request, "history", 1, lo=1, hi=5)
        n_bins = config_get(request, "n_bins", 3, lo=2, hi=10)
        n_sur = config_get(request, "n_surrogates", 199, lo=19, hi=5000)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        if n_bins ** (hist + 2) > T / 5:
            result.warnings.append(f"{n_bins}^{hist + 2} joint states for {T} samples: plug-in TE is strongly biased; reduce n_bins/history")
        rng = np.random.default_rng(request.random_seed)
        rows = []
        pairs = list(itertools.permutations(range(d), 2))
        min_shift = max(lag + hist + 1, T // 20)
        for m, (i, j) in enumerate(pairs):
            ctx.report(0.9 * m / len(pairs), "transfer entropy")
            te = transfer_entropy_binned(X[:, i], X[:, j], k=hist, lag=lag, n_bins=n_bins)
            shifts = rng.integers(min_shift, T - min_shift, size=n_sur) if T > 2 * min_shift + 1 else rng.integers(1, T, size=n_sur)
            null = np.array([transfer_entropy_binned(np.roll(X[:, i], s), X[:, j], k=hist, lag=lag, n_bins=n_bins) for s in shifts])
            rows.append({"source": names[i], "target": names[j], "te_nats": te, "effective_te": float(te - null.mean()),
                         "null_mean": float(null.mean()), "null_q95": float(np.quantile(null, 0.95)), "p_value": permutation_pvalue(te, null)})
        rej, q = benjamini_hochberg([r["p_value"] for r in rows], alpha)
        for r, s, qq in zip(rows, rej, q, strict=True):
            r["q_value"], r["significant"] = float(qq), bool(s)
        by = {(r["source"], r["target"]): r for r in rows}
        for r in rows:
            r["net_te"] = float(r["effective_te"] - by[(r["target"], r["source"])]["effective_te"])
        result.metrics.update(n_samples=T, lag=lag, history=hist, n_bins=n_bins, n_surrogates=n_sur, pairs=rows, alpha=alpha)
        result.visualizations.append({"type": "network", "title": "Significant transfer entropy (directed)",
                                      "nodes": [{"id": n_} for n_ in names],
                                      "edges": [{"source": r["source"], "target": r["target"], "weight": r["effective_te"], "directed": True}
                                                for r in rows if r["significant"]]})
        result.visualizations.append({"type": "heatmap", "title": "Effective TE (row = source, col = target)", "x": names, "y": names,
                                      "z": [[0.0 if a == b else by[(a, b)]["effective_te"] for b in names] for a in names]})
        result.warnings.append("transfer entropy is directed predictive information; common drivers and indirect paths can produce it")
        sig = [r for r in rows if r["significant"]]
        if not sig:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No significant transfer entropy between any ordered pair."
            result.claims.append(ScientificClaim(statement=f"No directed information transfer detected among {', '.join(names)}.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 variables=names, assumptions=["stationary series"],
                                                 limitations=["binning and limited length reduce power"]))
            return
        for r in sorted(sig, key=lambda r: -r["effective_te"]):
            result.claims.append(ScientificClaim(
                statement=f"Information flows from {r['source']} to {r['target']} at lag {lag} (effective TE = {r['effective_te']:.4f} nats, "
                          f"net {r['net_te']:+.4f}).",
                claim_type=ClaimType.DEPENDENCY, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED,
                variables=[r["source"], r["target"]],
                assumptions=["stationary series", f"Markov order {hist} for the target's own history", "equal-frequency binning adequate"],
                supporting_evidence=[Evidence(kind="surrogate_test", description=f"TE = {r['te_nats']:.4f} vs circular-shift surrogates "
                                              f"(mean {r['null_mean']:.4f}, 95% {r['null_q95']:.4f}); p = {r['p_value']:.3g}, q = {r['q_value']:.3g}",
                                              statistic={k2: r[k2] for k2 in ("te_nats", "null_mean", "p_value", "q_value")})],
                limitations=[NOT_CAUSAL, "pairwise TE does not condition on other series (common drivers)"],
                alternatives=[f"a common driver of {r['source']} and {r['target']} with different delays"],
                falsification_criteria=["TE vanishes when conditioning on another measured series"], data=r))
        result.summary = f"{len(sig)} significant directed information flows among {d} series."

    # ------------------------------------------------------------------ FDs
    def _algo_functional_dependency(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        max_unique = config_get(request, "max_unique", 50, lo=2, hi=10000)
        cols = list(dict.fromkeys([*request.target_variables, *request.feature_variables])) or list(frame.columns)
        cols = [str(c) for c in cols if str(c) in frame.columns and _is_discrete(frame[c], max_unique)]
        if len(cols) < 2:
            raise InputValidationError(f"need at least two discrete columns (≤ {max_unique} distinct integer/categorical values)")
        tol = config_get(request, "tolerance", 0.02, lo=0.0, hi=0.5)
        n_perm = config_get(request, "n_permutations", 99, lo=19, hi=2000)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        sub = frame[cols].dropna()
        n = len(sub)
        if n < 10:
            raise InputValidationError("need at least 10 complete rows")
        codes = {c: pd.factorize(sub[c])[0] for c in cols}
        rng = np.random.default_rng(request.random_seed)

        def g3(a: np.ndarray, b: np.ndarray) -> float:
            joint = pd.crosstab(a, b).to_numpy()
            return float(joint.max(axis=1).sum() / len(a))

        rows = []
        pairs = list(itertools.permutations(cols, 2))
        for m, (A, B) in enumerate(pairs):
            ctx.report(m / len(pairs), "functional dependencies")
            a, b = codes[A], codes[B]
            na, nb = len(np.unique(a)), len(np.unique(b))
            if nb < 2 or na == n:
                continue
            score = g3(a, b)
            vals, counts = np.unique(a, return_counts=True)
            support = int(np.sum(counts >= 2))
            null = np.array([g3(a, rng.permutation(b)) for _ in range(n_perm)])
            base = float(null.mean())
            reliable = float((score - base) / (1 - base)) if base < 1 else 0.0
            rows.append({"lhs": A, "rhs": B, "g3": score, "violating_rows": int(round((1 - score) * n)), "n_lhs_values": int(na),
                         "support_values": support, "rows_in_supported_groups": int(counts[counts >= 2].sum()),
                         "null_g3_mean": base, "reliable_score": reliable, "p_value": permutation_pvalue(score, null)})
        if not rows:
            raise InputValidationError("no testable column pairs (all LHS candidates are keys or RHS constant)")
        rej, q = benjamini_hochberg([r["p_value"] for r in rows], alpha)
        for r, s, qq in zip(rows, rej, q, strict=True):
            r["q_value"], r["significant"] = float(qq), bool(s)
            r["holds"] = bool(r["g3"] >= 1 - tol and s and r["support_values"] >= 2)
        result.metrics.update(n_rows=n, tolerance=tol, candidates=rows)
        held = [r for r in rows if r["holds"]]
        # drop FDs implied by transitivity? keep all but mark exact ones
        result.visualizations.append({"type": "bar", "title": "g3 determinism score by candidate FD",
                                      "x": [f"{r['lhs']}→{r['rhs']}" for r in rows][:200], "y": [r["g3"] for r in rows][:200],
                                      "x_label": "candidate", "y_label": "g3 (fraction consistent rows)"})
        if not held:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No functional dependency holds within tolerance with sufficient support."
            result.claims.append(ScientificClaim(statement=f"No (approximate) functional dependency among {', '.join(cols)}.",
                                                 claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED,
                                                 variables=cols, assumptions=["rows are a representative sample"],
                                                 limitations=["only single-column left-hand sides are searched"]))
            return
        for r in sorted(held, key=lambda r: (-r["g3"], -r["support_values"])):
            exact = r["violating_rows"] == 0
            result.claims.append(ScientificClaim(
                statement=f"{r['lhs']} → {r['rhs']}: each value of {r['lhs']} determines {r['rhs']} "
                          + ("exactly" if exact else f"in {r['g3']:.1%} of rows ({r['violating_rows']} violations)")
                          + f" (support: {r['support_values']} repeated {r['lhs']} values).",
                claim_type=ClaimType.DEPENDENCY,
                epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED,
                variables=[r["lhs"], r["rhs"]], assumptions=["the sample is representative of the population of records"],
                supporting_evidence=[Evidence(kind="permutation_test", description=f"g3 = {r['g3']:.4f} vs permutation null {r['null_g3_mean']:.4f} "
                                              f"(reliable score {r['reliable_score']:.3f}); p = {r['p_value']:.3g}, q = {r['q_value']:.3g}",
                                              statistic={k2: r[k2] for k2 in ("g3", "null_g3_mean", "reliable_score", "p_value", "q_value")})],
                limitations=["a dependency in a sample may fail on unseen LHS values", NOT_CAUSAL],
                falsification_criteria=[f"a new record with a known {r['lhs']} value but different {r['rhs']}"], data=r))
        result.summary = f"{len(held)} functional dependencies hold (tolerance {tol})."
