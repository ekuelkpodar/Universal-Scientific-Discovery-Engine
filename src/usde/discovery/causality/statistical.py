"""Module 20: Statistical Discovery Engine.

Algorithms
----------
``association_tests``     Pairwise Pearson and Spearman correlation tests (optionally distance
                          correlation with a permutation p-value) over numeric columns, Benjamini-Hochberg
                          FDR across all tests, effect sizes with Fisher-z and percentile-bootstrap CIs.
``group_comparison``      Outcome differences between the levels of a categorical group column: Welch t-test
                          and Mann-Whitney U (2 groups; Hedges' g with bootstrap CI, rank-biserial r) or one-way
                          ANOVA and Kruskal-Wallis (> 2 groups; eta² / epsilon²), Levene's test, BH across outcomes.
``distribution_fitting``  Maximum-likelihood fits of normal, lognormal, exponential, gamma and Weibull
                          distributions, ranked by AIC (Akaike weights); goodness of fit by the KS statistic with a
                          parametric-bootstrap p-value (Lilliefors-type correction for estimated parameters).
``power_analysis``        Power of the two-sided correlation test (Fisher-z approximation) and the sample size
                          needed to detect given effect sizes, checked by Monte-Carlo simulation.

Assumptions and limitations
---------------------------
Associations are not causal. BH controls the false discovery rate under independence or positive
dependence of the tests. Correlation tests assume i.i.d. rows; autocorrelated series inflate
significance. Distribution fits assume i.i.d. samples from one population.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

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
from usde.uncertainty.bootstrap import bootstrap_ci
from usde.validation.metrics import akaike_weights, benjamini_hochberg

ASSOC_ASSUMPTIONS = ["rows are independent and identically distributed",
                     "Pearson: linear association, approximately bivariate normal for exact p-values",
                     "Spearman: monotone association"]
NOT_CAUSAL = "statistical association only; it does not establish causation or its direction"

DISTRIBUTIONS = {
    "normal": (stats.norm, {}),
    "lognormal": (stats.lognorm, {"floc": 0}),
    "exponential": (stats.expon, {"floc": 0}),
    "gamma": (stats.gamma, {"floc": 0}),
    "weibull": (stats.weibull_min, {"floc": 0}),
}
POSITIVE_ONLY = {"lognormal", "exponential", "gamma", "weibull"}


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Székely-Rizzo-Bakirov sample distance correlation (V-statistic)."""
    def centred(a):
        D = np.abs(a[:, None] - a[None, :])
        return D - D.mean(axis=0) - D.mean(axis=1)[:, None] + D.mean()
    A, B = centred(np.asarray(x, float)), centred(np.asarray(y, float))
    dcov = (A * B).mean()
    dvx, dvy = (A * A).mean(), (B * B).mean()
    return float(np.sqrt(max(dcov, 0) / np.sqrt(dvx * dvy))) if dvx > 0 and dvy > 0 else 0.0


def fisher_ci(r: float, n: int, level: float = 0.95) -> tuple[float, float]:
    if n <= 3:
        return -1.0, 1.0
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    h = stats.norm.ppf(0.5 + level / 2) / np.sqrt(n - 3)
    return float(np.tanh(z - h)), float(np.tanh(z + h))


def corr_power(r: float, n: int, alpha: float = 0.05) -> float:
    """Power of the two-sided test of rho = 0 when the true correlation is r (Fisher-z approximation)."""
    if n <= 3:
        return float("nan")
    zc = stats.norm.ppf(1 - alpha / 2)
    delta = np.arctanh(abs(r)) * np.sqrt(n - 3)
    return float(stats.norm.sf(zc - delta) + stats.norm.cdf(-zc - delta))


def corr_n_required(r: float, alpha: float = 0.05, power: float = 0.8) -> int:
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(((za + zb) / np.arctanh(abs(r))) ** 2 + 3))


class StatisticalDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="statistical_discovery",
        number=20,
        name="Statistical Discovery Engine",
        category="causal_and_mechanistic",
        description="Classical statistical discovery: multiple-testing-controlled association screens, group comparisons, "
                    "distribution identification and power analysis, each with effect sizes and uncertainty.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular"],
        algorithms=[
            algo("association_tests", "Pairwise association tests with FDR", "Pearson, Spearman (and optional distance correlation) "
                 "for all numeric pairs, Benjamini-Hochberg, Fisher-z and bootstrap CIs.",
                 references=["Benjamini & Hochberg (1995) JRSS-B 57:289", "Székely, Rizzo & Bakirov (2007) Ann. Stat. 35:2769"],
                 parameters={"alpha": {"type": "float", "default": 0.05}, "distance_correlation": {"type": "bool", "default": False},
                             "n_bootstrap": {"type": "int", "default": 200}, "n_permutations": {"type": "int", "default": 199}},
                 limitations=["pairwise only; confounded associations are reported as associations"]),
            algo("group_comparison", "Group comparisons", "Welch t / Mann-Whitney (2 groups) or ANOVA / Kruskal-Wallis (>2) with "
                 "effect sizes and BH across outcomes.",
                 references=["Welch (1947) Biometrika 34:28", "Mann & Whitney (1947) Ann. Math. Stat. 18:50", "Kruskal & Wallis (1952) JASA 47:583"],
                 parameters={"group": {"type": "str", "description": "categorical group column (auto-detected otherwise)"},
                             "alpha": {"type": "float", "default": 0.05}}),
            algo("distribution_fitting", "Distribution fitting", "MLE fits of normal/lognormal/exponential/gamma/Weibull ranked by AIC, "
                 "KS goodness of fit with parametric-bootstrap p-values.",
                 references=["Akaike (1974) IEEE TAC 19:716", "Lilliefors (1967) JASA 62:399"],
                 parameters={"distributions": {"type": "list[str]", "default": list(DISTRIBUTIONS)},
                             "n_bootstrap": {"type": "int", "default": 99}}),
            algo("power_analysis", "Power analysis for correlation tests", "Fisher-z power and required n, verified by simulation.",
                 references=["Cohen (1988) Statistical Power Analysis for the Behavioral Sciences, 2nd ed.",
                             "Hoenig & Heisey (2001) Am. Stat. 55:19"],
                 parameters={"effect_sizes": {"type": "list[float]", "default": [0.1, 0.3, 0.5]},
                             "alpha": {"type": "float", "default": 0.05}, "power": {"type": "float", "default": 0.8}}),
        ],
        input_schema={"feature_variables": "numeric columns to screen", "target_variables": "outcomes (group comparison / fitting)",
                      "configuration.group": "categorical column for group comparisons"},
        output_claim_types=[ClaimType.STATISTICAL_ASSOCIATION, ClaimType.MODEL_SELECTION, ClaimType.EXPERIMENT_DESIGN,
                            ClaimType.NULL_RESULT],
        validation_methodology="recovery of planted correlations and group shifts, FDR behaviour on pure-noise columns, "
                               "distribution recovery from simulated samples, Monte-Carlo verification of power formulas",
        limitations=["associations are not causal", "i.i.d. rows assumed", "multiple testing is corrected only within a run"],
        references=["Wasserman (2004) All of Statistics, Springer"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["association_heatmap", "effect_sizes", "distribution_fit"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)

    # ------------------------------------------------------------------ associations
    def _algo_association_tests(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        numeric = list(frame.select_dtypes("number").columns)
        cols = [*request.target_variables, *[c for c in request.feature_variables if c not in request.target_variables]]
        if request.target_variables and not request.feature_variables:
            # target(s) only: test them against every other numeric column (time column excluded)
            cols += [c for c in numeric if c not in cols and c != request.time_variable]
        if not cols:
            cols = numeric
        if len(cols) < 2:
            raise InputValidationError("association tests need at least two numeric columns")
        if len(cols) > 60:
            raise InputValidationError("at most 60 columns (1770 pairs); select feature_variables")
        X, names = numeric_matrix(frame, cols, min_rows=8)
        n = len(X)
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        use_dcor = config_get(request, "distance_correlation", False) and n <= 2000
        n_perm = config_get(request, "n_permutations", 199, lo=19, hi=5000)
        n_boot = config_get(request, "n_bootstrap", 200, lo=0, hi=5000)
        rng = np.random.default_rng(request.random_seed)
        if targets := [t for t in request.target_variables if t in names]:
            pairs = [(names.index(t), j) for t in targets for j in range(len(names)) if names[j] not in targets]
            pairs += [(names.index(a), names.index(b)) for a, b in itertools.combinations(targets, 2)]
        else:
            pairs = list(itertools.combinations(range(len(names)), 2))
        rows = []
        for m, (i, j) in enumerate(pairs):
            ctx.report(0.6 * m / max(len(pairs), 1), "association tests")
            x, y = X[:, i], X[:, j]
            if x.std() == 0 or y.std() == 0:
                continue
            pr, pp = stats.pearsonr(x, y)
            sr, sp_ = stats.spearmanr(x, y)
            rows.append({"x": names[i], "y": names[j], "method": "pearson", "statistic": float(pr), "p_value": float(pp), "i": i, "j": j})
            rows.append({"x": names[i], "y": names[j], "method": "spearman", "statistic": float(sr), "p_value": float(sp_), "i": i, "j": j})
            if use_dcor:
                dc = distance_correlation(x, y)
                null = np.array([distance_correlation(x, rng.permutation(y)) for _ in range(n_perm)])
                rows.append({"x": names[i], "y": names[j], "method": "distance_correlation", "statistic": dc,
                             "p_value": float((1 + np.sum(null >= dc)) / (1 + n_perm)), "i": i, "j": j})
        if not rows:
            raise InputValidationError("no testable (non-constant) column pairs")
        rej, q = benjamini_hochberg([r["p_value"] for r in rows], alpha)
        for r, s, qq in zip(rows, rej, q, strict=True):
            r["q_value"], r["significant"] = float(qq), bool(s)
        by_pair: dict[tuple[int, int], list[dict]] = {}
        for r in rows:
            by_pair.setdefault((r["i"], r["j"]), []).append(r)
        n_tests = len(rows)
        result.metrics.update(n_samples=n, n_tests=n_tests, alpha=alpha, tests=[{k: v for k, v in r.items() if k not in ("i", "j")}
                                                                                 for r in rows][:3000])
        result.warnings.append(f"{n_tests} tests; Benjamini-Hochberg FDR at {alpha} (expected false discoveries among "
                               f"rejections ≤ {alpha:.0%})")
        if n < 30:
            result.warnings.append(f"small sample (n={n}); correlation estimates are imprecise")
        C = np.corrcoef(X, rowvar=False)
        result.visualizations.append({"type": "heatmap", "title": "Pearson correlation matrix", "x": names, "y": names,
                                      "z": np.nan_to_num(C).round(4).tolist()})
        sig_pairs = [(k, v) for k, v in by_pair.items() if any(r["significant"] for r in v)]
        if not sig_pairs:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No association survived FDR control at {alpha} across {n_tests} tests."
            result.claims.append(ScientificClaim(
                statement=f"No pairwise association among {len(names)} variables survived Benjamini-Hochberg FDR at {alpha}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=ASSOC_ASSUMPTIONS, limitations=["limited power for weak or non-monotone associations"]))
            return
        effects = []
        for (i, j), tests in sorted(sig_pairs, key=lambda kv: min(r["q_value"] for r in kv[1])):
            x, y = X[:, i], X[:, j]
            pear = next(r for r in tests if r["method"] == "pearson")
            spear = next(r for r in tests if r["method"] == "spearman")
            primary = min(tests, key=lambda r: r["q_value"])
            lo_f, hi_f = fisher_ci(pear["statistic"], n)
            unc = [UncertaintyEstimate(quantity=f"Pearson r({names[i]}, {names[j]})", kind=UncertaintyKind.SAMPLING,
                                       value=pear["statistic"], lower=lo_f, upper=hi_f, level=0.95,
                                       method="Fisher z-transformation (bivariate normal approximation)",
                                       interpretation="95% confidence interval for the population Pearson correlation")]
            if n_boot > 0:
                b = bootstrap_ci(lambda idx, x=x, y=y: stats.spearmanr(x[idx], y[idx])[0], n, n_boot=n_boot,
                                 seed=request.random_seed + i * 1000 + j)
                unc.append(UncertaintyEstimate(quantity=f"Spearman rho({names[i]}, {names[j]})", kind=UncertaintyKind.SAMPLING,
                                               value=spear["statistic"], lower=float(b["lower"]), upper=float(b["upper"]), level=0.95,
                                               method=f"nonparametric percentile bootstrap over rows, {b['n_successful']} resamples",
                                               interpretation="95% interval for the population Spearman correlation (i.i.d. rows)"))
            effects.append((names[i], names[j], pear["statistic"]))
            nonsig = [r for r in tests if not r["significant"]]
            result.claims.append(ScientificClaim(
                statement=f"{names[i]} and {names[j]} are associated ({primary['method']} = {primary['statistic']:.3f}, "
                          f"BH q = {primary['q_value']:.2e}).",
                claim_type=ClaimType.STATISTICAL_ASSOCIATION, epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED,
                variables=[names[i], names[j]], assumptions=ASSOC_ASSUMPTIONS,
                supporting_evidence=[Evidence(kind="statistical_test", description=f"{r['method']} = {r['statistic']:.3f}, p = "
                                              f"{r['p_value']:.2e}, q = {r['q_value']:.2e}",
                                              statistic={k: r[k] for k in ("method", "statistic", "p_value", "q_value")})
                                     for r in tests if r["significant"]],
                contradictory_evidence=[Evidence(kind="statistical_test", supports=False, description=f"{r['method']} not significant "
                                                 f"after FDR (q = {r['q_value']:.2e})", statistic={"q_value": r["q_value"]}) for r in nonsig],
                limitations=[NOT_CAUSAL, "may be produced by a common cause, selection or autocorrelation"],
                alternatives=[f"confounding by an unmeasured variable affecting both {names[i]} and {names[j]}"],
                falsification_criteria=["association disappears in an independent sample", "association vanishes after adjustment for a confounder"],
                validity_domain={names[i]: [float(x.min()), float(x.max())], names[j]: [float(y.min()), float(y.max())]},
                uncertainty=unc, data={"tests": [{k: v for k, v in r.items() if k not in ("i", "j")} for r in tests]}))
        result.visualizations.append({"type": "bar", "title": "Significant associations (Pearson r)",
                                      "x": [f"{a}~{b}" for a, b, _ in effects[:100]], "y": [e for _, _, e in effects[:100]],
                                      "x_label": "pair", "y_label": "Pearson r"})
        result.summary = f"{len(sig_pairs)} of {len(by_pair)} variable pairs associated after BH-FDR at {alpha}."

    # ------------------------------------------------------------------ groups
    def _group_column(self, request, frame) -> str:
        g = request.configuration.get("group")
        if g is not None:
            if g not in frame.columns:
                raise InputValidationError(f"group column {g!r} not in dataset")
            return str(g)
        for c in frame.columns:
            s = frame[c]
            categorical = not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
            if categorical and 2 <= s.nunique() <= 20:
                return str(c)
        raise InputValidationError("no categorical group column found; set configuration 'group'")

    def _algo_group_comparison(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        gcol = self._group_column(request, frame)
        outcomes = request.target_variables or [c for c in frame.select_dtypes("number").columns if c != gcol]
        if not outcomes:
            raise InputValidationError("no numeric outcome columns")
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        levels = [lv for lv in pd.unique(frame[gcol].dropna())]
        if len(levels) < 2:
            raise InputValidationError(f"group column {gcol!r} has fewer than two levels")
        if len(levels) > 50:
            raise InputValidationError(f"group column {gcol!r} has {len(levels)} levels; at most 50")
        rows = []
        for m, out in enumerate(outcomes):
            ctx.report(m / len(outcomes), f"comparing {out}")
            y = pd.to_numeric(frame[out], errors="coerce")
            groups = [y[frame[gcol] == lv].dropna().to_numpy(float) for lv in levels]
            keep = [(lv, g) for lv, g in zip(levels, groups, strict=True) if len(g) >= 2]
            if len(keep) < 2:
                continue
            lvls, gs = [str(k[0]) for k in keep], [k[1] for k in keep]
            rec: dict[str, Any] = {"outcome": out, "levels": lvls, "n": [len(g) for g in gs],
                                   "means": [float(g.mean()) for g in gs], "sds": [float(g.std(ddof=1)) for g in gs]}
            if all(np.ptp(g) == 0 for g in gs) and len({float(g[0]) for g in gs}) == 1:
                continue
            lev = stats.levene(*gs)
            rec["levene_p"] = float(lev.pvalue)
            if len(gs) == 2:
                a, b = gs
                t = stats.ttest_ind(a, b, equal_var=False)
                u = stats.mannwhitneyu(a, b, alternative="two-sided")
                sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
                J = 1 - 3 / (4 * (len(a) + len(b)) - 9)
                g_eff = float(J * (a.mean() - b.mean()) / sp) if sp > 0 else float("nan")
                rec.update(test="welch_t", statistic=float(t.statistic), p_value=float(t.pvalue),
                           nonparametric_test="mann_whitney_u", nonparametric_p=float(u.pvalue), effect_size_name="hedges_g",
                           effect_size=g_eff, rank_biserial=float(1 - 2 * u.statistic / (len(a) * len(b))))
                rng = np.random.default_rng(request.random_seed + m)
                draws = []
                for _ in range(config_get(request, "n_bootstrap", 200, lo=0, hi=5000)):
                    aa, bb = rng.choice(a, len(a)), rng.choice(b, len(b))
                    s2 = np.sqrt(((len(a) - 1) * aa.var(ddof=1) + (len(b) - 1) * bb.var(ddof=1)) / (len(a) + len(b) - 2))
                    if s2 > 0:
                        draws.append(J * (aa.mean() - bb.mean()) / s2)
                if draws:
                    rec["effect_ci95"] = [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
            else:
                f = stats.f_oneway(*gs)
                k = stats.kruskal(*gs)
                allv = np.concatenate(gs)
                ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in gs)
                ss_total = float(np.sum((allv - allv.mean()) ** 2))
                N = len(allv)
                rec.update(test="one_way_anova", statistic=float(f.statistic), p_value=float(f.pvalue),
                           nonparametric_test="kruskal_wallis", nonparametric_p=float(k.pvalue), effect_size_name="eta_squared",
                           effect_size=float(ss_between / ss_total) if ss_total > 0 else float("nan"),
                           epsilon_squared=float(k.statistic / ((N ** 2 - 1) / (N + 1))))
            rows.append(rec)
        if not rows:
            raise InputValidationError("no outcome has at least two groups with two or more observations")
        rej, q = benjamini_hochberg([r["p_value"] for r in rows], alpha)
        rej_np, q_np = benjamini_hochberg([r["nonparametric_p"] for r in rows], alpha)
        for r, s, qq, s2, q2 in zip(rows, rej, q, rej_np, q_np, strict=True):
            r.update(q_value=float(qq), significant=bool(s), nonparametric_q=float(q2), nonparametric_significant=bool(s2))
        result.metrics.update(group_column=gcol, levels=[str(lv) for lv in levels], comparisons=rows, alpha=alpha)
        result.visualizations.append({"type": "bar", "title": f"Effect sizes by outcome (groups: {gcol})",
                                      "x": [r["outcome"] for r in rows], "y": [r["effect_size"] for r in rows],
                                      "x_label": "outcome", "y_label": rows[0]["effect_size_name"]})
        if len(rows) > 1:
            result.warnings.append(f"{len(rows)} outcomes compared; Benjamini-Hochberg FDR at {alpha}")
        sig = [r for r in rows if r["significant"] or r["nonparametric_significant"]]
        if not sig:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No outcome differs between levels of {gcol} after FDR control."
            result.claims.append(ScientificClaim(
                statement=f"No outcome differs significantly between the levels of {gcol}.", claim_type=ClaimType.NULL_RESULT,
                epistemic_status=EpistemicStatus.UNRESOLVED, variables=[gcol, *[r["outcome"] for r in rows]],
                assumptions=["independent observations within and between groups"],
                limitations=["absence of a detected difference is not equivalence; consider an equivalence test"]))
            return
        for r in sig:
            both = r["significant"] and r["nonparametric_significant"]
            ev = [Evidence(kind="statistical_test", supports=r["significant"], description=f"{r['test']}: statistic {r['statistic']:.3f}, "
                           f"p = {r['p_value']:.2e}, q = {r['q_value']:.2e}", statistic={"p_value": r["p_value"], "q_value": r["q_value"]}),
                  Evidence(kind="statistical_test", supports=r["nonparametric_significant"], description=f"{r['nonparametric_test']}: "
                           f"p = {r['nonparametric_p']:.2e}, q = {r['nonparametric_q']:.2e}",
                           statistic={"p_value": r["nonparametric_p"], "q_value": r["nonparametric_q"]})]
            unc = []
            if "effect_ci95" in r:
                unc.append(UncertaintyEstimate(quantity=f"Hedges' g of {r['outcome']} ({r['levels'][0]} - {r['levels'][1]})",
                                               kind=UncertaintyKind.SAMPLING, value=r["effect_size"], lower=r["effect_ci95"][0],
                                               upper=r["effect_ci95"][1], level=0.95,
                                               method="stratified percentile bootstrap within groups",
                                               interpretation="95% interval for the standardised mean difference"))
            lims = [NOT_CAUSAL + " unless groups were randomly assigned"]
            if r["levene_p"] < 0.05:
                lims.append("unequal variances (Levene p < 0.05); Welch/Kruskal results preferred over classical ANOVA")
            result.claims.append(ScientificClaim(
                statement=f"{r['outcome']} differs between levels of {gcol} ({r['effect_size_name']} = {r['effect_size']:.3f}; "
                          f"means {dict(zip(r['levels'], [round(m, 4) for m in r['means']], strict=True))}).",
                claim_type=ClaimType.STATISTICAL_ASSOCIATION,
                epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED if both else EpistemicStatus.PROPOSED,
                variables=[gcol, r["outcome"]], assumptions=["independent observations", "parametric test: approximately normal group means"],
                supporting_evidence=[e for e in ev if e.supports], contradictory_evidence=[e for e in ev if not e.supports],
                limitations=lims, falsification_criteria=["difference absent in a replication sample"],
                uncertainty=unc, data=r))
        result.summary = f"{len(sig)} of {len(rows)} outcomes differ between levels of {gcol} (BH-FDR {alpha})."

    # ------------------------------------------------------------------ distributions
    def _algo_distribution_fitting(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        cols = request.target_variables or list(frame.select_dtypes("number").columns)[:10]
        if not cols:
            raise InputValidationError("no numeric columns to fit")
        names = request.configuration.get("distributions") or list(DISTRIBUTIONS)
        bad = [d for d in names if d not in DISTRIBUTIONS]
        if bad:
            raise InputValidationError(f"unknown distributions {bad}; available: {list(DISTRIBUTIONS)}")
        n_boot = config_get(request, "n_bootstrap", 99, lo=0, hi=2000)
        rng = np.random.default_rng(request.random_seed)
        fits_all = {}
        for ci, col in enumerate(cols):
            ctx.report(ci / len(cols), f"fitting {col}")
            x = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy(float)
            if len(x) < 20:
                raise InputValidationError(f"column {col!r} needs at least 20 values, has {len(x)}")
            if np.ptp(x) == 0:
                raise InputValidationError(f"column {col!r} is constant")
            fits = []
            for d in names:
                if d in POSITIVE_ONLY and np.any(x <= 0):
                    continue
                dist, kw = DISTRIBUTIONS[d]
                try:
                    with np.errstate(all="ignore"):
                        params = dist.fit(x, **kw)
                    ll = float(np.sum(dist.logpdf(x, *params)))
                except Exception:  # noqa: BLE001 - a failed fit is skipped and recorded
                    fits.append({"distribution": d, "error": "fit failed"})
                    continue
                if not np.isfinite(ll):
                    continue
                k = len(params) - (1 if "floc" in kw else 0)
                ks = stats.kstest(x, dist.cdf, args=params)
                fits.append({"distribution": d, "params": [float(p) for p in params], "loglik": ll, "k": k,
                             "aic": float(2 * k - 2 * ll), "ks_statistic": float(ks.statistic), "ks_p_naive": float(ks.pvalue)})
            ok = [f for f in fits if "aic" in f]
            if not ok:
                continue
            w = akaike_weights([f["aic"] for f in ok])
            for f, wi in zip(ok, w, strict=True):
                f["akaike_weight"] = float(wi)
            ok.sort(key=lambda f: f["aic"])
            best = ok[0]
            dist, kw = DISTRIBUTIONS[best["distribution"]]
            # parametric bootstrap of the KS statistic with re-estimated parameters (Lilliefors-type)
            null_ks = []
            for _ in range(n_boot):
                xs = dist.rvs(*best["params"], size=len(x), random_state=rng)
                try:
                    with np.errstate(all="ignore"):
                        pb = dist.fit(xs, **kw)
                    null_ks.append(stats.kstest(xs, dist.cdf, args=pb).statistic)
                except Exception:  # noqa: BLE001
                    continue
            best["ks_p_bootstrap"] = float((1 + np.sum(np.asarray(null_ks) >= best["ks_statistic"])) / (1 + len(null_ks))) if null_ks else None
            fits_all[col] = ok
            gof_p = best["ks_p_bootstrap"] if best["ks_p_bootstrap"] is not None else best["ks_p_naive"]
            gof_ok = gof_p > 0.05
            dominant = best["akaike_weight"] > 0.9
            hist, edges = np.histogram(x, bins=min(50, max(10, len(x) // 20)), density=True)
            mids = (edges[:-1] + edges[1:]) / 2
            if len(result.visualizations) < 3:
                result.visualizations.append({"type": "line", "title": f"{col}: histogram density vs fitted {best['distribution']}",
                                              "x": mids.tolist(), "y": hist.tolist(), "y2": dist.pdf(mids, *best["params"]).tolist(),
                                              "x_label": col, "y_label": "density"})
            ev = [Evidence(kind="model_comparison", description="AIC ranking: " + ", ".join(f"{f['distribution']} {f['aic']:.1f} "
                           f"(w={f['akaike_weight']:.2f})" for f in ok), statistic={"akaike_weight": best["akaike_weight"]})]
            gof_ev = Evidence(kind="goodness_of_fit", supports=gof_ok,
                              description=f"KS D = {best['ks_statistic']:.4f}, parametric-bootstrap p = {gof_p:.3f}",
                              statistic={"ks_statistic": best["ks_statistic"], "p_value": gof_p})
            if not gof_ok:
                result.claims.append(ScientificClaim(
                    statement=f"None of {', '.join(f['distribution'] for f in ok)} adequately describes {col} "
                              f"(best: {best['distribution']}, KS bootstrap p = {gof_p:.3f}).",
                    claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[col],
                    assumptions=["i.i.d. sample"], contradictory_evidence=[gof_ev], supporting_evidence=ev,
                    limitations=["the true distribution may be a mixture or outside the candidate set"], data={"fits": ok}))
                continue
            result.claims.append(ScientificClaim(
                statement=f"{col} is best described by a {best['distribution']} distribution with parameters "
                          f"{[round(p, 5) for p in best['params']]} (Akaike weight {best['akaike_weight']:.2f}).",
                claim_type=ClaimType.MODEL_SELECTION,
                epistemic_status=EpistemicStatus.STATISTICALLY_SUPPORTED if dominant else EpistemicStatus.PROPOSED,
                variables=[col], assumptions=["i.i.d. sample from a single population", "candidate set contains a good approximation"],
                supporting_evidence=[*ev, gof_ev],
                limitations=["passing a goodness-of-fit test does not prove the distribution; tails are weakly constrained",
                             "scipy parameterisation (shape, loc, scale) is reported"],
                alternatives=[f["distribution"] for f in ok[1:3]],
                falsification_criteria=["goodness-of-fit rejection on a larger sample", "systematic tail deviations in a Q-Q plot"],
                validity_domain={col: [float(x.min()), float(x.max())]}, data={"best": best, "fits": ok}))
        result.metrics["fits"] = fits_all
        sup = [c for c in result.claims if c.claim_type == ClaimType.MODEL_SELECTION]
        if not sup:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No candidate distribution fitted adequately."
        else:
            result.summary = "; ".join(f"{c.variables[0]}: {c.data['best']['distribution']}" for c in sup)

    # ------------------------------------------------------------------ power
    def _algo_power_analysis(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        power = config_get(request, "power", 0.8, lo=0.05, hi=0.9999)
        effects = request.configuration.get("effect_sizes", [0.1, 0.3, 0.5])
        try:
            effects = [float(e) for e in (effects if isinstance(effects, list) else [effects])]
        except (TypeError, ValueError):
            raise InputValidationError("effect_sizes must be numbers in (0, 1)") from None
        if not effects or any(not 0 < abs(e) < 1 for e in effects):
            raise InputValidationError("effect_sizes must be correlations with 0 < |r| < 1")
        n_rows = int(len(frame))
        rng = np.random.default_rng(request.random_seed)
        n_sim = config_get(request, "n_simulations", 1000, lo=100, hi=20000)
        table = []
        for e in effects:
            n_req = corr_n_required(e, alpha, power)
            xs = rng.standard_normal((n_sim, n_req))
            ys = e * xs + np.sqrt(1 - e ** 2) * rng.standard_normal((n_sim, n_req))
            xs -= xs.mean(axis=1, keepdims=True)
            ys -= ys.mean(axis=1, keepdims=True)
            rs = np.clip((xs * ys).sum(1) / np.sqrt((xs ** 2).sum(1) * (ys ** 2).sum(1)), -0.999999, 0.999999)
            tt = rs * np.sqrt((n_req - 2) / (1 - rs ** 2))
            hits = int(np.sum(2 * stats.t.sf(np.abs(tt), n_req - 2) < alpha))
            table.append({"effect_size_r": e, "n_required": n_req, "simulated_power_at_n_required": hits / n_sim,
                          "power_at_current_n": corr_power(e, n_rows, alpha), "current_n": n_rows})
        result.metrics.update(alpha=alpha, target_power=power, table=table)
        result.visualizations.append({"type": "line", "title": "Required n vs effect size (two-sided correlation test)",
                                      "x": [t["effect_size_r"] for t in table], "y": [t["n_required"] for t in table],
                                      "x_label": "|r|", "y_label": f"n for power {power}"})
        cols = [*request.target_variables, *request.feature_variables]
        if len(cols) >= 2:
            X, names = numeric_matrix(frame, cols[:2], min_rows=4)
            r_obs = float(np.corrcoef(X[:, 0], X[:, 1])[0, 1])
            result.metrics["observed_r"] = r_obs
            result.warnings.append("power computed from an observed effect size ('post-hoc power') is a transformation of the "
                                   "p-value and is uninformative about the study (Hoenig & Heisey 2001)")
        for t in table:
            ok = abs(t["simulated_power_at_n_required"] - power) < 0.05
            ev = Evidence(kind="simulation", supports=ok, description=f"Monte-Carlo power at n={t['n_required']}: "
                          f"{t['simulated_power_at_n_required']:.3f} ({n_sim} bivariate-normal simulations)",
                          statistic={"simulated_power": t["simulated_power_at_n_required"]})
            result.claims.append(ScientificClaim(
                statement=f"Detecting a correlation of |r| = {abs(t['effect_size_r'])} with power {power} at two-sided alpha {alpha} "
                          f"requires n ≈ {t['n_required']} (current n = {n_rows} gives power {t['power_at_current_n']:.3f}).",
                claim_type=ClaimType.EXPERIMENT_DESIGN,
                epistemic_status=EpistemicStatus.MODEL_SUPPORTED if ok else EpistemicStatus.PROPOSED,
                variables=cols[:2], assumptions=["bivariate normal data", "Fisher-z approximation", "i.i.d. rows", "single test (no multiplicity)"],
                supporting_evidence=[ev] if ok else [], contradictory_evidence=[] if ok else [ev],
                limitations=["multiple testing raises the required n", "non-normal data change power"],
                falsification_criteria=["simulated power at the computed n deviates from the target"], data=t))
        result.summary = "; ".join(f"|r|={t['effect_size_r']}: n={t['n_required']}" for t in table)
