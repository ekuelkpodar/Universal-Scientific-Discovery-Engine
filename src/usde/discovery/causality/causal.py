"""Module 17: Causal Discovery Engine.

Algorithms
----------
``pc``            Stable PC algorithm (Colombo & Maathuis 2014) with Fisher-z partial-correlation
                  conditional-independence tests, conflict-aware v-structure orientation and Meek's
                  rules R1-R3. Output: a CPDAG (Markov equivalence class). Directed edges are reported
                  as causal claims under assumptions; undirected edges as unresolved orientation.
``granger``       Pairwise-conditional Granger causality in a VAR(p) fitted to all selected series; the
                  lag order is chosen by AIC/BIC, each ordered pair gets an F-test and p-values are
                  Benjamini-Hochberg corrected across pairs. Output: a directed graph of predictive
                  (Granger) influences.
``direct_lingam`` DirectLiNGAM (Shimizu et al. 2011) with the pairwise likelihood-ratio entropy measure
                  (Hyvärinen & Smith 2013), implemented in numpy; edges pruned by OLS t-tests + BH.
                  Output: a DAG under LiNGAM assumptions (linear, acyclic, non-Gaussian independent
                  noise). EXPERIMENTAL.
``notears``       NOTEARS linear (Zheng et al. 2018): continuous optimisation with the acyclicity
                  constraint tr(exp(W∘W)) = d, augmented Lagrangian + L-BFGS-B. EXPERIMENTAL; results
                  depend on variable scaling (Reisach et al. 2021).
``ges``, ``fci``  Wrappers around causal-learn (optional dependency ``causal-learn``). GES returns a
                  CPDAG; FCI returns a PAG that allows latent confounders.

Assumptions and limitations
---------------------------
Constraint-based results assume causal sufficiency (except FCI), faithfulness, i.i.d. samples and,
for the Fisher-z test, linear-Gaussian relations. Observational data can identify edge orientations
only up to the Markov equivalence class; unmeasured confounders can create spurious edges. All
causal claims are therefore at most ``CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS``.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy import stats
from scipy.linalg import expm
from scipy.optimize import minimize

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
)
from usde.core.module import BaseDiscoveryModule, algo, config_get, numeric_matrix
from usde.validation.metrics import benjamini_hochberg

from ._graph import dag_to_cpdag, edge_list, edges_to_matrix, meek_rules, shd
from ._stats import (
    ADF_CRIT_5PCT,
    adf_statistic,
    fisher_z_test,
    granger_test,
    ols,
    ordered_time,
    select_var_lag,
    t_pvalues,
)

PC_ASSUMPTIONS = [
    "causal sufficiency: no unmeasured common causes of the analysed variables",
    "causal Markov condition and faithfulness",
    "linear-Gaussian relations (Fisher-z partial-correlation CI tests)",
    "i.i.d. observations without selection bias",
]
GRANGER_ASSUMPTIONS = [
    "Granger causality is predictive: lagged values of the cause improve prediction of the effect",
    "no unobserved common driver of the analysed series (causal sufficiency)",
    "covariance-stationary series and linear VAR dynamics",
    "sampling interval fine enough to resolve the interaction (no instantaneous effects)",
]
LINGAM_ASSUMPTIONS = [
    "linear structural equations with an acyclic causal order",
    "independent, non-Gaussian error terms (at most one Gaussian)",
    "causal sufficiency: no unmeasured confounders",
    "i.i.d. observations",
]
NOTEARS_ASSUMPTIONS = [
    "linear structural equation model with a DAG structure",
    "least-squares score with comparable noise variances (results are not scale invariant)",
    "causal sufficiency: no unmeasured confounders",
    "i.i.d. observations",
]
CONFOUNDING_WARNING = (
    "Observational causal discovery cannot exclude unmeasured confounding; an edge may reflect a hidden "
    "common cause. Treat oriented edges as hypotheses for experimental testing."
)


# ---------------------------------------------------------------------------- PC algorithm


def pc_skeleton(C: np.ndarray, n: int, alpha: float, max_cond: int, ctx: ExecutionContext | None = None,
                max_tests: int = 200_000) -> tuple[np.ndarray, dict, list[dict], dict]:
    """Stable PC skeleton. Returns (adjacency, sepsets, test log, max p-value per retained pair)."""
    d = len(C)
    adj = np.ones((d, d), int) - np.eye(d, dtype=int)
    sepset: dict[tuple[int, int], tuple[int, ...]] = {}
    tests: list[dict] = []
    max_p: dict[tuple[int, int], dict] = {}
    level = 0
    n_tests = 0
    while level <= max_cond:
        snapshot = {i: set(np.flatnonzero(adj[i])) for i in range(d)}
        any_tested = False
        for i in range(d):
            if ctx is not None:
                ctx.report(0.05 + 0.6 * (i / d) * (1 / (max_cond + 1)) + 0.6 * level / (max_cond + 1), f"PC level {level}")
            for j in sorted(snapshot[i]):
                if not adj[i, j]:
                    continue
                cand = sorted(snapshot[i] - {j})
                if len(cand) < level:
                    continue
                any_tested = True
                for S in itertools.combinations(cand, level):
                    r, z, p = fisher_z_test(C, n, i, j, S)
                    n_tests += 1
                    rec = {"x": i, "y": j, "cond": list(S), "partial_r": r, "z": z, "p_value": p}
                    if len(tests) < 5000:
                        tests.append(rec)
                    key = (min(i, j), max(i, j))
                    if key not in max_p or p > max_p[key]["p_value"]:
                        max_p[key] = rec
                    if p > alpha:
                        adj[i, j] = adj[j, i] = 0
                        sepset[(i, j)] = sepset[(j, i)] = S
                        break
                    if n_tests >= max_tests:
                        raise InputValidationError(f"PC exceeded {max_tests} CI tests; reduce variables or max_cond_set")
        if not any_tested:
            break
        level += 1
    return adj, sepset, tests, max_p


def orient_pc(adj: np.ndarray, sepset: dict) -> tuple[np.ndarray, list[tuple[int, int, int]], list[str]]:
    """Orient v-structures (conflicts left undirected) and close under Meek's rules."""
    d = len(adj)
    G = adj.copy()
    arrows: dict[tuple[int, int], int] = {}  # (tail, head) -> count
    vstructs = []
    for k in range(d):
        nb = np.flatnonzero(adj[k])
        for i, j in itertools.combinations(nb, 2):
            if adj[i, j]:
                continue
            if k not in sepset.get((i, j), ()):
                vstructs.append((int(i), int(k), int(j)))
                arrows[(int(i), k)] = 1
                arrows[(int(j), k)] = 1
    conflicts = []
    for (a, b) in list(arrows):
        if (b, a) in arrows:
            conflicts.append(f"conflicting v-structure orientations on edge {a}-{b}; left undirected")
    for (a, b) in arrows:
        if (b, a) not in arrows:
            G[b, a] = 0
    return meek_rules(G), vstructs, conflicts


# ---------------------------------------------------------------------------- DirectLiNGAM


def _entropy_approx(u: np.ndarray) -> float:
    """Maximum-entropy approximation of differential entropy of a standardised variable (Hyvärinen 1998)."""
    k1, k2, gamma = 79.047, 7.4129, 0.37457
    return float((1 + np.log(2 * np.pi)) / 2 - k1 * (np.mean(np.log(np.cosh(u))) - gamma) ** 2
                 - k2 * (np.mean(u * np.exp(-(u ** 2) / 2))) ** 2)


def _std(a: np.ndarray) -> np.ndarray:
    s = a.std()
    return (a - a.mean()) / s if s > 0 else a - a.mean()


def _resid(xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
    v = np.var(xj)
    return xi - (np.cov(xi, xj, bias=True)[0, 1] / v) * xj if v > 0 else xi


def direct_lingam_order(X: np.ndarray) -> list[int]:
    X = X.copy()
    d = X.shape[1]
    U = list(range(d))
    order = []
    while U:
        if len(U) == 1:
            order.append(U[0])
            break
        Xs = {i: _std(X[:, i]) for i in U}
        scores = []
        for j in U:
            M = 0.0
            for i in U:
                if i == j:
                    continue
                # log-likelihood ratio of "j -> i" versus "i -> j" (positive when candidate j is the cause)
                r_i_on_j = _std(_resid(Xs[i], Xs[j]))
                r_j_on_i = _std(_resid(Xs[j], Xs[i]))
                diff = (_entropy_approx(Xs[i]) + _entropy_approx(r_j_on_i)) - (_entropy_approx(Xs[j]) + _entropy_approx(r_i_on_j))
                M += min(0.0, diff) ** 2
            scores.append(M)
        m = U[int(np.argmin(scores))]
        order.append(m)
        U.remove(m)
        for i in U:
            X[:, i] = _resid(X[:, i], X[:, m])
    return order


# ---------------------------------------------------------------------------- NOTEARS


def notears_linear(X: np.ndarray, lambda1: float = 0.05, max_iter: int = 50, h_tol: float = 1e-8,
                   rho_max: float = 1e16, w_threshold: float = 0.3) -> tuple[np.ndarray, float]:
    n, d = X.shape
    X = X - X.mean(axis=0)

    def _adj(w):
        return (w[: d * d] - w[d * d:]).reshape(d, d)

    def _h(W):
        E = expm(W * W)
        return float(np.trace(E) - d), E.T * W * 2

    def _func(w, rho, alpha):
        W = _adj(w)
        R = X - X @ W
        loss = 0.5 / n * float((R ** 2).sum())
        g_loss = -1.0 / n * X.T @ R
        h, g_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        g_smooth = g_loss + (rho * h + alpha) * g_h
        return obj, np.concatenate([(g_smooth + lambda1).ravel(), (-g_smooth + lambda1).ravel()])

    w = np.zeros(2 * d * d)
    rho, alpha, h = 1.0, 0.0, np.inf
    bounds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        w_new, h_new = w, h
        while rho < rho_max:
            sol = minimize(_func, w, args=(rho, alpha), method="L-BFGS-B", jac=True, bounds=bounds)
            w_new = sol.x
            h_new, _ = _h(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W = _adj(w)
    W[np.abs(W) < w_threshold] = 0
    return W, float(h)


# ---------------------------------------------------------------------------- module


class CausalDiscovery(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="causal_discovery",
        number=17,
        name="Causal Discovery Engine",
        category="causal_and_mechanistic",
        description="Learns causal graph structure from observational tabular or time-series data: PC (CPDAG), "
                    "Granger causality (VAR), DirectLiNGAM and NOTEARS (DAG), with optional GES/FCI via causal-learn.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("pc", "PC algorithm (stable, Fisher-z)", "Constraint-based skeleton search with partial-correlation CI tests, "
                 "v-structure orientation and Meek rules; returns a CPDAG with separating sets and test statistics.",
                 references=["Spirtes, Glymour & Scheines (2000) Causation, Prediction, and Search, 2nd ed., MIT Press",
                             "Colombo & Maathuis (2014) JMLR 15:3741", "Meek (1995) UAI"],
                 parameters={"alpha": {"type": "float", "default": 0.01}, "max_cond_set": {"type": "int", "default": 3},
                             "reference_dag": {"type": "dict", "description": "optional true DAG {child: [parents]} to report SHD"}},
                 limitations=["linear-Gaussian CI tests miss nonlinear dependence", "orientation only up to Markov equivalence",
                              "error propagation: early CI-test errors change later orientations"]),
            algo("granger", "Granger causality (VAR + F-tests)", "VAR lag order by AIC/BIC, conditional F-test per ordered pair, "
                 "Benjamini-Hochberg across pairs.",
                 references=["Granger (1969) Econometrica 37:424", "Lütkepohl (2005) New Introduction to Multiple Time Series Analysis"],
                 parameters={"max_lag": {"type": "int", "default": 5}, "criterion": {"type": "str", "default": "bic"},
                             "alpha": {"type": "float", "default": 0.05}},
                 limitations=["predictive, not interventional, causality", "linear dynamics", "requires stationarity"]),
            algo("direct_lingam", "DirectLiNGAM", "Causal ordering from non-Gaussianity using pairwise likelihood-ratio entropy "
                 "approximations; adjacency by OLS on predecessors with BH-corrected t-tests.", ModuleStatus.EXPERIMENTAL,
                 references=["Shimizu et al. (2011) JMLR 12:1225", "Hyvärinen & Smith (2013) JMLR 14:111"],
                 parameters={"alpha": {"type": "float", "default": 0.01}},
                 limitations=["fails when noise is close to Gaussian", "sensitive to latent confounding and nonlinearity"]),
            algo("notears", "NOTEARS (linear)", "Continuous DAG optimisation with the trace-exponential acyclicity constraint.",
                 ModuleStatus.EXPERIMENTAL, references=["Zheng, Aragam, Ravikumar & Xing (2018) NeurIPS",
                                                        "Reisach, Seiler & Weichwald (2021) NeurIPS"],
                 parameters={"lambda1": {"type": "float", "default": 0.05}, "w_threshold": {"type": "float", "default": 0.3},
                             "standardize": {"type": "bool", "default": False}},
                 limitations=["not scale invariant: orientations can follow variance ordering", "non-convex; local optima"]),
            algo("ges", "Greedy Equivalence Search (causal-learn)", "Score-based CPDAG search with the BIC score.",
                 ModuleStatus.EXPERIMENTAL, requires=["causallearn"], references=["Chickering (2002) JMLR 3:507"],
                 limitations=["needs the optional package causal-learn"]),
            algo("fci", "Fast Causal Inference (causal-learn)", "Constraint-based PAG search allowing latent confounders.",
                 ModuleStatus.EXPERIMENTAL, requires=["causallearn"], references=["Spirtes, Meek & Richardson (1995) UAI",
                                                                                  "Zhang (2008) Artificial Intelligence 172:1873"],
                 limitations=["needs the optional package causal-learn", "PAG edges are often only partially oriented"]),
        ],
        input_schema={"feature_variables": "numeric columns to include (default: all numeric)",
                      "time_variable": "orders rows for granger", "configuration": "algorithm parameters"},
        output_claim_types=[ClaimType.CAUSAL, ClaimType.STRUCTURE, ClaimType.NULL_RESULT],
        validation_methodology="recovery of skeleton and v-structures of known DAGs (SHD against the true CPDAG), "
                               "no edges among independent variables, Granger direction recovery on simulated lagged systems",
        limitations=[
            "observational data identify orientation only up to Markov equivalence",
            "unmeasured confounding can induce spurious edges (except FCI, which models it)",
            "CI-test power limits recovery of weak edges in small samples",
        ],
        references=["Pearl (2009) Causality, 2nd ed., Cambridge University Press", "Glymour, Zhang & Spirtes (2019) Front. Genet. 10:524"],
        resources=ResourceRequirements(typical_runtime_s=2),
        visualizations=["causal_graph", "test_pvalues"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        super().validate_input(request, frame)

    def _matrix(self, request, frame, min_rows=20) -> tuple[np.ndarray, list[str]]:
        cols = [*request.feature_variables, *[t for t in request.target_variables if t not in request.feature_variables]]
        if not cols:
            cols = [c for c in frame.select_dtypes("number").columns if c != request.time_variable]
        if len(cols) < 2:
            raise InputValidationError("causal discovery needs at least two numeric variables")
        if len(cols) > 50:
            raise InputValidationError("causal discovery is limited to 50 variables; select feature_variables")
        X, names = numeric_matrix(frame, cols, min_rows=min_rows)
        sd = X.std(axis=0)
        if np.any(sd == 0):
            raise InputValidationError(f"constant columns: {[n for n, s in zip(names, sd, strict=True) if s == 0]}")
        return X, names

    # ------------------------------------------------------------------ shared claim emission
    def _emit(self, request, result: DiscoveryResult, names: list[str], edges: list[dict], graph_type: str,
              assumptions: list[str], directed_status: EpistemicStatus, evidence: dict[tuple[str, str], Evidence],
              extra_limitations: list[str]) -> None:
        result.metrics["graph_type"] = graph_type
        result.metrics["edges"] = edges
        result.metrics["n_directed"] = sum(e["type"] == "directed" for e in edges)
        result.metrics["n_unresolved"] = sum(e["type"] != "directed" for e in edges)
        result.visualizations.append({
            "type": "network", "title": f"Estimated {graph_type}",
            "nodes": [{"id": n} for n in names],
            "edges": [{"source": e["source"], "target": e["target"], "directed": e["type"] == "directed", "kind": e["type"]}
                      for e in edges],
        })
        ref = request.configuration.get("reference_dag")
        if isinstance(ref, dict) and graph_type.startswith("CPDAG"):
            ref_parents = {str(k): [str(p) for p in v] for k, v in ref.items()}
            if set(itertools.chain(ref_parents, *ref_parents.values())) <= set(names):
                true = dag_to_cpdag(names, ref_parents)
                result.metrics["shd_vs_reference_cpdag"] = shd(edges_to_matrix(edges, names), true)
        if not edges:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = f"No edges retained: no evidence of dependence among {len(names)} variables under the tests used."
            result.claims.append(ScientificClaim(
                statement=f"No causal or associational edges detected among {', '.join(names)}.",
                claim_type=ClaimType.NULL_RESULT, epistemic_status=EpistemicStatus.UNRESOLVED, variables=names,
                assumptions=assumptions,
                limitations=["absence of detected dependence is not proof of independence (limited test power)"]))
            return
        for e in edges:
            a, b = e["source"], e["target"]
            ev = evidence.get((a, b)) or evidence.get((b, a))
            sup = [ev] if ev is not None else []
            base_lims = [*extra_limitations, "an unmeasured common cause could produce the same statistical pattern"]
            if e["type"] == "directed":
                result.claims.append(ScientificClaim(
                    statement=f"{a} → {b} ({graph_type}; causal direction supported only under the stated assumptions)",
                    claim_type=ClaimType.CAUSAL, epistemic_status=directed_status, variables=[a, b],
                    assumptions=assumptions, supporting_evidence=sup, limitations=base_lims,
                    alternatives=[f"hidden common cause of {a} and {b}", f"{b} → {a} if assumptions fail"],
                    falsification_criteria=[f"a randomized intervention on {a} leaves {b} unchanged",
                                            f"{a} and {b} become independent given a newly measured variable"],
                    data={**e, "graph_type": graph_type}))
            else:
                result.claims.append(ScientificClaim(
                    statement=f"{a} — {b} adjacent; orientation unresolved ({e['type']} edge in {graph_type}, Markov equivalence)",
                    claim_type=ClaimType.STRUCTURE, epistemic_status=EpistemicStatus.UNRESOLVED, variables=[a, b],
                    assumptions=assumptions, supporting_evidence=sup, limitations=base_lims,
                    alternatives=[f"{a} → {b}", f"{b} → {a}", f"hidden common cause of {a} and {b}"],
                    falsification_criteria=[f"{a} and {b} found conditionally independent given some measured set"],
                    data={**e, "graph_type": graph_type, "orientation": "unresolved"}))
        nd = result.metrics["n_directed"]
        result.summary = (f"{graph_type} with {len(edges)} edges ({nd} oriented, {len(edges) - nd} unresolved) "
                          f"among {len(names)} variables.")

    # ------------------------------------------------------------------ PC
    def _algo_pc(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = self._matrix(request, frame)
        n, d = X.shape
        alpha = config_get(request, "alpha", 0.01, lo=1e-6, hi=0.5)
        max_cond = config_get(request, "max_cond_set", 3, lo=0, hi=10)
        C = np.corrcoef(X, rowvar=False)
        adj, sepset, tests, max_p = pc_skeleton(C, n, alpha, max_cond, ctx)
        G, vstructs, conflicts = orient_pc(adj, sepset)
        edges = edge_list(G, names)
        evidence = {}
        for (i, j), rec in max_p.items():
            if adj[i, j]:
                evidence[(names[i], names[j])] = Evidence(
                    kind="statistical_test",
                    description=f"weakest dependence over all tested conditioning sets: partial r={rec['partial_r']:.3f} "
                                f"given {[names[k] for k in rec['cond']]}, Fisher-z p={rec['p_value']:.2e} (< alpha={alpha})",
                    statistic={"partial_r": rec["partial_r"], "z": rec["z"], "p_value": rec["p_value"],
                               "conditioning_set": [names[k] for k in rec["cond"]]})
        result.metrics.update(
            n_samples=n, n_variables=d, alpha=alpha, max_cond_set=max_cond, n_ci_tests_logged=len(tests),
            separating_sets={f"{names[i]}|{names[j]}": [names[k] for k in S] for (i, j), S in sepset.items() if i < j},
            v_structures=[[names[a], names[k], names[b]] for a, k, b in vstructs],
            ci_tests=[{**t, "x": names[t["x"]], "y": names[t["y"]], "cond": [names[k] for k in t["cond"]]} for t in tests[:2000]],
        )
        result.warnings.append(CONFOUNDING_WARNING)
        result.warnings.extend(conflicts)
        if n < 100:
            result.warnings.append(f"small sample (n={n}): CI tests have low power; missing edges are likely")
        result.warnings.append(f"{len(tests)} CI tests at alpha={alpha} without family-wise correction; "
                               "some edges may be removed or kept by chance")
        result.visualizations.append({"type": "bar", "title": "CI test p-values (first 200)",
                                      "x": list(range(min(200, len(tests)))), "y": [t["p_value"] for t in tests[:200]],
                                      "x_label": "test index", "y_label": "p-value"})
        self._emit(request, result, names, edges, "CPDAG", PC_ASSUMPTIONS, EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS,
                   evidence, ["edge orientation inferred from v-structures and Meek rules; one wrong CI decision can flip it"])

    # ------------------------------------------------------------------ Granger
    def _algo_granger(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        frame = ordered_time(frame, request.time_variable)
        X, names = self._matrix(request, frame, min_rows=30)
        T, d = X.shape
        max_lag = config_get(request, "max_lag", 5, lo=1, hi=50)
        max_lag = min(max_lag, max(1, (T - 10) // (d + 2)))
        criterion = str(request.configuration.get("criterion", "bic")).lower()
        if criterion not in ("aic", "bic"):
            raise InputValidationError("criterion must be 'aic' or 'bic'")
        alpha = config_get(request, "alpha", 0.05, lo=1e-6, hi=0.5)
        p, table = select_var_lag(X, max_lag, criterion)
        if request.configuration.get("lag"):
            p = config_get(request, "lag", 1, lo=1, hi=max_lag)
        nonstat = []
        for k, nm in enumerate(names):
            s = adf_statistic(X[:, k], lags=min(p, 4))
            if np.isfinite(s) and s > ADF_CRIT_5PCT:
                nonstat.append(nm)
        pairs = list(itertools.permutations(range(d), 2))
        res = []
        for m, (i, j) in enumerate(pairs):
            ctx.report(m / len(pairs), "Granger tests")
            res.append(granger_test(X, i, j, p))
        rej, adj_p = benjamini_hochberg([r.p_value for r in res], alpha)
        tests = [{"cause": names[r.cause], "effect": names[r.effect], "F": r.f_stat, "p_value": r.p_value, "q_value": float(q),
                  "significant": bool(s), "coef_sum": r.coef_sum, "dominant_lag": r.dominant_lag, "delta_r2": r.delta_r2}
                 for r, q, s in zip(res, adj_p, rej, strict=True)]
        result.metrics.update(n_samples=T, lag=p, criterion=criterion, lag_selection=table, tests=tests, alpha=alpha,
                              nonstationary_series=nonstat)
        if nonstat:
            result.warnings.append(f"ADF test does not reject a unit root for {nonstat}; Granger tests on nonstationary "
                                   "series can be spurious; consider differencing")
        result.warnings.append(CONFOUNDING_WARNING)
        result.warnings.append(f"{len(pairs)} ordered pairs tested; Benjamini-Hochberg FDR at {alpha}")
        edges, evidence = [], {}
        for r, t in zip(res, tests, strict=True):
            if t["significant"]:
                a, b = names[r.cause], names[r.effect]
                edges.append({"source": a, "target": b, "type": "directed", "lag": r.dominant_lag, "coef_sum": r.coef_sum})
                evidence[(a, b)] = Evidence(kind="statistical_test",
                                            description=f"Granger F={r.f_stat:.2f} (df {r.df_num},{r.df_den}), p={r.p_value:.2e}, "
                                                        f"BH q={t['q_value']:.2e}; VAR({p}) conditional on all other series",
                                            statistic={k: t[k] for k in ("F", "p_value", "q_value", "coef_sum", "delta_r2")})
        result.visualizations.append({"type": "heatmap", "title": "-log10 Granger q-value (row=cause, col=effect)",
                                      "x": names, "y": names,
                                      "z": [[0.0 if i == j else float(-np.log10(max(adj_p[pairs.index((i, j))], 1e-300)))
                                             for j in range(d)] for i in range(d)]})
        self._emit(request, result, names, edges, "Granger-causal directed graph (VAR)", GRANGER_ASSUMPTIONS,
                   EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS, evidence,
                   ["Granger causality is predictive; it equals causation only without hidden drivers and with adequate sampling"])
        if nonstat:
            for c in result.claims:
                if c.claim_type == ClaimType.CAUSAL:
                    c.epistemic_status = EpistemicStatus.STATISTICALLY_SUPPORTED
                    c.contradictory_evidence.append(Evidence(kind="stationarity_check", supports=False,
                                                             description=f"possible unit root in {nonstat}"))

    # ------------------------------------------------------------------ DirectLiNGAM
    def _algo_direct_lingam(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = self._matrix(request, frame, min_rows=50)
        n, d = X.shape
        alpha = config_get(request, "alpha", 0.01, lo=1e-6, hi=0.5)
        ctx.report(0.1, "causal ordering")
        order = direct_lingam_order(X - X.mean(axis=0))
        pvals, coefs, pairs = [], [], []
        resid_by_var = {}
        for pos, v in enumerate(order):
            preds = order[:pos]
            Z = np.column_stack([np.ones(n), *[X[:, k] for k in preds]]) if preds else np.ones((n, 1))
            fit = ols(Z, X[:, v])
            resid_by_var[v] = fit.resid
            pv = t_pvalues(fit)
            for m, k in enumerate(preds):
                pairs.append((k, v))
                pvals.append(float(pv[1 + m]))
                coefs.append(float(fit.coef[1 + m]))
        rej, q = benjamini_hochberg(pvals, alpha) if pvals else (np.zeros(0, bool), np.zeros(0))
        # non-Gaussianity of the estimated disturbances (identifiability check)
        gauss = {}
        for v, r in resid_by_var.items():
            stat, p = stats.normaltest(r) if n >= 20 else (np.nan, np.nan)
            gauss[names[v]] = {"normaltest_p": float(p), "excess_kurtosis": float(stats.kurtosis(r))}
        n_gauss = sum(1 for g in gauss.values() if g["normaltest_p"] > 0.05)
        edges, evidence = [], {}
        for (k, v), c, p, qq, s in zip(pairs, coefs, pvals, q, rej, strict=True):
            if s:
                a, b = names[k], names[v]
                edges.append({"source": a, "target": b, "type": "directed", "coefficient": c})
                evidence[(a, b)] = Evidence(kind="statistical_test", description=f"OLS coefficient {c:.3g} on causal predecessors, "
                                            f"p={p:.2e}, BH q={qq:.2e}", statistic={"coefficient": c, "p_value": p, "q_value": float(qq)})
        result.metrics.update(causal_order=[names[k] for k in order], residual_gaussianity=gauss, n_gaussian_like_residuals=n_gauss)
        result.warnings.append(CONFOUNDING_WARNING)
        status = EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS
        if n_gauss > 1:
            result.warnings.append(f"{n_gauss} estimated disturbances look Gaussian (D'Agostino p>0.05); LiNGAM orientation "
                                   "is not identifiable for Gaussian noise; edges downgraded to PROPOSED")
            status = EpistemicStatus.PROPOSED
        self._emit(request, result, names, edges, "DAG under LiNGAM assumptions", LINGAM_ASSUMPTIONS, status, evidence,
                   ["EXPERIMENTAL estimator; orientation relies on non-Gaussianity of the disturbances"])

    # ------------------------------------------------------------------ NOTEARS
    def _algo_notears(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        X, names = self._matrix(request, frame, min_rows=30)
        if X.shape[1] > 20:
            raise InputValidationError("notears is limited to 20 variables in this implementation")
        if config_get(request, "standardize", False):
            X = (X - X.mean(axis=0)) / X.std(axis=0)
            result.warnings.append("data standardised: NOTEARS orientations on standardised data are weakly identified")
        ctx.report(0.1, "optimising")
        W, h = notears_linear(X, lambda1=config_get(request, "lambda1", 0.05, lo=0.0, hi=10.0),
                              w_threshold=config_get(request, "w_threshold", 0.3, lo=0.0, hi=10.0))
        edges, evidence = [], {}
        for i, j in zip(*np.nonzero(W), strict=True):
            a, b = names[i], names[j]
            edges.append({"source": a, "target": b, "type": "directed", "weight": float(W[i, j])})
            evidence[(a, b)] = Evidence(kind="model_fit", description=f"NOTEARS weight {W[i, j]:.3f} above threshold",
                                        statistic={"weight": float(W[i, j])})
        result.metrics.update(weights=W.tolist(), acyclicity_residual=h)
        result.warnings.append(CONFOUNDING_WARNING)
        result.warnings.append("NOTEARS is not scale invariant; orientation may follow marginal variance (varsortability)")
        self._emit(request, result, names, edges, "DAG (NOTEARS, linear SEM score)", NOTEARS_ASSUMPTIONS, EpistemicStatus.PROPOSED,
                   evidence, ["EXPERIMENTAL; non-convex optimisation without statistical error control"])

    # ------------------------------------------------------------------ causal-learn wrappers
    @staticmethod
    def _decode_causallearn(graph: np.ndarray, names: list[str]) -> list[dict]:  # pragma: no cover - optional
        """causal-learn endpoint encoding: graph[a, b] is the mark at a on edge a-b (-1 tail, 1 arrow, 2 circle)."""
        mark = {-1: "tail", 1: "arrow", 2: "circle"}
        edges = []
        for i, j in itertools.combinations(range(len(names)), 2):
            if graph[i, j] == 0 and graph[j, i] == 0:
                continue
            mi, mj = mark.get(int(graph[i, j])), mark.get(int(graph[j, i]))
            if mi == "tail" and mj == "arrow":
                edges.append({"source": names[i], "target": names[j], "type": "directed"})
            elif mi == "arrow" and mj == "tail":
                edges.append({"source": names[j], "target": names[i], "type": "directed"})
            elif mi == "tail" and mj == "tail":
                edges.append({"source": names[i], "target": names[j], "type": "undirected"})
            elif mi == "arrow" and mj == "arrow":
                edges.append({"source": names[i], "target": names[j], "type": "bidirected"})
            elif mi == "circle" and mj == "arrow":
                edges.append({"source": names[i], "target": names[j], "type": "partially_directed"})
            elif mi == "arrow" and mj == "circle":
                edges.append({"source": names[j], "target": names[i], "type": "partially_directed"})
            else:
                edges.append({"source": names[i], "target": names[j], "type": "nondirected"})
        return edges

    def _algo_ges(self, request, frame, ctx, result) -> None:  # pragma: no cover - optional dependency
        from causallearn.search.ScoreBased.GES import ges

        X, names = self._matrix(request, frame)
        rec = ges(X, score_func="local_score_BIC")
        edges = self._decode_causallearn(np.asarray(rec["G"].graph), names)
        result.warnings.append(CONFOUNDING_WARNING)
        self._emit(request, result, names, edges, "CPDAG (GES, BIC score)", PC_ASSUMPTIONS,
                   EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS, {}, ["score-based; no per-edge test statistics"])

    def _algo_fci(self, request, frame, ctx, result) -> None:  # pragma: no cover - optional dependency
        from causallearn.search.ConstraintBased.FCI import fci

        X, names = self._matrix(request, frame)
        alpha = config_get(request, "alpha", 0.01, lo=1e-6, hi=0.5)
        g, _ = fci(X, "fisherz", alpha, verbose=False, show_progress=False)
        edges = self._decode_causallearn(np.asarray(g.graph), names)
        assumptions = [a for a in PC_ASSUMPTIONS if not a.startswith("causal sufficiency")] + \
            ["latent confounders allowed; directed PAG edges mean ancestral relations"]
        result.warnings.append("bidirected PAG edges indicate latent confounding between the pair")
        self._emit(request, result, names, edges, "PAG (FCI)", assumptions, EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS,
                   {}, ["circle endpoints are undetermined marks"])


def cpdag_matrix_from_result(result: DiscoveryResult, names: list[str]) -> np.ndarray:
    """Convenience for tests and benchmarks: adjacency matrix of the estimated graph."""
    return edges_to_matrix(result.metrics.get("edges", []), names)


def describe_edges(result: DiscoveryResult) -> list[dict[str, Any]]:
    return list(result.metrics.get("edges", []))
