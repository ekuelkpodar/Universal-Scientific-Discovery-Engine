"""Private helpers: user-declared causal graphs and fitted additive-noise structural causal models.

A graph is declared in the request configuration as either

* ``{"dag": {"y": ["x", "z"], "z": ["x"]}}`` (child -> list of parents), or
* ``{"edges": [["x", "y"], ["z", "y"], "a -> b", "a -- b", "a <-> b"]}``.

``--`` (undirected) and ``<->`` (bidirected) edges, as well as ``latent_confounders`` (a list of
variable pairs or groups sharing an unobserved cause), make interventional and counterfactual
queries non-identifiable by the simple adjustment used here; callers must refuse them.

The structural equations are additive-noise models ``v = f_v(pa(v)) + u_v`` fitted by least
squares: linear by default, or polynomial (degree 2-3) in the parents. Abduction recovers each
unit's noise ``u_v`` as the observed residual, which is exact only for additive-noise models.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from usde.core.contracts import InputValidationError


@dataclass
class DeclaredGraph:
    parents: dict[str, list[str]]
    undirected: list[tuple[str, str]] = field(default_factory=list)
    bidirected: list[tuple[str, str]] = field(default_factory=list)
    latent: list[list[str]] = field(default_factory=list)

    @property
    def nodes(self) -> list[str]:
        out: list[str] = []
        for c, ps in self.parents.items():
            for v in [*ps, c]:
                if v not in out:
                    out.append(v)
        for a, b in [*self.undirected, *self.bidirected]:
            for v in (a, b):
                if v not in out:
                    out.append(v)
        return out

    def digraph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for c, ps in self.parents.items():
            g.add_edges_from((p, c) for p in ps)
        return g

    def identifiability_problems(self) -> list[str]:
        probs = []
        if self.undirected:
            probs.append(f"undirected edges {self.undirected} leave the causal order unresolved (Markov equivalence)")
        if self.bidirected:
            probs.append(f"bidirected edges {self.bidirected} declare unobserved confounding")
        if self.latent:
            probs.append(f"latent confounders declared between {self.latent}")
        return probs


def _parse_edge(e: Any) -> tuple[str, str, str]:
    if isinstance(e, str):
        for tok, kind in (("<->", "bidirected"), ("->", "directed"), ("<-", "reverse"), ("--", "undirected")):
            if tok in e:
                a, _, b = e.partition(tok)
                a, b = a.strip(), b.strip()
                if kind == "reverse":
                    return b, a, "directed"
                return a, b, kind
        raise InputValidationError(f"cannot parse edge {e!r}; use 'a -> b', 'a -- b' or 'a <-> b'")
    if isinstance(e, dict):
        kind = str(e.get("type", "directed"))
        return str(e["source"]), str(e["target"]), kind
    if isinstance(e, list | tuple) and len(e) in (2, 3):
        kind = str(e[2]) if len(e) == 3 else "directed"
        return str(e[0]), str(e[1]), kind
    raise InputValidationError(f"cannot parse edge {e!r}")


def parse_graph(config: dict[str, Any]) -> DeclaredGraph:
    """Parse a declared causal graph. Raises InputValidationError on malformed input or directed cycles."""
    parents: dict[str, list[str]] = {}
    undirected: list[tuple[str, str]] = []
    bidirected: list[tuple[str, str]] = []
    if "dag" in config:
        dag = config["dag"]
        if not isinstance(dag, dict):
            raise InputValidationError("configuration 'dag' must map each child to a list of parents")
        for child, ps in dag.items():
            if isinstance(ps, str):
                ps = [ps]
            if not isinstance(ps, list | tuple):
                raise InputValidationError(f"parents of {child!r} must be a list")
            parents.setdefault(str(child), [])
            for p in ps:
                if str(p) not in parents[str(child)]:
                    parents[str(child)].append(str(p))
    if "edges" in config:
        if not isinstance(config["edges"], list):
            raise InputValidationError("configuration 'edges' must be a list")
        for e in config["edges"]:
            a, b, kind = _parse_edge(e)
            if kind in ("directed", "->"):
                parents.setdefault(b, [])
                if a not in parents[b]:
                    parents[b].append(a)
            elif kind in ("undirected", "--"):
                undirected.append((a, b))
            elif kind in ("bidirected", "<->"):
                bidirected.append((a, b))
            else:
                raise InputValidationError(f"unknown edge type {kind!r}")
    if not parents and not undirected and not bidirected:
        raise InputValidationError("a causal graph is required: configuration 'dag' ({child: [parents]}) or 'edges'")
    for c in list(parents):
        for p in parents[c]:
            parents.setdefault(p, [])
    latent_cfg = config.get("latent_confounders") or []
    if not isinstance(latent_cfg, list):
        raise InputValidationError("'latent_confounders' must be a list of variable groups")
    latent = [list(map(str, g)) for g in latent_cfg if isinstance(g, list | tuple)]
    g = DeclaredGraph(parents, undirected, bidirected, latent)
    dg = g.digraph()
    if not nx.is_directed_acyclic_graph(dg):
        cyc = next(nx.simple_cycles(dg))
        raise InputValidationError(f"declared graph has a directed cycle {cyc}; a DAG is required")
    return g


# ---------------------------------------------------------------------------- structural equations


def _features(P: np.ndarray, degree: int) -> np.ndarray:
    n, k = P.shape
    cols = [np.ones(n)]
    for deg in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(k), deg):
            cols.append(np.prod(P[:, list(combo)], axis=1) if combo else np.ones(n))
    return np.column_stack(cols)


@dataclass
class Equation:
    node: str
    parents: list[str]
    degree: int
    coef: np.ndarray
    resid: np.ndarray
    r2: float

    def predict(self, P: np.ndarray) -> np.ndarray:
        if not self.parents:
            return np.full(P.shape[0], self.coef[0])
        return _features(P, self.degree) @ self.coef

    def linear_coefs(self) -> dict[str, float]:
        if self.degree != 1:
            return {}
        return {p: float(self.coef[1 + i]) for i, p in enumerate(self.parents)}


@dataclass
class FittedSCM:
    order: list[str]
    equations: dict[str, Equation]
    data: pd.DataFrame

    def noise(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        """Abduction: recover each unit's additive noise u_v = v - f_v(pa(v))."""
        out = {}
        for v in self.order:
            eq = self.equations[v]
            P = rows[eq.parents].to_numpy(float) if eq.parents else np.zeros((len(rows), 0))
            out[v] = rows[v].to_numpy(float) - eq.predict(P)
        return out

    def propagate(self, noise: dict[str, np.ndarray], do: dict[str, float | np.ndarray], n: int) -> dict[str, np.ndarray]:
        """Action + prediction: evaluate the (mutilated) SCM in topological order."""
        vals: dict[str, np.ndarray] = {}
        for v in self.order:
            if v in do:
                vals[v] = np.broadcast_to(np.asarray(do[v], float), (n,)).astype(float)
                continue
            eq = self.equations[v]
            P = np.column_stack([vals[p] for p in eq.parents]) if eq.parents else np.zeros((n, 0))
            vals[v] = eq.predict(P) + noise[v]
        return vals

    def counterfactual(self, rows: pd.DataFrame, do: dict[str, float | np.ndarray]) -> dict[str, np.ndarray]:
        return self.propagate(self.noise(rows), do, len(rows))

    def interventional_mean(self, do: dict[str, float | np.ndarray]) -> dict[str, float]:
        """E[V | do(.)] estimated by pushing every observed unit's noise through the mutilated model."""
        vals = self.propagate(self.noise(self.data), do, len(self.data))
        return {v: float(np.mean(a)) for v, a in vals.items()}


def fit_scm(frame: pd.DataFrame, graph: DeclaredGraph, degree: int = 1) -> FittedSCM:
    nodes = graph.nodes
    missing = [v for v in nodes if v not in frame.columns]
    if missing:
        raise InputValidationError(f"graph variables {missing} are not columns of the dataset")
    data = frame[nodes].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 10:
        raise InputValidationError(f"need at least 10 complete numeric rows for the graph variables, have {len(data)}")
    order = list(nx.topological_sort(graph.digraph()))
    eqs = {}
    for v in order:
        ps = graph.parents.get(v, [])
        y = data[v].to_numpy(float)
        if ps:
            F = _features(data[ps].to_numpy(float), degree)
            if F.shape[1] >= len(data):
                raise InputValidationError(f"too many structural terms for {v!r} given {len(data)} rows")
            coef, *_ = np.linalg.lstsq(F, y, rcond=None)
            pred = F @ coef
        else:
            coef = np.array([y.mean()])
            pred = np.full(len(y), y.mean())
        resid = y - pred
        tss = float(np.sum((y - y.mean()) ** 2))
        eqs[v] = Equation(v, list(ps), degree, coef, resid, 1 - float(resid @ resid) / tss if tss > 0 else float("nan"))
    return FittedSCM(order, eqs, data)


def residual_independence_checks(scm: FittedSCM, graph: DeclaredGraph) -> list[dict[str, Any]]:
    """Correlations between residuals of non-adjacent nodes. Under a correct DAG with independent noises
    they should be ~0; a strong correlation signals a missing edge or latent confounding."""
    from scipy import stats

    dg = graph.digraph()
    out = []
    for a, b in itertools.combinations(scm.order, 2):
        if dg.has_edge(a, b) or dg.has_edge(b, a):
            continue
        r, p = stats.pearsonr(scm.equations[a].resid, scm.equations[b].resid)
        out.append({"a": a, "b": b, "residual_r": float(r), "p_value": float(p)})
    return out
