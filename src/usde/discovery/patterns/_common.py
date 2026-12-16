"""Shared helpers for the pattern/structure modules (1-8) and the regime/anomaly modules (31-32).

Only data extraction, JSON conversion, claim construction and a few graph utilities live
here; the statistics live in ``_timeseries``, ``_clustering`` and ``_hmm``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    Evidence,
    InputValidationError,
    RunStatus,
    ScientificClaim,
    UncertaintyEstimate,
)
from usde.core.module import numeric_matrix

MAX_POINTS = 5000


# ---------------------------------------------------------------------- JSON
def jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas objects into plain JSON-serialisable Python."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, pd.Series):
        return jsonable(obj.to_list())
    return obj


def cap(values: Iterable[Any], n: int = MAX_POINTS) -> list[Any]:
    out = jsonable(list(values))
    return out[:n]


# ---------------------------------------------------------------------- claims
def ev(kind: str, description: str, supports: bool = True, **statistic: Any) -> Evidence:
    return Evidence(kind=kind, description=description, supports=supports, statistic=jsonable(statistic))


def claim(
    statement: str,
    claim_type: ClaimType,
    status: EpistemicStatus,
    *,
    variables: Iterable[str] = (),
    assumptions: Iterable[str],
    limitations: Iterable[str],
    falsification: Iterable[str],
    support: Iterable[Evidence] = (),
    contra: Iterable[Evidence] = (),
    uncertainty: Iterable[UncertaintyEstimate] = (),
    alternatives: Iterable[str] = (),
    validity: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
) -> ScientificClaim:
    return ScientificClaim(
        statement=statement,
        claim_type=claim_type,
        epistemic_status=status,
        variables=list(variables),
        assumptions=list(assumptions),
        limitations=list(limitations),
        falsification_criteria=list(falsification),
        supporting_evidence=list(support),
        contradictory_evidence=list(contra),
        uncertainty=list(uncertainty),
        alternatives=list(alternatives),
        validity_domain=jsonable(validity or {}),
        data=jsonable(data or {}),
    )


def inconclusive(
    result: DiscoveryResult,
    summary: str,
    statement: str,
    *,
    assumptions: Iterable[str] = (),
    limitations: Iterable[str] = (),
    evidence: Iterable[Evidence] = (),
    variables: Iterable[str] = (),
    data: dict[str, Any] | None = None,
) -> None:
    """Mark the run INCONCLUSIVE and record a NULL_RESULT claim."""
    result.status = RunStatus.INCONCLUSIVE
    result.summary = summary
    result.claims.append(
        claim(
            statement,
            ClaimType.NULL_RESULT,
            EpistemicStatus.UNRESOLVED,
            variables=variables,
            assumptions=list(assumptions),
            limitations=[*limitations, "absence of evidence under this method is not evidence of absence"],
            falsification=["a better-powered analysis or more data reveals the structure"],
            support=evidence,
            data=data,
        )
    )


def viz(kind: str, title: str, x: Iterable[Any], y: Iterable[Any], x_label: str, y_label: str, **extra: Any) -> dict[str, Any]:
    return {"type": kind, "title": title, "x": cap(x), "y": cap(y), "x_label": x_label, "y_label": y_label,
            **jsonable(extra)}


# ---------------------------------------------------------------------- data access
def numeric_columns(request: DiscoveryRequest, frame: pd.DataFrame) -> list[str]:
    cols = list(request.feature_variables) or list(request.target_variables)
    if cols:
        return cols
    return [c for c in frame.select_dtypes(include=[np.number]).columns if c != request.time_variable]


def data_matrix(request: DiscoveryRequest, frame: pd.DataFrame, *, min_rows: int = 10, min_cols: int = 1,
                max_rows: int | None = None) -> tuple[np.ndarray, list[str]]:
    cols = numeric_columns(request, frame)
    if not cols:
        raise InputValidationError("no numeric columns available")
    X, names = numeric_matrix(frame, cols, min_rows=min_rows)
    if X.shape[1] < min_cols:
        raise InputValidationError(f"need at least {min_cols} numeric columns, have {X.shape[1]}")
    if max_rows is not None and len(X) > max_rows:
        raise InputValidationError(f"this algorithm accepts at most {max_rows} rows (have {len(X)}); subsample first")
    if not np.all(np.isfinite(X)):
        raise InputValidationError("data contain non-finite values")
    return X, names


def standardize(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0, ddof=1)
    if np.any(sd <= 0) or not np.all(np.isfinite(sd)):
        raise InputValidationError("one or more columns are constant; remove them first")
    return (X - X.mean(axis=0)) / sd


def ordered_frame(request: DiscoveryRequest, frame: pd.DataFrame) -> pd.DataFrame:
    if request.time_variable:
        return frame.sort_values(request.time_variable, kind="mergesort")
    return frame


def series(request: DiscoveryRequest, frame: pd.DataFrame, *, min_len: int = 20, index: int = 0) -> tuple[np.ndarray, str]:
    """One numeric series in time order (target_variables[index] or the index-th numeric column)."""
    f = ordered_frame(request, frame)
    candidates = [*request.target_variables, *request.feature_variables] or [
        c for c in f.select_dtypes(include=[np.number]).columns if c != request.time_variable
    ]
    if len(candidates) <= index:
        raise InputValidationError(f"need at least {index + 1} numeric series column(s)")
    col = candidates[index]
    y = pd.to_numeric(f[col], errors="coerce").to_numpy(dtype=float)
    if np.isnan(y).any():
        raise InputValidationError(f"series {col!r} has missing or non-numeric values; impute or drop them explicitly first")
    if len(y) < min_len:
        raise InputValidationError(f"series {col!r} has {len(y)} points; need at least {min_len}")
    if np.std(y) == 0:
        raise InputValidationError(f"series {col!r} is constant")
    return y, str(col)


# ---------------------------------------------------------------------- graphs
def is_graph_frame(request: DiscoveryRequest, frame: pd.DataFrame) -> bool:
    s = request.configuration.get("source_column", "source")
    t = request.configuration.get("target_column", "target")
    return s in frame.columns and t in frame.columns


def graph_from_frame(request: DiscoveryRequest, frame: pd.DataFrame, *, min_nodes: int = 4) -> nx.Graph:
    s = request.configuration.get("source_column", "source")
    t = request.configuration.get("target_column", "target")
    w = request.configuration.get("weight_column", "weight")
    if s not in frame.columns or t not in frame.columns:
        raise InputValidationError(f"graph datasets need columns {s!r} and {t!r} (configure source_column/target_column)")
    G = nx.Graph()
    weights = pd.to_numeric(frame[w], errors="coerce").to_numpy(float) if w in frame.columns else np.ones(len(frame))
    if np.isnan(weights).any() or np.any(weights < 0):
        raise InputValidationError("edge weights must be non-negative numbers")
    for a, b, wt in zip(frame[s].astype(str), frame[t].astype(str), weights, strict=True):
        if a == b:
            continue
        if G.has_edge(a, b):
            G[a][b]["weight"] += float(wt)
        else:
            G.add_edge(a, b, weight=float(wt))
    if G.number_of_nodes() < min_nodes or G.number_of_edges() == 0:
        raise InputValidationError(f"graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges; too small")
    return G


def louvain(G: nx.Graph, seed: int, resolution: float = 1.0) -> tuple[list[set[Any]], float]:
    """Seeded Louvain. Nodes are relabelled to integers first: networkx iterates over sets of nodes
    internally, and the order of sets of strings depends on PYTHONHASHSEED, which would make
    results irreproducible across processes."""
    nodes = list(G.nodes())
    H = nx.convert_node_labels_to_integers(G, ordering="default")
    comms = nx.community.louvain_communities(H, weight="weight", resolution=resolution, seed=seed)
    q = nx.community.modularity(H, comms, weight="weight", resolution=resolution)
    out = [{nodes[i] for i in c} for c in sorted(comms, key=min)]
    return out, float(q)


def induced_subgraph(G: nx.Graph, nodes: set[Any]) -> nx.Graph:
    """Induced subgraph whose node and edge order follows G (``G.subgraph`` may iterate over the
    given set, whose order for string nodes depends on PYTHONHASHSEED)."""
    H = nx.Graph()
    H.add_nodes_from(n for n in G if n in nodes)
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if u in nodes and v in nodes)
    return H


def degree_preserving_null(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Configuration-model null: double-edge swaps preserve every node's degree (weights reset to 1)."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from(G.edges())
    m = H.number_of_edges()
    if m >= 2:
        try:
            nx.double_edge_swap(H, nswap=2 * m, max_tries=20 * m, seed=int(rng.integers(2**31)))
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            pass
    nx.set_edge_attributes(H, 1.0, "weight")
    return H


def labels_from_communities(nodes: list[Any], comms: list[set[Any]]) -> np.ndarray:
    lookup = {n: i for i, c in enumerate(comms) for n in c}
    return np.array([lookup.get(n, -1) for n in nodes])


def network_viz(G: nx.Graph, groups: dict[Any, int] | None = None, title: str = "network") -> dict[str, Any]:
    nodes = [{"id": str(n), "group": int(groups.get(n, 0)) if groups else 0} for n in list(G.nodes())[:MAX_POINTS]]
    edges = [{"source": str(a), "target": str(b), "weight": float(d.get("weight", 1.0))}
             for a, b, d in list(G.edges(data=True))[:MAX_POINTS]]
    return {"type": "network", "title": title, "nodes": nodes, "edges": edges}


def empirical_p(observed: float, null: np.ndarray, *, greater: bool = True) -> float:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return float("nan")
    k = np.sum(null >= observed) if greater else np.sum(null <= observed)
    return float((1 + k) / (1 + null.size))
