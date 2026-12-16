"""Private graph helpers for causal discovery: mixed-graph adjacency matrices, Meek rules,
DAG -> CPDAG conversion and the structural Hamming distance (SHD).

Representation: ``G[i, j] = 1`` means there is an edge mark from i to j. ``G[i, j] = G[j, i] = 1`` is an
undirected edge i -- j; ``G[i, j] = 1, G[j, i] = 0`` is a directed edge i -> j.
"""

from __future__ import annotations

import itertools

import numpy as np


def is_directed(G: np.ndarray, i: int, j: int) -> bool:
    return bool(G[i, j] and not G[j, i])


def is_undirected(G: np.ndarray, i: int, j: int) -> bool:
    return bool(G[i, j] and G[j, i])


def adjacent(G: np.ndarray, i: int, j: int) -> bool:
    return bool(G[i, j] or G[j, i])


def meek_rules(G: np.ndarray) -> np.ndarray:
    """Apply Meek's rules R1-R3 until closure (complete for a pattern without background knowledge)."""
    G = G.copy()
    d = len(G)
    changed = True
    while changed:
        changed = False
        for i, j in itertools.permutations(range(d), 2):
            if not is_undirected(G, i, j):
                continue
            # R1: k -> i, i -- j, k and j non-adjacent  =>  i -> j
            r1 = any(is_directed(G, k, i) and not adjacent(G, k, j) for k in range(d) if k not in (i, j))
            # R2: i -> k -> j and i -- j  =>  i -> j
            r2 = any(is_directed(G, i, k) and is_directed(G, k, j) for k in range(d) if k not in (i, j))
            # R3: i -- k, i -- l, k -> j, l -> j, k and l non-adjacent, i -- j  =>  i -> j
            r3 = False
            ks = [k for k in range(d) if k not in (i, j) and is_undirected(G, i, k) and is_directed(G, k, j)]
            for k, m in itertools.combinations(ks, 2):
                if not adjacent(G, k, m):
                    r3 = True
                    break
            if r1 or r2 or r3:
                G[j, i] = 0
                changed = True
    return G


def dag_to_cpdag(nodes: list[str], parents: dict[str, list[str]]) -> np.ndarray:
    """CPDAG (essential graph) of a DAG: skeleton + v-structures + Meek closure."""
    idx = {v: k for k, v in enumerate(nodes)}
    d = len(nodes)
    G = np.zeros((d, d), int)
    for c, ps in parents.items():
        for p in ps:
            G[idx[p], idx[c]] = G[idx[c], idx[p]] = 1
    for c, ps in parents.items():
        for a, b in itertools.combinations(ps, 2):
            ia, ib, ic = idx[a], idx[b], idx[c]
            if not adjacent(G, ia, ib):
                G[ic, ia] = 0
                G[ic, ib] = 0
    return meek_rules(G)


def edge_list(G: np.ndarray, nodes: list[str]) -> list[dict]:
    out = []
    for i, j in itertools.combinations(range(len(nodes)), 2):
        if is_undirected(G, i, j):
            out.append({"source": nodes[i], "target": nodes[j], "type": "undirected"})
        elif is_directed(G, i, j):
            out.append({"source": nodes[i], "target": nodes[j], "type": "directed"})
        elif is_directed(G, j, i):
            out.append({"source": nodes[j], "target": nodes[i], "type": "directed"})
    return out


def shd(G_est: np.ndarray, G_true: np.ndarray) -> int:
    """Structural Hamming distance between two mixed graphs on the same node order: number of node pairs
    whose edge status (absent, i--j, i->j, j->i) differs."""
    d = len(G_est)
    total = 0
    for i, j in itertools.combinations(range(d), 2):
        if (G_est[i, j], G_est[j, i]) != (G_true[i, j], G_true[j, i]):
            total += 1
    return total


def edges_to_matrix(edges: list[dict], nodes: list[str]) -> np.ndarray:
    idx = {v: k for k, v in enumerate(nodes)}
    G = np.zeros((len(nodes), len(nodes)), int)
    for e in edges:
        a, b = idx[e["source"]], idx[e["target"]]
        G[a, b] = 1
        if e["type"] == "undirected":
            G[b, a] = 1
    return G
