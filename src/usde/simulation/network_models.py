"""Random-graph generators and stochastic processes on networks.

Graph generators (family ``network``) return an **edge list**: one row per undirected edge with
columns ``source, target`` (the stochastic block model adds ``source_block, target_block``).
The node count is stored in ``frame.attrs["n_nodes"]`` (isolated nodes have no rows).
``t_max`` and ``n_points`` are ignored by generators.

Network processes (family ``propagation`` / ``complexity``) build a fresh seeded graph per
replicate (``graph`` option: ``barabasi_albert``, ``erdos_renyi`` or ``watts_strogatz`` with the
requested mean degree) and run in discrete time steps (``t_max`` = number of steps; ``n_points``
is ignored, every step is reported).
"""

from __future__ import annotations

from typing import ClassVar

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from usde.core.contracts import InputValidationError

from .base import Parameter, SimulationModel, option_choice, option_float, option_int

GRAPHS = ("barabasi_albert", "erdos_renyi", "watts_strogatz")


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def make_graph(kind: str, n: int, mean_degree: float, rng: np.random.Generator, ws_beta: float = 0.1) -> np.ndarray:
    """Edge array (m, 2) of a seeded random graph with approximately the requested mean degree."""
    n = int(n)
    if kind == "barabasi_albert":
        m = max(1, min(n - 1, round(mean_degree / 2)))
        g = nx.barabasi_albert_graph(n, m, seed=_seed(rng))
    elif kind == "erdos_renyi":
        g = nx.fast_gnp_random_graph(n, min(1.0, mean_degree / max(n - 1, 1)), seed=_seed(rng))
    elif kind == "watts_strogatz":
        k = max(2, min(n - 1, 2 * round(mean_degree / 2)))
        g = nx.watts_strogatz_graph(n, k, ws_beta, seed=_seed(rng))
    else:
        raise InputValidationError(f"unknown graph {kind!r}; choose from {list(GRAPHS)}")
    e = np.array(g.edges(), dtype=np.int64).reshape(-1, 2)
    return e


def adjacency(n: int, edges: np.ndarray) -> csr_matrix:
    if len(edges) == 0:
        return csr_matrix((n, n))
    r = np.concatenate([edges[:, 0], edges[:, 1]])
    c = np.concatenate([edges[:, 1], edges[:, 0]])
    a = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    a.data[:] = 1.0  # collapse duplicates
    return a


def _edge_frame(g: nx.Graph) -> pd.DataFrame:
    e = np.array(g.edges(), dtype=np.int64).reshape(-1, 2)
    df = pd.DataFrame({"source": e[:, 0], "target": e[:, 1]})
    df.attrs["n_nodes"] = g.number_of_nodes()
    return df


class _GraphModel(SimulationModel):
    family = "network"
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "not applicable"
    output_format = "edge list: source, target (n_nodes in attrs)"
    supports_noise = False
    observables = ["degree distribution", "clustering", "path lengths", "components"]
    supported_modules = ["network_discovery", "pattern_oriented_modeling", "propagation_discovery", "topological_discovery"]
    solver = "networkx generator with a seed drawn from the model's generator"
    numerical_limitations = ["finite-size effects for small n"]

    def _run(self, p, init, t_max, n_points, rng, **options):
        return _edge_frame(self.graph(p, rng))

    def graph(self, p: dict[str, float], rng: np.random.Generator) -> nx.Graph:
        raise NotImplementedError


class ErdosRenyi(_GraphModel):
    id = "erdos_renyi"
    name = "Erdős–Rényi random graph G(n, p)"
    formulation = r"P(A_{ij}=1) = p\ \text{independently for } i<j"
    interpretation = "Maximally random graph with a given edge density; Poisson degrees for large n."
    parameters = {
        "n": Parameter(100, 2, 20000, "nodes", "number of nodes", integer=True),
        "p": Parameter(0.05, 0.0, 1.0, "1", "edge probability"),
    }
    assumptions = ["edges independent and equiprobable"]
    expected_behaviours = ["mean degree p(n-1)", "giant component appears at p(n-1) = 1", "clustering ≈ p"]
    references = ["Erdős P. & Rényi A. (1959) Publ. Math. Debrecen 6:290", "Gilbert E.N. (1959) Ann. Math. Stat. 30:1141"]

    def graph(self, p, rng):
        return nx.fast_gnp_random_graph(int(p["n"]), p["p"], seed=_seed(rng))


class WattsStrogatz(_GraphModel):
    id = "watts_strogatz"
    name = "Watts–Strogatz small-world graph"
    formulation = r"\text{ring lattice of degree } k,\ \text{each edge rewired with probability } \beta"
    interpretation = "Interpolates between a clustered lattice (beta=0) and a random graph (beta=1)."
    parameters = {
        "n": Parameter(100, 3, 20000, "nodes", "number of nodes", integer=True),
        "k": Parameter(4, 2, 1000, "neighbours", "lattice degree (even)", integer=True),
        "beta": Parameter(0.1, 0.0, 1.0, "1", "rewiring probability"),
    }
    assumptions = ["uniform rewiring"]
    expected_behaviours = ["high clustering and short paths for 0.01 < beta < 0.1"]
    references = ["Watts D.J. & Strogatz S.H. (1998) Nature 393:440"]

    def check_params(self, p):
        if p["k"] >= p["n"] or int(p["k"]) % 2:
            raise InputValidationError("watts_strogatz needs an even k < n")

    def graph(self, p, rng):
        return nx.watts_strogatz_graph(int(p["n"]), int(p["k"]), p["beta"], seed=_seed(rng))


class BarabasiAlbert(_GraphModel):
    id = "barabasi_albert"
    name = "Barabási–Albert preferential attachment"
    formulation = r"\Pi(k_i) = k_i / \sum_j k_j,\ m \text{ edges per new node}"
    interpretation = "Growth with preferential attachment produces scale-free degree distributions."
    parameters = {
        "n": Parameter(100, 3, 20000, "nodes", "number of nodes", integer=True),
        "m": Parameter(2, 1, 100, "edges", "edges added per new node", integer=True),
    }
    assumptions = ["linear preferential attachment", "growth by single nodes"]
    expected_behaviours = ["P(k) ~ k^-3 for large n", "mean degree ≈ 2m"]
    references = ["Barabási A.-L. & Albert R. (1999) Science 286:509"]

    def check_params(self, p):
        if p["m"] >= p["n"]:
            raise InputValidationError("barabasi_albert needs m < n")

    def graph(self, p, rng):
        return nx.barabasi_albert_graph(int(p["n"]), int(p["m"]), seed=_seed(rng))


class StochasticBlockModel(_GraphModel):
    id = "stochastic_block_model"
    name = "Stochastic block model"
    formulation = r"P(A_{ij}=1) = p_{\text{in}} \text{ if } b_i=b_j \text{ else } p_{\text{out}}"
    interpretation = "Planted community structure with equal-size blocks."
    parameters = {
        "n_blocks": Parameter(2, 1, 50, "blocks", "number of communities", integer=True),
        "block_size": Parameter(50, 1, 5000, "nodes", "nodes per block", integer=True),
        "p_in": Parameter(0.2, 0.0, 1.0, "1", "within-block edge probability"),
        "p_out": Parameter(0.01, 0.0, 1.0, "1", "between-block edge probability"),
    }
    assumptions = ["edges independent given block labels"]
    expected_behaviours = ["communities detectable when (p_in - p_out) large relative to sqrt(mean degree)"]
    references = ["Holland, Laskey & Leinhardt (1983) Social Networks 5:109"]
    output_format = "edge list: source, target, source_block, target_block"

    def check_params(self, p):
        if p["n_blocks"] * p["block_size"] > 20000:
            raise InputValidationError("stochastic_block_model limited to 20000 nodes")

    def _run(self, p, init, t_max, n_points, rng, **options):
        nb, bs = int(p["n_blocks"]), int(p["block_size"])
        probs = np.full((nb, nb), p["p_out"])
        np.fill_diagonal(probs, p["p_in"])
        g = nx.stochastic_block_model([bs] * nb, probs.tolist(), seed=_seed(rng))
        df = _edge_frame(g)
        df["source_block"] = df["source"] // bs
        df["target_block"] = df["target"] // bs
        return df


class ConfigurationModel(_GraphModel):
    id = "configuration_model"
    name = "Configuration model with power-law degrees"
    formulation = r"P(k) \propto k^{-\gamma},\ k_{\min} \le k \le k_{\max},\ \text{random stub matching}"
    interpretation = "Random graph conditioned on a heavy-tailed degree sequence."
    parameters = {
        "n": Parameter(200, 10, 20000, "nodes", "number of nodes", integer=True),
        "gamma": Parameter(2.5, 2.01, 5.0, "1", "degree exponent"),
        "k_min": Parameter(2, 1, 100, "edges", "minimum degree", integer=True),
        "k_max": Parameter(50, 1, 10000, "edges", "maximum degree", integer=True),
    }
    assumptions = ["stub matching; multi-edges and self-loops removed afterwards (degrees slightly reduced)"]
    expected_behaviours = ["degree distribution follows the requested power law up to k_max"]
    references = ["Molloy M. & Reed B. (1995) Random Struct. Alg. 6:161", "Newman M.E.J. (2010) Networks: An Introduction"]

    def check_params(self, p):
        if p["k_max"] < p["k_min"] or p["k_max"] >= p["n"]:
            raise InputValidationError("configuration_model needs k_min <= k_max < n")

    def graph(self, p, rng):
        n = int(p["n"])
        u = rng.random(n)
        k = np.floor(p["k_min"] * (1 - u) ** (-1.0 / (p["gamma"] - 1))).astype(int)
        k = np.clip(k, int(p["k_min"]), int(p["k_max"]))
        if k.sum() % 2:
            k[int(rng.integers(n))] += 1
        g = nx.Graph(nx.configuration_model(k.tolist(), seed=_seed(rng)))
        g.remove_edges_from(nx.selfloop_edges(g))
        return g


# ---------------------------------------------------------------------- processes on networks
_NET_PARAMS = {
    "n": Parameter(500, 10, 20000, "nodes", "number of nodes", integer=True),
    "mean_degree": Parameter(4.0, 1.0, 50.0, "edges", "target mean degree of the generated graph"),
}
_NET_OPTIONS = {
    "graph": "network generator: barabasi_albert (default), erdos_renyi, watts_strogatz",
    "ws_beta": "rewiring probability for watts_strogatz (default 0.1)",
}


class _NetworkEpidemic(SimulationModel):
    family = "propagation"
    state_variables = ["S", "I", "R"]
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "initial_infected nodes chosen uniformly at random"
    supports_noise = False
    recovered_immune: ClassVar[bool] = True
    well_mixed: ClassVar[bool] = False
    default_t_max = 100.0
    max_t = 100000.0
    output_format = "long: replicate, t, S, I, R, new_infections (one row per step per replicate; counts)"
    observables = ["epidemic curve I(t)", "incidence", "final size R(∞)/n", "peak time"]
    supported_modules = ["propagation_discovery", "pattern_oriented_modeling", "simulation_based_inference"]
    numerical_limitations = ["discrete-time approximation of a continuous process", "stochastic extinction for small initial_infected"]
    options_doc: ClassVar[dict[str, str]] = {**_NET_OPTIONS, "n_replicates": "independent replicates (graph and epidemic), default 1"}

    def check_params(self, p):
        if p["initial_infected"] > p["n"]:
            raise InputValidationError("initial_infected cannot exceed n")

    def _run(self, p, init, t_max, n_points, rng, **options):
        reps = option_int(options, "n_replicates", 1, 1, 1000)
        kind = option_choice(options, "graph", "barabasi_albert", GRAPHS) if not self.well_mixed else ""
        ws_beta = option_float(options, "ws_beta", 0.1, 0.0, 1.0)
        n = int(p["n"])
        if reps * n > 2_000_000:
            raise InputValidationError("n_replicates * n limited to 2e6 nodes")
        A = None
        if not self.well_mixed:
            # replicates are independent graphs, run together as one block-diagonal graph
            edges = [make_graph(kind, n, p["mean_degree"], rng, ws_beta) + r * n for r in range(reps)]
            A = adjacency(reps * n, np.vstack(edges))
        return self._epidemic(A, n, reps, p, int(t_max), rng)

    def _epidemic(self, A, n, reps, p, steps, rng) -> pd.DataFrame:
        """Synchronous discrete-time SIR/SIS on ``reps`` independent blocks of ``n`` nodes."""
        state = np.zeros((reps, n), dtype=np.int8)  # 0 S, 1 I, 2 R
        i0 = int(p["initial_infected"])
        for r in range(reps):
            state[r, rng.choice(n, i0, replace=False)] = 1
        out = np.zeros((reps, steps + 1, 4), dtype=np.int64)
        out[:, 0] = np.stack([(state == 0).sum(1), (state == 1).sum(1), (state == 2).sum(1), np.full(reps, i0)], 1)
        beta, gamma = p["beta"], p["gamma"]
        for t in range(1, steps + 1):
            inf = state == 1
            sus = state == 0
            u = rng.random((reps, n))
            if self.well_mixed:
                pinf = 1.0 - np.exp(-beta * p["mean_degree"] * inf.sum(1, keepdims=True) / n)
                new = sus & (u < pinf)
            else:
                k = (A @ inf.ravel().astype(float)).reshape(reps, n)
                new = sus & (k > 0) & (u < 1.0 - (1.0 - beta) ** k)
            rec = inf & (rng.random((reps, n)) < gamma)
            state[new] = 1
            state[rec] = 2 if self.recovered_immune else 0
            out[:, t] = np.stack([(state == 0).sum(1), (state == 1).sum(1), (state == 2).sum(1), new.sum(1)], 1)
        df = pd.DataFrame(out.reshape(-1, 4), columns=["S", "I", "R", "new_infections"])
        df.insert(0, "t", np.tile(np.arange(steps + 1, dtype=float), reps))
        df.insert(0, "replicate", np.repeat(np.arange(reps), steps + 1))
        return df


class NetworkSIR(_NetworkEpidemic):
    id = "network_sir"
    name = "Stochastic SIR on a network (discrete time)"
    formulation = r"P(S_i\to I_i) = 1-(1-\beta)^{k_i^{I}},\quad P(I_i\to R_i)=\gamma \text{ per step}"
    interpretation = "Contact-network epidemic: infection passes along edges; recovered nodes are immune."
    parameters = {
        **_NET_PARAMS,
        "beta": Parameter(0.1, 0.0, 1.0, "1/step", "per-edge transmission probability per step"),
        "gamma": Parameter(0.1, 0.0, 1.0, "1/step", "recovery probability per step"),
        "initial_infected": Parameter(5, 1, 20000, "nodes", "initially infected nodes", integer=True),
    }
    assumptions = ["static network", "independent transmission along each S–I edge", "geometric infectious period"]
    solver = "synchronous discrete-time Monte Carlo with a seeded generator"
    expected_behaviours = ["S+I+R = n", "heterogeneous (BA) networks: faster early growth and lower epidemic threshold than ER at equal mean degree"]
    references = ["Pastor-Satorras R. et al. (2015) Rev. Mod. Phys. 87:925", "Keeling M.J. & Eames K.T.D. (2005) J. R. Soc. Interface 2:295"]


class NetworkSIS(_NetworkEpidemic):
    id = "network_sis"
    name = "Stochastic SIS on a network (discrete time)"
    formulation = r"P(S_i\to I_i) = 1-(1-\beta)^{k_i^{I}},\quad P(I_i\to S_i)=\gamma \text{ per step}"
    interpretation = "Contact-network epidemic without immunity; endemic state above the threshold."
    parameters = NetworkSIR.parameters
    recovered_immune = False
    assumptions = ["static network", "no immunity", "geometric infectious period"]
    solver = "synchronous discrete-time Monte Carlo with a seeded generator"
    expected_behaviours = ["R column stays 0", "endemic prevalence above the epidemic threshold"]
    references = ["Pastor-Satorras R. & Vespignani A. (2001) Phys. Rev. Lett. 86:3200"]


class StochasticSIR(_NetworkEpidemic):
    id = "stochastic_sir"
    name = "Well-mixed stochastic SIR (chain binomial)"
    formulation = r"P(S\to I) = 1 - \exp(-\beta \bar k I / n),\quad P(I\to R)=\gamma"
    interpretation = "Mass-action (homogeneous mixing) counterpart of network_sir with the same mean contact number."
    parameters = NetworkSIR.parameters
    well_mixed = True
    options_doc: ClassVar[dict[str, str]] = {"n_replicates": "independent replicates, default 1"}
    assumptions = ["homogeneous mixing", "geometric infectious period"]
    solver = "chain-binomial (Reed–Frost-type) discrete-time Monte Carlo"
    expected_behaviours = ["R0 ≈ beta·mean_degree/gamma", "final size close to the SIR final-size relation for large n"]
    references = ["Bailey N.T.J. (1975) The Mathematical Theory of Infectious Diseases"]


class _Cascade(SimulationModel):
    family = "propagation"
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "n_seeds seed nodes chosen uniformly at random per cascade"
    supports_noise = False
    output_format = "one row per cascade: cascade, size (active nodes incl. seeds), depth (rounds)"
    observables = ["cascade size distribution", "cascade depth"]
    supported_modules = ["propagation_discovery", "pattern_oriented_modeling", "simulation_based_inference"]
    numerical_limitations = ["one graph per simulate() call; cascades share that graph"]
    options_doc: ClassVar[dict[str, str]] = {**_NET_OPTIONS, "n_cascades": "number of cascades (default 200)"}

    def check_params(self, p):
        if p["n_seeds"] > p["n"]:
            raise InputValidationError("n_seeds cannot exceed n")

    def _run(self, p, init, t_max, n_points, rng, **options):
        nc = option_int(options, "n_cascades", 200, 1, 100000)
        kind = option_choice(options, "graph", "barabasi_albert", GRAPHS)
        n = int(p["n"])
        A = adjacency(n, make_graph(kind, n, p["mean_degree"], rng, option_float(options, "ws_beta", 0.1, 0, 1)))
        sizes, depths = np.zeros(nc, int), np.zeros(nc, int)
        for c in range(nc):
            sizes[c], depths[c] = self._cascade(A, n, p, rng)
        return pd.DataFrame({"cascade": np.arange(nc), "size": sizes, "depth": depths})


class IndependentCascade(_Cascade):
    id = "independent_cascade"
    name = "Independent cascade model"
    formulation = r"\text{each newly active } u \text{ activates each inactive neighbour } v \text{ once with probability } p"
    interpretation = "Information or contagion spreading with one-shot independent activation attempts."
    parameters = {
        **_NET_PARAMS,
        "p_activation": Parameter(0.1, 0.0, 1.0, "1", "activation probability per edge"),
        "n_seeds": Parameter(1, 1, 1000, "nodes", "seed nodes per cascade", integer=True),
    }
    assumptions = ["independent activation attempts", "progressive (no deactivation)"]
    solver = "breadth-first Monte Carlo"
    expected_behaviours = ["cascade sizes heavy-tailed near the critical point p·(<k²>-<k>)/<k> = 1"]
    references = ["Kempe, Kleinberg & Tardos (2003) KDD:137", "Goldenberg, Libai & Muller (2001) Marketing Letters 12:211"]

    def _cascade(self, A, n, p, rng):
        active = np.zeros(n, bool)
        frontier = rng.choice(n, int(p["n_seeds"]), replace=False)
        active[frontier] = True
        depth = 0
        while len(frontier):
            nbrs = np.concatenate([A.indices[A.indptr[u]:A.indptr[u + 1]] for u in frontier])
            hit = nbrs[rng.random(len(nbrs)) < p["p_activation"]]
            hit = np.unique(hit[~active[hit]])
            if len(hit) == 0:
                break
            active[hit] = True
            frontier = hit
            depth += 1
        return int(active.sum()), depth


class LinearThreshold(_Cascade):
    id = "linear_threshold"
    name = "Linear threshold model"
    formulation = r"v \text{ activates when } \sum_{u\in N(v)\,\text{active}} 1/k_v \ge \theta_v,\ \theta_v\sim U(0,\theta_{\max})"
    interpretation = "Complex contagion: adoption once the active fraction of neighbours exceeds a private threshold."
    parameters = {
        **_NET_PARAMS,
        "threshold_max": Parameter(1.0, 1e-6, 1.0, "1", "thresholds are uniform on [0, threshold_max]"),
        "n_seeds": Parameter(1, 1, 1000, "nodes", "seed nodes per cascade", integer=True),
    }
    assumptions = ["uniform neighbour weights 1/k_v", "fresh random thresholds per cascade", "progressive"]
    solver = "synchronous threshold updates until no change"
    expected_behaviours = ["global cascades for low thresholds; small cascades when thresholds are high (Watts 2002)"]
    references = ["Granovetter M. (1978) Am. J. Sociol. 83:1420", "Watts D.J. (2002) PNAS 99:5766"]

    def _cascade(self, A, n, p, rng):
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        theta = rng.uniform(0, p["threshold_max"], n)
        active = np.zeros(n, bool)
        active[rng.choice(n, int(p["n_seeds"]), replace=False)] = True
        depth = 0
        while True:
            infl = (A @ active.astype(float)) / deg
            new = (~active) & (infl >= theta) & (infl > 0)
            if not new.any():
                break
            active |= new
            depth += 1
        return int(active.sum()), depth


class Percolation(SimulationModel):
    id = "percolation"
    name = "Bond/site percolation on a random network"
    family = "complexity"
    formulation = r"\text{keep each edge (bond) or node (site) with probability } p;\ P_\infty(p) = |\text{giant}|/n"
    interpretation = "Robustness/connectivity transition: a giant component appears above a critical occupation probability."
    parameters = {
        **_NET_PARAMS,
        "p_min": Parameter(0.0, 0.0, 1.0, "1", "smallest occupation probability"),
        "p_max": Parameter(1.0, 0.0, 1.0, "1", "largest occupation probability"),
    }
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}
    initial_description = "not applicable"
    assumptions = ["independent occupation", "fresh graph per trial"]
    solver = "scipy.sparse.csgraph.connected_components on the occupied subgraph"
    observables = ["giant_fraction", "mean_cluster_size"]
    expected_behaviours = ["bond threshold p_c ≈ <k>/(<k²>-<k>) (Molloy–Reed)", "mean finite-cluster size peaks near p_c"]
    numerical_limitations = ["finite n rounds the transition", "n_points ignored; use n_p"]
    supported_modules = ["phase_transition_discovery", "pattern_oriented_modeling"]
    references = ["Callaway D.S. et al. (2000) Phys. Rev. Lett. 85:5468", "Stauffer D. & Aharony A. (1994) Introduction to Percolation Theory"]
    output_format = "one row per p: p, giant_fraction, giant_fraction_sd, mean_cluster_size, n (graph size)"
    supports_noise = False
    options_doc: ClassVar[dict[str, str]] = {
        **_NET_OPTIONS,
        "mode": "'bond' (default) or 'site'",
        "n_p": "number of p values (default 21)",
        "n_trials": "graphs per p value (default 5)",
    }

    def check_params(self, p):
        if p["p_min"] > p["p_max"]:
            raise InputValidationError("p_min must not exceed p_max")

    def _run(self, p, init, t_max, n_points, rng, **options):
        kind = option_choice(options, "graph", "barabasi_albert", GRAPHS)
        mode = option_choice(options, "mode", "bond", ("bond", "site"))
        n_p = option_int(options, "n_p", 21, 2, 500)
        trials = option_int(options, "n_trials", 5, 1, 1000)
        n = int(p["n"])
        ps = np.linspace(p["p_min"], p["p_max"], n_p)
        rows = []
        for q in ps:
            g_frac, chi = [], []
            for _ in range(trials):
                e = make_graph(kind, n, p["mean_degree"], rng, option_float(options, "ws_beta", 0.1, 0, 1))
                if mode == "bond":
                    keep_nodes = np.ones(n, bool)
                    e = e[rng.random(len(e)) < q]
                else:
                    keep_nodes = rng.random(n) < q
                    e = e[keep_nodes[e[:, 0]] & keep_nodes[e[:, 1]]]
                _, lab = connected_components(adjacency(n, e), directed=False)
                sizes = np.bincount(lab[keep_nodes], minlength=lab.max() + 1) if keep_nodes.any() else np.zeros(1, int)
                sizes = sizes[sizes > 0]
                if len(sizes) == 0:
                    g_frac.append(0.0)
                    chi.append(0.0)
                    continue
                big = sizes.max()
                g_frac.append(big / n)
                rest = np.sort(sizes)[:-1]
                chi.append(float((rest**2).sum() / rest.sum()) if rest.sum() > 0 else 0.0)
            rows.append((q, float(np.mean(g_frac)), float(np.std(g_frac)), float(np.mean(chi)), n))
        return pd.DataFrame(rows, columns=["p", "giant_fraction", "giant_fraction_sd", "mean_cluster_size", "n"])


NETWORK_MODELS: list[type[SimulationModel]] = [
    ErdosRenyi, WattsStrogatz, BarabasiAlbert, StochasticBlockModel, ConfigurationModel,
    NetworkSIR, NetworkSIS, StochasticSIR, IndependentCascade, LinearThreshold, Percolation,
]


def edges_from_frame(frame: pd.DataFrame, source: str = "source", target: str = "target") -> tuple[int, np.ndarray]:
    """(n_nodes, edge array) from an edge-list frame with integer or arbitrary node labels."""
    if source not in frame.columns or target not in frame.columns:
        raise InputValidationError(f"edge list needs columns {source!r} and {target!r}")
    labels, inv = np.unique(np.concatenate([frame[source].to_numpy(), frame[target].to_numpy()]), return_inverse=True)
    m = len(frame)
    e = np.stack([inv[:m], inv[m:]], axis=1)
    n = int(frame.attrs.get("n_nodes", len(labels))) if np.issubdtype(labels.dtype, np.integer) else len(labels)
    return max(n, len(labels)), e
