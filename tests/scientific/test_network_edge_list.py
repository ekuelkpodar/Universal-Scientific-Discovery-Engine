"""network_discovery must not correlate node-id columns of an edge list."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest

from usde.core.contracts import RunStatus
from usde.core.testing import run_on_frame


def _edge_list(seed: int = 0) -> pd.DataFrame:
    G = nx.barabasi_albert_graph(200, 2, seed=seed)
    return pd.DataFrame(list(G.edges()), columns=["source", "target"])


def test_edge_list_without_algorithm_runs_link_prediction():
    res = run_on_frame("network_discovery", _edge_list())
    assert res.status in (RunStatus.SUCCEEDED, RunStatus.INCONCLUSIVE), res.error
    assert res.algorithm == "link_prediction"
    assert any("edge list" in w for w in res.warnings)


@pytest.mark.parametrize("algo", ["correlation_network", "partial_correlation_network", "mutual_information_network"])
def test_association_algorithm_on_edge_list_is_refused(algo):
    res = run_on_frame("network_discovery", _edge_list(), algorithm=algo)
    assert res.status == RunStatus.FAILED
    assert "edge list" in (res.error or "")
    assert not res.claims


def test_explicit_features_still_allowed():
    df = _edge_list().assign(w=lambda d: d.source * 0.5 + 1.0)
    res = run_on_frame("network_discovery", df, algorithm="correlation_network", feature_variables=["source", "w"])
    assert res.status == RunStatus.SUCCEEDED, res.error

