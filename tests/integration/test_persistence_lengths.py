"""Stored values must fit their declared column lengths.

SQLite ignores VARCHAR lengths but PostgreSQL enforces them, so a value that is too long only fails in a PostgreSQL
deployment (where it aborts knowledge-graph recording half-way). These tests check the declared lengths explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import String, func, select

from usde.core.contracts import DiscoveryRequest, InputValidationError
from usde.knowledge.graph import assumption_node_id
from usde.persistence.db import EDGE_ENDPOINT_MAX, Base

LONG = "a_rather_long_measured_variable_name_from_a_real_instrument_export_channel_07"  # 76 characters


def _run(platform, frame: pd.DataFrame, module: str, **req):
    ds = platform.datasets.add_frame(frame, name="lengths")
    rid = platform.submit(module, DiscoveryRequest(dataset_id=ds.id, **req), synchronous=True)
    return platform.jobs.get(rid)


def test_values_fit_declared_column_lengths(platform):
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    y = 0.8 * x + rng.normal(scale=0.5, size=n)
    z = 0.6 * y + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame({LONG + "_x": x, LONG + "_y": y, LONG + "_z": z})
    # statistical tests carry long assumption texts; causal discovery creates edges between column names
    assert _run(platform, frame, "statistical_discovery")["status"] in ("succeeded", "inconclusive")
    assert _run(platform, frame, "causal_discovery")["status"] in ("succeeded", "inconclusive")

    over = []
    with platform.db.session() as s:
        for table in Base.metadata.sorted_tables:
            for col in table.columns:
                length = getattr(col.type, "length", None)
                if isinstance(col.type, String) and length:
                    longest = s.execute(select(func.max(func.length(col)))).scalar() or 0
                    if longest > length:
                        over.append(f"{table.name}.{col.name}: {longest} > {length}")
    assert not over, over
    edges = platform.db.edges(limit=10_000)
    assert any(e["relation"] == "HAS_ASSUMPTION" for e in edges)


def test_add_edge_rejects_endpoints_longer_than_the_column(platform):
    with pytest.raises(InputValidationError):
        platform.db.add_edge("claim_x", "v" * (EDGE_ENDPOINT_MAX + 1), "HAS_ASSUMPTION")
    with pytest.raises(InputValidationError):
        platform.db.add_edge("", "claim_x", "HAS_ASSUMPTION")


def test_assumption_ids_are_bounded_stable_and_labelled_with_their_text(platform):
    text = "Pearson: linear association, approximately bivariate normal for exact p-values " * 3
    nid = assumption_node_id(text)
    assert len(nid) <= 64 and nid == assumption_node_id("  " + text.upper() + " ")
    assert nid != assumption_node_id(text + " different")
    platform.kg.relate("claim_demo", nid, "HAS_ASSUMPTION", text=text)
    node = next(n for n in platform.kg.subgraph()["nodes"] if n["id"] == nid)
    assert node["label"].startswith("Pearson: linear association")
