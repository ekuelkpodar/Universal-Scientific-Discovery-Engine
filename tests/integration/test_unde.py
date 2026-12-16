"""Live UNDE integration (contract usde-unde-adapter/1). Skipped unless USDE_UNDE_PYTHON points at a Python
environment where UNDE (github.com/ekuelkpodar/Network-Dynamics-Engine) is installed. UNDE must live in its own
environment: its wheel ships an unrelated ``usde`` package that would shadow this one."""

from __future__ import annotations

import os

import pytest

from usde.integrations.unde.adapter import UNDEAdapter

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get("USDE_UNDE_PYTHON"), reason="USDE_UNDE_PYTHON not set")]

UNDE_PYTHON = os.environ.get("USDE_UNDE_PYTHON", "")
GRAPH = {"generator": "erdos_renyi", "args": {"n": 300, "mean_degree": 6}, "seed": 1}


@pytest.fixture(scope="module")
def unde():
    a = UNDEAdapter()
    st = a.status()
    assert st["available"], st
    assert st["transport"] == "subprocess"
    return a


def test_models(unde):
    models = unde.list_models()
    assert len(models) > 100
    sir = unde.get_model("PM-003")
    assert sir["name"] == "SIR"
    assert {p["name"] for p in sir["params"]} >= {"beta", "gamma"}


def test_single_and_ensemble(unde):
    r = unde.simulate("SIR", graph=GRAPH, params={"beta": 0.5}, seed=0, initial=5)
    assert r["kind"] == "single" and set(r["series"]) >= {"S", "I", "R"}
    assert r["scalars"]["final_S"] + r["scalars"]["final_R"] + r["scalars"]["final_I"] == 300
    e = unde.simulate("SIR", graph=GRAPH, params={"beta": 0.5}, seed=0, initial=5, kind="ensemble", n=5)
    assert len(e["scalars"]["cascade_size"]) == 5


def test_sweep_shows_epidemic_threshold(unde):
    sw = unde.parameter_sweep("SIR", "beta", [0.02, 0.6], graph=GRAPH, seed=0, initial=5)
    assert sw[0]["summary"]["cascade_size"] < sw[1]["summary"]["cascade_size"]


def test_api_route(platform, unde, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("USDE_UNDE_PYTHON", UNDE_PYTHON)  # the isolation fixture clears it
    from usde.api.app import create_app

    c = TestClient(create_app(platform), raise_server_exceptions=False)
    r = c.post("/api/v1/integrations/unde/simulate",
               json={"model": "SIR", "graph": GRAPH, "params": {"beta": 0.5}, "initial": 5, "ensemble": 3})
    assert r.status_code == 200, r.text
    assert len(r.json()["scalars"]["cascade_size"]) == 3
