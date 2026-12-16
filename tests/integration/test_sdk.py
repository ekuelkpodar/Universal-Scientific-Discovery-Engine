"""SDK in local mode uses the same Platform execution path as the API."""

from __future__ import annotations

from usde.sdk import DiscoveryEngine


def test_discover_and_explain(platform):
    eng = DiscoveryEngine(platform=platform)
    ds = eng.datasets.demo("logistic_growth")
    r = eng.discover(ds, "differential_equation_discovery", target="N", time="t")
    assert r.ok
    eq = r.best_equation()
    assert eq is not None and "N**2" in eq.statement
    assert "differential_equation_discovery" in r.explain()


def test_workflow_builder_uses_passes_run_ids(platform):
    eng = DiscoveryEngine(platform=platform)
    ds = eng.datasets.demo("logistic_growth")
    wf = (eng.workflow("sr_then_hypotheses").on(ds)
          .add("symbolic_regression", id="eq", target="N", features=["t"])
          .then("hypothesis_generation", id="hg", uses=["eq"])
          .report())
    assert "source_nodes" in wf.to_yaml()
    out = wf.run()
    assert out["status"] == "completed", out
    assert out["nodes"]["eq"]["status"] == "succeeded"
    assert out["nodes"]["hg"]["status"] in ("succeeded", "inconclusive")
    assert eng.hypotheses()


def test_simulation_and_export(platform, tmp_path):
    eng = DiscoveryEngine(platform=platform)
    models = eng.simulation_models()
    assert len(models) >= 20
    df = eng.simulate("exponential_growth")
    assert len(df) > 10
    ds = eng.datasets.load(df, name="sim")
    r = eng.discover(ds, "statistical_discovery", features=list(df.columns))
    path = eng.export([r], tmp_path / "pkg")
    assert str(path).endswith(".zip")
