"""CLI end-to-end through ``usde.cli.main`` (same Platform as API and SDK)."""

from __future__ import annotations

import json

import pytest

from usde.cli import main


@pytest.fixture(autouse=True)
def _iso(settings):
    yield


def test_doctor(capsys):
    assert main(["doctor"]) == 0
    assert "module registry loads" in capsys.readouterr().out


def test_modules_list_and_describe(capsys):
    assert main(["modules", "list"]) == 0
    out = capsys.readouterr().out
    assert "symbolic_regression" in out
    assert main(["--json", "modules", "describe", "causal_discovery"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "causal_discovery"


def test_discover_demo(capsys):
    assert main(["--json", "discover", "--demo", "free_fall", "-m", "symbolic_regression", "-y", "height", "-x", "t"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["status"] == "succeeded"
    assert "t**2" in d["summary"]


def test_unknown_demo_exits_2(capsys):
    assert main(["discover", "--demo", "nope", "-m", "symbolic_regression"]) == 2


def test_benchmark_run(capsys):
    assert main(["benchmark", "run", "--ids", "sr_quadratic,neg_sr_noise", "--seeds", "0"]) == 0
    assert "recovery rate" in capsys.readouterr().out


def test_integration_status_unde(capsys):
    assert main(["--json", "integration", "status", "unde"]) == 0
    assert json.loads(capsys.readouterr().out)["available"] is False


def test_workflow_execute(tmp_path, capsys):
    spec = tmp_path / "wf.yaml"
    spec.write_text(
        "name: cli_wf\nnodes:\n"
        "  - id: stats\n    type: discovery\n    module: statistical_discovery\n    feature_variables: [t, N]\n"
    )
    assert main(["--json", "workflow", "execute", str(spec), "--demo", "logistic_growth"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "completed"
