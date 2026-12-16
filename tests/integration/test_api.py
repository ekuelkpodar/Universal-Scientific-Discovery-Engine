"""HTTP API: shared execution path, structured errors, idempotency, auth/RBAC, uploads, SSE, exports."""

from __future__ import annotations

import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from usde.api.app import create_app
from usde.platform import Platform

API = "/api/v1"


@pytest.fixture()
def client(platform):
    return TestClient(create_app(platform), raise_server_exceptions=False)


def _demo(client, name="logistic_growth") -> str:
    r = client.post(f"{API}/datasets/demos/{name}")
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_health_and_status(client):
    assert client.get(f"{API}/health").json()["status"] == "ok"
    st = client.get(f"{API}/system/status").json()
    assert "version" in st
    assert r_headers_ok(client.get(f"{API}/health"))


def r_headers_ok(r) -> bool:
    return r.headers.get("x-content-type-options") == "nosniff" and "x-request-id" in {k.lower() for k in r.headers}


def test_module_catalog_is_honest(client):
    items = client.get(f"{API}/modules?limit=100").json()["items"]
    assert len(items) == 40
    statuses = {m["status"] for m in items}
    assert statuses <= {"operational", "experimental", "partial", "planned", "unavailable"}


def test_run_module_synchronously_records_claims(client):
    did = _demo(client)
    body = {"dataset_id": did, "target_variables": ["N"], "time_variable": "t"}
    r = client.post(f"{API}/modules/differential_equation_discovery/run?wait=true", json=body)
    assert r.status_code == 202
    run = r.json()
    assert run["status"] == "succeeded"
    assert "N**2" in run["result"]["summary"]
    claims = client.get(f"{API}/claims").json()
    assert claims["count"] >= 1
    cid = claims["items"][0]["id"]
    assert client.get(f"{API}/claims/{cid}").status_code == 200
    kg = client.get(f"{API}/knowledge-graph").json()
    assert kg["nodes"] and kg["edges"]
    prov = client.get(f"{API}/knowledge-graph/prov").json()
    assert "@context" in prov


def test_idempotency_key_returns_same_run(client):
    did = _demo(client)
    body = {"dataset_id": did, "feature_variables": ["t", "N"]}
    h = {"Idempotency-Key": "same-key"}
    a = client.post(f"{API}/modules/statistical_discovery/run?wait=true", json=body, headers=h).json()
    b = client.post(f"{API}/modules/statistical_discovery/run?wait=true", json=body, headers=h).json()
    assert a["id"] == b["id"]


def test_background_run_and_event_stream(client):
    did = _demo(client)
    r = client.post(f"{API}/modules/statistical_discovery/run", json={"dataset_id": did, "feature_variables": ["t", "N"]})
    rid = r.json()["id"]
    for _ in range(100):
        status = client.get(f"{API}/runs/{rid}").json()["status"]
        if status in ("succeeded", "failed", "inconclusive", "cancelled"):
            break
        time.sleep(0.1)
    assert status == "succeeded"
    with client.stream("GET", f"{API}/runs/{rid}/events") as ev:
        text = ""
        for chunk in ev.iter_text():
            text += chunk
            if "event: done" in text:
                break
    assert "event: done" in text


@pytest.mark.parametrize("path,code,status", [
    (f"{API}/runs/does-not-exist", "not_found", 404),
    (f"{API}/datasets/does-not-exist", "not_found", 404),
    (f"{API}/modules/does-not-exist", "not_found", 404),
])
def test_unknown_entities_are_404(client, path, code, status):
    r = client.get(path)
    assert r.status_code == status
    assert r.json()["error"]["code"] == code
    assert "request_id" in r.json()["error"]


def test_invalid_requests_are_422_without_tracebacks(client):
    did = _demo(client)
    r = client.post(f"{API}/modules/differential_equation_discovery/run", json={"dataset_id": did, "algorithm": "nope"})
    assert r.status_code == 422 and "no algorithm" in r.json()["error"]["message"]
    r = client.post(f"{API}/modules/differential_equation_discovery/run", json={"unexpected": 1})
    assert r.status_code == 422
    r = client.post(f"{API}/workflows", json={"bogus": 1})
    assert r.status_code == 422
    assert "Traceback" not in r.text


def test_upload_csv_and_refuse_pickle(client):
    csv = b"x,y\n" + b"".join(f"{i},{2 * i + 1}\n".encode() for i in range(50))
    r = client.post(f"{API}/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")},
                    data={"name": "lin", "units": json.dumps({"x": "m"})})
    assert r.status_code == 201, r.text
    did = r.json()["id"]
    prof = client.get(f"{API}/datasets/{did}/profile").json()
    assert prof["n_rows"] == 50
    r = client.post(f"{API}/datasets", files={"file": ("d.pkl", io.BytesIO(b"\x80\x04K\x01."), "application/octet-stream")},
                    data={"name": "bad"})
    assert r.status_code == 422
    assert "refused" in r.json()["error"]["message"]


def test_upload_size_limit(platform, monkeypatch):
    platform.settings.max_upload_mb = 0
    c = TestClient(create_app(platform), raise_server_exceptions=False)
    r = c.post(f"{API}/datasets", files={"file": ("d.csv", io.BytesIO(b"x\n" + b"1\n" * 10), "text/csv")}, data={"name": "x"})
    assert r.status_code == 413


def test_workflow_template_roundtrip_and_execute(client):
    did = _demo(client)
    wf = client.post(f"{API}/workflows", json={"template": "scientific_investigation", "target": "N", "time_variable": "t"})
    assert wf.status_code == 201
    wid = wf.json()["id"]
    y = client.get(f"{API}/workflows/{wid}?format=yaml").json()["yaml"]
    assert "scientific_investigation" in y
    r = client.post(f"{API}/workflows/{wid}/execute", json={"dataset_id": did, "wait": True})
    assert r.status_code == 202, r.text
    run = r.json()
    assert run["status"] in ("completed", "awaiting_approval", "partial"), run["status"]


def test_report_and_export(client):
    did = _demo(client)
    run = client.post(f"{API}/modules/statistical_discovery/run?wait=true",
                      json={"dataset_id": did, "feature_variables": ["t", "N"]}).json()
    rep = client.post(f"{API}/reports", json={"run_ids": [run["id"]]})
    assert rep.status_code == 201
    ex = client.post(f"{API}/exports", json={"run_ids": [run["id"]]}).json()
    d = client.get(ex["download"])
    assert d.status_code == 200 and d.headers["content-type"] == "application/zip"


def test_literature_requires_opt_in(client):
    r = client.get(f"{API}/literature/search?q=lotka")
    assert r.status_code == 424


def test_unde_status_reports_fallback(client):
    st = client.get(f"{API}/integrations/unde/status").json()
    assert st["available"] is False and st["error"]


# ---------------------------------------------------------------- auth / RBAC
@pytest.fixture()
def secured(settings, monkeypatch):
    monkeypatch.setenv("USDE_API_TOKENS", "v-tok:viewer:vic,r-tok:researcher:ria,a-tok:admin:ada")
    settings.auth_required = True
    return TestClient(create_app(Platform(settings)), raise_server_exceptions=False)


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_auth_required(secured):
    assert secured.get(f"{API}/health").status_code == 200
    assert secured.get(f"{API}/modules").status_code == 401
    assert secured.get(f"{API}/modules", headers=_h("wrong")).status_code == 401


def test_rbac_roles(secured):
    assert secured.get(f"{API}/modules", headers=_h("v-tok")).status_code == 200
    assert secured.post(f"{API}/datasets/demos/lorenz", headers=_h("v-tok")).status_code == 403
    assert secured.post(f"{API}/datasets/demos/lorenz", headers=_h("r-tok")).status_code == 201
    assert secured.get(f"{API}/audit", headers=_h("r-tok")).status_code == 403
    assert secured.get(f"{API}/audit", headers=_h("a-tok")).status_code == 200


def test_rate_limit(settings):
    settings.rate_limit_per_minute = 3
    c = TestClient(create_app(Platform(settings)), raise_server_exceptions=False)
    codes = [c.get(f"{API}/modules").status_code for _ in range(5)]
    assert 429 in codes


GATED = {"name": "gated", "nodes": [
    {"id": "profile", "type": "data_validation"},
    {"id": "gate", "type": "human_approval", "depends_on": ["profile"]},
    {"id": "stats", "type": "discovery", "module": "statistical_discovery", "depends_on": ["gate"]},
]}


def _wait_wf(client, wf_run_id, until=("completed", "failed"), timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = client.get(f"{API}/workflow-runs/{wf_run_id}").json()
        if st["status"] in until:
            return st
        time.sleep(0.1)
    raise AssertionError(f"workflow run did not reach {until}: {st}")


@pytest.mark.parametrize("mode", ["sync_resume", "async_resume", "approve_and_resume"])
def test_human_approval_gate_resumes_downstream_nodes(client, mode):
    did = _demo(client)
    wid = client.post(f"{API}/workflows", json=GATED).json()["id"]
    first = client.post(f"{API}/workflows/{wid}/execute", json={"dataset_id": did, "wait": True}).json()
    assert first["status"] == "awaiting_approval"
    assert first["nodes"]["gate"]["status"] == "awaiting_approval"
    assert first["nodes"]["stats"]["status"] == "skipped"
    rid = first["id"]
    # approving a node that is not waiting is refused
    assert client.post(f"{API}/workflow-runs/{rid}/approve", json={"node_id": "stats"}).status_code == 422
    if mode == "approve_and_resume":
        r = client.post(f"{API}/workflow-runs/{rid}/approve", json={"node_id": "gate", "resume": True})
        assert r.status_code == 200
        done = _wait_wf(client, rid)
    else:
        assert client.post(f"{API}/workflow-runs/{rid}/approve", json={"node_id": "gate"}).status_code == 200
        body = {"dataset_id": did, "resume_run_id": rid, "wait": mode == "sync_resume"}
        r = client.post(f"{API}/workflows/{wid}/execute", json=body)
        assert r.status_code == 202, r.text
        if mode == "async_resume":
            # the queued document keeps approvals and earlier node results
            assert "gate" in client.get(f"{API}/workflow-runs/{rid}").json()["approvals"]
        done = r.json() if mode == "sync_resume" else _wait_wf(client, rid)
    assert done["status"] == "completed", done
    assert done["nodes"]["gate"]["status"] == "succeeded"
    assert done["nodes"]["stats"]["status"] == "succeeded", done["nodes"]["stats"]
    assert done["nodes"]["stats"].get("run_id")


def test_pagination_has_more_and_timestamps_are_utc(client):
    for name in ("logistic_growth", "free_fall", "pendulum_periods"):
        _demo(client, name)
    p1 = client.get(f"{API}/datasets?limit=2").json()
    assert p1["count"] == 2 and p1["has_more"] is True and p1["next_offset"] == 2
    p2 = client.get(f"{API}/datasets?limit=2&offset=2").json()
    assert p2["count"] == 1 and p2["has_more"] is False and p2["next_offset"] is None
    assert {d["id"] for d in p1["items"]}.isdisjoint({d["id"] for d in p2["items"]})
    for d in p1["items"] + p2["items"]:
        assert d["created_at"].endswith("+00:00") or d["created_at"].endswith("Z"), d["created_at"]


def test_failed_run_carries_message_and_report_hides_server_path(client):
    did = _demo(client)
    r = client.post(f"{API}/modules/statistical_discovery/run?wait=true",
                    json={"dataset_id": did, "feature_variables": ["no_such_column"]}).json()
    assert r["status"] == "failed" and "no_such_column" in r["message"], r
    assert r["created_at"].endswith("+00:00")
    run = client.post(f"{API}/modules/statistical_discovery/run?wait=true",
                      json={"dataset_id": did, "feature_variables": ["t", "N"]}).json()
    rep = client.post(f"{API}/reports", json={"run_ids": [run["id"]]}).json()
    assert not rep["path"].startswith("/") and rep["path"].startswith("reports/")
