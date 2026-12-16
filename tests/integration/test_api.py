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
