"""USDE REST API (``/api/v1``).

Thin layer over :class:`usde.platform.Platform`: every scientific operation goes through the same
platform methods the SDK and CLI use. Cross-cutting concerns:

* authentication (bearer tokens) and role-based authorisation (viewer < researcher < admin);
* per-client sliding-window rate limiting;
* idempotency for run submission (``Idempotency-Key`` header);
* offset/limit pagination (``{"items", "limit", "offset", "count"}``);
* structured errors ``{"error": {"code", "message", "request_id"}}``;
* progress via polling (``GET /runs/{id}``) or server-sent events (``GET /runs/{id}/events``), and
  cooperative cancellation (``POST /runs/{id}/cancel``).
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from usde import __version__
from usde.core.contracts import (
    DiscoveryRequest,
    EpistemicStatus,
    InputValidationError,
    NotFoundError,
    ScientificClaim,
    USDEError,
    new_id,
)
from usde.platform import Platform, get_platform
from usde.security.auth import Principal, RateLimiter, authenticate

STATUS_FOR_CODE = {"invalid_input": 422, "not_found": 404, "dependency_unavailable": 424, "budget_exceeded": 429, "approval_required": 403,
                   "simulation_failed": 422, "usde_error": 400}
TERMINAL = {"succeeded", "failed", "inconclusive", "cancelled"}


def _err(status: int, code: str, message: str, request_id: str | None, details: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"error": {"code": code, "message": message, "request_id": request_id}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(body, status_code=status)


def page(fetch: Any, limit: int, offset: int) -> dict[str, Any]:
    """Page envelope. ``fetch(limit, offset)`` is asked for one extra item so ``has_more`` is exact;
    ``count`` is the number of items on this page, not a collection total."""
    items = list(fetch(limit + 1, offset))
    has_more = len(items) > limit
    items = items[:limit]
    return {"items": items, "limit": limit, "offset": offset, "count": len(items), "has_more": has_more,
            "next_offset": offset + limit if has_more else None}


# ---------------------------------------------------------------------- request bodies
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    domain: str = "general"
    research_question: str = ""


class StatusChange(BaseModel):
    status: EpistemicStatus
    reason: str = Field(min_length=3)
    evidence_run_id: str | None = None
    supports: bool | None = None


class WorkflowExec(BaseModel):
    dataset_id: str
    seed: int = 42
    wait: bool = False
    resume_run_id: str | None = None


class Approval(BaseModel):
    node_id: str
    resume: bool = False  # also resume the run in the background once approved


class SimRun(BaseModel):
    model: str
    params: dict[str, Any] = Field(default_factory=dict)
    initial: dict[str, Any] = Field(default_factory=dict)
    t_max: float | None = None
    n_points: int = Field(500, ge=2, le=200_000)
    seed: int = 0
    options: dict[str, Any] = Field(default_factory=dict)
    save_as_dataset: bool = False
    project_id: str = "default"


class ReportIn(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=200)
    title: str = "USDE research report"
    project_id: str = "default"


class ExportIn(ReportIn):
    include_raw_data: bool = False
    authorised_by: str | None = None


class PrincipleCheck(BaseModel):
    claim: ScientificClaim
    principles: list[str] | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class UNDESim(BaseModel):
    model: str
    graph: dict[str, Any] | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    initial: Any = None
    ensemble: int | None = Field(None, ge=1, le=1000)
    max_time: float | None = Field(None, gt=0)
    max_steps: int | None = Field(None, ge=1, le=50_000_000)
    variant: str | None = None


class BenchmarkIn(BaseModel):
    benchmark_ids: list[str] | None = None
    seeds: list[int] = Field(default_factory=lambda: [0])
    quick: bool = True


# ---------------------------------------------------------------------- application
def create_app(platform: Platform | None = None) -> FastAPI:
    app = FastAPI(title="Universal Scientific Discovery Engine", version=__version__,
                  description="Evidence-based scientific discovery platform. All claims carry epistemic status, evidence and provenance.",
                  openapi_url="/api/v1/openapi.json", docs_url="/api/v1/docs", redoc_url=None)
    state: dict[str, Any] = {"platform": platform}

    def P() -> Platform:
        if state["platform"] is None:
            state["platform"] = get_platform()
        return state["platform"]

    origins = [o for o in os.environ.get("USDE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Request-ID"])
    limiter = RateLimiter(P().settings.rate_limit_per_minute)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_id("req")
        request.state.request_id = rid[:64]
        if request.url.path.startswith("/api/v1") and request.method != "OPTIONS":
            key = request.headers.get("authorization") or (request.client.host if request.client else "anon")
            if not limiter.allow(key):
                return _err(429, "rate_limited", "too many requests; slow down", rid)
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = request.state.request_id
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    @app.exception_handler(USDEError)
    async def usde_error(request: Request, exc: USDEError):
        return _err(STATUS_FOR_CODE.get(exc.code, 400), exc.code, str(exc), getattr(request.state, "request_id", None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return _err(422, "invalid_input", "request validation failed", getattr(request.state, "request_id", None), details)

    @app.exception_handler(PydanticValidationError)
    async def model_validation_error(request: Request, exc: PydanticValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return _err(422, "invalid_input", f"{exc.title} validation failed", getattr(request.state, "request_id", None), details)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {401: "unauthenticated", 403: "forbidden", 404: "not_found", 409: "conflict", 413: "payload_too_large"}.get(
            exc.status_code, "http_error")
        return _err(exc.status_code, code, str(exc.detail), getattr(request.state, "request_id", None))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # never leak tracebacks to clients
        return _err(500, "internal_error", "internal error; see server logs", getattr(request.state, "request_id", None))

    def principal(authorization: str | None = Header(None)) -> Principal:
        p = authenticate(authorization, P().settings.auth_required)
        if p is None:
            raise HTTPException(401, "missing or invalid bearer token")
        return p

    def require(role: str):
        def dep(p: Principal = Depends(principal)) -> Principal:
            if not p.allows(role):
                raise HTTPException(403, f"role {p.role!r} cannot perform this action (needs {role})")
            return p
        return dep

    viewer, researcher, admin = require("viewer"), require("researcher"), require("admin")
    r = APIRouter(prefix="/api/v1")
    Lim = Query(50, ge=1, le=500)
    Off = Query(0, ge=0)

    # ------------------------------------------------------------------ system
    @r.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @r.get("/system/status")
    def system_status(_: Principal = Depends(viewer)) -> dict[str, Any]:
        from usde.core.provenance import environment, source_version
        from usde.integrations.foundation_models.registry import list_adapters
        from usde.integrations.literature.connectors import status as lit_status
        from usde.integrations.llm.providers import llm_status
        from usde.integrations.unde.adapter import get_adapter

        p = P()
        return {"version": __version__, "source_version": source_version(), "environment": environment(),
                "modules": p.registry.summary(), "database": p.settings.database_url.split(":", 1)[0],
                "auth_required": p.settings.auth_required,
                "integrations": {"unde": get_adapter().status(), "llm": llm_status(), "literature": lit_status(),
                                 "foundation_models": list_adapters()}}

    # ------------------------------------------------------------------ projects
    @r.get("/projects")
    def projects(limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().projects(limit, offset), limit, offset)

    @r.post("/projects", status_code=201)
    def create_project(body: ProjectIn, who: Principal = Depends(researcher)):
        return P().create_project(body.name, body.description, body.domain, body.research_question, owner=who.name)

    @r.get("/projects/{project_id}")
    def project(project_id: str, _: Principal = Depends(viewer)):
        return P().project(project_id)

    # ------------------------------------------------------------------ datasets
    @r.get("/datasets")
    def datasets(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: [json.loads(d.model_dump_json()) for d in P().datasets.list(project_id, limit, offset)], limit, offset)

    @r.post("/datasets", status_code=201)
    async def upload(file: UploadFile = File(...), name: str | None = Form(None), project_id: str = Form("default"),
                     domain: str = Form("general"), time_column: str | None = Form(None), units: str | None = Form(None),
                     description: str = Form(""), access: str = Form("private"), who: Principal = Depends(researcher)):
        p = P()
        cap = p.settings.max_upload_mb * 1024 * 1024
        chunks, size = [], 0
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > cap:
                raise HTTPException(413, f"upload exceeds {p.settings.max_upload_mb} MB")
            chunks.append(chunk)
        try:
            unit_map = json.loads(units) if units else None
        except json.JSONDecodeError as exc:
            raise InputValidationError("units must be a JSON object") from exc
        if unit_map is not None and not isinstance(unit_map, dict):
            raise InputValidationError("units must be a JSON object")
        desc = p.datasets.add_bytes(b"".join(chunks), file.filename or "upload.csv", name=name or file.filename or "upload",
                                    project_id=project_id, domain=domain, time_column=time_column, units=unit_map,
                                    description=description, access=access)
        p.db.audit("dataset.upload", desc.id, actor=who.name, bytes=size)
        return json.loads(desc.model_dump_json())

    @r.get("/datasets/demos")
    def demos(_: Principal = Depends(viewer)):
        from usde.data.demos import list_demos

        return {"items": list_demos()}

    @r.post("/datasets/demos/{name}", status_code=201)
    def make_demo(name: str, project_id: str = "default", who: Principal = Depends(researcher)):
        from usde.data.demos import make_demo as mk

        return json.loads(mk(P().datasets, name, project_id=project_id).model_dump_json())

    @r.get("/datasets/{dataset_id}")
    def dataset(dataset_id: str, _: Principal = Depends(viewer)):
        return json.loads(P().datasets.descriptor(dataset_id).model_dump_json())

    @r.get("/datasets/{dataset_id}/profile")
    def profile(dataset_id: str, target: str | None = None, _: Principal = Depends(viewer)):
        return P().datasets.profile(dataset_id, target)

    @r.get("/datasets/{dataset_id}/preview")
    def preview(dataset_id: str, rows: int = Query(50, ge=1, le=1000), offset: int = Off, _: Principal = Depends(viewer)):
        df = P().datasets.load(dataset_id)
        sub = df.iloc[offset: offset + rows]
        return {"columns": list(map(str, df.columns)), "n_rows": len(df), "offset": offset,
                "rows": json.loads(sub.to_json(orient="values", date_format="iso"))}

    # ------------------------------------------------------------------ modules and runs
    @r.get("/modules")
    def modules(category: str | None = None, status: str | None = None, _: Principal = Depends(viewer)):
        items = [m for m in P().registry.list() if (category is None or m["category"] == category)
                 and (status is None or m["status"] == status)]
        return {"items": items, "summary": P().registry.summary()}

    @r.get("/modules/{module_id}")
    def module(module_id: str, _: Principal = Depends(viewer)):
        return P().registry.describe(module_id)

    @r.post("/modules/{module_id}/run", status_code=202)
    def run_module(module_id: str, body: DiscoveryRequest, wait: bool = False,
                   idempotency_key: str | None = Header(None, alias="Idempotency-Key"), who: Principal = Depends(researcher)):
        p = P()
        desc = p.registry.describe(module_id)
        if desc.get("requires_human_approval") and module_id in ("intervention_discovery",):
            p.db.audit("run.approval_note", module_id, actor=who.name,
                       note="intervention proposals are advisory; real-world action needs separate human approval")
        run_id = p.submit(module_id, body, idempotency_key=idempotency_key, synchronous=wait)
        p.db.audit("run.submitted_by", run_id, actor=who.name)
        return p.get_run(run_id)

    @r.get("/runs")
    def runs(project_id: str | None = None, status: str | None = None, limit: int = Lim, offset: int = Off,
             _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().jobs.list(project_id, limit, offset, status), limit, offset)

    @r.get("/runs/{run_id}")
    def run(run_id: str, _: Principal = Depends(viewer)):
        return P().get_run(run_id)

    @r.post("/runs/{run_id}/cancel")
    def cancel(run_id: str, who: Principal = Depends(researcher)):
        p = P()
        p.get_run(run_id)
        ok = p.jobs.cancel(run_id)
        p.db.audit("run.cancel", run_id, actor=who.name, accepted=ok)
        return {"run_id": run_id, "cancellation_requested": ok}

    @r.get("/runs/{run_id}/events")
    async def run_events(run_id: str, _: Principal = Depends(viewer)):
        p = P()
        p.get_run(run_id)

        async def gen():
            last = None
            for _i in range(7200):
                r_ = p.jobs.get(run_id) or {}
                snap = (r_.get("status"), r_.get("progress"), r_.get("message"))
                if snap != last:
                    last = snap
                    yield f"event: progress\ndata: {json.dumps({'status': snap[0], 'progress': snap[1], 'message': snap[2]})}\n\n"
                if snap[0] in TERMINAL:
                    yield f"event: done\ndata: {json.dumps({'status': snap[0]})}\n\n"
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ claims, hypotheses, knowledge graph
    @r.get("/claims")
    def claims(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().db.list_documents(P().kg.claim_kinds(), project_id, limit, offset), limit, offset)

    @r.get("/claims/{claim_id}")
    def claim(claim_id: str, _: Principal = Depends(viewer)):
        d = P().kg.node(claim_id)
        if d is None:
            raise NotFoundError(f"unknown claim {claim_id!r}")
        return {**d, "evidence_chain": P().kg.evidence_chain(claim_id), "history": P().db.document_history(claim_id)}

    @r.post("/claims/{claim_id}/status")
    def claim_status(claim_id: str, body: StatusChange, who: Principal = Depends(researcher)):
        p = P()
        out = p.kg.set_status(claim_id, body.status, body.reason, body.evidence_run_id)
        p.db.audit("claim.status", claim_id, actor=who.name, status=body.status.value, reason=body.reason)
        return out

    @r.get("/hypotheses")
    def hypotheses(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        from usde.knowledge.hypotheses import HypothesisStore

        return page(lambda limit, offset: HypothesisStore(P().db).list(project_id, limit, offset), limit, offset)

    @r.get("/hypotheses/{hid}")
    def hypothesis(hid: str, _: Principal = Depends(viewer)):
        from usde.knowledge.hypotheses import HypothesisStore

        return {**HypothesisStore(P().db).get(hid).model_dump(mode="json"), "history": P().db.document_history(hid)}

    @r.post("/hypotheses/{hid}/status")
    def hypothesis_status(hid: str, body: StatusChange, who: Principal = Depends(researcher)):
        from usde.knowledge.hypotheses import HypothesisStore

        needs_evidence = {EpistemicStatus.INDEPENDENTLY_VALIDATED, EpistemicStatus.REPRODUCED, EpistemicStatus.FALSIFIED}
        if body.status in needs_evidence and not body.evidence_run_id:
            raise InputValidationError(f"status {body.status.value!r} requires evidence_run_id")
        if body.evidence_run_id:
            P().get_run(body.evidence_run_id)
        h = HypothesisStore(P().db).update_status(hid, body.status, body.reason, body.evidence_run_id, body.supports)
        P().db.audit("hypothesis.status", hid, actor=who.name, status=body.status.value)
        return h.model_dump(mode="json")

    @r.get("/knowledge-graph")
    def kg(project_id: str | None = None, limit: int = Query(2000, ge=1, le=20000), _: Principal = Depends(viewer)):
        return P().kg.subgraph(project_id, limit)

    @r.get("/knowledge-graph/prov")
    def kg_prov(project_id: str | None = None, _: Principal = Depends(viewer)):
        return JSONResponse(P().kg.to_jsonld(project_id), media_type="application/ld+json")

    # ------------------------------------------------------------------ workflows
    @r.get("/workflows/templates")
    def wf_templates(_: Principal = Depends(viewer)):
        from usde.workflows.engine import NODE_TYPES, template

        return {"templates": {"scientific_investigation": template("scientific_investigation").model_dump(mode="json")},
                "node_types": sorted(NODE_TYPES)}

    @r.get("/workflows")
    def workflows(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().db.list_documents("workflow", project_id, limit, offset), limit, offset)

    @r.post("/workflows", status_code=201)
    async def save_workflow(request: Request, who: Principal = Depends(researcher)):
        from usde.workflows.engine import WorkflowRunner, WorkflowSpec

        raw = await request.body()
        if len(raw) > 1_000_000:
            raise HTTPException(413, "workflow spec too large")
        ctype = request.headers.get("content-type", "")
        if "yaml" in ctype:
            spec = WorkflowSpec.from_yaml(raw.decode())
        else:
            try:
                data = json.loads(raw or b"{}")
            except ValueError as exc:
                raise InputValidationError(f"workflow body is not valid JSON: {exc}") from exc
            if isinstance(data, dict) and "template" in data and set(data) <= {"template", "target", "time_variable"}:
                from usde.workflows.engine import template

                spec = template(str(data["template"]), target=data.get("target"), time_variable=data.get("time_variable"))
            else:
                spec = WorkflowSpec.model_validate(data)
        out = WorkflowRunner(P()).save(spec)
        P().db.audit("workflow.save", spec.id, actor=who.name)
        return out

    @r.get("/workflows/{wf_id}")
    def workflow(wf_id: str, format: str = "json", _: Principal = Depends(viewer)):
        from usde.workflows.engine import WorkflowRunner

        spec = WorkflowRunner(P()).get(wf_id)
        if format == "yaml":
            return JSONResponse({"yaml": spec.to_yaml()})
        return spec.model_dump(mode="json")

    @r.post("/workflows/{wf_id}/execute", status_code=202)
    def execute_workflow(wf_id: str, body: WorkflowExec, who: Principal = Depends(researcher)):
        from usde.workflows.engine import WorkflowRunner

        p = P()
        runner = WorkflowRunner(p)
        spec = runner.get(wf_id)
        p.datasets.descriptor(body.dataset_id)
        p.db.audit("workflow.execute", wf_id, actor=who.name, dataset=body.dataset_id)
        if body.wait:
            return runner.execute(spec, body.dataset_id, seed=body.seed, resume_run_id=body.resume_run_id)
        if body.resume_run_id:
            wf_run_id = body.resume_run_id
            prev = p.db.get_document(wf_run_id, "workflow_run")
            if prev is None:
                raise NotFoundError(f"unknown workflow run {wf_run_id!r}")
            queued = {k: v for k, v in prev.items() if not k.startswith("_")} | {"status": "queued"}
        else:
            wf_run_id = new_id("wfrun")
            queued = {"id": wf_run_id, "workflow_id": wf_id, "workflow_name": spec.name, "status": "queued", "nodes": {},
                      "approvals": {}, "dataset_id": body.dataset_id}
        p.db.put_document(wf_run_id, "workflow_run", queued, project_id=spec.project_id)
        threading.Thread(target=lambda: runner.execute(spec, body.dataset_id, seed=body.seed, resume_run_id=body.resume_run_id,
                                                       wf_run_id=wf_run_id), daemon=True).start()
        return {"id": wf_run_id, "status": "queued"}

    @r.get("/workflow-runs")
    def workflow_runs(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().db.list_documents("workflow_run", project_id, limit, offset), limit, offset)

    @r.get("/workflow-runs/{wf_run_id}")
    def workflow_run(wf_run_id: str, _: Principal = Depends(viewer)):
        d = P().db.get_document(wf_run_id, "workflow_run")
        if d is None:
            raise NotFoundError(f"unknown workflow run {wf_run_id!r}")
        return d

    @r.post("/workflow-runs/{wf_run_id}/approve")
    def approve(wf_run_id: str, body: Approval, who: Principal = Depends(researcher)):
        from usde.workflows.engine import WorkflowRunner

        runner = WorkflowRunner(P())
        state = runner.approve(wf_run_id, body.node_id, who.name)
        if body.resume:
            spec = runner.get(state["workflow_id"])
            state["status"] = "queued"
            threading.Thread(target=lambda: runner.execute(spec, state["dataset_id"], resume_run_id=wf_run_id),
                             daemon=True).start()
        return state

    # ------------------------------------------------------------------ simulation, POM, UNDE
    @r.get("/simulations/models")
    def sim_models(family: str | None = None, _: Principal = Depends(viewer)):
        from usde.simulation.registry import list_models

        return {"items": list_models(family)}

    @r.get("/simulations/models/{model_id}")
    def sim_model(model_id: str, _: Principal = Depends(viewer)):
        from usde.simulation.registry import get_model

        return get_model(model_id).metadata()

    @r.post("/simulations/run")
    def sim_run(body: SimRun, who: Principal = Depends(researcher)):
        from usde.simulation.registry import get_model

        df = get_model(body.model).simulate(body.params, body.initial, t_max=body.t_max, n_points=body.n_points,
                                            seed=body.seed, **body.options)
        out: dict[str, Any] = {"model": body.model, "columns": list(map(str, df.columns)), "n_rows": len(df)}
        if body.save_as_dataset:
            desc = P().datasets.add_frame(df, name=f"sim:{body.model}", project_id=body.project_id, is_demo=True,
                                          description=f"Simulated by {body.model} (seed {body.seed})",
                                          provenance={"simulation": body.model_dump()})
            out["dataset_id"] = desc.id
        step = max(1, len(df) // 2000)
        out["data"] = json.loads(df.iloc[::step].to_json(orient="split"))
        return out

    @r.post("/pom/experiments")
    def pom(spec: dict[str, Any], who: Principal = Depends(researcher)):
        from usde.pattern_oriented_modeling.runner import run_pom_experiment

        p = P()
        if spec.get("observed_dataset_id"):
            spec = {**spec, "observed_frame": p.datasets.load(spec.pop("observed_dataset_id"))}
        res = run_pom_experiment(spec)
        rid = new_id("pom")
        p.db.put_document(rid, "pom_experiment", res, project_id=spec.get("project_id", "default"))
        p.db.audit("pom.run", rid, actor=who.name)
        return {"id": rid, **res}

    @r.get("/integrations/unde/status")
    def unde_status(_: Principal = Depends(viewer)):
        from usde.integrations.unde.adapter import get_adapter

        return get_adapter().status()

    @r.get("/integrations/unde/models")
    def unde_models(_: Principal = Depends(viewer)):
        from usde.integrations.unde.adapter import get_adapter

        return {"items": get_adapter().list_models()}

    @r.post("/integrations/unde/simulate")
    def unde_sim(body: UNDESim, _: Principal = Depends(researcher)):
        from usde.integrations.unde.adapter import get_adapter

        return get_adapter().simulate(body.model, graph=body.graph, params=body.params, initial=body.initial, seed=body.seed,
                                      max_time=body.max_time, max_steps=body.max_steps, variant=body.variant,
                                      kind="ensemble" if body.ensemble else "single", n=body.ensemble or 20)

    # ------------------------------------------------------------------ knowledge resources
    @r.get("/domains")
    def domains(_: Principal = Depends(viewer)):
        from usde.domains.profiles import list_profiles

        return {"items": list_profiles()}

    @r.get("/domains/{domain_id}")
    def domain(domain_id: str, _: Principal = Depends(viewer)):
        from usde.domains.principles import list_principles
        from usde.domains.profiles import get_profile

        return {**get_profile(domain_id).model_dump(), "principle_details": list_principles(domain_id)}

    @r.get("/principles")
    def principles(domain: str | None = None, _: Principal = Depends(viewer)):
        from usde.domains.principles import list_principles

        return {"items": list_principles(domain)}

    @r.post("/principles/check")
    def check_principles(body: PrincipleCheck, _: Principal = Depends(viewer)):
        from usde.domains.principles import check_claim

        return {"results": check_claim(body.claim, body.principles, body.context)}

    @r.get("/foundation-models")
    def foundation_models(_: Principal = Depends(viewer)):
        from usde.integrations.foundation_models.registry import list_adapters

        return {"items": list_adapters()}

    @r.get("/literature/search")
    def literature(q: str = Query(..., min_length=2, max_length=300), provider: str = "openalex",
                   limit: int = Query(10, ge=1, le=50), _: Principal = Depends(researcher)):
        from usde.integrations.literature.connectors import search

        return search(q, provider, limit)

    # ------------------------------------------------------------------ reports, exports, artifacts
    @r.post("/reports", status_code=201)
    def report(body: ReportIn, who: Principal = Depends(researcher)):
        from usde.reports.report import build_report

        return build_report(P(), body.run_ids, title=body.title, project_id=body.project_id)

    @r.get("/reports")
    def reports(project_id: str | None = None, limit: int = Lim, offset: int = Off, _: Principal = Depends(viewer)):
        return page(lambda limit, offset: P().db.list_documents("report", project_id, limit, offset), limit, offset)

    @r.get("/reports/{report_id}")
    def get_report(report_id: str, _: Principal = Depends(viewer)):
        d = P().db.get_document(report_id, "report")
        if d is None:
            raise NotFoundError(f"unknown report {report_id!r}")
        return d

    @r.post("/exports", status_code=201)
    def export(body: ExportIn, who: Principal = Depends(researcher)):
        from usde.reports.report import export_package

        p = P()
        eid = new_id("export")
        out = p.settings.data_dir / "reports" / eid
        zpath = export_package(p, body.run_ids, out, title=body.title, include_raw_data=body.include_raw_data,
                               authorised_by=body.authorised_by)
        p.db.put_document(eid, "export", {"id": eid, "zip": str(Path(zpath).name), "run_ids": body.run_ids,
                                          "include_raw_data": body.include_raw_data, "authorised_by": body.authorised_by},
                          project_id=body.project_id)
        p.db.audit("export.create", eid, actor=who.name, raw=body.include_raw_data)
        return {"id": eid, "download": f"/api/v1/exports/{eid}/download"}

    @r.get("/exports/{export_id}/download")
    def export_download(export_id: str, _: Principal = Depends(viewer)):
        p = P()
        d = p.db.get_document(export_id, "export")
        if d is None:
            raise NotFoundError(f"unknown export {export_id!r}")
        root = (p.settings.data_dir / "reports").resolve()
        path = (root / d["zip"]).resolve()
        if root not in path.parents or not path.is_file():
            raise InputValidationError("export file missing")
        return FileResponse(path, media_type="application/zip", filename=path.name)

    @r.get("/artifacts/{artifact_id}")
    def artifact(artifact_id: str, _: Principal = Depends(viewer)):
        path = P().artifact_path(artifact_id)
        return FileResponse(path, filename=path.name)

    # ------------------------------------------------------------------ benchmarks
    @r.get("/benchmarks")
    def benchmarks(_: Principal = Depends(viewer)):
        from usde.benchmarks.suite import list_benchmarks

        return {"items": list_benchmarks(), "latest": P().db.list_documents("benchmark_report", None, 5, 0)}

    @r.post("/benchmarks/run", status_code=201)
    def run_benchmarks(body: BenchmarkIn, who: Principal = Depends(researcher)):
        from usde.benchmarks.runner import run_suite

        rep = run_suite(body.benchmark_ids, seeds=body.seeds, quick=body.quick)
        P().db.put_document(rep["id"], "benchmark_report", rep)
        P().db.audit("benchmark.run", rep["id"], actor=who.name)
        return rep

    # ------------------------------------------------------------------ audit
    @r.get("/audit")
    def audit(limit: int = Query(200, ge=1, le=2000), _: Principal = Depends(admin)):
        return {"items": P().db.audit_log(limit)}

    @r.get("/me")
    def me(p: Principal = Depends(principal)):
        return {"name": p.name, "role": p.role}

    app.include_router(r)
    app.state.usde = state
    return app


app = None  # created lazily by ``usde serve`` / uvicorn factory


def get_app() -> FastAPI:
    return create_app()
