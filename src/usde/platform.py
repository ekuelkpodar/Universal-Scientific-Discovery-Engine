"""The USDE platform service: one object shared by the API, SDK, CLI, workflows and agents.

Everything that executes science goes through :meth:`Platform.run_module`, so the four
interfaces never diverge.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from usde.core.contracts import (
    Artifact,
    CancellationToken,
    DiscoveryRequest,
    DiscoveryResult,
    ExecutionContext,
    InputValidationError,
    NotFoundError,
    RunStatus,
    new_id,
)
from usde.core.settings import Settings, get_settings
from usde.data.store import DatasetStore
from usde.knowledge.graph import KnowledgeGraph
from usde.persistence.db import Database, ProjectRow
from usde.registry.modules import ModuleRegistry, get_registry
from usde.workers.jobs import JobManager


class Platform:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.db = Database(self.settings.database_url)
        self.datasets = DatasetStore(self.db, self.settings.data_dir / "datasets", max_rows=self.settings.max_rows,
                                     max_columns=self.settings.max_columns)
        self.registry: ModuleRegistry = get_registry()
        self.jobs = JobManager(self.db, max_workers=self.settings.worker_threads, max_queued=100)
        self.kg = KnowledgeGraph(self.db)
        self.artifact_root = self.settings.data_dir / "artifacts"
        self.ensure_project("default", "Default project")

    # ------------------------------------------------------------------ projects
    def ensure_project(self, project_id: str, name: str, **kw: Any) -> dict[str, Any]:
        with self.db.session() as s, s.begin():
            row = s.get(ProjectRow, project_id)
            if row is None:
                row = ProjectRow(id=project_id, name=name, **kw)
                s.add(row)
        return self.project(project_id)

    def create_project(self, name: str, description: str = "", domain: str = "general", research_question: str = "",
                       owner: str = "local") -> dict[str, Any]:
        pid = new_id("proj")
        with self.db.session() as s, s.begin():
            s.add(ProjectRow(id=pid, name=name, description=description, domain=domain, research_question=research_question, owner=owner))
        self.db.audit("project.create", pid, actor=owner, name=name)
        return self.project(pid)

    def project(self, project_id: str) -> dict[str, Any]:
        with self.db.session() as s:
            row = s.get(ProjectRow, project_id)
            if row is None:
                raise NotFoundError(f"unknown project {project_id!r}")
            return {"id": row.id, "name": row.name, "description": row.description, "domain": row.domain,
                    "research_question": row.research_question, "owner": row.owner, "created_at": row.created_at.isoformat()}

    def projects(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        from sqlalchemy import select

        with self.db.session() as s:
            rows = s.scalars(select(ProjectRow).order_by(ProjectRow.created_at.desc()).limit(limit).offset(offset))
            return [{"id": r.id, "name": r.name, "description": r.description, "domain": r.domain,
                     "research_question": r.research_question, "created_at": r.created_at.isoformat()} for r in rows]

    # ------------------------------------------------------------------ artifacts
    def _artifact_saver(self, run_id: str):
        def save(name: str, payload: Any, media_type: str) -> Artifact:
            art = Artifact(name=name, media_type=media_type)
            d = self.artifact_root / run_id
            d.mkdir(parents=True, exist_ok=True)
            safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)[:80]
            path = d / f"{art.id}_{safe}"
            if isinstance(payload, bytes):
                path.write_bytes(payload)
            elif isinstance(payload, str):
                path.write_text(payload)
            else:
                path.write_text(json.dumps(payload, default=str))
            art.path = str(path.relative_to(self.artifact_root))
            self.db.put_document(art.id, "artifact", {**art.model_dump(), "run_id": run_id})
            return art

        return save

    def artifact_path(self, artifact_id: str) -> Path:
        doc = self.db.get_document(artifact_id, "artifact")
        if doc is None:
            raise NotFoundError(f"unknown artifact {artifact_id!r}")
        p = (self.artifact_root / doc["path"]).resolve()
        if not str(p).startswith(str(self.artifact_root.resolve())):
            raise InputValidationError("artifact path escapes the artifact store")
        return p

    # ------------------------------------------------------------------ execution
    def make_context(self, run_id: str, token: CancellationToken | None = None, progress=None,
                     time_budget_s: float | None = None) -> ExecutionContext:
        return ExecutionContext(
            load_frame=self.datasets.load,
            load_descriptor=self.datasets.descriptor,
            run_id=run_id,
            cancel=token,
            progress=progress,
            save_artifact=self._artifact_saver(run_id),
            time_budget_s=time_budget_s or self.settings.default_run_timeout_s,
            extra={"platform": self},
        )

    def _execute(self, request: DiscoveryRequest, ctx: ExecutionContext, module_id: str) -> DiscoveryResult:
        module = self.registry.get(module_id)
        result = module.run(request, ctx)
        result.metrics.setdefault("structural_check", module.validate_result(result))
        return result

    def _after(self, result: DiscoveryResult, project_id: str) -> None:
        if result.status in (RunStatus.SUCCEEDED, RunStatus.INCONCLUSIVE):
            self.kg.record_run(result, project_id)
        self.db.audit("run.finished", result.run_id, module=result.module_id, status=result.status.value)

    def submit(self, module_id: str, request: DiscoveryRequest | dict, *, idempotency_key: str | None = None,
               synchronous: bool = False) -> str:
        if not isinstance(request, DiscoveryRequest):
            request = DiscoveryRequest.model_validate(request)
        module = self.registry.get(module_id)  # fail fast for unknown / non-runnable modules
        if request.algorithm:
            module.algorithm_spec(request.algorithm)  # fail fast (HTTP 422) for an unknown algorithm
        self.datasets.descriptor(request.dataset_id)
        self.db.audit("run.submit", module_id, dataset=request.dataset_id, algorithm=request.algorithm)
        return self.jobs.submit(
            request,
            lambda req, ctx: self._execute(req, ctx, module_id),
            lambda run_id, tok, prog: self.make_context(run_id, tok, prog),
            module_id=module_id,
            idempotency_key=idempotency_key,
            on_done=lambda res: self._after(res, request.research_project_id),
            synchronous=synchronous,
        )

    def run_module(self, module_id: str, request: DiscoveryRequest | dict) -> DiscoveryResult:
        """Synchronous execution (SDK, CLI, workflows). Same code path as background runs."""
        run_id = self.submit(module_id, request, synchronous=True)
        return DiscoveryResult.model_validate(self.jobs.get(run_id)["result"])

    def get_run(self, run_id: str) -> dict[str, Any]:
        r = self.jobs.get(run_id)
        if r is None:
            raise NotFoundError(f"unknown run {run_id!r}")
        return r


_platform: Platform | None = None
_lock = threading.Lock()


def get_platform() -> Platform:
    global _platform
    with _lock:
        if _platform is None:
            _platform = Platform()
        return _platform


def set_platform(p: Platform | None) -> None:
    global _platform
    _platform = p
