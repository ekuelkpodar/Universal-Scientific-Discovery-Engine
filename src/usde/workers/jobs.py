"""Background execution of discovery runs.

The default executor is an in-process thread pool (no Redis needed) with:
cooperative cancellation (CancellationToken checked at every ``ctx.report``), per-run time
budgets, a global concurrency limit, progress persisted to the database and idempotency
keys. Thread workers cannot be killed forcibly; a run that ignores cancellation keeps its
thread until it returns, which is why modules must call ``ctx.report`` in long loops.
A Celery/Redis executor can implement the same ``Executor`` protocol (see docs/DECISIONS.md).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from sqlalchemy import select

from usde.core.contracts import (
    CancellationToken,
    DiscoveryRequest,
    DiscoveryResult,
    ExecutionContext,
    RunStatus,
    USDEError,
    new_id,
    utcnow,
)
from usde.persistence.db import Database, RunRow

log = logging.getLogger(__name__)


class JobManager:
    def __init__(self, db: Database, max_workers: int = 2, max_queued: int = 100) -> None:
        self.db = db
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="usde-run")
        self.max_queued = max_queued
        self.tokens: dict[str, CancellationToken] = {}
        self.futures: dict[str, Future] = {}
        self.lock = threading.Lock()
        self.listeners: list[Callable[[str, float, str], None]] = []

    # ------------------------------------------------------------------ state
    def _update(self, run_id: str, **fields: Any) -> None:
        with self.db.session() as s, s.begin():
            row = s.get(RunRow, run_id)
            if row is None:
                return
            for k, v in fields.items():
                setattr(row, k, v)
            row.updated_at = utcnow()

    def find_idempotent(self, key: str) -> str | None:
        with self.db.session() as s:
            row = s.scalars(select(RunRow).where(RunRow.idempotency_key == key)).first()
            return row.id if row else None

    def active_count(self) -> int:
        with self.lock:
            return sum(1 for f in self.futures.values() if not f.done())

    # ------------------------------------------------------------------ submit
    def submit(
        self,
        request: DiscoveryRequest,
        execute: Callable[[DiscoveryRequest, ExecutionContext], DiscoveryResult],
        make_ctx: Callable[[str, CancellationToken, Callable[[float, str], None]], ExecutionContext],
        *,
        module_id: str,
        idempotency_key: str | None = None,
        on_done: Callable[[DiscoveryResult], None] | None = None,
        synchronous: bool = False,
    ) -> str:
        if idempotency_key:
            existing = self.find_idempotent(idempotency_key)
            if existing:
                return existing
        if self.active_count() >= self.max_queued:
            raise RuntimeError("job queue is full; retry later")
        run_id = new_id("run")
        with self.db.session() as s, s.begin():
            s.add(RunRow(id=run_id, project_id=request.research_project_id, dataset_id=request.dataset_id, module_id=module_id,
                         algorithm=request.algorithm or "", status=RunStatus.QUEUED.value, request=request.model_dump(mode="json"),
                         idempotency_key=idempotency_key))
        token = CancellationToken()
        self.tokens[run_id] = token

        def progress(frac: float, msg: str) -> None:
            self._update(run_id, progress=frac, message=msg[:500])
            for cb in self.listeners:
                try:
                    cb(run_id, frac, msg)
                except Exception:  # noqa: BLE001
                    pass

        def work() -> DiscoveryResult:
            self._update(run_id, status=RunStatus.RUNNING.value)
            ctx = make_ctx(run_id, token, progress)
            try:
                result = execute(request, ctx)
            except Exception as exc:  # noqa: BLE001 - execute already captures module errors; this is a last resort
                if isinstance(exc, USDEError):
                    log.warning("run %s rejected: %s", run_id, exc)
                else:
                    log.exception("run %s crashed", run_id)
                result = DiscoveryResult(run_id=run_id, module_id=module_id, algorithm=request.algorithm or "",
                                         status=RunStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            if token.cancelled and result.status not in (RunStatus.FAILED,):
                result.status = RunStatus.CANCELLED
            self._update(run_id, status=result.status.value, progress=1.0, algorithm=result.algorithm,
                         result=result.model_dump(mode="json"),
                         message=(result.summary or (f"failed: {result.error}" if result.error else ""))[:500])
            if on_done:
                try:
                    on_done(result)
                except Exception:  # noqa: BLE001
                    log.exception("post-processing of run %s failed", run_id)
            return result

        if synchronous:
            work()
        else:
            with self.lock:
                self.futures[run_id] = self.pool.submit(work)
        return run_id

    def cancel(self, run_id: str) -> bool:
        tok = self.tokens.get(run_id)
        if tok is None:
            return False
        tok.cancel()
        fut = self.futures.get(run_id)
        if fut is not None and fut.cancel():  # never started
            self._update(run_id, status=RunStatus.CANCELLED.value, message="cancelled before start")
        return True

    def wait(self, run_id: str, timeout: float | None = None) -> None:
        fut = self.futures.get(run_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self.db.session() as s:
            row = s.get(RunRow, run_id)
            if row is None:
                return None
            return {
                "id": row.id, "project_id": row.project_id, "dataset_id": row.dataset_id, "module_id": row.module_id,
                "algorithm": row.algorithm, "status": row.status, "progress": row.progress, "message": row.message,
                "request": row.request, "result": row.result, "created_at": row.created_at.isoformat(),
                "updated_at": row.updated_at.isoformat(),
            }

    def list(self, project_id: str | None = None, limit: int = 50, offset: int = 0, status: str | None = None) -> list[dict[str, Any]]:
        with self.db.session() as s:
            q = select(RunRow)
            if project_id:
                q = q.where(RunRow.project_id == project_id)
            if status:
                q = q.where(RunRow.status == status)
            q = q.order_by(RunRow.created_at.desc()).limit(limit).offset(offset)
            return [{"id": r.id, "module_id": r.module_id, "algorithm": r.algorithm, "status": r.status, "progress": r.progress,
                     "dataset_id": r.dataset_id, "project_id": r.project_id, "message": r.message,
                     "created_at": r.created_at.isoformat()} for r in s.scalars(q)]

    def shutdown(self) -> None:
        for tok in self.tokens.values():
            tok.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
