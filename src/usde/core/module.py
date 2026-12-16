"""Base class and helpers for discovery modules.

A concrete module subclasses :class:`BaseDiscoveryModule`, sets ``descriptor``
and implements one method per algorithm named ``_algo_<algorithm_id>``. The base
class handles algorithm dispatch, input validation, timing, provenance,
dependency checks and error capture, so that the API, SDK, CLI and workflow
engine all execute exactly the same code path (``run``).
"""

from __future__ import annotations

import importlib.util
import time
import traceback
from abc import ABC
from typing import Any

import numpy as np
import pandas as pd

from .contracts import (
    AlgorithmSpec,
    CancelledError,
    DependencyUnavailableError,
    DiscoveryRequest,
    DiscoveryResult,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    RunStatus,
    USDEError,
    utcnow,
)
from .provenance import build_provenance


def has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class BaseDiscoveryModule(ABC):
    descriptor: ModuleDescriptor

    # ------------------------------------------------------------------ description
    def describe(self) -> dict[str, Any]:
        d = self.descriptor.model_copy(deep=True)
        algos = []
        for a in d.algorithms:
            a = a.model_copy()
            missing = [p for p in a.requires if not has_package(p)]
            if missing and a.status in (ModuleStatus.OPERATIONAL, ModuleStatus.EXPERIMENTAL, ModuleStatus.PARTIAL):
                a.status = ModuleStatus.UNAVAILABLE
                a.limitations = [*a.limitations, f"missing optional package(s): {', '.join(missing)}"]
            algos.append(a)
        d.algorithms = algos
        out = d.model_dump(mode="json")
        out["available_algorithms"] = [a.id for a in algos if a.status in (ModuleStatus.OPERATIONAL, ModuleStatus.EXPERIMENTAL)]
        return out

    @property
    def id(self) -> str:
        return self.descriptor.id

    def algorithm_spec(self, algorithm: str) -> AlgorithmSpec:
        for a in self.descriptor.algorithms:
            if a.id == algorithm:
                return a
        raise InputValidationError(
            f"module {self.id!r} has no algorithm {algorithm!r}; available: {[a.id for a in self.descriptor.algorithms]}"
        )

    def default_algorithm(self) -> str:
        for a in self.descriptor.algorithms:
            if a.status in (ModuleStatus.OPERATIONAL, ModuleStatus.EXPERIMENTAL) and all(has_package(p) for p in a.requires):
                return a.id
        raise DependencyUnavailableError(f"module {self.id!r} has no runnable algorithm in this installation")

    # ------------------------------------------------------------------ validation
    def validate_input(self, request: DiscoveryRequest, frame: pd.DataFrame) -> None:
        """Override to add module-specific checks. Raise InputValidationError."""
        if frame is None or len(frame) == 0:
            raise InputValidationError("dataset is empty")
        for col in [*request.target_variables, *request.feature_variables]:
            if col not in frame.columns:
                raise InputValidationError(f"column {col!r} not in dataset; columns: {list(frame.columns)[:50]}")
        if request.time_variable and request.time_variable not in frame.columns:
            raise InputValidationError(f"time column {request.time_variable!r} not in dataset")

    def validate_result(self, result: DiscoveryResult) -> dict[str, Any]:
        """Structural sanity checks of a result. Scientific validation lives in the validation module."""
        problems = []
        for c in result.claims:
            if not c.assumptions and c.claim_type.value not in ("null_result",):
                problems.append(f"claim {c.id} lists no assumptions")
            for u in c.uncertainty:
                if not u.method:
                    problems.append(f"claim {c.id} has an uncertainty number without a method")
        return {"ok": not problems, "problems": problems}

    # ------------------------------------------------------------------ execution
    def run(self, request: DiscoveryRequest, ctx: ExecutionContext) -> DiscoveryResult:
        algorithm = request.algorithm or self.default_algorithm()
        spec = self.algorithm_spec(algorithm)
        started = utcnow()
        t0 = time.perf_counter()
        result = DiscoveryResult(run_id=ctx.run_id, module_id=self.id, algorithm=algorithm, algorithm_version=spec.version)
        result.started_at = started
        frame = None
        try:
            if spec.status in (ModuleStatus.PLANNED, ModuleStatus.UNAVAILABLE):
                raise DependencyUnavailableError(f"algorithm {algorithm!r} is {spec.status.value}")
            missing = [p for p in spec.requires if not has_package(p)]
            if missing:
                raise DependencyUnavailableError(
                    f"algorithm {algorithm!r} needs optional package(s) {missing}; install the matching extra"
                )
            frame = ctx.load_frame(request.dataset_id)
            self.validate_input(request, frame)
            fn = getattr(self, f"_algo_{algorithm}", None)
            if fn is None:
                raise DependencyUnavailableError(f"algorithm {algorithm!r} has no implementation")
            ctx.report(0.0, f"{self.id}:{algorithm} started")
            with _blas_limit():
                fn(request, frame, ctx, result)
            if result.status == RunStatus.SUCCEEDED and not result.claims:
                result.status = RunStatus.INCONCLUSIVE
                result.summary = result.summary or "The algorithm ran but produced no supported claim."
            ctx.report(1.0, "finished")
        except CancelledError:
            result.status = RunStatus.CANCELLED
            result.error = "cancelled"
        except USDEError as exc:
            result.status = RunStatus.FAILED
            result.error = f"{exc.code}: {exc}"
        except Exception as exc:  # noqa: BLE001 - captured into the result, never swallowed silently
            result.status = RunStatus.FAILED
            result.error = f"{type(exc).__name__}: {exc}"
            result.provenance["traceback"] = traceback.format_exc(limit=8)
        result.finished_at = utcnow()
        result.provenance.update(
            build_provenance(
                module_id=self.id,
                algorithm=algorithm,
                algorithm_version=spec.version,
                request=request,
                frame=frame,
                runtime_s=time.perf_counter() - t0,
                packages=["numpy", "scipy", "pandas", "scikit-learn", "sympy", "networkx", *spec.requires],
            )
        )
        result.metrics.setdefault("runtime_s", round(time.perf_counter() - t0, 4))
        return sanitize_result(result)


def _blas_limit():
    """Cap BLAS/OpenMP threads per run (default 1, ``USDE_BLAS_THREADS``): runs execute in parallel worker threads and
    oversubscribed BLAS pools were measured to slow small linear-algebra workloads by >10×."""
    import contextlib
    import os

    n = int(os.environ.get("USDE_BLAS_THREADS", "1") or 0)
    if n <= 0:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(n)


def jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas scalars and arrays to JSON-safe Python; non-finite floats -> None."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def sanitize_result(result: DiscoveryResult) -> DiscoveryResult:
    """Make free-form fields (metrics, claim data, visualizations, ...) JSON-safe without touching typed fields."""
    result.metrics = jsonable(result.metrics)
    result.visualizations = jsonable(result.visualizations)
    result.provenance = jsonable(result.provenance)
    result.safeguards = jsonable(result.safeguards)
    for c in result.claims:
        c.data = jsonable(c.data)
        c.validity_domain = jsonable(c.validity_domain)
        for e in [*c.supporting_evidence, *c.contradictory_evidence]:
            if e.statistic is not None:
                e.statistic = jsonable(e.statistic)
        for u in c.uncertainty:
            u.details = jsonable(u.details)
    for u in result.uncertainty:
        u.details = jsonable(u.details)
    return result


# ---------------------------------------------------------------------- helpers for modules
def numeric_matrix(
    frame: pd.DataFrame, columns: list[str] | None = None, *, dropna: bool = True, min_rows: int = 3
) -> tuple[np.ndarray, list[str]]:
    """Numeric columns as a float matrix. Never mutates the frame."""
    if columns:
        sub = frame[columns]
    else:
        sub = frame.select_dtypes(include=[np.number])
    sub = sub.apply(pd.to_numeric, errors="coerce")
    if dropna:
        sub = sub.dropna()
    if sub.shape[1] == 0:
        raise InputValidationError("no numeric columns available")
    if len(sub) < min_rows:
        raise InputValidationError(f"need at least {min_rows} complete numeric rows, have {len(sub)}")
    return sub.to_numpy(dtype=float), [str(c) for c in sub.columns]


def config_get(request: DiscoveryRequest, key: str, default: Any, *, lo: float | None = None, hi: float | None = None) -> Any:
    v = request.configuration.get(key, default)
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            v = int(v)
        except (TypeError, ValueError):
            raise InputValidationError(f"configuration {key!r} must be an integer") from None
    elif isinstance(default, float):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise InputValidationError(f"configuration {key!r} must be a number") from None
    if lo is not None and v < lo:
        raise InputValidationError(f"configuration {key!r} must be >= {lo}")
    if hi is not None and v > hi:
        raise InputValidationError(f"configuration {key!r} must be <= {hi}")
    return v


def algo(
    id: str,
    name: str,
    description: str,
    status: ModuleStatus = ModuleStatus.OPERATIONAL,
    *,
    requires: list[str] | None = None,
    references: list[str] | None = None,
    parameters: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> AlgorithmSpec:
    return AlgorithmSpec(
        id=id,
        name=name,
        description=description,
        status=status,
        requires=requires or [],
        references=references or [],
        parameters=parameters or {},
        limitations=limitations or [],
    )
