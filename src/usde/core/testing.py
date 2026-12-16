"""Helpers to execute a module directly on an in-memory DataFrame (tests, notebooks, benchmarks).

This uses exactly the same ``BaseDiscoveryModule.run`` path as the API and SDK.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from usde.core.contracts import DiscoveryRequest, DiscoveryResult, ExecutionContext


def run_on_frame(module_id: str, frame: pd.DataFrame, *, extra: dict[str, Any] | None = None, **request: Any) -> DiscoveryResult:
    from usde.registry.modules import get_registry

    module = get_registry().get(module_id)
    req = DiscoveryRequest(dataset_id=request.pop("dataset_id", "inline"), **request)
    ctx = ExecutionContext(load_frame=lambda _id: frame.copy(), extra=extra or {})
    return module.run(req, ctx)
