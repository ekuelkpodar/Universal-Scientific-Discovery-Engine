"""Shared helpers for autonomous-science modules: access to prior runs and claims."""

from __future__ import annotations

from typing import Any

from usde.core.contracts import (
    DiscoveryRequest,
    ExecutionContext,
    InputValidationError,
    NotFoundError,
    ScientificClaim,
)


def platform_of(ctx: ExecutionContext):
    return ctx.extra.get("platform")


def source_runs(request: DiscoveryRequest, ctx: ExecutionContext) -> list[dict[str, Any]]:
    """Prior run records named in configuration.source_run_ids (needs the platform)."""
    ids = request.configuration.get("source_run_ids") or []
    if not ids:
        return []
    p = platform_of(ctx)
    if p is None:
        raise InputValidationError("source_run_ids need the platform (run through the API/SDK)")
    out = []
    for rid in ids:
        r = p.jobs.get(rid)
        if r is None:
            raise NotFoundError(f"unknown run {rid!r}")
        out.append(r)
    return out


def source_claims(request: DiscoveryRequest, ctx: ExecutionContext) -> list[tuple[str | None, ScientificClaim]]:
    """Claims from configuration.claims (inline) and from configuration.source_run_ids."""
    out: list[tuple[str | None, ScientificClaim]] = []
    for c in request.configuration.get("claims") or []:
        out.append((None, ScientificClaim.model_validate(c)))
    for r in source_runs(request, ctx):
        for c in (r.get("result") or {}).get("claims", []):
            out.append((r["id"], ScientificClaim.model_validate(c)))
    return out
