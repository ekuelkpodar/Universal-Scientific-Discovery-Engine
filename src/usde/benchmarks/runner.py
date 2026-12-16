"""Benchmark runner: executes benchmarks across seeds and noise levels and writes a report."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from usde.core.contracts import new_id, utcnow
from usde.core.provenance import environment, source_version
from usde.core.testing import run_on_frame
from usde.registry.modules import get_registry

from .suite import BENCHMARKS, BY_ID, Benchmark


def run_one(b: Benchmark, seed: int, noise: float) -> dict[str, Any]:
    reg = get_registry()
    st = reg.describe(b.module)["status"]
    cell = {"benchmark": b.id, "module": b.module, "seed": seed, "noise": noise, "negative": b.negative}
    if st in ("planned", "unavailable"):
        return {**cell, "outcome": "skipped", "reason": f"module {st}"}
    frame, truth = b.generate(seed, noise)
    req = dict(b.request)
    t0 = time.perf_counter()
    res = run_on_frame(b.module, frame, random_seed=seed, **req)  # the module never receives ``truth``
    runtime = time.perf_counter() - t0
    if res.status.value == "failed" and not b.negative:
        return {**cell, "outcome": "error", "error": res.error, "runtime_s": runtime}
    try:
        score = b.score(res, truth)
    except Exception as exc:  # noqa: BLE001 - a scorer bug must show up, not crash the suite
        return {**cell, "outcome": "error", "error": f"scorer: {type(exc).__name__}: {exc}", "runtime_s": runtime}
    if res.status.value == "failed":
        score = {"passed": False, "error": res.error}
    return {**cell, "outcome": "pass" if score.get("passed") else "fail", "score": score, "status": res.status.value,
            "runtime_s": round(runtime, 3)}


def run_suite(ids: list[str] | None = None, *, seeds: list[int] | None = None, quick: bool = True,
              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    seeds = seeds or [0]
    chosen = [BY_ID[i] for i in ids] if ids else [b for b in BENCHMARKS if not (quick and b.slow)]
    unknown = [i for i in (ids or []) if i not in BY_ID]
    if unknown:
        raise KeyError(f"unknown benchmarks {unknown}")
    cells = []
    for b in chosen:
        levels = b.noise_levels[:1] if quick else b.noise_levels
        for noise in levels:
            for seed in seeds:
                c = run_one(b, seed, noise)
                cells.append(c)
                if progress:
                    progress(f"{b.id:<28} noise={noise:<6} seed={seed:<3} {c['outcome']}")
    scored = [c for c in cells if c["outcome"] in ("pass", "fail")]
    pos = [c for c in scored if not c["negative"]]
    neg = [c for c in scored if c["negative"]]
    summary = {
        "cells": len(cells), "passed": sum(c["outcome"] == "pass" for c in cells), "failed": sum(c["outcome"] == "fail" for c in cells),
        "errors": sum(c["outcome"] == "error" for c in cells), "skipped": sum(c["outcome"] == "skipped" for c in cells),
        "recovery_rate": (sum(c["outcome"] == "pass" for c in pos) / len(pos)) if pos else None,
        "negative_control_pass_rate": (sum(c["outcome"] == "pass" for c in neg) / len(neg)) if neg else None,
    }
    rep = {"id": new_id("bench"), "created_at": utcnow().isoformat(), "source_version": source_version(), "environment": environment(),
           "quick": quick, "seeds": seeds, "summary": summary, "cells": cells}
    rep["markdown"] = to_markdown(rep)
    return rep


def to_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    lines = ["# USDE benchmark report", "", f"- created: {rep['created_at']}", f"- source: {rep['source_version']}",
             f"- seeds: {rep['seeds']}; quick mode: {rep['quick']}",
             f"- cells: {s['cells']} (pass {s['passed']}, fail {s['failed']}, error {s['errors']}, skipped {s['skipped']})",
             f"- recovery rate (positive benchmarks): {s['recovery_rate']:.0%}" if s["recovery_rate"] is not None else "- recovery rate: n/a",
             f"- negative-control pass rate: {s['negative_control_pass_rate']:.0%}" if s["negative_control_pass_rate"] is not None
             else "- negative-control pass rate: n/a", "",
             "| benchmark | module | noise | seed | outcome | detail |", "|---|---|---|---|---|---|"]
    for c in rep["cells"]:
        detail = c.get("reason") or c.get("error") or ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                                                for k, v in (c.get("score") or {}).items()
                                                                if k != "passed" and not isinstance(v, (list, dict, set)))
        lines.append(f"| {c['benchmark']} | {c['module']} | {c['noise']} | {c['seed']} | {c['outcome']} | {str(detail)[:120]} |")
    return "\n".join(lines)
