"""Provenance records (W3C PROV-inspired) for every execution."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd


def frame_hash(frame: pd.DataFrame | None) -> str | None:
    if frame is None:
        return None
    h = hashlib.sha256()
    h.update(",".join(map(str, frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return h.hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=256)
def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def source_version() -> str:
    env = os.environ.get("USDE_SOURCE_VERSION")
    if env:
        return env
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2, check=False
        )
        sha = out.stdout.strip()
        if sha:
            dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--", "src"],
                capture_output=True, text=True, timeout=2, check=False,
            ).stdout.strip()
            return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    from usde import __version__

    return f"usde-{__version__}"


def environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def build_provenance(
    *,
    module_id: str,
    algorithm: str,
    algorithm_version: str,
    request: Any,
    frame: pd.DataFrame | None,
    runtime_s: float,
    packages: list[str],
) -> dict[str, Any]:
    return {
        "prov:type": "usde:DiscoveryRun",
        "module_id": module_id,
        "algorithm": algorithm,
        "algorithm_version": algorithm_version,
        "dataset_id": getattr(request, "dataset_id", None),
        "dataset_content_sha256": frame_hash(frame),
        "dataset_shape": list(frame.shape) if frame is not None else None,
        "configuration": getattr(request, "configuration", {}),
        "constraints": getattr(request, "constraints", {}),
        "random_seed": getattr(request, "random_seed", None),
        "source_version": source_version(),
        "packages": {p: package_version(p) for p in dict.fromkeys(packages)},
        "environment": environment(),
        "runtime_s": round(runtime_s, 4),
    }
