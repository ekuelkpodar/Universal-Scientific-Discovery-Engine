"""Domain profiles: YAML files in ``configs/domains`` (or ``USDE_DOMAIN_DIR``) plus Python plugins
registered through the ``usde.domains`` entry-point group. A profile adapts defaults (preferred
modules, validation policy, plausibility constraints, simulators); it never changes module code."""

from __future__ import annotations

import os
from functools import lru_cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from usde.core.contracts import InputValidationError


class DomainProfile(BaseModel):
    id: str
    name: str
    description: str = ""
    common_modalities: list[str] = Field(default_factory=list)
    common_entities: list[str] = Field(default_factory=list)
    units_policy: str = "optional"  # required | recommended | optional
    preferred_modules: list[str] = Field(default_factory=list)
    principles: list[str] = Field(default_factory=list)
    validation: dict[str, Any] = Field(default_factory=dict)
    plausibility_constraints: list[str] = Field(default_factory=list)
    simulators: list[str] = Field(default_factory=list)
    pom_patterns: list[str] = Field(default_factory=list)
    human_approval_required_for: list[str] = Field(default_factory=list)
    external_engines: list[str] = Field(default_factory=list)
    source: str = "yaml"


def _domain_dir() -> Path:
    env = os.environ.get("USDE_DOMAIN_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "configs" / "domains"
        if cand.is_dir():
            return cand
    return Path("configs/domains")


@lru_cache(maxsize=1)
def _profiles() -> dict[str, DomainProfile]:
    out: dict[str, DomainProfile] = {}
    d = _domain_dir()
    if d.is_dir():
        for f in sorted(d.glob("*.yaml")):
            data = yaml.safe_load(f.read_text()) or {}
            p = DomainProfile.model_validate(data)
            out[p.id] = p
    for ep in entry_points(group="usde.domains"):
        try:
            obj = ep.load()
            p = obj() if callable(obj) else obj
            p = p if isinstance(p, DomainProfile) else DomainProfile.model_validate(p)
            p.source = f"plugin:{ep.value}"
            out[p.id] = p
        except Exception:  # noqa: BLE001 - a broken plugin must not break the platform
            continue
    return out


def list_profiles() -> list[dict[str, Any]]:
    return [p.model_dump() for p in _profiles().values()]


def get_profile(domain_id: str) -> DomainProfile:
    p = _profiles().get(domain_id)
    if p is None:
        raise InputValidationError(f"unknown domain {domain_id!r}; available: {sorted(_profiles())}")
    return p
