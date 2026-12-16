"""Discovery module registry with lazy loading and third-party plugins (entry point group ``usde.modules``)."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from functools import lru_cache
from typing import Any

from usde.core.contracts import InputValidationError, ModuleDescriptor, ModuleStatus, NotFoundError
from usde.core.module import BaseDiscoveryModule

from .catalog import CATEGORIES, MODULES

log = logging.getLogger(__name__)


class ModuleRegistry:
    def __init__(self) -> None:
        self._instances: dict[str, BaseDiscoveryModule] = {}
        self._errors: dict[str, str] = {}
        self._catalog = {mid: (num, name, cat, path) for num, mid, name, cat, path in MODULES}
        self._plugins: dict[str, str] = {}
        try:
            for ep in importlib.metadata.entry_points(group="usde.modules"):
                self._plugins[ep.name] = ep.value
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read usde.modules entry points: %s", exc)

    def ids(self) -> list[str]:
        return [*self._catalog, *(p for p in self._plugins if p not in self._catalog)]

    def _load(self, module_id: str) -> BaseDiscoveryModule | None:
        if module_id in self._instances:
            return self._instances[module_id]
        if module_id in self._errors:
            return None
        path = self._catalog[module_id][3] if module_id in self._catalog else self._plugins.get(module_id)
        if path is None:
            raise NotFoundError(f"unknown module {module_id!r}")
        mod_name, _, cls_name = path.partition(":")
        try:
            cls = getattr(importlib.import_module(mod_name), cls_name)
            inst = cls()
            if inst.descriptor.id != module_id:
                raise ValueError(f"class {path} declares id {inst.descriptor.id!r}, expected {module_id!r}")
            self._instances[module_id] = inst
            return inst
        except ModuleNotFoundError as exc:
            self._errors[module_id] = f"not implemented ({exc.name} missing)"
        except Exception as exc:  # noqa: BLE001
            self._errors[module_id] = f"{type(exc).__name__}: {exc}"
            log.exception("failed to load module %s", module_id)
        return None

    def get(self, module_id: str) -> BaseDiscoveryModule:
        if module_id not in self._catalog and module_id not in self._plugins:
            raise NotFoundError(f"unknown module {module_id!r}")
        inst = self._load(module_id)
        if inst is None:
            raise InputValidationError(f"module {module_id!r} is not runnable: {self._errors.get(module_id)}")
        return inst

    def describe(self, module_id: str) -> dict[str, Any]:
        if module_id not in self._catalog and module_id not in self._plugins:
            raise NotFoundError(f"unknown module {module_id!r}")
        inst = self._load(module_id)
        if inst is not None:
            return inst.describe()
        num, name, cat, _ = self._catalog.get(module_id, (0, module_id, "plugin", ""))
        err = self._errors.get(module_id, "")
        status = ModuleStatus.PLANNED if err.startswith("not implemented") else ModuleStatus.UNAVAILABLE
        d = ModuleDescriptor(id=module_id, number=num, name=name, category=cat, description="", status=status,
                             limitations=[err] if err else [])
        out = d.model_dump(mode="json")
        out["available_algorithms"] = []
        return out

    def list(self) -> list[dict[str, Any]]:
        out = []
        for mid in self.ids():
            d = self.describe(mid)
            d["category_title"] = CATEGORIES.get(d["category"], d["category"])
            out.append(d)
        return out

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.list():
            counts[d["status"]] = counts.get(d["status"], 0) + 1
        return counts


@lru_cache(maxsize=1)
def get_registry() -> ModuleRegistry:
    return ModuleRegistry()
