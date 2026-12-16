"""Adapter registry for scientific foundation models.

USDE does not bundle foundation models. Each adapter declares what it would provide and which
package it needs; its status is computed at runtime and is ``unavailable`` unless the package is
installed. Private datasets are never sent to remote model providers without explicit
authorisation (``USDE_ALLOW_EXTERNAL_LLM=1`` covers only the LLM providers in ``integrations.llm``).
Untrusted serialized model files (pickle etc.) are never loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from usde.core.module import has_package


@dataclass
class FoundationModelAdapter:
    id: str
    name: str
    modality: str
    tasks: list[str]
    package: str
    notes: str = ""
    references: list[str] = field(default_factory=list)
    implemented: bool = False  # True only where USDE has adapter code that has been executed

    def status(self) -> dict[str, Any]:
        installed = has_package(self.package)
        if not self.implemented:
            st, reason = "planned", "adapter code not implemented yet"
        elif not installed:
            st, reason = "unavailable", f"package {self.package!r} not installed"
        else:
            st, reason = "experimental", ""
        return {"id": self.id, "name": self.name, "modality": self.modality, "tasks": self.tasks, "package": self.package,
                "package_installed": installed, "status": st, "reason": reason, "notes": self.notes, "references": self.references}


ADAPTERS = [
    FoundationModelAdapter("chronos", "Chronos time-series forecaster", "time_series", ["forecasting", "anomaly_scoring"],
                           "chronos", "local weights only", ["Ansari et al. (2024) arXiv:2403.07815"]),
    FoundationModelAdapter("esm", "ESM protein language model", "sequence", ["embedding", "variant_effect"], "esm",
                           references=["Lin et al. (2023) Science 379:1123"]),
    FoundationModelAdapter("molformer", "Molecular transformer embeddings", "molecule", ["embedding", "property_prediction"],
                           "transformers"),
    FoundationModelAdapter("tabpfn", "TabPFN tabular prior-fitted network", "tabular", ["classification", "regression"], "tabpfn",
                           references=["Hollmann et al. (2025) Nature 637:319"]),
]


def list_adapters() -> list[dict[str, Any]]:
    return [a.status() for a in ADAPTERS]
