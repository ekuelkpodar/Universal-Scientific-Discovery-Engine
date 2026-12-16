"""Registry of the scientific simulation models served by the local backend.

Public contract (used by the API, POM, SBI and mechanism discovery)::

    list_models() -> list[dict]                 # JSON-serialisable metadata of every model
    get_model(model_id) -> SimulationModel      # InputValidationError if unknown
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from usde.core.contracts import InputValidationError

from .base import FAMILIES, SimulationModel
from .network_models import NETWORK_MODELS
from .ode_models import ODE_MODELS
from .pde_models import PDE_MODELS
from .stochastic_models import STOCHASTIC_MODELS


@lru_cache(maxsize=1)
def _models() -> dict[str, SimulationModel]:
    out: dict[str, SimulationModel] = {}
    for cls in [*ODE_MODELS, *PDE_MODELS, *NETWORK_MODELS, *STOCHASTIC_MODELS]:
        m = cls()
        if m.family not in FAMILIES:
            raise RuntimeError(f"model {m.id} has unknown family {m.family}")
        if m.id in out:
            raise RuntimeError(f"duplicate model id {m.id}")
        out[m.id] = m
    return out


def model_ids() -> list[str]:
    return list(_models())


def list_models(family: str | None = None) -> list[dict[str, Any]]:
    """Metadata of every registered model (optionally only one family)."""
    if family is not None and family not in FAMILIES:
        raise InputValidationError(f"unknown family {family!r}; choose from {list(FAMILIES)}")
    return [m.metadata() for m in _models().values() if family is None or m.family == family]


def get_model(model_id: str) -> SimulationModel:
    models = _models()
    if not isinstance(model_id, str) or model_id not in models:
        raise InputValidationError(f"unknown simulation model {model_id!r}; available: {sorted(models)}")
    return models[model_id]
