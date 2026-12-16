"""Typed dataset descriptors (scientific metadata travelling with every dataset)."""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from usde.core.contracts import new_id, utcnow


class Modality(str, enum.Enum):
    TABULAR = "tabular"
    TIME_SERIES = "time_series"
    SPATIAL = "spatial"
    SPATIOTEMPORAL = "spatiotemporal"
    GRAPH = "graph"
    TEMPORAL_GRAPH = "temporal_graph"
    MULTILAYER_GRAPH = "multilayer_graph"
    HYPERGRAPH = "hypergraph"
    TENSOR = "tensor"
    IMAGE = "image"
    TEXT = "text"
    TRAJECTORY = "trajectory"
    FIELD = "field"
    EVENT_STREAM = "event_stream"
    SIMULATION = "simulation"


class FeatureDefinition(BaseModel):
    name: str
    dtype: str
    unit: str | None = None  # Pint-compatible unit string, e.g. "m/s"
    description: str = ""
    role: str = "observed"  # observed | time | space | intervention | target | identifier | group
    measurement_uncertainty: float | None = None  # one standard deviation in the column's unit


class DatasetDescriptor(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ds"))
    name: str
    version: int = 1
    parent_id: str | None = None  # lineage: dataset this one was derived from
    domain: str = "general"
    modality: Modality = Modality.TABULAR
    features: list[FeatureDefinition] = Field(default_factory=list)
    sampling_frequency: float | None = None
    time_column: str | None = None
    coordinate_columns: list[str] = Field(default_factory=list)
    coordinate_system: str | None = None
    missing_value_policy: str = "keep"  # never imputed silently; modules drop incomplete rows explicitly
    experimental_conditions: dict[str, Any] = Field(default_factory=dict)
    intervention_columns: list[str] = Field(default_factory=list)
    source_format: str = "csv"
    source_filename: str | None = None
    content_sha256: str | None = None
    n_rows: int = 0
    n_columns: int = 0
    license: str | None = None
    access: str = "private"  # private | project | public | restricted
    project_id: str = "default"
    provenance: dict[str, Any] = Field(default_factory=dict)
    is_demo: bool = False  # demonstration / synthetic datasets are always labelled
    created_at: datetime = Field(default_factory=utcnow)
    description: str = ""
    graph: dict[str, Any] | None = None  # for graph modalities: {"source": col, "target": col, "weight": col?, "directed": bool}

    def unit_of(self, column: str) -> str | None:
        for f in self.features:
            if f.name == column:
                return f.unit
        return None
