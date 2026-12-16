"""Pydantic specifications of patterns, candidate models and POM experiments."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .distances import DISTANCES
from .extractors import EXTRACTORS


class PatternSpec(BaseModel):
    """One pattern: how to extract it and how to compare observed with simulated values."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)
    extractor: str
    params: dict[str, Any] = Field(default_factory=dict)
    distance: str | None = None  # default: the extractor's default distance
    distance_params: dict[str, Any] = Field(default_factory=dict)
    weight: float = Field(default=1.0, gt=0)
    threshold: float | None = Field(default=None, gt=0)  # explicit acceptance threshold on the raw distance
    description: str = ""

    @field_validator("extractor")
    @classmethod
    def _known_extractor(cls, v: str) -> str:
        if v not in EXTRACTORS:
            raise ValueError(f"unknown extractor {v!r}; available: {sorted(EXTRACTORS)}")
        return v

    @field_validator("distance")
    @classmethod
    def _known_distance(cls, v: str | None) -> str | None:
        if v is not None and v not in DISTANCES:
            raise ValueError(f"unknown distance {v!r}; available: {sorted(DISTANCES)}")
        return v

    def resolved_distance(self) -> str:
        return self.distance or EXTRACTORS[self.extractor][2]

    def signature(self) -> tuple:
        """What the pattern measures (extractor + parameters), independent of its id and distance."""
        return (self.extractor, tuple(sorted((k, repr(v)) for k, v in self.params.items())))


class PriorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    low: float
    high: float
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def _order(self) -> PriorSpec:
        if not self.low < self.high:
            raise ValueError("prior needs low < high")
        if self.scale == "log" and self.low <= 0:
            raise ValueError("log-uniform prior needs low > 0")
        return self


class CandidateSpec(BaseModel):
    """A candidate mechanism: a registry model, priors of the free parameters and fixed settings."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    label: str | None = None
    priors: dict[str, PriorSpec] = Field(default_factory=dict)
    fixed_params: dict[str, float] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    initial: dict[str, float] = Field(default_factory=dict)
    t_max: float | None = None
    n_points: int = 500
    description: str = ""

    @property
    def name(self) -> str:
        return self.label or self.model_id


class POMExperimentSpec(BaseModel):
    """A pattern-oriented modelling experiment.

    Exactly one of ``observed_frame`` (raw observed data; patterns are extracted from it) or
    ``observed_patterns`` (pre-computed pattern values keyed by pattern id) is required.
    ``simulation_budget`` caps the total number of ``simulate`` calls; the number of prior
    samples is reduced to fit, never the replicates.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str = "pom_experiment"
    observed_frame: Any = None
    observed_patterns: dict[str, list[float]] | None = None
    candidates: list[CandidateSpec] = Field(min_length=1)
    calibration_patterns: list[PatternSpec] = Field(min_length=1)
    validation_patterns: list[PatternSpec] = Field(min_length=1)
    simulation_budget: int = Field(default=3000, ge=10, le=1_000_000)
    n_prior_samples: int = Field(default=40, ge=5, le=100_000)
    n_replicates: int = Field(default=3, ge=1, le=1000)
    acceptance_fraction: float = Field(default=0.2, gt=0, le=1)
    n_refinement_generations: int = Field(default=2, ge=0, le=20)
    n_race: int = Field(default=5, ge=1, le=100)
    n_race_batches: int = Field(default=2, ge=0, le=20)
    n_confirm: int = Field(default=4, ge=2, le=100)
    n_validation_draws: int = Field(default=4, ge=2, le=100)
    validation_mode: Literal["best", "posterior"] = "best"
    threshold_quantile: float = Field(default=0.95, gt=0.5, lt=1)
    threshold_factor: float = Field(default=1.5, ge=1.0, le=100.0)
    normalise: Literal["pool_median", "none"] = "pool_median"
    seed: int = 0
