"""Typed contracts shared by every discovery module, the API, the SDK and the CLI.

These contracts are the stable surface of USDE. A discovery module receives a
:class:`DiscoveryRequest` plus an :class:`ExecutionContext` and returns a
:class:`DiscoveryResult` made of :class:`ScientificClaim` objects, metrics,
uncertainty records, warnings and provenance.

Design rules (see docs/SCIENTIFIC_VALIDATION.md):

* A claim always carries an explicit :class:`EpistemicStatus` and a
  :class:`ClaimType`; prediction, explanation, causation and mathematical
  relationships are different claim types and are never merged.
* Numbers that look like confidence must name how they were computed
  (``UncertaintyEstimate.method``).
* When nothing reliable can be concluded the module returns
  ``status = RunStatus.INCONCLUSIVE`` rather than a weak claim.
"""

from __future__ import annotations

import enum
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


class ModuleStatus(str, enum.Enum):
    """Implementation status of a module or algorithm (never inflated)."""

    OPERATIONAL = "operational"  # real algorithm, tested, benchmarked where applicable
    EXPERIMENTAL = "experimental"  # real algorithm, limited testing or known weaknesses
    PARTIAL = "partial"  # some of the advertised methods exist, others do not
    PLANNED = "planned"  # designed, no executable algorithm yet
    UNAVAILABLE = "unavailable"  # needs an optional dependency or service that is missing


class RunStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    INCONCLUSIVE = "inconclusive"  # ran correctly, evidence insufficient for any claim
    FAILED = "failed"
    CANCELLED = "cancelled"


class EpistemicStatus(str, enum.Enum):
    """Claim lifecycle states. Not a linear ladder (docs/SCIENTIFIC_VALIDATION.md)."""

    PROPOSED = "proposed"
    OBSERVED = "observed"
    STATISTICALLY_SUPPORTED = "statistically_supported"
    MODEL_SUPPORTED = "model_supported"
    MECHANISTICALLY_PLAUSIBLE = "mechanistically_plausible"
    CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS = "causally_supported_under_assumptions"
    INDEPENDENTLY_VALIDATED = "independently_validated"
    REPRODUCED = "reproduced"
    CONTRADICTED = "contradicted"
    FALSIFIED = "falsified"
    UNRESOLVED = "unresolved"
    SUPERSEDED = "superseded"


class ClaimType(str, enum.Enum):
    PATTERN = "pattern"
    STRUCTURE = "structure"
    LATENT_STRUCTURE = "latent_structure"
    NETWORK = "network"
    STATISTICAL_ASSOCIATION = "statistical_association"
    PREDICTIVE = "predictive"
    EQUATION = "equation"
    DIFFERENTIAL_EQUATION = "differential_equation"
    INVARIANT = "invariant"
    CONSERVATION = "conservation"
    SYMMETRY = "symmetry"
    SCALING = "scaling"
    PARAMETER = "parameter"
    CAUSAL = "causal"
    MECHANISM = "mechanism"
    COUNTERFACTUAL = "counterfactual"
    INTERVENTION = "intervention"
    DEPENDENCY = "dependency"
    DYNAMICAL = "dynamical"
    EMERGENCE = "emergence"
    PHASE_TRANSITION = "phase_transition"
    MULTISCALE = "multiscale"
    PROPAGATION = "propagation"
    FEEDBACK = "feedback"
    REGIME = "regime"
    ANOMALY = "anomaly"
    HYPOTHESIS = "hypothesis"
    MODEL_SELECTION = "model_selection"
    EXPERIMENT_DESIGN = "experiment_design"
    VALIDATION = "validation"
    ANALOGY = "analogy"
    THEORY = "theory"
    NULL_RESULT = "null_result"


class UncertaintyKind(str, enum.Enum):
    MEASUREMENT = "measurement"
    PARAMETER = "parameter"
    MODEL_STRUCTURE = "model_structure"
    NUMERICAL = "numerical"
    SAMPLING = "sampling"
    ALEATORIC = "aleatoric"
    EPISTEMIC = "epistemic"
    CAUSAL = "causal"
    EXTRAPOLATION = "extrapolation"


class UncertaintyEstimate(BaseModel):
    """A documented uncertainty number. ``method`` and ``interpretation`` are mandatory."""

    quantity: str
    kind: UncertaintyKind
    method: str  # e.g. "nonparametric bootstrap, 200 resamples"
    interpretation: str  # what the number means and does not mean
    value: float | None = None
    lower: float | None = None
    upper: float | None = None
    level: float | None = None  # e.g. 0.95
    details: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ev"))
    kind: str  # "statistical_test", "held_out_validation", "null_model", "literature", ...
    description: str
    supports: bool = True  # False => contradictory evidence
    statistic: dict[str, Any] = Field(default_factory=dict)
    source_run_id: str | None = None


class ScientificClaim(BaseModel):
    id: str = Field(default_factory=lambda: new_id("claim"))
    statement: str
    claim_type: ClaimType
    epistemic_status: EpistemicStatus = EpistemicStatus.PROPOSED
    variables: list[str] = Field(default_factory=list)
    expression: str | None = None  # canonical SymPy string for equation-like claims
    latex: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    supporting_evidence: list[Evidence] = Field(default_factory=list)
    contradictory_evidence: list[Evidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    falsification_criteria: list[str] = Field(default_factory=list)
    validity_domain: dict[str, Any] = Field(default_factory=dict)
    uncertainty: list[UncertaintyEstimate] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)  # machine-readable payload


class Artifact(BaseModel):
    id: str = Field(default_factory=lambda: new_id("art"))
    name: str
    media_type: str = "application/json"
    path: str | None = None  # relative to the artifact store root
    description: str = ""


class DiscoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    research_project_id: str = "default"
    algorithm: str | None = None
    target_variables: list[str] = Field(default_factory=list)
    feature_variables: list[str] = Field(default_factory=list)
    time_variable: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    constraints: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = 42


class DiscoveryResult(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    module_id: str
    algorithm: str
    algorithm_version: str = "0.1.0"
    status: RunStatus = RunStatus.SUCCEEDED
    summary: str = ""
    claims: list[ScientificClaim] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    uncertainty: list[UncertaintyEstimate] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    visualizations: list[dict[str, Any]] = Field(default_factory=list)  # chart specs (data, not images)
    provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    safeguards: list[dict[str, Any]] = Field(default_factory=list)  # triggered scientific safeguards
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None

    def short(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "module_id": self.module_id,
            "algorithm": self.algorithm,
            "status": self.status.value,
            "summary": self.summary,
            "n_claims": len(self.claims),
            "warnings": self.warnings,
        }


class AlgorithmSpec(BaseModel):
    id: str
    name: str
    description: str
    status: ModuleStatus
    version: str = "0.1.0"
    requires: list[str] = Field(default_factory=list)  # optional python packages
    references: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)  # name -> {type, default, description}
    limitations: list[str] = Field(default_factory=list)


class ResourceRequirements(BaseModel):
    cpu_cores: int = 1
    memory_mb: int = 512
    gpu: bool = False
    typical_runtime_s: float = 5.0
    max_rows_default: int = 200_000


class ModuleDescriptor(BaseModel):
    """Metadata every module publishes through ``describe()``."""

    id: str
    number: int  # 1..40 as in the master specification
    name: str
    category: str  # e.g. "pattern_and_structure"
    description: str
    status: ModuleStatus
    modalities: list[str] = Field(default_factory=list)
    algorithms: list[AlgorithmSpec] = Field(default_factory=list)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_claim_types: list[ClaimType] = Field(default_factory=list)
    validation_methodology: str = ""
    limitations: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    resources: ResourceRequirements = Field(default_factory=ResourceRequirements)
    visualizations: list[str] = Field(default_factory=list)
    requires_human_approval: bool = False


class CancelledError(RuntimeError):
    """Raised inside a module when cooperative cancellation was requested."""


class USDEError(Exception):
    """Base class of structured USDE errors (mapped to HTTP 4xx by the API)."""

    code = "usde_error"


class InputValidationError(USDEError):
    code = "invalid_input"


class NotFoundError(InputValidationError):
    """A referenced entity (dataset, run, module, claim, ...) does not exist. Maps to HTTP 404."""

    code = "not_found"


class DependencyUnavailableError(USDEError):
    code = "dependency_unavailable"


class BudgetExceededError(USDEError):
    code = "budget_exceeded"


class ApprovalRequiredError(USDEError):
    code = "approval_required"


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise CancelledError("run cancelled")


class ExecutionContext:
    """Everything a module may use besides its request: data access, progress, cancellation, budget.

    Modules must not open files or the network themselves; they read datasets via
    ``load_frame`` and write artifacts via ``save_artifact``.
    """

    def __init__(
        self,
        load_frame: Callable[[str], Any],
        *,
        run_id: str | None = None,
        cancel: CancellationToken | None = None,
        progress: Callable[[float, str], None] | None = None,
        save_artifact: Callable[[str, Any, str], Artifact] | None = None,
        load_descriptor: Callable[[str], Any] | None = None,
        time_budget_s: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.run_id = run_id or new_id("run")
        self._load_frame = load_frame
        self._load_descriptor = load_descriptor
        self.cancel = cancel or CancellationToken()
        self._progress = progress
        self._save_artifact = save_artifact
        self.time_budget_s = time_budget_s
        self.extra = extra or {}
        self.started = utcnow()

    def load_frame(self, dataset_id: str) -> Any:
        return self._load_frame(dataset_id)

    def descriptor(self, dataset_id: str) -> Any:
        return self._load_descriptor(dataset_id) if self._load_descriptor else None

    def report(self, fraction: float, message: str = "") -> None:
        self.cancel.check()
        if self.time_budget_s is not None:
            elapsed = (utcnow() - self.started).total_seconds()
            if elapsed > self.time_budget_s:
                raise BudgetExceededError(f"time budget of {self.time_budget_s}s exceeded")
        if self._progress:
            self._progress(max(0.0, min(1.0, fraction)), message)

    def save_artifact(self, name: str, payload: Any, media_type: str = "application/json") -> Artifact | None:
        if self._save_artifact is None:
            return None
        return self._save_artifact(name, payload, media_type)
