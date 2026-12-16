"""Structured, testable hypotheses and their lifecycle."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from usde.core.contracts import EpistemicStatus, InputValidationError, NotFoundError, new_id, utcnow
from usde.persistence.db import Database


class Hypothesis(BaseModel):
    id: str = Field(default_factory=lambda: new_id("hyp"))
    project_id: str = "default"
    statement: str
    associated_observations: list[str] = Field(default_factory=list)  # run ids, dataset ids, claim ids
    predicted_outcomes: list[str] = Field(default_factory=list)
    proposed_mechanism: str = ""
    assumptions: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    falsification_criteria: list[str] = Field(default_factory=list)
    suggested_experiments: list[str] = Field(default_factory=list)
    uncertainty: str = ""
    test: dict[str, Any] = Field(default_factory=dict)  # executable test: {"module": ..., "algorithm": ..., "configuration": ..., "dataset_id": ...}
    source: str = "manual"  # manual | rule_based | llm_assisted (LLM output is never evidence)
    status: EpistemicStatus = EpistemicStatus.PROPOSED
    status_history: list[dict[str, Any]] = Field(default_factory=list)


class HypothesisStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, h: Hypothesis) -> Hypothesis:
        if not h.statement.strip():
            raise InputValidationError("hypothesis statement is empty")
        if not h.falsification_criteria:
            raise InputValidationError("a hypothesis must state at least one falsification criterion")
        h.status_history.append({"status": h.status.value, "at": utcnow().isoformat(), "reason": "created"})
        self.db.put_document(h.id, "hypothesis", h.model_dump(mode="json"), project_id=h.project_id, title=h.statement[:200])
        self.db.put_document(h.id + ":kg", "kg:Hypothesis", {"id": h.id, "entity_type": "Hypothesis", "statement": h.statement,
                                                              "epistemic_status": h.status.value}, project_id=h.project_id)
        for obs in h.associated_observations:
            self.db.add_edge(h.id, obs, "DERIVED_FROM", project_id=h.project_id)
        return h

    def get(self, hid: str) -> Hypothesis:
        d = self.db.get_document(hid, "hypothesis")
        if d is None:
            raise NotFoundError(f"unknown hypothesis {hid!r}")
        return Hypothesis.model_validate({k: v for k, v in d.items() if not k.startswith("_")})

    def list(self, project_id: str | None = None, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.db.list_documents("hypothesis", project_id, limit, offset)

    def update_status(self, hid: str, status: EpistemicStatus, reason: str, run_id: str | None = None,
                      supports: bool | None = None) -> Hypothesis:
        h = self.get(hid)
        h.status = status
        h.status_history.append({"status": status.value, "at": utcnow().isoformat(), "reason": reason, "run_id": run_id})
        if run_id and supports is True:
            h.supporting_evidence.append(run_id)
        elif run_id and supports is False:
            h.contradictory_evidence.append(run_id)
        self.db.put_document(h.id, "hypothesis", h.model_dump(mode="json"), project_id=h.project_id, note=reason)
        if run_id:
            self.db.add_edge(run_id, h.id, "SUPPORTS" if supports else "CONTRADICTS" if supports is False else "ASSOCIATED_WITH",
                             project_id=h.project_id, properties={"evidence": reason, "source_run_id": run_id})
        return h
