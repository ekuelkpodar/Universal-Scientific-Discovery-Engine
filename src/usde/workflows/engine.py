"""Directed-acyclic scientific workflows (YAML/JSON specs) executed through the platform.

Bounded iteration is done by the orchestrator (``max_iterations`` on a node re-runs it with
updated configuration) instead of graph cycles. ``human_approval`` nodes pause the run until
approved through the API/SDK.
"""

from __future__ import annotations

import time
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, Field

from usde.core.contracts import (
    DiscoveryRequest,
    InputValidationError,
    NotFoundError,
    RunStatus,
    new_id,
    utcnow,
)

if TYPE_CHECKING:
    from usde.platform import Platform

NODE_TYPES = {
    "dataset_input", "data_validation", "preprocessing", "feature_extraction", "discovery", "pattern_discovery",
    "structure_discovery", "symbolic_regression", "equation_discovery", "causal_discovery", "hypothesis_generation",
    "model_selection", "parameter_estimation", "simulation", "pattern_comparison", "uncertainty_quantification",
    "scientific_validation", "report_generation", "knowledge_graph_update", "human_approval",
}
# node types that are shorthands for a discovery module
TYPE_TO_MODULE = {
    "pattern_discovery": "pattern_discovery", "structure_discovery": "structural_discovery",
    "symbolic_regression": "symbolic_regression", "equation_discovery": "equation_discovery",
    "causal_discovery": "causal_discovery", "hypothesis_generation": "hypothesis_generation",
    "model_selection": "automated_model_discovery", "parameter_estimation": "parameter_discovery",
    "scientific_validation": "scientific_validation", "uncertainty_quantification": "scientific_validation",
}


class WorkflowNode(BaseModel):
    id: str
    type: str
    module: str | None = None
    algorithm: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    target_variables: list[str] = Field(default_factory=list)
    feature_variables: list[str] = Field(default_factory=list)
    time_variable: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    condition: dict[str, Any] | None = None  # {"node": id, "status_in": ["succeeded"]}
    optional: bool = False  # failure does not stop the workflow


class WorkflowSpec(BaseModel):
    id: str = Field(default_factory=lambda: new_id("wf"))
    name: str
    description: str = ""
    project_id: str = "default"
    nodes: list[WorkflowNode]
    budget: dict[str, Any] = Field(default_factory=lambda: {"max_runtime_s": 1800, "max_nodes": 50})

    def validate_graph(self) -> list[str]:
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise InputValidationError("duplicate node ids")
        if len(self.nodes) > int(self.budget.get("max_nodes", 50)):
            raise InputValidationError("workflow exceeds its node budget")
        for n in self.nodes:
            if n.type not in NODE_TYPES:
                raise InputValidationError(f"node {n.id}: unknown type {n.type!r}")
            for d in n.depends_on:
                if d not in ids:
                    raise InputValidationError(f"node {n.id} depends on unknown node {d!r}")
            if n.type == "discovery" and not n.module:
                raise InputValidationError(f"node {n.id}: discovery nodes need a module")
        try:
            return list(TopologicalSorter({n.id: set(n.depends_on) for n in self.nodes}).static_order())
        except CycleError as exc:
            raise InputValidationError("workflow graph has a cycle; use bounded iteration instead") from exc

    @classmethod
    def from_yaml(cls, text: str) -> WorkflowSpec:
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise InputValidationError("workflow YAML must be a mapping")
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _retryable_skip(node_state: dict[str, Any]) -> bool:
    reason = str(node_state.get("reason", ""))
    return reason.startswith("upstream not completed") or reason.startswith("workflow time budget") or reason.startswith("condition on")


def template(name: str, *, target: str | None = None, time_variable: str | None = None) -> WorkflowSpec:
    """Built-in templates."""
    tv = [target] if target else []
    if name == "scientific_investigation":
        nodes = [
            WorkflowNode(id="profile", type="data_validation"),
            WorkflowNode(id="patterns", type="pattern_discovery", depends_on=["profile"], optional=True),
            WorkflowNode(id="statistics", type="discovery", module="statistical_discovery", depends_on=["profile"], optional=True),
            WorkflowNode(id="hypotheses", type="hypothesis_generation", depends_on=["patterns", "statistics"], optional=True),
            WorkflowNode(id="equations", type="symbolic_regression", target_variables=tv, depends_on=["profile"], optional=True,
                         condition={"requires": "target"}),
            WorkflowNode(id="dynamics", type="discovery", module="differential_equation_discovery", time_variable=time_variable,
                         depends_on=["profile"], optional=True, condition={"requires": "time"}),
            WorkflowNode(id="validation", type="scientific_validation", target_variables=tv,
                         depends_on=["equations", "dynamics"], optional=True),
            WorkflowNode(id="report", type="report_generation", depends_on=["validation", "hypotheses"]),
        ]
        return WorkflowSpec(name=name, nodes=nodes, description="profile → patterns/statistics → hypotheses → equations/dynamics → validation → report")
    raise NotFoundError(f"unknown workflow template {name!r}")


class WorkflowRunner:
    def __init__(self, platform: Platform) -> None:
        self.p = platform

    def save(self, spec: WorkflowSpec) -> dict[str, Any]:
        spec.validate_graph()
        self.p.db.put_document(spec.id, "workflow", spec.model_dump(mode="json"), project_id=spec.project_id, title=spec.name)
        return spec.model_dump(mode="json")

    def get(self, wf_id: str) -> WorkflowSpec:
        d = self.p.db.get_document(wf_id, "workflow")
        if d is None:
            raise NotFoundError(f"unknown workflow {wf_id!r}")
        return WorkflowSpec.model_validate({k: v for k, v in d.items() if not k.startswith("_")})

    def approve(self, wf_run_id: str, node_id: str, approver: str) -> dict[str, Any]:
        d = self.p.db.get_document(wf_run_id, "workflow_run")
        if d is None:
            raise NotFoundError(f"unknown workflow run {wf_run_id!r}")
        node_state = (d.get("nodes") or {}).get(node_id)
        if node_state is None or node_state.get("status") != "awaiting_approval":
            raise InputValidationError(f"node {node_id!r} of workflow run {wf_run_id!r} is not awaiting approval")
        approvals = d.setdefault("approvals", {})
        approvals[node_id] = {"by": approver, "at": utcnow().isoformat()}
        body = {k: v for k, v in d.items() if not k.startswith("_")}
        self.p.db.put_document(wf_run_id, "workflow_run", body, note=f"approved {node_id}")
        self.p.db.audit("workflow.approve", wf_run_id, actor=approver, node=node_id)
        return body

    def execute(self, spec: WorkflowSpec, dataset_id: str, *, seed: int = 42, resume_run_id: str | None = None,
                wf_run_id: str | None = None) -> dict[str, Any]:
        order = spec.validate_graph()
        desc = self.p.datasets.descriptor(dataset_id)
        nodes = {n.id: n for n in spec.nodes}
        if resume_run_id:
            prev = self.p.db.get_document(resume_run_id, "workflow_run")
            if prev is None:
                raise NotFoundError(f"unknown workflow run {resume_run_id!r}")
            state = {k: v for k, v in prev.items() if not k.startswith("_")}
            state.setdefault("approvals", {})
            # Re-evaluate everything that did not finish: the approval gate itself, nodes skipped because an
            # upstream node had not completed (or the time budget ran out) and failed nodes.
            state["nodes"] = {nid: st for nid, st in (state.get("nodes") or {}).items()
                              if st.get("status") in ("succeeded", "inconclusive")
                              or (st.get("status") == "skipped" and not _retryable_skip(st))}
            state["status"] = "running"
            state.pop("finished_at", None)
            state["resumed_at"] = utcnow().isoformat()
        else:
            state = {"id": wf_run_id or new_id("wfrun"), "workflow_id": spec.id, "workflow_name": spec.name, "dataset_id": dataset_id,
                     "status": "running", "nodes": {}, "approvals": {}, "started_at": utcnow().isoformat()}
        t0 = time.monotonic()
        max_rt = float(spec.budget.get("max_runtime_s", 1800))
        run_ids: list[str] = []
        for nid in order:
            node = nodes[nid]
            prev = state["nodes"].get(nid)
            if prev and prev.get("status") in ("succeeded", "inconclusive", "skipped"):
                if prev.get("run_id"):
                    run_ids.append(prev["run_id"])
                continue
            if time.monotonic() - t0 > max_rt:
                state["nodes"][nid] = {"status": "skipped", "reason": "workflow time budget exhausted"}
                continue
            failed_deps = [d for d in node.depends_on if state["nodes"].get(d, {}).get("status") in ("failed", "awaiting_approval")
                           and not nodes[d].optional]
            if failed_deps or any(state["nodes"].get(d, {}).get("status") == "awaiting_approval" for d in node.depends_on):
                state["nodes"][nid] = {"status": "skipped", "reason": f"upstream not completed: {node.depends_on}"}
                continue
            cond = node.condition or {}
            if cond.get("requires") == "target" and not node.target_variables:
                state["nodes"][nid] = {"status": "skipped", "reason": "no target variable given"}
                continue
            if cond.get("requires") == "time" and not (node.time_variable or desc.time_column):
                state["nodes"][nid] = {"status": "skipped", "reason": "dataset has no time column"}
                continue
            if "node" in cond:
                st = state["nodes"].get(cond["node"], {}).get("status")
                if st not in cond.get("status_in", ["succeeded"]):
                    state["nodes"][nid] = {"status": "skipped", "reason": f"condition on {cond['node']} not met ({st})"}
                    continue
            try:
                state["nodes"][nid] = self._run_node(node, dataset_id, desc, seed, state, run_ids, spec.project_id)
            except Exception as exc:  # noqa: BLE001 - node failures are recorded, not hidden
                state["nodes"][nid] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if state["nodes"][nid].get("run_id"):
                run_ids.append(state["nodes"][nid]["run_id"])
            self.p.db.put_document(state["id"], "workflow_run", state, project_id=spec.project_id, title=spec.name)
        statuses = [v["status"] for v in state["nodes"].values()]
        state["status"] = ("awaiting_approval" if "awaiting_approval" in statuses else
                           "failed" if any(s == "failed" and not nodes[k].optional for k, s in zip(state["nodes"], statuses, strict=True)) else
                           "completed")
        state["finished_at"] = utcnow().isoformat()
        state["run_ids"] = run_ids
        self.p.db.put_document(state["id"], "workflow_run", state, project_id=spec.project_id, title=spec.name)
        return state

    def _run_node(self, node: WorkflowNode, dataset_id: str, desc, seed: int, state: dict[str, Any], run_ids: list[str],
                  project_id: str) -> dict[str, Any]:
        if node.type == "dataset_input":
            return {"status": "succeeded", "dataset_id": dataset_id}
        if node.type == "data_validation":
            prof = self.p.datasets.profile(dataset_id)
            return {"status": "succeeded", "warnings": prof["warnings"], "n_rows": prof["n_rows"]}
        if node.type == "human_approval":
            if node.id in state.get("approvals", {}):
                return {"status": "succeeded", "approved_by": state["approvals"][node.id]["by"]}
            return {"status": "awaiting_approval", "reason": node.configuration.get("reason", "human approval required")}
        if node.type in ("knowledge_graph_update",):
            return {"status": "succeeded", "note": "runs are recorded in the knowledge graph automatically"}
        if node.type == "report_generation":
            from usde.reports.report import build_report

            rep = build_report(self.p, run_ids, title=node.configuration.get("title", "Workflow report"), project_id=project_id)
            return {"status": "succeeded", "report_id": rep["id"]}
        if node.type in ("preprocessing", "feature_extraction", "simulation", "pattern_comparison"):
            return {"status": "skipped", "reason": f"{node.type} nodes need explicit configuration via the corresponding API (not automated in v0.1)"}
        module = node.module or TYPE_TO_MODULE.get(node.type)
        if module is None:
            return {"status": "skipped", "reason": f"no module for node type {node.type}"}
        cfg = dict(node.configuration)
        src_nodes = cfg.pop("source_nodes", None)
        if src_nodes:
            cfg["source_run_ids"] = [state["nodes"][n]["run_id"] for n in src_nodes if state["nodes"].get(n, {}).get("run_id")]
        elif module in ("hypothesis_generation", "theory_synthesis", "scientific_validation", "cross_domain_discovery"):
            cfg.setdefault("source_run_ids", list(run_ids))
        req = DiscoveryRequest(dataset_id=dataset_id, research_project_id=project_id, algorithm=node.algorithm,
                               target_variables=node.target_variables, feature_variables=node.feature_variables,
                               time_variable=node.time_variable or desc.time_column, configuration=cfg, random_seed=seed)
        res = self.p.run_module(module, req)
        st = res.status.value if res.status != RunStatus.SUCCEEDED else "succeeded"
        return {"status": st, "run_id": res.run_id, "module": module, "summary": res.summary, "error": res.error}
