"""Module 40: Autonomous Scientific Reasoning Engine (deterministic Research Director).

Plans and runs a bounded investigation over the platform's own modules, then critiques it:

1. profile the dataset (leakage, sample size, time structure);
2. build an agenda from the data's shape and the stated research question (targets, time column);
3. run the agenda modules within a budget (max runs, time) — every run is an ordinary, recorded run;
4. generate hypotheses from what was found;
5. skeptic pass: claim audit (safeguards), reproducibility spot check;
6. synthesise a candidate theory and list next steps.

It never executes interventions or physical experiments: experimental designs are *proposed*
and flagged as requiring human approval. No LLM is needed; decisions are rule-based and
recorded so that the investigation is reproducible.
"""

from __future__ import annotations

import time
from typing import Any

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    Evidence,
    ExecutionContext,
    InputValidationError,
    ModuleDescriptor,
    ModuleStatus,
    RunStatus,
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get

from ._common import platform_of


def build_agenda(profile: dict[str, Any], request: DiscoveryRequest, available: set[str]) -> list[dict[str, Any]]:
    """Rule-based agenda. Each step: module, request overrides, rationale."""
    cols = profile.get("columns", [])
    n = int(profile.get("n_rows", 0))
    numeric = [c["name"] for c in cols if c.get("kind") == "numeric" and not c.get("is_constant")
               and not (c.get("is_integer") and c.get("n_unique") == n and n > 20)]  # drop row-index-like columns
    tcol = request.time_variable or (profile.get("descriptor") or {}).get("time_column")
    targets = list(request.target_variables)
    feats = [c for c in numeric if c not in targets and c != tcol]
    steps: list[dict[str, Any]] = []

    def add(module: str, why: str, **req: Any) -> None:
        if module in available:
            steps.append({"module": module, "rationale": why, "request": req})

    add("statistical_discovery", "establish which variables are associated before modelling (FDR-controlled)",
        feature_variables=[c for c in numeric if c != tcol][:30])
    if targets:
        for t in targets[:2]:
            add("symbolic_regression", f"look for a closed-form law for {t}", target_variables=[t], feature_variables=feats[:6],
                algorithm="template_search" if len(feats) == 1 else "sparse_library")
            add("automated_model_discovery", f"benchmark predictability of {t} across model families",
                target_variables=[t], feature_variables=feats[:30])
    if tcol and 1 <= len([c for c in numeric if c != tcol]) <= 6 and n >= 50:
        add("differential_equation_discovery", "time-resolved state variables: try sparse ODE identification",
            time_variable=tcol, target_variables=[c for c in numeric if c != tcol][:6])
    if tcol:
        add("regime_discovery", "check for regime shifts that would invalidate single-model fits", time_variable=tcol,
            feature_variables=[c for c in numeric if c != tcol][:6])
    if len(numeric) >= 3 and n >= 50:
        add("causal_discovery", "propose causal structure among measured variables (assumption-laden)",
            feature_variables=[c for c in numeric if c != tcol][:12])
    add("anomaly_discovery", "flag anomalous observations that could drive spurious findings")
    return steps


class AutonomousReasoning(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="autonomous_reasoning",
        number=40,
        name="Autonomous Scientific Reasoning Engine",
        category="autonomous_scientific_intelligence",
        description="Deterministic research director: profiles data, plans and runs a bounded investigation, critiques it and proposes next steps.",
        status=ModuleStatus.EXPERIMENTAL,
        modalities=["tabular", "time_series"],
        algorithms=[
            algo("research_director", "Rule-based research director",
                 "Profile → agenda → bounded runs → hypotheses → skeptic audit → theory synthesis → next steps.",
                 parameters={"max_runs": {"type": "int", "default": 8}, "time_budget_s": {"type": "float", "default": 600.0},
                             "agenda": {"type": "list[str]", "default": "derived from data"}}),
        ],
        input_schema={"target_variables": "optional research targets", "time_variable": "optional"},
        output_claim_types=[ClaimType.HYPOTHESIS, ClaimType.THEORY, ClaimType.VALIDATION, ClaimType.EXPERIMENT_DESIGN],
        validation_methodology="Every sub-run is recorded; skeptic audit and reproducibility check run on the outputs",
        limitations=["rule-based planning; no open-ended exploration", "does not execute interventions or experiments",
                     "budget limits can truncate the agenda (reported)"],
        references=["King et al. (2009) Science 324:85 (Adam robot scientist)"],
        requires_human_approval=True,
    )

    def _algo_research_director(self, request: DiscoveryRequest, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        p = platform_of(ctx)
        if p is None:
            raise InputValidationError("autonomous reasoning runs through the platform (API, SDK or CLI)")
        max_runs = config_get(request, "max_runs", 8, lo=1, hi=50)
        budget = config_get(request, "time_budget_s", 600.0, lo=10.0, hi=86400.0)
        t0 = time.monotonic()
        ctx.report(0.02, "profiling dataset")
        profile = p.datasets.profile(request.dataset_id, request.target_variables[0] if request.target_variables else None)
        available = {m["id"] for m in p.registry.list() if m["status"] in ("operational", "experimental", "partial")}
        agenda = build_agenda(profile, request, available)
        if request.configuration.get("agenda"):
            wanted = list(request.configuration["agenda"])
            agenda = [s for s in agenda if s["module"] in wanted]
        decisions: list[dict[str, Any]] = []
        run_ids: list[str] = []
        tcol = request.time_variable or (profile.get("descriptor") or {}).get("time_column")
        base = {"dataset_id": request.dataset_id, "research_project_id": request.research_project_id,
                "random_seed": request.random_seed, "time_variable": tcol}
        for i, step in enumerate(agenda):
            elapsed = time.monotonic() - t0
            if len(run_ids) >= max_runs or elapsed > budget:
                decisions.append({"step": step["module"], "decision": "skipped", "reason": "budget exhausted"})
                continue
            ctx.report(0.05 + 0.6 * i / max(len(agenda), 1), f"running {step['module']}")
            req = {**base, **{k: v for k, v in step["request"].items() if v}}
            try:
                r = p.run_module(step["module"], req)
            except Exception as ex:  # noqa: BLE001 - a failing step must not end the investigation
                decisions.append({"step": step["module"], "decision": "failed_to_start", "reason": str(ex)[:300]})
                continue
            run_ids.append(r.run_id)
            decisions.append({"step": step["module"], "decision": "ran", "rationale": step["rationale"], "run_id": r.run_id,
                              "status": r.status.value, "n_claims": len(r.claims), "summary": r.summary[:300]})
        productive = [d["run_id"] for d in decisions if d.get("decision") == "ran" and d["status"] in ("succeeded",) and d["n_claims"]]
        follow: dict[str, DiscoveryResult] = {}
        for k, (mod, cfg) in enumerate([("hypothesis_generation", {}), ("scientific_validation", {"algorithm": "claim_audit"}),
                                        ("theory_synthesis", {})]):
            if not productive or mod not in available:
                continue
            ctx.report(0.7 + 0.08 * k, f"running {mod}")
            req = {**base, "algorithm": cfg.get("algorithm"), "configuration": {"source_run_ids": productive}}
            try:
                follow[mod] = p.run_module(mod, req)
                run_ids.append(follow[mod].run_id)
            except Exception as ex:  # noqa: BLE001
                decisions.append({"step": mod, "decision": "failed_to_start", "reason": str(ex)[:300]})
        repro = None
        if productive and "scientific_validation" in available and time.monotonic() - t0 < budget:
            ctx.report(0.95, "reproducibility spot check")
            repro = p.run_module("scientific_validation", {**base, "algorithm": "reproducibility",
                                                           "configuration": {"source_run_ids": productive[:1]}})
            run_ids.append(repro.run_id)

        findings = [d for d in decisions if d.get("decision") == "ran" and d["n_claims"]]
        audit = follow.get("scientific_validation")
        audit_findings = (audit.metrics.get("findings") or audit.safeguards) if audit else []
        next_steps = []
        if any(d.get("decision") == "skipped" for d in decisions):
            next_steps.append("increase max_runs/time_budget_s to complete the agenda")
        if not request.target_variables:
            next_steps.append("state a research target (target_variables) to focus law discovery")
        if follow.get("hypothesis_generation") and follow["hypothesis_generation"].claims:
            next_steps.append("test the generated hypotheses (each lists its test module and configuration)")
        next_steps.append("validate key claims on independent data before treating them as established")
        next_steps.append("experimental_design can propose informative new measurements (requires human approval to execute)")
        result.metrics.update(agenda=[s["module"] for s in agenda], decisions=decisions, sub_run_ids=run_ids,
                              profile_warnings=profile.get("warnings", []), audit_findings=audit_findings,
                              reproducibility=(repro.summary if repro else None), next_steps=next_steps,
                              elapsed_s=round(time.monotonic() - t0, 2))
        status = EpistemicStatus.PROPOSED
        result.claims.append(ScientificClaim(
            statement=(f"Investigation of {request.dataset_id}: {len(findings)} of {len(agenda)} agenda steps produced findings; "
                       f"{len(follow.get('hypothesis_generation').claims) if follow.get('hypothesis_generation') else 0} hypotheses; "
                       f"{len(audit_findings)} skeptic finding(s)."),
            claim_type=ClaimType.THEORY if follow.get("theory_synthesis") and follow["theory_synthesis"].claims else ClaimType.HYPOTHESIS,
            epistemic_status=status, variables=list(request.target_variables),
            assumptions=["the agenda's modules' own assumptions apply to their findings"],
            supporting_evidence=[Evidence(kind="sub_run", description=d["summary"], source_run_id=d["run_id"]) for d in findings],
            contradictory_evidence=[Evidence(kind="skeptic_finding", description=str(f)[:300], supports=False) for f in audit_findings[:10]],
            limitations=["a summary of sub-runs; each finding keeps its own epistemic status",
                         "rule-based agenda may miss relevant analyses"],
            data={"decisions": decisions, "next_steps": next_steps},
        ))
        if not findings:
            result.status = RunStatus.INCONCLUSIVE
        result.summary = result.claims[0].statement + " Next: " + "; ".join(next_steps[:3])
