"""Scientific knowledge graph backed by the relational store (Neo4j/RDF are optional exports).

Nodes are versioned documents (claims, hypotheses, theories, equations, models, datasets,
runs, publications...). Edges carry a relation from the controlled vocabulary below plus
properties. Relations that assert causation or validation must carry evidence and an
epistemic status (enforced in :meth:`KnowledgeGraph.relate`).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from usde.core.contracts import (
    DiscoveryResult,
    EpistemicStatus,
    InputValidationError,
    NotFoundError,
    ScientificClaim,
    utcnow,
)
from usde.persistence.db import Database

ENTITY_TYPES = {
    "ScientificDomain", "ResearchProject", "ResearchQuestion", "Dataset", "DatasetVersion", "Observation", "Variable",
    "PhysicalQuantity", "Unit", "Pattern", "Hypothesis", "ScientificClaim", "Equation", "Model", "ModelVersion",
    "Parameter", "Mechanism", "ScientificPrinciple", "Invariant", "Symmetry", "ConservationLaw", "Experiment",
    "Simulation", "Intervention", "ValidationResult", "Evidence", "Publication", "Researcher", "Discovery", "Theory",
    "Assumption", "Limitation", "UncertaintyEstimate", "Contradiction", "DiscoveryRun",
}
RELATIONS = {
    "OBSERVED_IN", "DERIVED_FROM", "SUPPORTS", "CONTRADICTS", "EXPLAINS", "PREDICTS", "CAUSES", "ASSOCIATED_WITH",
    "DEPENDS_ON", "SIMULATES", "VALIDATES", "FALSIFIES", "HAS_PARAMETER", "HAS_ASSUMPTION", "HAS_LIMITATION", "HAS_UNIT",
    "HAS_EVIDENCE", "GENERALIZES_TO", "SPECIALIZES", "REPRODUCES_PATTERN", "REQUIRES_CONDITION", "CANDIDATE_EQUIVALENT_TO",
    "SUPERSEDES", "USED", "WAS_GENERATED_BY", "PART_OF",
}
EVIDENCE_REQUIRED = {"CAUSES", "VALIDATES", "FALSIFIES", "SUPPORTS", "CONTRADICTS"}

CLAIM_TYPE_TO_ENTITY = {
    "equation": "Equation", "differential_equation": "Equation", "invariant": "Invariant", "conservation": "ConservationLaw",
    "symmetry": "Symmetry", "pattern": "Pattern", "mechanism": "Mechanism", "intervention": "Intervention",
    "hypothesis": "Hypothesis", "theory": "Theory", "validation": "ValidationResult",
}



def assumption_node_id(text: str) -> str:
    """Stable, bounded node id for an assumption; the full text travels on the edge (``text`` property)."""
    norm = " ".join(text.split()).lower()
    return "assumption:" + hashlib.sha256(norm.encode()).hexdigest()[:16]

class KnowledgeGraph:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------ nodes
    def upsert_node(self, node_id: str, entity_type: str, body: dict[str, Any], *, project_id: str = "default",
                    title: str = "", note: str = "") -> int:
        if entity_type not in ENTITY_TYPES:
            raise InputValidationError(f"unknown entity type {entity_type!r}")
        return self.db.put_document(node_id, "kg:" + entity_type, {**body, "id": node_id, "entity_type": entity_type},
                                    project_id=project_id, title=title or body.get("statement", "")[:200], note=note)

    def claim_kinds(self) -> list[str]:
        """Document kinds under which claims are stored (one per claim entity type)."""
        return sorted({"kg:" + e for e in CLAIM_TYPE_TO_ENTITY.values()} | {"kg:ScientificClaim"})

    def node(self, node_id: str) -> dict[str, Any] | None:
        return self.db.get_document(node_id)

    def relate(self, source: str, target: str, relation: str, *, project_id: str = "default", **props: Any) -> None:
        if relation not in RELATIONS:
            raise InputValidationError(f"unknown relation {relation!r}")
        if relation in EVIDENCE_REQUIRED and not (props.get("evidence") or props.get("source_run_id")):
            raise InputValidationError(f"relation {relation} requires evidence or a source run")
        if relation == "CAUSES" and not props.get("epistemic_status"):
            raise InputValidationError("CAUSES relations require an epistemic_status and assumptions")
        self.db.add_edge(source, target, relation, project_id=project_id, properties=props)

    # ------------------------------------------------------------------ ingestion of results
    def record_run(self, result: DiscoveryResult, project_id: str) -> list[str]:
        """Add a run (prov:Activity), its dataset usage and its claims (prov:Entity) to the graph."""
        run_node = result.run_id
        self.upsert_node(run_node, "DiscoveryRun", {
            "module_id": result.module_id, "algorithm": result.algorithm, "status": result.status.value,
            "summary": result.summary, "provenance": result.provenance, "finished_at": str(result.finished_at),
        }, project_id=project_id, title=f"{result.module_id}:{result.algorithm}")
        ds = result.provenance.get("dataset_id")
        if ds:
            self.relate(run_node, ds, "USED", project_id=project_id)
        ids = []
        for claim in result.claims:
            ids.append(self.record_claim(claim, project_id=project_id, run_id=run_node))
        return ids

    def record_claim(self, claim: ScientificClaim, *, project_id: str, run_id: str | None = None) -> str:
        body = json.loads(claim.model_dump_json())
        body["status_history"] = [{"status": claim.epistemic_status.value, "at": utcnow().isoformat(), "reason": "created"}]
        entity = CLAIM_TYPE_TO_ENTITY.get(claim.claim_type.value, "ScientificClaim")
        self.upsert_node(claim.id, entity, body, project_id=project_id)
        if run_id:
            self.relate(claim.id, run_id, "WAS_GENERATED_BY", project_id=project_id)
        for ev in claim.supporting_evidence:
            self.relate(ev.id, claim.id, "SUPPORTS", project_id=project_id, evidence=ev.description, source_run_id=run_id,
                        kind=ev.kind)
        for ev in claim.contradictory_evidence:
            self.relate(ev.id, claim.id, "CONTRADICTS", project_id=project_id, evidence=ev.description, source_run_id=run_id,
                        kind=ev.kind)
        for a in claim.assumptions:
            self.relate(claim.id, assumption_node_id(a), "HAS_ASSUMPTION", project_id=project_id, text=a)
        if claim.claim_type.value == "causal" and claim.data.get("cause") and claim.data.get("effect"):
            self.relate(claim.data["cause"], claim.data["effect"], "CAUSES", project_id=project_id,
                        epistemic_status=claim.epistemic_status.value, assumptions=claim.assumptions, source_run_id=run_id,
                        claim_id=claim.id)
        return claim.id

    def set_status(self, claim_id: str, status: EpistemicStatus, reason: str, evidence_run_id: str | None = None) -> dict[str, Any]:
        doc = self.db.get_document(claim_id)
        if doc is None:
            raise NotFoundError(f"unknown claim {claim_id!r}")
        if not reason:
            raise InputValidationError("a status change needs a reason")
        if status in (EpistemicStatus.INDEPENDENTLY_VALIDATED, EpistemicStatus.REPRODUCED, EpistemicStatus.FALSIFIED) and not evidence_run_id:
            raise InputValidationError(f"status {status.value} requires the id of the run providing the evidence")
        body = {k: v for k, v in doc.items() if not k.startswith("_")}
        body["epistemic_status"] = status.value
        body.setdefault("status_history", []).append({"status": status.value, "at": utcnow().isoformat(), "reason": reason,
                                                      "evidence_run_id": evidence_run_id})
        self.db.put_document(claim_id, doc["_kind"], body, project_id=doc["_project_id"], note=f"status -> {status.value}: {reason}")
        if evidence_run_id:
            rel = "FALSIFIES" if status == EpistemicStatus.FALSIFIED else "VALIDATES"
            self.relate(evidence_run_id, claim_id, rel, project_id=doc["_project_id"], evidence=reason, source_run_id=evidence_run_id)
        return body

    # ------------------------------------------------------------------ queries / export
    def subgraph(self, project_id: str | None = None, limit: int = 2000) -> dict[str, Any]:
        edges = self.db.edges(project_id=project_id, limit=limit)
        node_ids = {e["source"] for e in edges} | {e["target"] for e in edges}
        # nodes without a document (assumptions) carry their text on the edge that points at them
        edge_text = {e["target"]: (e.get("properties") or {}).get("text") for e in edges
                     if (e.get("properties") or {}).get("text")}
        nodes = []
        for nid in node_ids:
            d = self.db.get_document(nid)
            if d is not None:
                nodes.append({"id": nid, "type": d.get("entity_type"), "label": (d.get("statement") or d.get("title") or d.get("summary") or nid)[:120],
                              "status": d.get("epistemic_status")})
            else:
                kind = nid.split(":")[0] if ":" in nid else ("Dataset" if nid.startswith("ds_") else "Evidence" if nid.startswith("ev_") else "Node")
                nodes.append({"id": nid, "type": kind, "label": (edge_text.get(nid) or nid.split(":", 1)[-1])[:120]})
        return {"nodes": nodes, "edges": edges}

    def evidence_chain(self, claim_id: str) -> dict[str, Any]:
        edges = self.db.edges(node=claim_id)
        sup = [e for e in edges if e["relation"] in ("SUPPORTS", "VALIDATES") and e["target"] == claim_id]
        con = [e for e in edges if e["relation"] in ("CONTRADICTS", "FALSIFIES") and e["target"] == claim_id]
        return {"claim": self.node(claim_id), "supporting": sup, "contradicting": con,
                "history": self.db.document_history(claim_id), "other": [e for e in edges if e not in sup and e not in con]}

    def to_jsonld(self, project_id: str | None = None) -> dict[str, Any]:
        """PROV-O / JSON-LD export of the project graph."""
        g = self.subgraph(project_id)
        graph = []
        for n in g["nodes"]:
            t = n.get("type") or "Node"
            prov = "prov:Activity" if t == "DiscoveryRun" else "prov:Entity"
            graph.append({"@id": f"usde:{n['id']}", "@type": [prov, f"usde:{t}"], "rdfs:label": n.get("label"),
                          "usde:epistemicStatus": n.get("status")})
        prov_map = {"USED": "prov:used", "WAS_GENERATED_BY": "prov:wasGeneratedBy", "DERIVED_FROM": "prov:wasDerivedFrom"}
        for e in g["edges"]:
            rel = prov_map.get(e["relation"], f"usde:{e['relation']}")
            graph.append({"@id": f"usde:{e['source']}", rel: {"@id": f"usde:{e['target']}"}})
        return {
            "@context": {"prov": "http://www.w3.org/ns/prov#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                         "usde": "urn:usde:ns#"},
            "@graph": graph,
        }
