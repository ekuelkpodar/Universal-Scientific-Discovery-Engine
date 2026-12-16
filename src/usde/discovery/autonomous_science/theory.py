"""Module 39: Theory Synthesis Engine.

Integrates claims from earlier runs into a candidate *theory*: a connected set of claims over
shared variables, with explicit conflicts, unexplained variables and open questions. A theory is a
structured summary of what the evidence jointly suggests — it inherits the weakest epistemic status
of its components and is never stronger than its evidence.

``claim_integration``  Builds a variable–claim graph, finds connected clusters, checks pairwise
                       consistency (sign conflicts between associations/causal edges, opposite causal
                       directions, competing equations for the same target evaluated on the dataset),
                       and emits one THEORY claim per cluster with ≥2 components.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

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
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo
from usde.expressions.safe import parse_expression, to_callable
from usde.validation.metrics import r2

from ._common import source_claims

# ordering from weakest to strongest support used for "weakest link" aggregation
STRENGTH = [EpistemicStatus.PROPOSED, EpistemicStatus.OBSERVED, EpistemicStatus.STATISTICALLY_SUPPORTED,
            EpistemicStatus.MODEL_SUPPORTED, EpistemicStatus.MECHANISTICALLY_PLAUSIBLE,
            EpistemicStatus.CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS, EpistemicStatus.INDEPENDENTLY_VALIDATED,
            EpistemicStatus.REPRODUCED]
EXCLUDED = {EpistemicStatus.FALSIFIED, EpistemicStatus.SUPERSEDED, EpistemicStatus.CONTRADICTED}
SKIP_TYPES = {ClaimType.NULL_RESULT, ClaimType.HYPOTHESIS, ClaimType.EXPERIMENT_DESIGN, ClaimType.VALIDATION, ClaimType.THEORY}


def _sign(c: ScientificClaim) -> int | None:
    d = c.data or {}
    for k in ("sign", "direction_sign"):
        if isinstance(d.get(k), (int, float)) and d[k] != 0:
            return int(np.sign(d[k]))
    for k in ("rho", "r", "correlation", "effect", "coefficient", "ate"):
        v = d.get(k)
        if isinstance(v, (int, float)) and v != 0:
            return int(np.sign(v))
    return None


def _edge(c: ScientificClaim) -> tuple[str, str] | None:
    d = c.data or {}
    if c.claim_type == ClaimType.CAUSAL:
        if d.get("source") and d.get("target"):
            return str(d["source"]), str(d["target"])
        if d.get("cause") and d.get("effect"):
            return str(d["cause"]), str(d["effect"])
    return None


def _target(c: ScientificClaim) -> str | None:
    d = c.data or {}
    t = d.get("target") or d.get("lhs")
    if t:
        return str(t)
    if c.claim_type in (ClaimType.EQUATION, ClaimType.PREDICTIVE) and c.variables:
        return c.variables[0]
    return None


class TheorySynthesis(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="theory_synthesis",
        number=39,
        name="Theory Synthesis Engine",
        category="autonomous_scientific_intelligence",
        description="Integrates claims from earlier runs into candidate theories with explicit conflicts, gaps and open questions.",
        status=ModuleStatus.EXPERIMENTAL,
        modalities=["claims"],
        algorithms=[
            algo("claim_integration", "Claim integration", "Variable–claim graph clustering, consistency checks and weakest-link status.",
                 parameters={"source_run_ids": {"type": "list[str]"}, "claims": {"type": "list[ScientificClaim]"}}),
        ],
        input_schema={"configuration": "source_run_ids and/or inline claims; dataset used to adjudicate competing equations"},
        output_claim_types=[ClaimType.THEORY],
        validation_methodology="Consistency checks; competing equations adjudicated on the dataset; status = weakest component status",
        limitations=["consistency checks are pairwise and syntactic (sign / direction / predictive)",
                     "no automated derivation of components from first principles",
                     "a coherent theory can still be wrong: it is only as strong as its weakest component"],
        references=["Langley et al. (1987) Scientific Discovery: Computational Explorations of the Creative Processes"],
    )

    def _algo_claim_integration(self, request: DiscoveryRequest, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        all_claims = source_claims(request, ctx)
        if not all_claims:
            raise InputValidationError("theory synthesis needs claims (configuration.claims or source_run_ids)")
        claims = [(rid, c) for rid, c in all_claims if c.epistemic_status not in EXCLUDED and c.claim_type not in SKIP_TYPES
                  and (c.data or {}).get("selected", True) is not False]  # skip non-selected Pareto alternatives
        result.metrics["n_input_claims"] = len(all_claims)
        result.metrics["n_used_claims"] = len(claims)
        G = nx.Graph()
        by_id: dict[str, tuple[str | None, ScientificClaim]] = {}
        for rid, c in claims:
            by_id[c.id] = (rid, c)
            G.add_node(("c", c.id))
            for v in c.variables:
                G.add_edge(("c", c.id), ("v", v))
        conflicts = self._conflicts(claims, frame, result)
        dataset_vars = set(map(str, frame.columns)) if frame is not None else set()
        n_theories = 0
        for comp in nx.connected_components(G):
            cids = [n[1] for n in comp if n[0] == "c"]
            if len(cids) < 2:
                continue
            vars_ = sorted(n[1] for n in comp if n[0] == "v")
            members = [by_id[i] for i in cids]
            comp_conf = [x for x in conflicts if set(x["claims"]) & set(cids)]
            statuses = [c.epistemic_status for _, c in members if c.epistemic_status in STRENGTH]
            weakest = min(statuses, key=STRENGTH.index) if statuses else EpistemicStatus.PROPOSED
            status = EpistemicStatus.UNRESOLVED if comp_conf else weakest
            unexplained = sorted(dataset_vars - set(vars_) - {request.time_variable or ""}) if dataset_vars else []
            types = sorted({c.claim_type.value for _, c in members})
            n_theories += 1
            result.claims.append(ScientificClaim(
                statement=(f"Candidate theory over {', '.join(vars_[:8])}{'…' if len(vars_) > 8 else ''}: "
                           f"{len(members)} components ({', '.join(types)})"
                           + (f"; {len(comp_conf)} unresolved conflict(s)." if comp_conf else "; no detected conflicts.")),
                claim_type=ClaimType.THEORY, epistemic_status=status, variables=vars_,
                assumptions=sorted({a for _, c in members for a in c.assumptions})[:20],
                supporting_evidence=[Evidence(kind="component_claim", description=c.statement[:300], source_run_id=rid,
                                              statistic={"claim_id": c.id, "status": c.epistemic_status.value})
                                     for rid, c in members],
                contradictory_evidence=[Evidence(kind="conflict", description=x["description"], supports=False) for x in comp_conf],
                limitations=["status is the weakest component status (or unresolved if components conflict)",
                             *(["variables in the dataset not covered: " + ", ".join(unexplained[:10])] if unexplained else [])],
                falsification_criteria=sorted({f for _, c in members for f in c.falsification_criteria})[:20],
                alternatives=[a for _, c in members for a in c.alternatives][:10],
                data={"components": [{"claim_id": c.id, "run_id": rid, "type": c.claim_type.value, "statement": c.statement,
                                      "status": c.epistemic_status.value} for rid, c in members],
                      "conflicts": comp_conf, "open_questions": self._questions(members, comp_conf, unexplained)},
            ))
        result.metrics["conflicts"] = conflicts
        result.summary = (f"{n_theories} candidate theor{'y' if n_theories == 1 else 'ies'} from {len(claims)} claims; "
                          f"{len(conflicts)} conflict(s) detected.") if n_theories else \
            f"No connected set of ≥2 compatible claims among {len(claims)} usable claims."

    @staticmethod
    def _questions(members, conflicts, unexplained) -> list[str]:
        q = [f"Resolve: {x['description']}" for x in conflicts]
        if not any(c.claim_type in (ClaimType.CAUSAL, ClaimType.MECHANISM) for _, c in members):
            q.append("Which components are causal rather than associational? (run causal_discovery / intervention_discovery)")
        if not any(c.epistemic_status in (EpistemicStatus.INDEPENDENTLY_VALIDATED, EpistemicStatus.REPRODUCED) for _, c in members):
            q.append("No component is independently validated or reproduced yet.")
        if unexplained:
            q.append("How do " + ", ".join(unexplained[:5]) + " relate to the theory?")
        return q

    def _conflicts(self, claims, frame, result) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        assoc: dict[frozenset, list[tuple[str, int]]] = {}
        edges: dict[tuple[str, str], str] = {}
        eqs: dict[str, list[ScientificClaim]] = {}
        for _, c in claims:
            if len(c.variables) >= 2 and c.claim_type in (ClaimType.STATISTICAL_ASSOCIATION, ClaimType.CAUSAL, ClaimType.DEPENDENCY):
                s = _sign(c)
                if s is not None:
                    assoc.setdefault(frozenset(c.variables[:2]), []).append((c.id, s))
            e = _edge(c)
            if e:
                if (e[1], e[0]) in edges:
                    out.append({"kind": "direction", "claims": [c.id, edges[(e[1], e[0])]],
                                "description": f"opposite causal directions {e[0]}→{e[1]} and {e[1]}→{e[0]}"})
                edges[e] = c.id
            t = _target(c)
            if c.expression and t and c.claim_type == ClaimType.EQUATION:
                eqs.setdefault(t, []).append(c)
        for pair, signs in assoc.items():
            if len({s for _, s in signs}) > 1:
                out.append({"kind": "sign", "claims": [i for i, _ in signs],
                            "description": f"conflicting signs for the relation between {' and '.join(sorted(pair))}"})
        if frame is not None:
            for t, cs in eqs.items():
                if len(cs) < 2 or t not in frame.columns:
                    continue
                scores = {}
                for c in cs:
                    try:
                        e = parse_expression(c.expression)
                        vs = sorted(map(str, e.free_symbols))
                        if not set(vs) <= set(frame.columns):
                            continue
                        sub = frame[[*vs, t]].dropna()
                        f = to_callable(e, vs)
                        pred = np.asarray(f(*[sub[v].to_numpy(float) for v in vs]), float) * np.ones(len(sub))
                        scores[c.id] = float(r2(sub[t].to_numpy(float), pred))
                    except Exception as ex:  # noqa: BLE001
                        result.warnings.append(f"could not evaluate {c.id}: {ex}")
                if len(scores) >= 2:
                    result.metrics.setdefault("competing_equations", {})[t] = scores
                    best = max(scores.values())
                    bad = [i for i, s in scores.items() if s < best - 0.1]
                    if bad:
                        out.append({"kind": "competing_equations", "claims": list(scores),
                                    "description": f"competing equations for {t}: R² on this dataset " +
                                                   ", ".join(f"{i}={s:.3f}" for i, s in scores.items())})
        return out
