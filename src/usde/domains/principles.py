"""Scientific principles registry.

Each principle states a constraint that discovered claims should respect. Where a principle can
be checked automatically from a claim (and the dataset's units), ``check`` returns
``{"applicable": bool, "satisfied": bool | None, "reason": str}``; ``satisfied=None`` means it
could not be decided. A failed check is a *flag for review*, not an automatic falsification:
principles have domains of validity too.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from usde.core.contracts import ClaimType, InputValidationError, ScientificClaim


@dataclass
class Principle:
    id: str
    name: str
    statement: str
    domains: list[str]
    claim_types: list[ClaimType] = field(default_factory=list)
    check: Callable[[ScientificClaim, dict[str, Any]], dict[str, Any]] | None = None
    references: list[str] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "statement": self.statement, "domains": self.domains,
                "claim_types": [c.value for c in self.claim_types], "automatically_checkable": self.check is not None,
                "references": self.references}


def _na(reason: str) -> dict[str, Any]:
    return {"applicable": False, "satisfied": None, "reason": reason}


def _dimensional(claim: ScientificClaim, ctx: dict[str, Any]) -> dict[str, Any]:
    from usde.expressions.dimensions import check_dimensions
    from usde.expressions.safe import parse_expression

    units: dict[str, str] = ctx.get("units") or {}
    if not claim.expression or not units:
        return _na("needs an expression and declared units")
    target = (claim.data or {}).get("target") or (claim.variables[0] if claim.variables else None)
    try:
        expr = parse_expression(claim.expression)
    except Exception as exc:  # noqa: BLE001
        return _na(f"expression not parseable: {exc}")
    res = check_dimensions(expr, units, units.get(target) if target else None)
    return {"applicable": True, "satisfied": res["consistent"], "reason": str(res["reason"])}


def _nonneg_state(claim: ScientificClaim, ctx: dict[str, Any]) -> dict[str, Any]:
    """For dx/dt = f(x, ...): at x = 0 the derivative must not be negative, otherwise x can cross zero."""
    from usde.expressions.safe import parse_expression

    if claim.claim_type != ClaimType.DIFFERENTIAL_EQUATION or not claim.expression:
        return _na("applies to differential-equation claims")
    state = (claim.data or {}).get("equation_for") or (claim.data or {}).get("state") or (claim.data or {}).get("lhs") or (claim.variables[0] if claim.variables else None)
    nonneg = set(ctx.get("nonnegative") or [])
    if not state or (nonneg and state not in nonneg):
        return _na("state variable not declared non-negative")
    try:
        expr = parse_expression(claim.expression)
    except Exception as exc:  # noqa: BLE001
        return _na(f"expression not parseable: {exc}")
    means: dict[str, float] = ctx.get("means") or {}
    subs = {s: (0.0 if str(s) == state else means.get(str(s), 1.0)) for s in expr.free_symbols}
    try:
        v = float(expr.subs(subs))
    except (TypeError, ValueError):
        return _na("could not evaluate at the boundary")
    if not np.isfinite(v):
        return _na("non-finite at the boundary")
    ok = v >= -1e-9
    return {"applicable": True, "satisfied": ok,
            "reason": f"d{state}/dt at {state}=0 is {v:.4g}" + ("" if ok else " (< 0: the state can become negative)")}


def _causality(claim: ScientificClaim, ctx: dict[str, Any]) -> dict[str, Any]:
    lag = (claim.data or {}).get("lag")
    if claim.claim_type not in (ClaimType.CAUSAL, ClaimType.PROPAGATION, ClaimType.DEPENDENCY) or lag is None:
        return _na("needs a lagged causal/propagation claim")
    ok = float(lag) >= 0
    return {"applicable": True, "satisfied": ok, "reason": f"lag {lag} " + ("≥ 0" if ok else "< 0: effect precedes cause")}


PRINCIPLES: dict[str, Principle] = {p.id: p for p in [
    Principle("dimensional_homogeneity", "Dimensional homogeneity",
              "Every additive term of a physical equation has the same dimensions; arguments of exp/log/sin are dimensionless.",
              ["physics", "chemistry", "engineering", "general"], [ClaimType.EQUATION, ClaimType.DIFFERENTIAL_EQUATION, ClaimType.SCALING],
              _dimensional, ["Buckingham (1914) Phys. Rev. 4:345"]),
    Principle("positivity_of_populations", "Non-negativity of populations",
              "Population sizes, counts and densities cannot become negative.", ["ecology", "epidemiology", "biology"],
              [ClaimType.DIFFERENTIAL_EQUATION, ClaimType.DYNAMICAL], _nonneg_state),
    Principle("positivity_of_absolute_quantities", "Non-negativity of absolute quantities",
              "Mass, absolute temperature, energy density and lengths are non-negative.", ["physics", "chemistry"],
              [ClaimType.DIFFERENTIAL_EQUATION], _nonneg_state),
    Principle("causality", "Temporal causality", "Causes precede their effects.", ["general", "physics", "economics", "epidemiology"],
              [ClaimType.CAUSAL, ClaimType.PROPAGATION, ClaimType.DEPENDENCY], _causality),
    Principle("energy_conservation_closed", "Energy conservation (closed systems)",
              "The total energy of an isolated system is constant.", ["physics"], [ClaimType.CONSERVATION, ClaimType.INVARIANT]),
    Principle("momentum_conservation_closed", "Momentum conservation (closed systems)",
              "Total momentum of a system without external forces is constant.", ["physics"], [ClaimType.CONSERVATION]),
    Principle("mass_balance", "Mass balance", "Change of stock = inflow − outflow + production − consumption.",
              ["ecology", "chemistry", "engineering"], [ClaimType.DIFFERENTIAL_EQUATION, ClaimType.CONSERVATION]),
    Principle("population_conservation_closed", "Closed-population conservation",
              "In closed compartmental models the compartments sum to a constant population.", ["epidemiology"],
              [ClaimType.CONSERVATION, ClaimType.INVARIANT]),
    Principle("finite_carrying_capacity", "Finite resources", "Unbounded exponential growth cannot persist indefinitely.",
              ["ecology"], [ClaimType.DIFFERENTIAL_EQUATION, ClaimType.SCALING]),
    Principle("degree_sum", "Handshake lemma", "In an undirected graph the degrees sum to twice the number of edges.",
              ["network_science"], [ClaimType.NETWORK]),
    Principle("accounting_identities", "Accounting identities", "Stocks and flows must balance (e.g. saving = investment in a closed economy).",
              ["economics"], [ClaimType.EQUATION]),
]}


def list_principles(domain: str | None = None) -> list[dict[str, Any]]:
    return [p.describe() for p in PRINCIPLES.values() if domain is None or domain in p.domains]


def check_claim(claim: ScientificClaim, principle_ids: list[str] | None = None, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    ids = principle_ids or list(PRINCIPLES)
    unknown = [i for i in ids if i not in PRINCIPLES]
    if unknown:
        raise InputValidationError(f"unknown principles {unknown}")
    out = []
    for i in ids:
        p = PRINCIPLES[i]
        if p.claim_types and claim.claim_type not in p.claim_types:
            continue
        res = p.check(claim, context or {}) if p.check else _na("no automatic check; review manually")
        out.append({"principle": i, **res})
    return out
