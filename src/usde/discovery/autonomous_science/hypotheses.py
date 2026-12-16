"""Module 33: Hypothesis Generation Engine.

``rule_based``  Turns earlier claims (patterns, associations, equations, ODEs, anomalies, regimes,
                scaling laws, invariants, causal edges ...) into structured, *testable* hypotheses
                with predictions, falsification criteria and an executable test (module +
                configuration). When no earlier claims are given, it screens the dataset itself
                (rank correlations with FDR control, strong nonlinearity hints) to seed hypotheses.
``llm_assisted`` Optional: asks a configured LLM provider to paraphrase/extend rule-based hypotheses
                from claim *metadata only* (never raw data, and only when USDE_ALLOW_EXTERNAL_LLM=1).
                LLM text is marked ``source=llm_assisted`` and is never evidence.

Every hypothesis has status PROPOSED: generation is not support.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from usde.core.contracts import (
    ClaimType,
    DiscoveryRequest,
    DiscoveryResult,
    EpistemicStatus,
    ExecutionContext,
    ModuleDescriptor,
    ModuleStatus,
    RunStatus,
    ScientificClaim,
)
from usde.core.module import BaseDiscoveryModule, algo, config_get
from usde.validation.metrics import benjamini_hochberg

from ._common import platform_of, source_claims


def _h(statement: str, *, observations: list[str], predictions: list[str], mechanism: str, assumptions: list[str],
       falsification: list[str], experiments: list[str], test: dict[str, Any], uncertainty: str) -> dict[str, Any]:
    return {"statement": statement, "associated_observations": observations, "predicted_outcomes": predictions,
            "proposed_mechanism": mechanism, "assumptions": assumptions, "falsification_criteria": falsification,
            "suggested_experiments": experiments, "test": test, "uncertainty": uncertainty, "source": "rule_based"}


def hypotheses_from_claim(c: ScientificClaim, run_id: str | None) -> list[dict[str, Any]]:
    obs = [x for x in (run_id, c.id) if x]
    v = c.variables
    t = c.claim_type
    out: list[dict[str, Any]] = []
    if t == ClaimType.STATISTICAL_ASSOCIATION and len(v) >= 2:
        a, b = v[0], v[1]
        out.append(_h(f"The association between {a} and {b} reflects a direct causal link or a shared cause.",
                      observations=obs, predictions=[f"conditioning on candidate common causes leaves {a}–{b} dependence",
                                                     f"an intervention on {a} shifts the distribution of {b} (if {a}→{b})"],
                      mechanism="unknown; to be specified", assumptions=["the association is not a sampling artefact"],
                      falsification=[f"{a} ⫫ {b} | Z for some measured Z (common cause)", f"intervening on {a} leaves {b} unchanged"],
                      experiments=["randomised manipulation of " + a, "collect candidate confounders"],
                      test={"module": "causal_discovery", "algorithm": "pc", "feature_variables": []}, uncertainty="association only"))
    elif t in (ClaimType.EQUATION, ClaimType.PREDICTIVE) and c.expression:
        dom = c.validity_domain
        rng = "; ".join(f"{k}∈[{lo:.3g}, {hi:.3g}]" for k, (lo, hi) in dom.items()) if dom else "the observed range"
        out.append(_h(f"The relationship {c.statement} extends beyond {rng}.", observations=obs,
                      predictions=["new observations outside the fitted range fall within the held-out error band"],
                      mechanism="a process whose functional form is " + c.expression,
                      assumptions=["conditions outside the range are otherwise unchanged"],
                      falsification=["prediction error outside the range exceeds 3× the in-range held-out error"],
                      experiments=[f"measure at values beyond {rng}"],
                      test={"module": "scientific_validation", "algorithm": "holdout_validation",
                            "configuration": {"expression": c.expression}}, uncertainty="extrapolation uncertainty is unquantified"))
    elif t == ClaimType.DIFFERENTIAL_EQUATION:
        terms = list((c.data or {}).get("terms", {}))
        inter = [x for x in terms if "*" in x and not x.startswith(("1", "-"))]
        mech = ("pairwise interaction terms " + ", ".join(inter) + " suggest coupling between state variables") if inter else \
            "self-regulation terms only"
        out.append(_h(f"The dynamics {c.statement} generalise to new initial conditions.", observations=obs,
                      predictions=["trajectories from new initial conditions follow the integrated equation"], mechanism=mech,
                      assumptions=["autonomous dynamics", "no unobserved state variables"],
                      falsification=["new trajectories deviate beyond measurement noise"],
                      experiments=["perturb the system to a new initial state and observe its relaxation"],
                      test={"module": "differential_equation_discovery", "algorithm": "sindy"}, uncertainty="identified from one trajectory"))
    elif t == ClaimType.ANOMALY:
        out.append(_h(f"The flagged observations ({c.statement[:80]}) come from a different generating process rather than measurement error.",
                      observations=obs, predictions=["anomalies co-occur with identifiable covariate conditions"],
                      mechanism="distinct regime or rare event", assumptions=["instrument behaved normally"],
                      falsification=["anomalies vanish after re-measurement", "anomalies are uniformly scattered in time/covariates"],
                      experiments=["re-measure flagged samples", "audit instrument logs"],
                      test={"module": "regime_discovery"}, uncertainty="anomaly scores are relative"))
    elif t in (ClaimType.PATTERN, ClaimType.REGIME, ClaimType.STRUCTURE, ClaimType.LATENT_STRUCTURE):
        out.append(_h(f"The discovered structure ({c.statement[:100]}) corresponds to distinct underlying mechanisms or states.",
                      observations=obs, predictions=["the groups/states differ in an independent variable not used for discovery"],
                      mechanism="heterogeneous generative regimes", assumptions=["structure is not an artefact of scaling or algorithm choice"],
                      falsification=["structure disappears under resampling or alternative algorithms", "no external variable differs between groups"],
                      experiments=["measure an independent covariate per group"], test={"module": "statistical_discovery"},
                      uncertainty="exploratory structure"))
    elif t == ClaimType.SCALING:
        out.append(_h(f"The scaling relation ({c.statement[:100]}) holds over a wider range of scales.", observations=obs,
                      predictions=["the exponent is stable when the range of the covariate is extended"],
                      mechanism="scale-invariant (e.g. multiplicative or network) process", assumptions=["no finite-size cut-off in range"],
                      falsification=["exponent drifts with scale", "alternative distribution fits better on extended data"],
                      experiments=["collect data at larger and smaller scales"], test={"module": "scaling_law_discovery"},
                      uncertainty="exponent CI from limited range"))
    elif t in (ClaimType.INVARIANT, ClaimType.CONSERVATION):
        out.append(_h(f"The quantity in '{c.statement[:100]}' is conserved by the underlying mechanism, not by coincidence.",
                      observations=obs, predictions=["the quantity stays constant in new trajectories and under perturbations that respect the mechanism"],
                      mechanism="a symmetry or balance law", assumptions=["closed system over the observation window"],
                      falsification=["drift of the quantity beyond measurement noise in new experiments"],
                      experiments=["observe from different initial states", "add/remove material at known rate (source test)"],
                      test={"module": "conservation_law_discovery"}, uncertainty="conservation tested on observed trajectories only"))
    elif t == ClaimType.CAUSAL and len(v) >= 2:
        out.append(_h(f"Manipulating {v[0]} changes {v[1]}.", observations=obs,
                      predictions=[f"randomised changes of {v[0]} produce changes of {v[1]} of the estimated sign"],
                      mechanism="direct causal influence (under the stated assumptions)", assumptions=list(c.assumptions),
                      falsification=[f"randomised intervention on {v[0]} has no effect on {v[1]}"],
                      experiments=[f"randomised controlled manipulation of {v[0]}"],
                      test={"module": "counterfactual_inference"}, uncertainty="observational causal discovery"))
    return out


class HypothesisGeneration(BaseDiscoveryModule):
    descriptor = ModuleDescriptor(
        id="hypothesis_generation",
        number=33,
        name="Hypothesis Generation Engine",
        category="autonomous_scientific_intelligence",
        description="Generates structured, falsifiable hypotheses (predictions, mechanisms, falsification criteria, executable tests) from discovered claims or from a dataset screen.",
        status=ModuleStatus.OPERATIONAL,
        modalities=["any"],
        algorithms=[
            algo("rule_based", "Rule-based hypothesis generation", "Deterministic templates per claim type + dataset screen.",
                 parameters={"source_run_ids": {"type": "list[str]"}, "claims": {"type": "list"}, "max_hypotheses": {"type": "int", "default": 20}}),
            algo("llm_assisted", "LLM-assisted (optional)", "Rule-based output paraphrased/extended by a configured LLM provider; metadata only.",
                 ModuleStatus.EXPERIMENTAL, limitations=["disabled unless USDE_ALLOW_EXTERNAL_LLM=1 and a provider key is set",
                                                         "LLM output is never treated as evidence"]),
        ],
        output_claim_types=[ClaimType.HYPOTHESIS],
        validation_methodology="hypotheses are tested by executing their attached test (module + configuration) on new or held-out data",
        limitations=["templates cover common claim types only; creative hypotheses need human input",
                     "the dataset screen is exploratory and FDR-controlled but not causal"],
        references=["Popper (1959) The Logic of Scientific Discovery", "Platt (1964) Science 146:347 (strong inference)"],
    )

    def validate_input(self, request: DiscoveryRequest, frame) -> None:
        if frame is None:
            super().validate_input(request, frame)

    def _screen(self, frame, ctx) -> list[dict[str, Any]]:
        num = frame.select_dtypes("number").dropna()
        cols = list(num.columns)[:30]
        if len(num) < 10 or len(cols) < 2:
            return []
        pairs, ps, rhos = [], [], []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if np.ptp(num[cols[i]]) == 0 or np.ptp(num[cols[j]]) == 0:
                    continue
                rho, p = stats.spearmanr(num[cols[i]], num[cols[j]])
                pairs.append((cols[i], cols[j]))
                ps.append(p)
                rhos.append(rho)
        if not ps:
            return []
        rej, padj = benjamini_hochberg(ps, 0.05)
        out = []
        for (a, b), r_, rj, pa in sorted(zip(pairs, rhos, rej, padj, strict=True), key=lambda z: -abs(z[1])):
            if not rj:
                continue
            c = ScientificClaim(statement=f"{a} and {b} are monotonically associated (Spearman ρ={r_:.2f}, FDR-adjusted p={pa:.2g})",
                                claim_type=ClaimType.STATISTICAL_ASSOCIATION, variables=[a, b], assumptions=["i.i.d. rows"])
            out += hypotheses_from_claim(c, None)
        return out

    def _algo_rule_based(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        pairs = source_claims(request, ctx)
        hyps: list[dict[str, Any]] = []
        for rid, c in pairs:
            if c.claim_type in (ClaimType.NULL_RESULT, ClaimType.HYPOTHESIS, ClaimType.VALIDATION):
                continue
            if c.epistemic_status in (EpistemicStatus.FALSIFIED, EpistemicStatus.CONTRADICTED):
                continue
            hyps += hypotheses_from_claim(c, rid)
        if not pairs:
            hyps += self._screen(frame, ctx)
            result.metrics["mode"] = "dataset_screen"
        else:
            result.metrics["mode"] = "from_claims"
        seen, uniq = set(), []
        for h in hyps:
            if h["statement"] not in seen:
                seen.add(h["statement"])
                uniq.append(h)
        uniq = uniq[: config_get(request, "max_hypotheses", 20, lo=1, hi=200)]
        self._emit(request, ctx, result, uniq)

    def _emit(self, request, ctx, result, hyps: list[dict[str, Any]]) -> None:
        p = platform_of(ctx)
        stored = []
        for h in hyps:
            test = dict(h.get("test", {}))
            test.setdefault("dataset_id", request.dataset_id)
            h["test"] = test
            if p is not None:
                from usde.knowledge.hypotheses import Hypothesis, HypothesisStore

                obj = HypothesisStore(p.db).create(Hypothesis(project_id=request.research_project_id, **h))
                h["id"] = obj.id
                stored.append(obj.id)
            result.claims.append(ScientificClaim(
                statement=h["statement"], claim_type=ClaimType.HYPOTHESIS, epistemic_status=EpistemicStatus.PROPOSED,
                assumptions=h["assumptions"] or ["see hypothesis record"], falsification_criteria=h["falsification_criteria"],
                limitations=["a generated hypothesis has no evidential weight until tested"], data=h,
            ))
        result.metrics.update(n_hypotheses=len(hyps), stored_hypothesis_ids=stored)
        if not hyps:
            result.status = RunStatus.INCONCLUSIVE
            result.summary = "No testable hypothesis could be derived (no usable claims and no FDR-significant associations)."
        else:
            result.summary = f"Generated {len(hyps)} testable hypotheses (status: proposed)."

    def _algo_llm_assisted(self, request, frame, ctx: ExecutionContext, result: DiscoveryResult) -> None:
        from usde.integrations.llm.providers import get_provider

        self._algo_rule_based(request, frame, ctx, result)
        provider = get_provider()
        if provider is None:
            result.warnings.append("no LLM provider enabled (USDE_ALLOW_EXTERNAL_LLM=1 and an API key are required); rule-based output only")
            return
        statements = [c.statement for c in result.claims if c.claim_type == ClaimType.HYPOTHESIS][:15]
        prompt = ("You assist scientists. Given these machine-generated candidate hypotheses (metadata only), propose up to 5 "
                  "alternative or competing hypotheses, each with one falsification criterion. Output lines 'H: ... | F: ...'.\n\n"
                  + "\n".join(f"- {s}" for s in statements))
        text = provider.complete(prompt, max_tokens=800)
        extra = []
        for line in text.splitlines():
            if line.strip().startswith("H:") and "| F:" in line:
                hs, fs = line.split("| F:", 1)
                extra.append({"statement": hs.replace("H:", "", 1).strip(), "falsification_criteria": [fs.strip()],
                              "associated_observations": [], "predicted_outcomes": [], "proposed_mechanism": "",
                              "assumptions": ["LLM-suggested; requires expert review"], "suggested_experiments": [],
                              "test": {}, "uncertainty": "unassessed", "source": "llm_assisted"})
        self._emit(request, ctx, result, extra)
        result.metrics["llm_provider"] = provider.name
