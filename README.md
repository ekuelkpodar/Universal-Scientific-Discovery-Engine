# Universal Scientific Discovery Engine (USDE)

A computational platform for automated scientific discovery: it finds patterns, equations, differential
equations, invariants, conservation and scaling laws, causal structure, regimes and anomalies in data, generates
and challenges hypotheses, designs experiments, runs simulations and pattern-oriented model comparisons, and
records every claim with its evidence, assumptions, uncertainty and epistemic status.

It is built to say **"nothing found"** when nothing is there: every module runs null-model checks, and the
benchmark suite includes negative controls that must stay negative.

## Status at a glance

- 40 discovery modules on one plugin contract; live status per module in `docs/CAPABILITY_MATRIX.md`
  (generated from the registry; the CLI shows it with `usde modules list`).
- HTTP API (`/api/v1`), Python SDK and CLI over one execution path; Next.js web app in `apps/web`.
- 32 simulators, pattern-oriented modelling, workflows with human-approval nodes, knowledge graph with W3C PROV export,
  research-package export.
- Benchmark suite with ground truth kept away from the modules; latest results in `docs/IMPLEMENTATION_STATUS.md`.
- Optional integrations, all off by default: UNDE network dynamics engine (verified against UNDE 0.1.0), literature
  connectors, Anthropic LLM wording, foundation-model adapters (planned).

## Quick start

```bash
make setup                     # .venv with the core platform + API + I/O + dev tools
.venv/bin/usde doctor          # environment and capability check
.venv/bin/usde modules list    # honest module status
.venv/bin/usde discover --demo free_fall -m symbolic_regression -y height -x t
.venv/bin/usde discover --demo logistic_growth -m differential_equation_discovery --time t
.venv/bin/usde benchmark run --seeds 0
make serve                     # API on http://localhost:8000 (docs at /docs)
make web                       # web app on http://localhost:3000
```

Python SDK:

```python
from usde.sdk import DiscoveryEngine

eng = DiscoveryEngine()                       # local; DiscoveryEngine(url=..., token=...) for a server
ds = eng.datasets.demo("logistic_growth")     # or eng.datasets.load("data.csv", time_column="t")
r = eng.discover(ds, "differential_equation_discovery", target="N", time="t")
print(r.explain())                            # claims with status, evidence, assumptions, limitations

wf = (eng.workflow("sr_then_hypotheses").on(ds)
      .add("symbolic_regression", id="eq", target="N", features=["t"])
      .then("hypothesis_generation", id="hg", uses=["eq"])
      .report())
print(wf.run()["status"])
```

Docker: `cp .env.example .env && docker compose --profile core up --build` (profiles: `core`, `scientific`,
`knowledge-graph`, `gpu`, `observability`).

## Documentation

| | |
|---|---|
| `docs/ARCHITECTURE.md` | packages, execution path, storage, limits |
| `docs/MODULE_CATALOG.md` | every module and algorithm with status, claim types, validation, limitations (generated) |
| `docs/CAPABILITY_MATRIX.md` | status matrix (generated) |
| `docs/SCIENTIFIC_VALIDATION.md` | how recovery and false-discovery control are tested |
| `docs/BENCHMARKS.md`, `docs/SIMULATION_MODELS.md` | catalogues (generated) |
| `docs/INTEGRATION_CONTRACTS.md` | UNDE, literature, LLM, foundation models, plugins |
| `docs/IMPLEMENTATION_STATUS.md` | what works, with execution evidence; continuation state |
| `docs/IMPLEMENTATION_ROADMAP.md` | what is next |
| `docs/DECISIONS.md` | architecture decisions |
| `docs/MODULE_DEVELOPMENT.md` | writing a module or plugin |
| `SECURITY.md`, `CONTRIBUTING.md`, `CLAUDE.md` | security model, contribution rules, agent guide |

## Safety

USDE never executes uploaded code, never loads pickled or serialized models from uploads, parses expressions
through a whitelist, sends nothing to external LLMs or literature services unless explicitly enabled, refuses to
export restricted raw data, and never fabricates citations. Proposals for interventions or experiments are advisory
and flagged for human approval. See `SECURITY.md`.

## Licence

Apache-2.0.
