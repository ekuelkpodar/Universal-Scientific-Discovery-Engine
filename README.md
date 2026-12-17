# Universal Scientific Discovery Engine (USDE)

**Give it a dataset; it finds the equations, causes and patterns in it, and tells you plainly how much to trust each finding.**

![USDE home page: one-click examples, a three-step guide and the evidence ladder](docs/images/home.png)

USDE is a platform for automated scientific discovery. It looks for patterns, equations, differential
equations, invariants, conservation and scaling laws, causal structure, regimes and anomalies in data. It
also generates and challenges hypotheses, designs experiments, and runs simulations and pattern-oriented model
comparisons. Every claim is recorded with its evidence, assumptions, uncertainty and epistemic status.

It is built to say **"nothing found"** when nothing is there. Every module runs null-model checks, and the
benchmark suite includes negative controls that must stay negative.

## How it works

1. **Bring data.** Load a bundled demo, or upload a CSV, Parquet or JSON table.
2. **Ask a question.** Pick a method: equation discovery, symbolic regression, causal search, anomaly detection
   and 36 more.
3. **Read the verdict.** Each finding comes with a strength label (*proposed* → *observed* → *statistically
   supported* → *model supported* → *independently validated*), the checks it passed or failed, its assumptions
   and its limitations.

## A tour of the web app

The screenshots below come from a fresh install. The examples were run by clicking **Run this example** on the
home page, and every value shown was computed by that run.

**A result, explained in plain language.** The verdict panel gives the main finding, how strong it is, how many
checks it passed and failed, and what it does *not* mean. Every candidate follows below with its full evidence.

![Result page for the pendulum example: verdict panel, strength label, checks passed and against, candidate claims](docs/images/run-result.png)

**Discovery Lab.** Choose a dataset and a method. The page shows what the method expects before you run it.

![Discovery Lab with the pendulum dataset and the symbolic regression module selected](docs/images/discovery-lab.png)

**Methods.** The 40 discovery modules are grouped by scientific domain. Each one shows its status as the backend reports it; planned or
unavailable modules are labelled as such and cannot be run.

![Methods catalogue with module status legend and module cards](docs/images/methods.png)

**Knowledge graph.** Every dataset, run, claim, piece of evidence and assumption is linked, and the graph can be
exported as W3C PROV JSON-LD.

![Knowledge graph of datasets, runs, claims, evidence and assumptions](docs/images/knowledge-graph.png)

<details>
<summary>Full home page after running the four examples</summary>

![Full home page with workspace counts, recent runs, module status and system information](docs/images/home-workspace.png)

</details>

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

Then open http://localhost:3000 and click **Run this example** on any card on the home page.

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
| `docs/images/` | web app screenshots used in this README |
| `docs/MODULE_DEVELOPMENT.md` | writing a module or plugin |
| `SECURITY.md`, `CONTRIBUTING.md`, `CLAUDE.md` | security model, contribution rules, agent guide |

## Safety

USDE never executes uploaded code, never loads pickled or serialized models from uploads, parses expressions
through a whitelist, sends nothing to external LLMs or literature services unless explicitly enabled, refuses to
export restricted raw data, and never fabricates citations. Proposals for interventions or experiments are advisory
and flagged for human approval. See `SECURITY.md`.

## Licence

Apache-2.0.
