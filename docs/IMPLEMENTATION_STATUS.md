# Implementation status and continuation state

This file is the hand-over point: what exists, what was verified, by which command, and what is left. Every number
below comes from a command run on 2026-12-16 at commit `f12bc09` plus the working-tree changes committed with this
file. They were run in a Linux container (4 vCPU, Python 3.13.18). Re-run the commands rather than trusting these
numbers after further changes.

## Verified results

| Check | Command | Result |
|---|---|---|
| Lint | `.venv/bin/ruff check src tests scripts` | clean |
| Test suite | `.venv/bin/python -m pytest -q` | **294 passed, 4 skipped** in 117 s (the 4 skips are the UNDE tests, which need `USDE_UNDE_PYTHON`) |
| UNDE integration (real UNDE 0.1.0 in its own venv) | `USDE_UNDE_PYTHON=<unde-venv>/bin/python pytest tests/integration/test_unde.py` | 4 passed (model catalog, single + ensemble SIR, β sweep across the epidemic threshold, API route) |
| Benchmark matrix | `usde benchmark run --full --seeds 0,1,2 --out benchmarks/reports/latest.json` | **210 / 210 cells pass**: 47 benchmarks, recovery rate 1.000, negative-control pass rate 1.000, 63 s |
| Health check | `usde doctor` | healthy; registry reports 34 operational, 4 experimental, 2 partial modules |
| Web app | `cd apps/web && npx tsc --noEmit && npm run lint && npm test && npm run build` | all pass (5 unit tests); production build succeeds |
| Web app against the live API | Playwright script (kept outside the repository) driving `next start` + `usde serve` | demo load, discovery runs with claims rendered, SSE progress, knowledge graph, workflow with human approval + resume, simulation, benchmarks, report + export zip, claim status change; no console errors |
| Docker: API image | `docker build -t usde-api .`, then `docker run` | builds in 51 s (1.09 GB); healthcheck `healthy`; runs as uid 10001; `usde doctor` healthy; a discovery run through the API recovers the logistic law |
| Docker: web image | `docker build -t usde-web apps/web`, then `docker run` | builds in 28 s (331 MB); healthcheck `healthy`; runs as non-root; on the compose ports, a headless browser loads live API data with no console errors |
| Docker: other API images | builds with `USDE_EXTRAS` for the `scientific` and `knowledge-graph` profiles | both build; the scientific image has `pysindy` and `ripser`; the knowledge-graph image runs against PostgreSQL 16 (tables created, runs, claims and knowledge-graph edges stored) |
| Compose | `docker compose --profile <p> config -q` for all five profiles | all valid |
| Docs generation | `python scripts/gen_docs.py` | regenerates MODULE_CATALOG, CAPABILITY_MATRIX, SIMULATION_MODELS, BENCHMARKS |

An earlier run of this matrix failed one cell: `topology_three_components` at noise 0.05, seed 0, which reported 2
components instead of 3. This failed CI on PR #1. The detector was fixed rather than the gate relaxed (see
DECISIONS D16). Over seeds 0–39 the topology benchmarks now pass 80/80 recovery cells, and the Gaussian negative
control gives 1 false split in 40, within the test's 5% level.

The per-cell report is `benchmarks/reports/latest.json` (environment and source revision are recorded in it), and its
rendering is `docs/BENCHMARKS.md`.

## What exists

- **Core:**
  - Pydantic contracts (`core/contracts.py`), the module plugin base class, and the lazy registry;
  - the content-addressed dataset store with row/column limits;
  - SQLAlchemy persistence (documents, edges, audit), the knowledge graph with PROV relations, and the hypothesis store;
  - the job manager (thread pool, idempotency, cancellation, progress);
  - the safe expression parser and dimensional analysis.
- **40 discovery modules** on one contract. The status of each comes from the registry; see `docs/MODULE_CATALOG.md`
  and `docs/CAPABILITY_MATRIX.md`.
  - `partial`: system identification (21) and automated model discovery (34).
  - `experimental`: symmetry (14), cross-domain (38), theory synthesis (39) and autonomous reasoning (40).
- **Simulation:** 32 local simulation models (`docs/SIMULATION_MODELS.md`), plus pattern-oriented modelling experiments
  and simulation-based inference (ABC, plus a coverage check).
- **UNDE adapter:** the subprocess bridge (recommended, separate venv) and an HTTP transport; the local fallback is
  used when UNDE is not configured. Contract: `docs/INTEGRATION_CONTRACTS.md`.
- **Front doors**, all calling `usde.platform.Platform`:
  - HTTP API `/api/v1`: bearer-token auth, RBAC, rate limiting, idempotency keys, structured errors, SSE progress;
  - Python SDK (`DiscoveryEngine`, `WorkflowBuilder`);
  - CLI (`usde doctor | modules | datasets | discover | benchmark | workflow | integration | serve`);
  - workflow engine (DAG, YAML/JSON, human-approval gates, resume);
  - the research director agent.
- **Web app** (`apps/web`, Next.js 16 / React 19 / Tailwind 4): dashboard, datasets, discovery, modules, runs, claims,
  hypotheses, knowledge graph, workflows, simulation, benchmarks, integrations, reports, settings. Every number shown
  comes from the API.
- **Benchmarks:** 47 benchmarks including 13 negative controls. Ground truth is passed only to scorers.
- **Infrastructure:**
  - Makefile, Dockerfile, docker-compose profiles, and CI for Python 3.11–3.13 plus the web app;
  - SECURITY.md, CONTRIBUTING.md and CLAUDE.md.

## Web app usability pass

- Home page rebuilt around first use: plain-language hero, a three-step guide, four one-click guided examples
  (`apps/web/src/lib/examples.ts`) and the evidence ladder. Example cards state only the question and the method;
  each click loads a bundled demo and runs the module through the normal API (`POST /modules/{id}/run?wait=true`).
- Run pages open with a verdict panel (`Verdict.tsx`): main claim, strength label with its meaning, counts of
  supporting and contradicting evidence, and a "what this does not mean" note. Failed and claim-less runs get
  their own panels. Metrics, run record and raw JSON are collapsed below.
- Sidebar grouped into Start / Discover / Results / Advanced / System with icons; "Modules" is labelled "Methods".
- Checked with `npx tsc --noEmit`, `npm run lint`, `npm test` and `npm run build`. Screenshots in `docs/images/`
  were taken with Playwright against `usde serve` and `next start`, using a fresh data directory; all four
  examples ran and succeeded.
- Known issue seen while choosing examples: `dynamical_systems_discovery` on the `lorenz` demo calls x(t)
  "periodic", although the Lorenz system is chaotic. This is likely a short-window effect; it has not been fixed
  and is not used as an example.

## Found and fixed while verifying the Docker images

- **Knowledge-graph recording failed on PostgreSQL.** Assumption node ids were `"assumption:" + text[:80]` (up to 91
  characters) in 64-character columns.
  - SQLite ignores declared lengths, so tests passed. PostgreSQL rejected the insert, which aborted recording of a
    claim's edges, while the run still reported success.
  - Fix: assumption ids are now a 16-hex hash of the normalised text, with the text kept on the edge and used as the
    node label. Edge endpoints are 255 characters (they can be dataset column names), and over-long endpoints raise
    an input error.
  - `tests/integration/test_persistence_lengths.py` checks every stored value against its declared column length, so
    the bug is caught on SQLite. It reports `kg_edges.target 89 > 64` on the old code.
- **`docker compose --profile core up` failed on a fresh checkout.** The knowledge-graph services used `:?`-required
  password variables, and compose checks every service whatever the profile. The passwords now default to empty; both
  database images refuse to start with an empty password, which was checked, so that profile still fails closed.
- **The web app's API URL was set at runtime in compose,** but Next.js inlines it at build time. It is now a build
  argument.
- **There was no root `.dockerignore`,** so the build context included `.venv`, `node_modules` and any local `.env`.
  One was added, and `apps/web/.dockerignore` now also excludes `.env`.

## Fixed in the last iteration

The web-app work surfaced several backend defects, which were fixed and are covered by tests in
`tests/integration/test_api.py` and `tests/scientific/test_network_edge_list.py`:

1. Resuming a workflow after approval left the downstream nodes "skipped". Resume now re-evaluates gates, the nodes
   skipped behind them, and failed nodes.
2. An asynchronous resume overwrote the run document and lost its approvals. The queued document now keeps its state.
3. Approval did not continue the run. `POST /workflow-runs/{id}/approve` accepts `resume: true`, and refuses nodes
   that are not awaiting approval (422).
4. List endpoints gave no way to know whether more items existed. They now return `has_more` and `next_offset`.
5. Failed runs had an empty `message`. It now carries the error.
6. Report documents exposed an absolute server path. The path is now relative to the data directory.
7. Timestamps read back from SQLite lost their UTC offset. A `UTCDateTime` column type fixes this.
8. `network_discovery` on an edge list correlated node-id columns and reported a "supported" claim.
   - With no algorithm named, it now runs link prediction.
   - An explicitly named association algorithm is refused.
9. The `scale_free_network` demo now matches its description (n=500, m=2).
10. DFA, Haar-wavelet and Hurst scaling claims used 19 shuffled surrogates. They now use 99 and require |z| > 3
    against the null as well as CI separation. Before the change `neg_dfa_white` produced a false positive in
    1 of 10 seeds; after it, `dfa_brownian` and `neg_dfa_white` pass 40/40 cells over seeds 0–19.

API changes are recorded as version 0.1.1 in `docs/INTEGRATION_CONTRACTS.md`, and `apps/web/src/lib/types.ts` was
updated to match.

## Known limitations (honest status)

- **Topological component counting is a 5%-level test, not a zero-error one.** In the grid of 102 configurations
  (`python scripts/validation_topology_grid.py`) it gets 3 wrong, against 20 for D15 and 54 for the original.
  All three are false splits of single-cluster clouds (about 6% of 48). The elliptical reference keeps each
  cluster's tail weight but not its skewness or curvature, so strongly skewed single clusters are the most likely
  to be split.
- **Largest Lyapunov exponent overshoots on Lorenz:** estimates of 1.3–1.4 against the true 0.906. Chaos is detected
  correctly and the AR(1) negative control passes, but the magnitude is not reliable.
- **Ising critical temperature** estimates carry finite-size bias.
- **Simulation-based inference:** ABC is approximate. Coverage was checked on 3 synthetic datasets only. Neural SBI is
  `unavailable` unless its optional extra is installed, and it has not been run here.
- **The default environment lacks the optional packages:** PySR, PySINDy, PyMC, causal-learn, ripser and anthropic.
  Algorithms that need them report `unavailable`, and the built-in baselines are used instead.
- **Docker verification caveats:**
  - This sandbox intercepts TLS, so `pip` and `npm` inside builds need its CA. The builds substituted local base
    images that trust that CA, via `docker build --build-context python:3.12-slim=docker-image://…` (and the same for
    `node:22-alpine`). The repository's Dockerfiles were used unmodified, but the images built here carry that extra
    CA and are not the ones to ship.
  - `node:22-alpine` and the database images came from `mirror.gcr.io`, because Docker Hub rate-limited anonymous
    pulls.
  - `docker compose up` itself was not run: compose would build without the CA substitution. The services were
    started individually with the same images, ports and environment instead.
  - The `gpu` and `observability` profiles were checked only with `docker compose config`.
- **Existing PostgreSQL databases are not migrated.** Schema changes (for example the knowledge-graph edge endpoints
  widened to 255 characters) apply to new databases only; there is no migration tool yet.
- **Jobs and storage:** the queue is in-process (thread pool), and workflows resume through a background thread.
  There is no external broker yet, and in-flight jobs are lost on restart.
- **Not yet built:** a Prometheus `/metrics` endpoint (the compose `observability` profile is scaffolding only), and
  dark mode in the web app.
- **API rough edges:**
  - `count` is the page size, not a total;
  - claims have no server-side status filter;
  - module descriptors expose `limitations` but no separate `assumptions` field (claims do carry assumptions);
  - a few algorithm parameter defaults are prose, such as `"auto (…)"` or `"observed range"`. The web app treats
    them as placeholders.
- **Literature connectors and the LLM provider are off by default** and need explicit opt-in flags. No citation, DOI
  or result is ever generated without a source.

## Continuation state / next steps

1. Install the optional extras in a separate environment (`pip install -e '.[symbolic,dynamics,bayes,causal,topology]'`)
   and re-run the benchmark matrix to compare with the reference packages.
2. Topology: the reference keeps tail weight but not skewness or curvature. A skew-aware reference would cut
   the remaining false splits. Track it with `scripts/validation_topology_grid.py` and do not loosen the
   negative control.
3. Lyapunov estimator: add a Rosenstein fit-window selector with a held-out check against known systems.
4. Add the `/metrics` endpoint and a persistent job queue (e.g. a database-backed queue) for multi-process
   deployments.
5. Run `docker compose --profile core up --build` on a machine without TLS interception, and add an image build
   to CI. Add schema migrations (e.g. Alembic) before the first PostgreSQL deployment holds data that must be kept.
6. Add a server-side claim filter, a total count, and descriptor-level `assumptions`. These are contract changes, so
   bump the API version note and the web types together.

Branch: `claude/pensive-tesla-3e6zkn`.
