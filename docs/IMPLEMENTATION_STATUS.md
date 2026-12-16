# Implementation status and continuation state

This file is the hand-over point: what exists, what was verified, by which command, and what is left. Every number
below comes from a command run on 2026-12-16 at commit `f12bc09` plus the working-tree changes committed with this
file. They were run in a Linux container (4 vCPU, Python 3.13.18). Re-run the commands rather than trusting these
numbers after further changes.

## Verified results

| Check | Command | Result |
|---|---|---|
| Lint | `.venv/bin/ruff check src tests scripts` | clean |
| Test suite | `.venv/bin/python -m pytest -q` | **291 passed, 4 skipped** in 118 s (the 4 skips are the UNDE tests, which need `USDE_UNDE_PYTHON`) |
| UNDE integration (real UNDE 0.1.0 in its own venv) | `USDE_UNDE_PYTHON=<unde-venv>/bin/python pytest tests/integration/test_unde.py` | 4 passed (model catalog, single + ensemble SIR, β sweep across the epidemic threshold, API route) |
| Benchmark matrix | `usde benchmark run --full --seeds 0,1,2 --out benchmarks/reports/latest.json` | **210 / 210 cells pass**: 47 benchmarks, recovery rate 1.000, negative-control pass rate 1.000, 63 s |
| Health check | `usde doctor` | healthy; registry reports 34 operational, 4 experimental, 2 partial modules |
| Web app | `cd apps/web && npx tsc --noEmit && npm run lint && npm test && npm run build` | all pass (5 unit tests); production build succeeds |
| Web app against the live API | Playwright script (kept outside the repository) driving `next start` + `usde serve` | demo load, discovery runs with claims rendered, SSE progress, knowledge graph, workflow with human approval + resume, simulation, benchmarks, report + export zip, claim status change; no console errors |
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
- **Docker:** the image build and the compose profiles were not run, because no Docker daemon was available. A
  non-editable wheel install in a fresh venv was verified instead: `usde doctor` was healthy and 40 modules loaded.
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
5. Verify the Docker image and the compose profiles on a machine with Docker.
6. Add a server-side claim filter, a total count, and descriptor-level `assumptions`. These are contract changes, so
   bump the API version note and the web types together.

Branch: `claude/pensive-tesla-3e6zkn`.
