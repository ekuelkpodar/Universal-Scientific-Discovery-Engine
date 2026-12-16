# Architecture

USDE is a **modular monolith**: one Python package (`src/usde`) with strict internal boundaries, one
execution path shared by the HTTP API, the Python SDK and the CLI, and a separate Next.js web client
(`apps/web`). Heavy scientific backends are optional extras discovered at runtime; nothing beyond the core
scientific Python stack is required to run the platform.

```
 apps/web (Next.js) ──HTTP──┐
 Python SDK (remote) ──HTTP─┤
                            ▼
                    usde.api.app  (FastAPI, /api/v1: auth, RBAC, rate limit, idempotency, errors, SSE)
 Python SDK (local) ──┐     │
 usde CLI ────────────┼─────┴──► usde.platform.Platform   ◄── the single execution path
 workflows / agents ──┘                 │
        ┌───────────────┬───────────────┼────────────────┬─────────────────┬─────────────────┐
        ▼               ▼               ▼                ▼                 ▼                 ▼
  data.store      registry.modules  workers.jobs   knowledge.graph   reports.report   integrations.*
  (immutable,     (40 modules,      (thread pool,  (claims, PROV,    (reports,        (UNDE, LLM,
   hashed)         lazy, plugins)    cancel, idem.) status history)   RO-Crate export)  literature, FMs)
        │               │
        ▼               ▼
  persistence.db   discovery.* modules ── core.module.BaseDiscoveryModule (contract)
  (SQLAlchemy:          │
   SQLite/Postgres)     ├── expressions (safe AST → SymPy, dimensions)
                        ├── inference, validation, uncertainty (shared numerics)
                        ├── simulation (32 models) + pattern_oriented_modeling
                        └── domains (profiles, principles)
```

## Packages

| package | responsibility |
|---|---|
| `core` | Pydantic contracts (`DiscoveryRequest`, `DiscoveryResult`, `ScientificClaim`, `Evidence`, `UncertaintyEstimate`, enums), `BaseDiscoveryModule`, `ExecutionContext`, provenance, settings, structured errors |
| `data` | ingestion (CSV/TSV/JSON/Parquet/Excel/GraphML/GEXF; refuses pickle, NumPy, Torch and executable formats by name *and* magic bytes), profiling, units, content-addressed immutable dataset store, demo datasets |
| `persistence` | SQLAlchemy models: runs, versioned documents with history, graph edges, audit log, projects, datasets |
| `registry` | catalogue of the 40 modules (numbers, ids, categories), lazy loading, `usde.modules` entry-point plugins, honest status calculation (planned / unavailable when required packages are missing) |
| `discovery` | the modules, grouped as `patterns`, `mathematics`, `causality`, `complex_systems`, `autonomous_science` |
| `expressions` | safe expression parser (Python AST whitelist → SymPy, never `eval`/`sympify` of user text), complexity, dimensional analysis |
| `inference`, `validation`, `uncertainty` | numerical differentiation, metrics, splits (random / blocked / extrapolation), bootstrap |
| `simulation` | 32 simulators (mathematical, ODE, PDE, stochastic, network) with typed parameter descriptors |
| `pattern_oriented_modeling` | POM experiments: pattern extractors, distances, calibration with independent validation patterns |
| `knowledge` | knowledge graph over persisted documents and edges, claim status transitions with history, W3C PROV JSON-LD export, hypothesis registry |
| `workers` | `JobManager`: bounded thread pool, idempotency keys, cooperative cancellation, progress events |
| `workflows` | DAG specs (YAML/JSON), templates, conditions, optional nodes, human-approval nodes, bounded iteration, resume |
| `reports` | Markdown reports, research-package export (manifest, configuration, claims, evidence, notebook, RO-Crate metadata, environment lock) |
| `security` | bearer-token auth with roles (viewer < researcher < admin), rate limiter, outbound URL guard (SSRF) |
| `integrations` | UNDE adapter (subprocess / in-process / HTTP transports), optional LLM provider, literature connectors, foundation-model adapter registry |
| `domains` | YAML domain profiles (`configs/domains`, `USDE_DOMAIN_DIR`, entry points) and the scientific principles registry |
| `api`, `sdk`, `cli` | the three front doors, all thin over `Platform` |
| `benchmarks` | benchmark generators (ground truth kept separate), scorers, runner |

## Execution path

1. A caller (API route, SDK, CLI, workflow node, research director) builds a `DiscoveryRequest`.
2. `Platform.submit(module_id, request)` validates the module, the algorithm and the dataset, then hands the
   job to `JobManager` (synchronously, or on the thread pool).
3. The job builds an `ExecutionContext`: a dataset loader with integrity check, progress reporting, a
   cancellation token, a time budget, artifact storage and a handle back to the platform.
4. `BaseDiscoveryModule.run` dispatches to `_algo_<id>`, caps BLAS threads, converts exceptions into
   structured failed results, and makes the result JSON-safe.
5. On completion, claims and the run are written to the knowledge graph with provenance edges
   (`WAS_GENERATED_BY`, `USED`, `SUPPORTS`, `CONTRADICTS`, `HAS_ASSUMPTION`) and the audit log.

Because every front door goes through steps 2–5, a result obtained from the CLI is identical to one
obtained from the API for the same request and seed.

## Module contract

See `docs/MODULE_DEVELOPMENT.md`. Every module declares a `ModuleDescriptor` (algorithms with parameters,
required packages, references, claim types, validation methodology, limitations, approval requirement) and
returns `DiscoveryResult` objects whose claims carry an epistemic status, evidence for and against, assumptions,
limitations, a validity domain and uncertainty. Modules never see benchmark ground truth.

## Epistemic model

Claims move through `proposed → observed / statistically_supported → model_supported → mechanistically_plausible
→ causally_supported_under_assumptions → independently_validated → reproduced`, or to `contradicted`,
`falsified`, `unresolved`, `superseded`. Promotion to `independently_validated`, `reproduced` or `falsified` via
the API requires an evidence run id. The status history is kept.

## Storage

SQLite by default (`.usde/usde.sqlite3`); PostgreSQL through `USDE_DATABASE_URL` (the `postgres` extra). Dataset
payloads are Parquet files addressed by content hash; descriptors are versioned and immutable. Neo4j is offered
in the `knowledge-graph` compose profile for exploration; the system of record is the relational store.

## Deliberate limits

The job manager is in-process: horizontal scaling needs an external queue (documented in the roadmap).
The rate limiter is per-process. Background workflow execution uses a thread. These are recorded in
`docs/DECISIONS.md` with the conditions under which they should change.
