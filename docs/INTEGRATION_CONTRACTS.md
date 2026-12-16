# Integration contracts

All external integrations are optional, versioned and replaceable. The platform works with every one of them
absent.

## HTTP API `/api/v1` — version notes

- **0.1.2** (knowledge-graph data shape):
  - assumption nodes are identified by `assumption:<16 hex>`, a hash of the normalised assumption text;
  - the text is on the `HAS_ASSUMPTION` edge (`properties.text`) and is the node's `label` in `/knowledge-graph`;
  - edge endpoints may be up to 255 characters.
- **0.1.1** (additive, backwards compatible):
  - list endpoints add `has_more` and `next_offset`; `count` remains the number of items on the page;
  - `POST /workflow-runs/{id}/approve` accepts `resume: true` to continue the run in the background, and returns
    422 when the node is not awaiting approval;
  - resuming a run (`resume_run_id`) re-evaluates gates and the nodes skipped behind them, and asynchronous resumes
    keep earlier approvals and node results;
  - failed runs carry `failed: <error>` in `message`;
  - report documents give `path` relative to the data directory;
  - every timestamp carries a UTC offset;
  - with no algorithm named, `network_discovery` on an edge-list dataset runs `link_prediction`. An explicitly
    named association algorithm on an edge list is refused.

## UNDE — Universal Network Dynamics Engine (`usde-unde-adapter/1`)

Source inspected: <https://github.com/ekuelkpodar/Network-Dynamics-Engine> (package `unde` 0.1.0). The adapter
uses only UNDE's public Python API; nothing was invented.

### Findings from the source

- Python API: `unde.models.implemented()`, `unde.models.get(id_or_name)`, `unde.graphs.from_spec({generator, args, seed})`,
  `unde.simulate(model, graph, params, initial=, seed=, max_time=, max_steps=, variant=)` → `RunResult(t, series,
  scalars, provenance, config)`, `unde.ensemble(...)` → `EnsembleResult`.
- 221 implemented models in 0.1.0 (ids such as `PM-003` = SIR), each with parameter descriptions and literature
  sources.
- **Package name clash:** UNDE's wheel also installs a top-level package called `usde` (its own embedded
  discovery prototype). Installing UNDE into the same environment as this project would shadow this project's
  `usde` package. UNDE must therefore live in its own virtual environment.
- UNDE's HTTP server (`unde serve`) exposes `/api/meta`, `/api/models`, `/api/models/{id}`, `/api/generators`,
  `POST /api/networks` and `POST /api/runs`; simulations advance over a WebSocket stream.

### Transports

| transport | configured by | capabilities |
|---|---|---|
| `subprocess` (recommended) | `USDE_UNDE_PYTHON=/path/to/unde-venv/bin/python` | everything below; `bridge.py` runs in UNDE's interpreter and speaks JSON over stdin/stdout (`usde-unde-bridge/1`) |
| `inprocess` | `import unde` works and is the real UNDE | same as subprocess |
| `http` | `USDE_UNDE_URL` | metadata and network creation only (runs need the WebSocket stream) |

Capability flags (reported by `GET /api/v1/integrations/unde/status` and `usde integration status unde`):
model enumeration, model configuration, network generation, single simulation, ensembles, parameter sweeps
(repeated simulate calls), initial conditions, result retrieval. Not available: intervention experiments (no
public UNDE API found) and multilayer simulation (UNDE has substrates for it, but the adapter does not wire them yet).

### Verification

`tests/integration/test_unde.py` runs against a real UNDE 0.1.0 installed in a separate venv
(`USDE_UNDE_PYTHON=...`). It covers model listing, SIR metadata, single and ensemble runs, an epidemic-threshold
sweep and the API route. It is skipped when UNDE is not configured.

### Fallback

When UNDE is unavailable, network and epidemic simulations use the local simulators (`network_sir`,
`network_sis`, `independent_cascade`, `linear_threshold`, `kuramoto` and others in `docs/SIMULATION_MODELS.md`).

## Literature connectors

OpenAlex, Crossref and arXiv, off unless `USDE_ALLOW_NETWORK=1`. URLs pass the outbound guard (https only,
host allowlist, no private or metadata addresses). Records are returned verbatim with their source; nothing is
summarised into citations, and DOIs are never constructed. arXiv XML with a DTD is refused.

## LLM provider (optional)

Anthropic SDK; off unless `USDE_ALLOW_EXTERNAL_LLM=1` **and** credentials exist. Used only for wording
(hypothesis phrasing, report narration) over claims that the deterministic modules have already produced. Raw
private data is never sent. The core platform, all modules and all benchmarks run with no LLM.

## Foundation-model adapters

A registry describes adapters (Chronos, ESM, MolFormer, TabPFN) with modality, tasks, package and licence. None
is implemented yet, so all report `planned`; `GET /api/v1/foundation-models` says so. Untrusted serialized model
weights are never loaded.

## Discovery-module plugins

Third-party packages register modules in the `usde.modules` entry-point group. A plugin must subclass
`BaseDiscoveryModule` and declare a descriptor; its status is computed the same way as for built-in modules.

## Domain profiles

YAML files in `configs/domains` (or `USDE_DOMAIN_DIR`), plus the `usde.domains` entry-point group. A profile names
typical modalities, default modules, relevant simulators (registry ids), principles and safety notes.
