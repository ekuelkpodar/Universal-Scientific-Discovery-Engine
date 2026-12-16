# CLAUDE.md — working on USDE

## Orientation
- Python package `src/usde`, web app `apps/web` (Next.js), docs `docs/`, domain YAML `configs/domains`.
- Start with `docs/IMPLEMENTATION_STATUS.md` (continuation state and evidence), then `docs/ARCHITECTURE.md`.
- Every front door (API `usde/api/app.py`, SDK `usde/sdk/engine.py`, CLI `usde/cli.py`, workflows, the research
  director) calls `usde.platform.Platform`. Do not add a second execution path.

## Commands
```bash
make setup            # .venv with api,io,dev extras
make lint test        # ruff + full pytest (under a minute on a laptop-class machine, UNDE tests skipped)
make test-fast        # unit, security, integration, e2e
make benchmark        # full benchmark matrix, writes benchmarks/reports/latest.json
make docs             # regenerate MODULE_CATALOG, CAPABILITY_MATRIX, SIMULATION_MODELS, BENCHMARKS
.venv/bin/usde doctor
```
Run a module on an in-memory frame in tests with `usde.core.testing.run_on_frame(module_id, df, **request)`.
Tests get an isolated data directory from the `settings`/`platform` fixtures in `tests/conftest.py`.

## Rules
- **No fabricated results.** Never hard-code numbers, citations, DOIs or example outputs in code, docs or UI.
  Benchmark and test numbers in docs must come from a command you ran; record the command.
- **Honest status.** `planned` until it runs and is tested; `experimental` if validation is thin. Missing
  optional packages make algorithms `unavailable` automatically via `requires=[...]`.
- **Claims need falsifiable support.** Any status above `proposed` must come from a check that could have failed
  (held-out error, null model, permutation, persistence skill, FDR). Include assumptions and limitations.
- **Ground truth stays out of modules.** Benchmarks pass truth only to scorers.
- **Every new algorithm** gets a seeded recovery test, a negative/null test and an input-validation test.
- **Security:** never `eval`/`exec`/`sympify` user text (use `usde.expressions.safe.parse_expression`), never
  unpickle or load uploaded models, keep network and LLM egress behind their opt-in flags, use
  `usde.security.net.check_url` for outbound URLs.
- Heavy dependencies go into optional extras, never the core dependency list.
- UNDE must stay in its own virtualenv (its wheel ships a conflicting `usde` package). Test it with
  `USDE_UNDE_PYTHON=/path/to/unde-venv/bin/python pytest tests/integration/test_unde.py`.
- Contract changes (`core/contracts.py`, API shapes, UNDE bridge protocol) need a version note in
  `docs/INTEGRATION_CONTRACTS.md` and matching type updates in `apps/web/src/lib/types.ts`.

## Gotchas
- `ExecutionContext.descriptor(id)` (not `load_descriptor`); `ctx.load_frame(id)` returns a copy.
- Results are sanitised to JSON-safe values in `BaseDiscoveryModule.run`; return plain floats anyway.
- BLAS is capped to `USDE_BLAS_THREADS` (default 1) inside algorithms; do not spawn your own thread pools.
- SymPy parses `I`, `E`, `S`, `N`, `Q` as built-ins; build symbols explicitly in tests.
