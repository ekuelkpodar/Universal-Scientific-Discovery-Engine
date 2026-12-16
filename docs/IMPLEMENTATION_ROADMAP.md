# Implementation roadmap

Phases follow the specification's priority on a working, validated vertical slice first. Status per item is in
`docs/IMPLEMENTATION_STATUS.md`; this file lists what comes next and why.

## Phase 1 — Foundations and vertical slice (done)
Contracts, dataset store, registry, safe expressions, persistence, job manager, knowledge graph with PROV,
API/SDK/CLI over one execution path, symbolic regression → hypothesis → validation → report slice, benchmark
harness with negative controls.

## Phase 2 — Module baselines (done except where the matrix says otherwise)
In-house baselines for all 40 modules. Remaining planned modules and algorithms are listed in
`docs/CAPABILITY_MATRIX.md`.

## Phase 3 — Hardening (next)
1. **Benchmarks for modules without one**: parameter discovery (known ODE parameters), Bayesian inference
   (posterior coverage), topology (known number of components and loops), spatial autocorrelation (Moran's I under
   a known field), intervention and experimental design (efficiency against random designs), hypothesis
   generation (traceability), simulation-based inference (calibration of posteriors on simulators).
2. **Coverage checks for uncertainty**: run bootstrap and posterior intervals over many seeds and report empirical
   coverage in the benchmark report.
3. **External job queue** (D1): queue-backed `JobManager` for multi-process API deployments; shared rate limiting.
4. **Metrics endpoint**: Prometheus `/metrics` (runs by status, durations, queue depth) for the observability profile.
5. **OIDC** for multi-tenant deployments (D14).
6. **Alembic migrations** for the relational schema (currently `create_all`).

## Phase 4 — Optional backends
Wire the optional packages behind already-declared algorithms: PySR, PySINDy (ensemble/weak forms), causal-learn
(FCI/GES), ripser (H1 persistence), PyMC (hierarchical models). Each must pass the same benchmarks as the baseline
before its status is raised.

## Phase 5 — Integrations
UNDE: intervention experiments and multilayer substrates when UNDE exposes public APIs for them; HTTP transport for
runs once a non-WebSocket run endpoint exists. Foundation-model adapters (Chronos, TabPFN first) behind explicit
opt-in, with weights only from verified sources and never from uploads. Literature: claim-to-literature linking that
stores source records verbatim.

## Phase 6 — Research workflow quality
Richer research-director agenda (experiment-design loops with human approval between iterations), report
templates per domain profile, and real-data case studies with pre-registered expectations.
