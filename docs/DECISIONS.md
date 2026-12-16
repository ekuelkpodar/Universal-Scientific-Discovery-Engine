# Decision record

Short architecture decision records. Each states the decision, why, and when to revisit.

## D1. Modular monolith, not services
One Python package with internal boundaries; one process serves the API and runs jobs. A research platform at this
stage benefits more from a single execution path and simple deployment than from independent scaling.
*Revisit when* job throughput needs more than one machine: move `JobManager` behind a queue (Redis/RQ, Celery or
Arq) — the `submit`/`get_run`/`cancel` interface is already the seam.

## D2. One execution path for API, SDK and CLI
All three call `Platform.submit` / `run_module`. This guarantees identical results for identical requests, and it
means tests through any front door exercise the same code.

## D3. Pure NumPy/SciPy/scikit-learn baselines first; heavy packages optional
PySR (Julia), PyMC, causal-learn, ripser, PySINDy, statsmodels are optional extras. Each module has an in-house
baseline that runs everywhere; algorithms needing a missing package report `unavailable` rather than failing at
run time. Keeps the default install small (spec: "do not install every proposed package").

## D4. Safe expression handling
User or module-supplied expressions are parsed with a Python-AST whitelist into SymPy; `eval`, `exec` and
`sympify` on raw text are never used. Expression callables are built with `lambdify` from the parsed tree only.

## D5. No deserialisation of untrusted binaries
Uploads are restricted to tabular and graph text/columnar formats. Pickle, NumPy, Torch, joblib and archives are
refused by extension and by magic bytes. Models are never loaded from uploaded weights.

## D6. Claims are documents with history; the relational store is the system of record
Claims, hypotheses, workflows and reports are versioned JSON documents with a history table; graph edges live in a
separate table. This keeps SQLite and PostgreSQL deployments identical. A Neo4j container is offered for
exploration only. *Revisit when* graph queries (multi-hop traversals) dominate.

## D7. UNDE in its own environment via a subprocess bridge
UNDE's wheel ships its own top-level `usde` package, so in-process installation would shadow this project. The
bridge speaks a versioned JSON protocol; the HTTP transport is metadata-only because UNDE streams runs over
WebSocket. See `docs/INTEGRATION_CONTRACTS.md`.

## D8. LLMs are optional and never the source of a claim
The deterministic modules produce all claims and statistics. An LLM may only reword already-produced content,
only when `USDE_ALLOW_EXTERNAL_LLM=1`, and never receives raw private data.

## D9. Honest status over coverage
A module or algorithm is `planned` until it runs and is tested; `experimental` when it runs but validation is thin.
The status is computed at run time (missing packages → `unavailable`) and shown in the API, CLI and UI.

## D10. Persistence-skill gate for ODE discovery
SINDy fitted to random walks produced models with good derivative fits. A discovered ODE is now accepted only if
forward integration beats a persistence (constant) forecast by a clear margin on held-out and whole-record
horizons. Cost: a model must have predictive skill, not just a good derivative fit.

## D11. Data-adaptive differentiation window
A fixed Savitzky–Golay window (31 points) biased derivatives on fast dynamics, so dense models beat the true
sparse ones (Lotka–Volterra). The window is now the largest one whose smoothing residual stays within the
estimated noise level. Derivative error on clean Lotka–Volterra fell from 0.53 to 0.005.

## D12. Exhaustive small-support search for implicit equations
Greedy backward elimination dropped a needed term under noise (ideal gas at 1% noise). After elimination, every
support of up to the size the greedy path found (bounded at 2 000 combinations per size) is checked; the sparsest
one whose residual is within 25% of the greedy result is kept.

## D13. Thread-capped BLAS inside modules
Nested BLAS threading inside the worker pool made Gaussian-process active learning more than 10× slower. Each
algorithm call runs under `threadpoolctl` with `USDE_BLAS_THREADS` (default 1).

## D14. Bearer tokens with roles; auth off for local use
`USDE_API_TOKENS="token:role:name"`, roles viewer < researcher < admin; `USDE_AUTH_REQUIRED=1` for shared
deployments. *Revisit when* multi-tenant hosting needs OIDC; `security.auth.authenticate` is the seam.

## D15. H0 component test: relative bars with a sequential mixture reference
The original H0 test compared every bar with the longest bar of one Gaussian fitted to the whole cloud. A cloud
made of separated clusters inflates that Gaussian, so the test found almost nothing (54 of 102 grid cases wrong,
nearly always "1 component"). Bars are now divided by the median MST edge and tested sequentially against a
mixture of k Gaussians fitted to the k components accepted so far: 21 of 102 wrong, nearly all conservative
under-counts when clusters are wide, and 1 false split in 30 unimodal clouds. Two alternatives were tried and
rejected: a divisive test with a density-normalised edge statistic (more power, but 10% false splits on uniform
and ring-shaped clouds) and a single-Gaussian reference per rank (over-splitting). Grid script and results are
recorded in docs/IMPLEMENTATION_STATUS.md.

## D16. H0 component test: size-filtered bars and an elliptical reference
D15's Gaussian-mixture reference is too conservative. Tail points of a fitted Gaussian create long H0 bars, so the
reference thresholds were inflated: it under-counted, and `topology_three_components` failed a cell even though the
clusters there are 10 standard deviations apart. Two changes fix this.

1. Only bars that join two groups of at least `min_component_size` points (default max(5, 2% of n)) are tested,
   both in the data and in every reference cloud.
2. Each reference component keeps its mean and covariance plus bootstrapped Mahalanobis radii in random directions,
   so it matches the data's tail weight. Radii are resampled with replacement: permuting the observed radii made
   every draw share the same tail and gave 3 false splits in 40 seeds on the Gaussian control, against 1 in 40 with
   the bootstrap.

The number of reference clouds went from 19 to 99 (the 95th-percentile estimate from 19 draws is noisy).

Results:
- Grid (`scripts/validation_topology_grid.py`, 102 cases): 3 wrong, against 20 before. All 54 multi-cluster cases
  are now correct. The 3 errors are false splits among 48 single-cluster cases (about 6%, near the nominal 5%).
- Benchmarks over seeds 0–39: `topology_three_components` passes 80 of 80 cells; `neg_topology_gaussian` gives
  1 false split in 40.

Rejected along the way: the Gaussian reference with the size filter alone. It had perfect recovery, but 4 of 6
exponential blobs were split, because a Gaussian cannot reproduce their tails.

