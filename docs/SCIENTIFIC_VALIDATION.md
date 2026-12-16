# Scientific validation

USDE is judged by whether it **recovers known structure** and **declines to report structure that is not
there**. This document describes how that is checked and what the checks do not establish.

## Principles

1. **Ground truth never reaches a module.** Benchmark generators return `(frame, truth)`. The runner passes only
   the frame (through the normal dataset store and `Platform` path) and gives `truth` to the scorer.
2. **Negative controls are first-class.** Every major claim type has a benchmark built on data where the honest
   answer is "nothing found": noise for symbolic regression, random walks for ODE discovery, independent
   variables for causal discovery, white noise for periodicity, unimodal data for clustering, stationary series
   for regimes, pure noise for automated model search. A negative benchmark passes only when no claim of the
   forbidden type is reported above `proposed`.
3. **Several noise levels and seeds.** The full matrix (`usde benchmark run --full --seeds 0,1,2`) runs each
   benchmark at each declared noise level for three seeds.
4. **Structure, not just fit.** Equation scorers compare the recovered expression to the true function over the
   stated domain (normalised RMSE ≤ 5%), and for ODE benchmarks the recovered sparsity (number of terms) must
   equal the true one. A dense model that integrates well still fails.
5. **Modules do their own null-model checks** at run time, so the safeguards also apply to user data, not only
   to benchmarks.

## Run-time safeguards in the modules (examples)

| module | safeguard |
|---|---|
| symbolic regression | held-out R², permutation null on the selected form, complexity–accuracy Pareto, dimensional check when units are declared |
| implicit equations | relative residual compared with a variable-permutation null; exhaustive small-support search after greedy elimination; held-out residual |
| SINDy | threshold chosen on held-out derivative error; data-adaptive smoothing; forward integration on a held-out final block; **skill against a persistence baseline** (rejects random walks); ensemble inclusion probabilities |
| causal discovery | CI-test statistics and separating sets reported; claims are `causally_supported_under_assumptions` with the assumptions listed (causal sufficiency, faithfulness, acyclicity) |
| statistical discovery | Benjamini–Hochberg FDR across all tested pairs |
| periodicity / trend | AR(1)-flattened periodogram with exact F tests and Bonferroni; AR-sieve bootstrap for trends (plain Mann–Kendall had 15–25% false positives on AR(1)) |
| clustering / regimes | comparison against a single-component null with BIC |
| anomaly detection | calibrated rate; results are "candidates for investigation", status `observed` |
| automated model search | K-fold CV with a permuted-target baseline; models no better than the baseline are reported as null results |
| hypothesis generation | every hypothesis cites the claims it came from and stays `proposed` |
| theory synthesis | detects sign, direction and competing-equation conflicts; conflicting components are `unresolved` |

## Current benchmark results

See `docs/IMPLEMENTATION_STATUS.md` for the latest full-matrix numbers with the command that produced them,
and `docs/BENCHMARKS.md` for the catalogue.

## Known gaps

- Benchmarks are synthetic. They show recovery under the generating assumptions, not performance on real data
  with model misspecification, measurement artefacts or confounding outside the generator.
- Modules without a benchmark entry (see `docs/CAPABILITY_MATRIX.md`) rely on their scientific test files in
  `tests/scientific/`; those tests also include recovery and negative cases, but with one or two seeds.
- Permutation and surrogate tests have a false-positive rate equal to their α by construction; across many
  runs some false positives are expected. FDR control is applied within a run, not across runs.
- Causal claims are only as good as their assumptions; no observational method here can rule out hidden
  confounding.
- External validation (new data, independent replication) is the user's responsibility; the platform tracks it
  through the `independently_validated` and `reproduced` statuses, which require an evidence run.

## Reproducibility

Every run stores its request (including seed), the dataset content hash and version, the module and algorithm
versions, the source revision and the environment. `scientific_validation` (module 37) has a `reproducibility`
algorithm that re-runs a stored run and compares claims. Research packages include an environment lock and a
notebook that re-executes the runs.
