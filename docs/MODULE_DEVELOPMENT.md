# Writing a USDE discovery module

This guide is the contract every discovery module follows, whether it ships with
USDE or arrives as a plugin through the `usde.modules` entry-point group.

## Read first

- `src/usde/core/contracts.py`: `DiscoveryRequest`, `DiscoveryResult`, `ScientificClaim`,
  `Evidence`, `UncertaintyEstimate` and the status enums.
- `src/usde/core/module.py`: `BaseDiscoveryModule`. Implement one method per algorithm,
  named `_algo_<algorithm_id>(self, request, frame, ctx, result)`. Helpers: `algo()`,
  `config_get()`, `numeric_matrix()` and `has_package()`.
- `src/usde/discovery/mathematics/symbolic_regression.py`: the reference module. It shows
  the descriptor, input validation, algorithms, claims, evidence, null model and
  visualizations.
- `src/usde/registry/catalog.py`: module ids and numbers, plus the file path and class name
  each module must use.
- `src/usde/core/testing.py`: `run_on_frame(module_id, df, **request_fields)` runs a module
  on an in-memory frame through the same code path as the API, SDK and CLI.
- Shared helpers:
  - `validation/metrics.py`, `validation/splits.py`
  - `uncertainty/bootstrap.py`
  - `inference/derivatives.py`
  - `discovery/mathematics/fitting.py`
  - `expressions/safe.py`

## Dependencies

The default installation has numpy, scipy, pandas, scikit-learn, sympy, networkx and pydantic.

Some algorithms need a heavy optional package, such as statsmodels, ripser, causal-learn or
pymc. For those:

- Declare the package in the algorithm's `requires=[...]`. The base class then reports the
  algorithm as `unavailable` when the package is missing.
- Import the package inside the algorithm method, not at module level.

Prefer implementing baselines with the core dependencies.

## Rules

1. **Real computation only.**
   - No placeholders or mock outputs.
   - Never hard-code expected answers.
   - If a method cannot be implemented properly, list it with status `PLANNED`, or with
     `requires=[pkg]`, and say so.
2. **Honest descriptors.**
   - Use the correct id, number, name and category from `catalog.py`.
   - `OPERATIONAL` is only for algorithms that are tested and scientifically sound.
   - `EXPERIMENTAL` is for real but weaker baselines.
   - A module is `PARTIAL` when some of its advertised methods are missing.
   - Cite only real, well-known references. Never invent DOIs.
3. **Claims.**
   - Use the correct `ClaimType`.
   - Set the epistemic status conservatively. An association is never `CAUSAL`. An
     observational causal result is at most `CAUSALLY_SUPPORTED_UNDER_ASSUMPTIONS`, with its
     assumptions listed.
   - Always list assumptions, limitations and falsification criteria.
   - Record supporting **and** contradictory `Evidence`.
   - Use `UncertaintyEstimate` only with a documented `method` and `interpretation`.
4. **Inconclusive is a valid answer.**
   - When evidence is insufficient, return `RunStatus.INCONCLUSIVE`, with a `NULL_RESULT`
     claim or no claims.
   - Use null models, permutation tests and multiple-testing correction
     (`benjamini_hochberg`) where appropriate.
   - Add `result.warnings` for safeguards: small n, nonstationarity, multiple comparisons,
     confounding, extrapolation and non-identifiability.
5. **Outputs.**
   - Put machine-readable outputs in `result.metrics` and `claim.data`.
   - Add one to three chart specs to `result.visualizations`, as plain data dicts. Use
     `scatter`/`line`/`bar` with `x`, `y`, `x_label` and `y_label`; `heatmap` with `z`, `x`
     and `y`; or `network` with `nodes` and `edges`.
   - Keep each list to at most 5000 points.
   - Everything must be JSON-serialisable.
6. **Input and execution.**
   - Never mutate the input frame.
   - Raise `InputValidationError` with a clear message for bad input.
   - Call `ctx.report(fraction, msg)` inside long loops. This also enforces cancellation and
     time budgets.
7. **Tests.** Every module needs scientific tests in `tests/scientific/`:
   - recovery of a known ground truth from synthetic data generated in the test, with a seed;
   - a negative test, where noise or data without structure yields no claim or
     `INCONCLUSIVE`;
   - an input-validation test.

   Keep each test file under about 60 s.
8. **Style.** Code must pass `ruff check src tests`. Use type hints, and start each module
   with a docstring explaining its algorithms, assumptions and limitations.
