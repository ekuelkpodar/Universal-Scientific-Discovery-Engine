# Contributing

1. `make setup`, then `make lint test`.
2. New discovery modules or algorithms follow `docs/MODULE_DEVELOPMENT.md`. A new algorithm needs a recovery
   test with a fixed seed, a negative (null) test, and an input-validation test. Add a benchmark in
   `src/usde/benchmarks/suite.py` when there is a well-defined ground truth.
3. Set status honestly: `planned` until it runs and is tested; `experimental` when validation is thin.
4. Never return a claim without evidence, assumptions and limitations; never mark a claim above `proposed`
   without a statistical or predictive check that could have failed.
5. Do not add a heavy dependency to the core; put it in an optional extra and declare it in the algorithm's
   `requires` so the registry reports `unavailable` when it is missing.
6. Regenerate generated docs with `make docs` and update `docs/IMPLEMENTATION_STATUS.md` with the commands you ran
   and their results.
