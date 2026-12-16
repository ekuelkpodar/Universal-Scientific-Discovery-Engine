# Universal Scientific Discovery Engine — developer tasks.
PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
EXTRAS ?= api,io,dev

.PHONY: docs help setup dev serve web test test-fast test-scientific lint format typecheck benchmark benchmark-quick doctor docker-up docker-down clean

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n", $$1, $$2}'

setup: ## create .venv and install the core platform with API, I/O and dev extras
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[$(EXTRAS)]"

dev: ## run API (reload) and web app together
	$(BIN)/usde serve --reload & cd apps/web && npm run dev

serve: ## run the API on :8000
	$(BIN)/usde serve --host 0.0.0.0 --port 8000

web: ## run the web app on :3000
	cd apps/web && npm install && npm run dev

test: ## full test suite
	$(BIN)/pytest

test-fast: ## unit, security, integration and e2e tests (no scientific/benchmark tests)
	$(BIN)/pytest tests/unit tests/security tests/integration tests/e2e

test-scientific: ## scientific recovery and benchmark regression tests
	$(BIN)/pytest tests/scientific tests/regression

lint: ## ruff
	$(BIN)/ruff check src tests

format:
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

typecheck:
	$(BIN)/mypy src/usde

benchmark: ## full benchmark matrix (all noise levels, 3 seeds)
	$(BIN)/usde benchmark run --full --seeds 0,1,2 --out benchmarks/reports/latest.json

benchmark-quick: ## one seed, first noise level, skip slow benchmarks
	$(BIN)/usde benchmark run --seeds 0

doctor: ## environment and capability check
	$(BIN)/usde doctor

docker-up: ## core profile (API + web)
	docker compose --profile core up --build

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

docs: ## regenerate module catalogue, capability matrix, simulation and benchmark catalogues
	$(BIN)/python scripts/gen_docs.py
