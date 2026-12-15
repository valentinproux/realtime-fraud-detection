.DEFAULT_GOAL := help
.PHONY: help install data notebook features train up infra reset-stream latency load-test down ps logs lint format test check

RAW_DIR := data/raw
PARQUET := data/processed/paysim.parquet
FEATURES := data/processed/features.parquet

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the Python environment from uv.lock (all groups)
	uv sync --frozen --all-groups

data: $(PARQUET) ## Download PaySim from Kaggle and convert it to Parquet

$(RAW_DIR)/.downloaded:
	@# Needs a configured Kaggle client (credentials in ~/.kaggle/); nothing is stored in the repo.
	uv run --frozen --group data kaggle datasets download -d ealaxi/paysim1 -p $(RAW_DIR) --unzip
	@touch $@

$(PARQUET): $(RAW_DIR)/.downloaded src/fraud/data.py
	uv run --frozen python -m fraud.data --raw-dir $(RAW_DIR) --out $@

notebook: $(PARQUET) ## Execute the EDA notebook in place (refreshes results/eda_summary.json)
	uv run --frozen --group notebook jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

features: $(FEATURES) ## Replay PaySim through fraud.features (offline feature table)

$(FEATURES): $(PARQUET) src/fraud/features.py src/fraud/build_features.py
	uv run --frozen python -m fraud.build_features --src $(PARQUET) --out $@

train: $(FEATURES) ## Train rules / logistic regression / LightGBM, log to MLflow, write results/
	docker compose up -d --wait mlflow
	uv run --frozen python -m fraud.train --features $(FEATURES)

up: ## Build and start the whole pipeline (needs `make data` and `make train` once)
	docker compose up -d --build

infra: ## Start only Redpanda, Redis, the console and MLflow
	docker compose up -d --wait redpanda redis console mlflow
	docker compose run --rm topics

reset-stream: ## Empty Redis and the topics, then restart the pipeline from the warm-up
	docker compose stop generator feature-worker scoring-api
	docker compose exec -T redis redis-cli FLUSHALL
	docker compose exec -T redpanda rpk topic delete transactions transactions.enriched decisions
	docker compose run --rm topics
	docker compose exec -T redpanda rpk group delete feature-worker scoring-api || true
	docker compose up -d feature-worker scoring-api generator

load-test: ## Stepped Locust load test on /score (writes results/load_test.*); needs `make up`
	uv run --frozen --group load python -m fraud.load_test

latency: ## Measure HTTP and end-to-end stream latency (writes results/latency.json)
	uv run --frozen python -m fraud.latency

down: ## Stop the stack and delete its volumes
	docker compose down -v

ps: ## Show container status
	docker compose ps

logs: ## Follow container logs
	docker compose logs -f

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the test suite
	uv run pytest

check: lint test ## Everything CI runs
