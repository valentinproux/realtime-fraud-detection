.DEFAULT_GOAL := help
.PHONY: help install data notebook features train mlflow up down ps logs lint format test check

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
	uv run --frozen python -m fraud.train --features $(FEATURES)

mlflow: ## Open the MLflow UI on http://localhost:5000
	uv run --frozen mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000

up: ## Start the local stack and wait until it is healthy
	docker compose up -d --wait redpanda redis console
	docker compose run --rm topics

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
