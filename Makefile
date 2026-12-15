.DEFAULT_GOAL := help
.PHONY: help install up down ps logs lint format test check

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the Python environment from uv.lock
	uv sync --frozen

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
