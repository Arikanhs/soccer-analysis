# Common tasks. Run `make` to list them.
SHELL := /bin/bash
.DEFAULT_GOAL := help
ML := cd ml && uv run
CVAT_DIR ?= $(HOME)/cvat
CVAT_VERSION := v2.84.0
WEB_PORT ?= 3030

.PHONY: help setup test e2e lint format contract fixtures config-check db-up db-down db-psql \
	db-migrate db-seed dev \
	ingest coverage sample-frames cvat-install cvat-up cvat-down cvat-admin \
	run-match review publish eval

help: ## List the targets
	@grep -hE '^[a-z][a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install the Python 3.12 env (uv) and JS deps (pnpm); create .env
	cd ml && uv sync
	pnpm install
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

test: ## Python + TypeScript tests and type checks
	$(ML) pytest
	pnpm test
	pnpm typecheck

e2e: db-up db-migrate ## Browser tests of the website (Playwright, desktop + phone width)
	pnpm --filter @saha/web e2e

lint: ## ruff + eslint + prettier
	$(ML) ruff check .
	$(ML) ruff format --check .
	pnpm lint

format: ## Auto-format Python and TypeScript
	$(ML) ruff format .
	$(ML) ruff check --fix .
	pnpm format

contract: ## Regenerate JSON Schema + zod/TS from the Pydantic models
	$(ML) saha contract export

fixtures: ## Regenerate the synthetic fixture matches
	$(ML) saha fixtures build

config-check: ## Validate the YAML configs
	$(ML) saha config check

db-up: ## Start local Postgres (Docker) and wait until it is healthy
	docker compose up -d --wait db

db-down: ## Stop local Postgres (data stays in the Docker volume)
	docker compose down

db-psql: ## Open psql in the local database
	docker compose exec db psql -U saha -d saha

db-migrate: ## Apply the website's database migrations
	pnpm --filter @saha/web db:migrate

db-seed: ## Load the synthetic fixture matches into the database (idempotent)
	pnpm --filter @saha/web db:seed

dev: db-up db-migrate db-seed ## Postgres + the website at http://localhost:3030 (WEB_PORT=… to change)
	WEB_PORT=$(WEB_PORT) pnpm --filter @saha/web dev

ingest: ## Download + prepare a match: make ingest URL=<youtube-url> MATCH=<id, e.g. 2026-12-02>
	$(ML) saha ingest "$(URL)" --match-id "$(MATCH)"

coverage: ## Coverage pass + colour-coded review video: make coverage MATCH=<id>
	$(ML) saha run-match "$(MATCH)" --stage quality
	$(ML) saha render coverage "$(MATCH)"

sample-frames: ## Pick frames to label: make sample-frames NAME=<name> COUNT=200 [HOLDOUT=40]
	$(ML) saha sample-frames --name "$(NAME)" --count "$(or $(COUNT),200)" --holdout "$(or $(HOLDOUT),0)"

cvat-install: ## Download CVAT (pinned version) to ~/cvat; labeling tool, ADR 0005
	@test -d "$(CVAT_DIR)" || git clone --depth 1 --branch $(CVAT_VERSION) https://github.com/cvat-ai/cvat "$(CVAT_DIR)"
	cp tools/cvat/docker-compose.override.yml "$(CVAT_DIR)/"

cvat-up: ## Start CVAT at http://localhost:8080 (this Mac only)
	cd "$(CVAT_DIR)" && docker compose up -d

cvat-down: ## Stop CVAT (labels stay in its Docker volumes)
	cd "$(CVAT_DIR)" && docker compose stop

cvat-admin: ## Create the CVAT login once; it is saved in .env
	tools/cvat/create-admin.sh

run-match: ## Run the pipeline stages on a match: make run-match MATCH=<id>
	$(ML) saha run-match "$(MATCH)"

review: ## Local review tools: make review WHAT=identities (Phase M4)
	$(ML) saha review "$(WHAT)"

publish: ## Push a processed match to the website: make publish MATCH=<id> (Phase W3)
	$(ML) saha publish "$(MATCH)"

eval: ## Evaluation report: make eval MATCH=<id> (Phase M2+)
	$(ML) saha eval "$(MATCH)"
