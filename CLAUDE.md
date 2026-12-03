# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**Phase 0 (Foundations) is done and waiting for the captain's OK**, which is given by merging the `phase-0` pull request.

Next up are **W1** (web skeleton) and **M1** (data and labeling). They can run in parallel.

Update this section when a phase starts and when it ends.

## Commands

| Command | What it does |
|---|---|
| `make setup` | Installs Python (uv, in `ml/`) and JS (pnpm) dependencies, and creates `.env` |
| `make test` | Runs pytest, vitest and tsc |
| `make lint` / `make format` | Run ruff, eslint and prettier |
| `make contract` | Regenerates the JSON Schema and zod/TS from the Pydantic models |
| `make fixtures` | Rebuilds the fixture match |
| `make db-up` / `make db-down` / `make db-psql` | Start, stop or open the local Postgres 17 (docker compose) |
| `cd ml && uv run saha --help` | Shows the pipeline CLI |

## Layout

- `ml/saha_ml/schemas/`: the data contract, which is the source of truth.
- `ml/configs/`: YAML pitch and rules configs.
- `ml/saha_ml/<stage>/`: one package per pipeline stage. Most stay empty until their phase.
- `packages/contract/`: generated JSON Schema, zod validators and TS types, plus the fixture match.
- `docs/`: the brief, [project facts](docs/project-facts.md), [data contract](docs/data-contract.md), [storage](docs/storage.md), [licenses](docs/licenses.md) and [ADRs](docs/adr/).

## Rules

- **The repo is public.** No videos, frames, datasets, weights, real player data or secrets in git. Large files go in `data/` and `models/`, which are gitignored (see `docs/storage.md`).
- **Ask first** before:
  - GPU runs over about an hour;
  - paid services;
  - contract changes;
  - deleting data;
  - libraries with license implications.
- **Never invent numbers.** Anything not measured is `null` or "unavailable". Open questions are listed in `docs/project-facts.md`.
- Thresholds and paths go in YAML configs, not in code.
- Never edit generated files by hand. Run `make contract` or `make fixtures` instead; tests fail when the generated files are stale.
- A new dependency needs a one-line reason in its commit and a row in `docs/licenses.md`.
- Use one branch per phase (`phase-<id>`), merged by pull request. Start each phase by restating its goal and "done when". End it with evidence.
