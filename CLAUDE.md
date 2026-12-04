# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**M1 (data and labeling setup) is in progress** on branch `phase-m1`, which is stacked on `phase-0` (PR #1, still open).

- Done so far: ingest, the coverage pass with its review video, the frame sampler, the Colab template, `docs/labeling.md` and `docs/evaluation.md`. Three matches are ingested.
- Also done: CVAT is running with the 24-frame trial task.
- Still to do: the captain reviews a coverage video, tries the trial frames in CVAT, and chooses the golden match.

Next up is W1 (web skeleton).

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
| `make ingest URL=… MATCH=…` | Downloads a match into `data/videos/<id>/` (`video.mp4`, `proxy.mp4`, `video.json`) |
| `make coverage MATCH=…` | Coverage pass, then the review video at `data/matches/<id>/review/coverage.mp4` |
| `make sample-frames NAME=… COUNT=…` | Picks varied frames to label into `data/datasets/` |
| `make cvat-up` / `make cvat-down` | Start or stop CVAT at http://localhost:8080; `saha cvat push <dataset>` uploads frames |
| `cd ml && uv run saha --help` | Shows the pipeline CLI |

## Layout

- `ml/saha_ml/schemas/`: the data contract, which is the source of truth.
- `ml/configs/`: YAML configs: pitch, rules, and one file per stage (`ingest`, `quality`, `sampler`, `golden`).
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
