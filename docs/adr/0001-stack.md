# 0001. Stack and tooling

- Status: Accepted
- Date: 2026-12-03

## Context

The brief (§5) proposes a default stack and asks for an ADR wherever we differ. Phase 0 only installs what the data contract, the fixtures and the tooling need. Everything else is added in the phase that first needs it.

## Decision

**Python (`ml/`).** Python 3.12 with uv, ruff, pytest, typer and Pydantic v2, as the brief proposes. `ml/.python-version` pins the interpreter and `ml/uv.lock` pins the packages, so the Mac and Colab install the same versions.

**TypeScript (`apps/`, `packages/`).** Node 24 and pnpm workspaces. TypeScript in strict mode, ESLint (flat config with typescript-eslint), Prettier and Vitest. TypeScript is pinned to `~6.0`: version 7 is out, but typescript-eslint 8.74 only supports versions below 6.1. Upgrade when typescript-eslint does.

**Contract generation.** The Pydantic models are the source of truth. `saha contract export` writes JSON Schema (draft 2020-12), then generates zod validators and TypeScript types (`z.infer`) with a small generator of our own, `ml/saha_ml/schemas/zodgen.py`. That keeps it to one command with no Node step and no extra dependency. The generator stops with an error on any JSON Schema keyword it doesn't handle, instead of quietly loosening a type. Tests fail if the generated files are out of date.

**Web (from Phase W1).** As the brief proposes: Next.js (App Router), Tailwind, shadcn/ui, next-intl (Turkish default, English), TanStack Query, custom SVG or D3 for the pitch and radar visuals, the YouTube IFrame Player API, and Playwright. **Drizzle rather than Prisma**: the schema and queries are plain TypeScript, with no separate schema language and no client generation step, and it has drivers for serverless Postgres (ADR 0004). Postgres 17, run locally with docker compose.

**ML (from Phase M1).** As the brief proposes: yt-dlp and FFmpeg, OpenCV, PyTorch, supervision and Ultralytics (licensing in ADR 0002). The detector turned out to be RF-DETR, chosen by measurement (ADR 0007), so Ultralytics isn't used. Track experiments with CSV files and plots, and add MLflow only if those stop being enough.

**Task runner.** `make`. It comes with the Xcode command line tools and is already on Colab; `just` would be one more install.

## Consequences

- Each dependency arrives with a one-line reason in its commit and a row in `docs/licenses.md`.
- We maintain the zod generator ourselves. It covers only the JSON Schema features the contract uses. If the contract outgrows it, replace it with a maintained converter.
