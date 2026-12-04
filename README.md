# soccer-analysis

Stats for an amateur 6v6 (halı saha) soccer team, computed from the match videos we already post on YouTube.

- **Offline pipeline (Python).** It detects and tracks the players and the ball, maps them onto the pitch, and turns that into events and stats: passes, dribbles, shots, tackles, times dribbled past, and running distance.
- **Website (Next.js).** It shows the stats in Turkish and English. Every number links to the moments behind it, which play in an embedded YouTube player. No video is hosted anywhere new.
- **Coverage.** The camera follows the ball and sometimes loses it, so each match reports its coverage, and each stat says what it's based on (for example, "31 of 44 minutes"). Events are never made up for missing footage, and estimates are labeled as estimates.

**Status:** Phase 0 (foundations) is done: the data contract, a synthetic fixture match, the pitch and rules configs, and the tooling. Phase M1 (data and labeling setup) is done: match ingest from YouTube, a coverage pass with a review video, a frame sampler, a local CVAT for labeling, and a golden match for evaluation. The website (W1) comes next. The full plan is in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

## Getting started (macOS)

You need [uv](https://docs.astral.sh/uv/), Node 24 with pnpm 10, Docker Desktop and `make`.

```bash
make setup    # install Python and JS dependencies, create .env
make test     # Python and TypeScript tests
make db-up    # start local Postgres 17
make          # list all targets
```

## Layout

```
ml/                 Python package `saha_ml`: pipeline, data contract, configs, tests
packages/contract/  Generated JSON Schema, zod validators and TS types; fixture match
apps/web/           Website and API (from Phase W1)
notebooks/colab/    Thin Colab wrappers for GPU runs (from Phase M1)
docs/               Brief, project facts, data contract, storage, licenses, ADRs
```

## Data and privacy

Videos, frames, datasets and model weights never go into this repository (see [docs/storage.md](docs/storage.md)). The fixture match is synthetic, and all of its players are made up.

## License

There is no license yet, so all rights are reserved. Third-party licenses are tracked in [docs/licenses.md](docs/licenses.md).
