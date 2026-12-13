# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**M2 (detection + tracking baseline) is in progress** on branch `phase-m2`. Phase 0, M1 and W1 are merged into `main`.

- **The detector is RF-DETR Large at 1280 px, fine-tuned on our labels** (ADR 0007, 2026-12-06). It beat fine-tuned YOLO26x on ball AP and recall and on every role; Ultralytics was removed. Weights: `models/rfdetr-l-1280/2026-12-05_v1/` (on the Mac and in Drive).
- The ball gets its own multi-frame model (captain's choice). WASB's ready-made soccer weights don't transfer to our footage (ball AP under 7), so it will be trained on our clips (ADR 0007).
- Colab: a private `My Drive/soccer-analysis/` folder holds `data/` and `models/`; training uses `notebooks/colab/train_detector.ipynb` and `train_ball.ipynb`.
- **Golden match boxes are in CVAT** (task 4, `2026-12-06_golden-boxes`): 287 frames, one every 10 s, pre-filled by the chosen detector at the captain's request (docs/evaluation.md). The captain reviews them.
- **Tracker baseline done** (ByteTrack from the `trackers` package): `2026-12-02` was detected, tracked and rendered in full on the Mac (4.4 h; `data/matches/2026-12-02/review/tracks.mp4`). Tracks break often (1,988 tracklets, median 6.7 s), to improve later. `2026-11-11` too (2026-12-07, 5.3 h: 3,157 tracklets, median 4.0 s; ball placed in 63% of frames), and `2026-11-26` (2026-12-08, 4.6 h: 2,034 tracklets, median 6.3 s; ball placed in 62%). The golden match `2026-10-21` was detected and tracked for `saha eval` (2026-12-08, 4.9 h: 2,349 tracklets, median 6.2 s; ball placed in 66%), not rendered. `2026-12-09` too (2026-12-12, 5.1 h: 2,372 tracklets, median 5.2 s; ball placed in 50%: the camera often lost the ball), not rendered. Tracking keeps boxes outside the boards (spectators by the near boards), to fix later.
- **Ball step done** (`ml/saha_ml/track/ball.py`, part of `--stage track`): strict Kalman linking into short ball tracks, one best path through them (generous speed limit for long balls), short gaps filled, long ones `in_gap`. On `2026-12-02` the ball is placed in 49% of frames.
- **Ball clips trial done** (2026-12-08): 8 clips labeled in CVAT (tasks 5 and 6); a pre-filled clip takes about 3.5 minutes. The main batch is 40 training + 12 held-out clips from the three training matches (captain's choice), `ball-v1` (CVAT tasks 8 and 7). Both are pre-filled, the held-out one too at the captain's request, plus points placed by eye (`visual.json`), for the captain to review frame by frame. `saha ball train` and `saha ball eval` are built; on the 2 trial held-out clips the ball path finds 61% of the visible balls, and none in the fast clip.
- **Ball model trained** (WASB's network from the soccer weights, Colab T4, 30 epochs, about 5 h a run). v1 found only 28% of the held-out balls close to the camera, where it had 3% of its training balls, so 10 `near` clips were labeled (`2026-12-09_ball-near`, CVAT task 9). v2 (`wasb-512/2026-12-10_v2`) on the 14 held-out clips: F1 74.3 (v1 68.5), 75% of the near balls; the ball path is still better (F1 77.4). The path with v2's dots continuing its tracks (`ball.model_starts_tracks: false`, chosen on v2's validation clips) found more balls but placed more wrong dots: F1 77.6, recall 71.1 against 67.5, precision 85.3 against 90.7. So the track stage still uses the detector alone; v2 hasn't been run over whole matches.
- **wasb-1024 trained** (`wasb-1024/2026-12-12_v1c`, 2026-12-11/12): Colab cut off both overnight runs (`_v1` after epoch 5, `_v1b` during epoch 19), so training now saves `last.pt` after every epoch and `--resume` continues a stopped run. `_v1c` went on from `_v1b`'s epoch-16 weights at epoch 20 with a fresh optimizer (11 min an epoch on Colab). Validation F1 70.2 (v2 67.6). On the 14 held-out clips: F1 79.2 alone (recall 70.6, precision 90.1), the first model to beat the ball path (77.4); the path with its dots 80.5 (recall 74.8, precision 87.3, fast clips 60.7 against 43.9). It gains most on far balls. Not in the pipeline yet: the track stage still uses the detector alone.
- **More `fast` clips** (2026-12-11, captain's choice): 10 new training clips, `2026-12-11_ball-fast` (CVAT task 10). Fast balls are the weakest kind for every method. `saha ball prefill --model wasb-1024/2026-12-12_v1c` pre-filled them from the path rebuilt with wasb-1024's dots, plus its own dots where that path has none (539 of the 900 frames). The captain labeled them (2026-12-11): the ball in 652 frames; 488 pre-filled points kept, 21 moved, 30 removed, 143 added. In 5 frames a pre-filled point on a second ball was left beside the captain's own, so those 5 were hidden in CVAT. They are in `train.datasets` and in Drive. Training clips go from 48 to 56 (fast 15 to 25), and the validation clips are redrawn (3 of 8 kept), so validation scores don't compare with v1c's; the held-out clips do. Trained into wasb-1024 `_v2` (below).
- **wasb-1024 v2 with the fast clips** (`wasb-1024/2026-12-12_v2`, 2026-12-12; Colab cut it off after epoch 16, and it went on from `last.pt`): best epoch 27. On the 14 held-out clips: F1 82.3 alone (recall 73.9, precision 93.1), the best method so far (path + v1c 80.5); fast clips recall 60.1 (v1c 55.2). But the path with v2's dots scores 78.5. In one fast clip the detector's track ended before v2's first dot, and the model's dots may only continue tracks, so 46 right dots in a row were dropped; v1c's dots happened to bridge that gap. On v2's own validation clips (`saha ball eval --on validation`), only continuing still beats starting tracks (F1 91.5 against 89.2; the detector alone 88.6; v2 alone 84.5), so `ball.model_starts_tracks` stays false. The two sets disagree on the path + model against the model alone. Both are small (5 and 3 fast clips), and the validation labels started from the path's points.
- **Smarter ball path** (2026-12-12; `ball.model_start_score` and `ball.model_fill_between_tracks` in `track.yaml`): with a model's dots, those of at least 0.5 may start ball tracks, and gaps are filled only inside one track (a gap between two long model tracks is mostly a kick or a stray). Chosen on v2's validation clips: F1 93.5, against 91.9 with its dots only continuing and 91.5 before. On the 14 held-out clips: 81.8 (recall 74.8, precision 90.3), up from 78.5; v2 alone 82.3. It beats v2 alone on crowded (90.0 against 85.6) and open (93.3 against 89.2) clips, not on fast ones (59.9 against 71.7): tracks in the path may not overlap in time, so a model track that overlaps a detector track by a few frames is dropped. Letting the path cut a track where the next one starts scored lower on validation (92.9, tried in a scratch script). The track stage still uses the detector alone.
- Next: the captain reviews the 12 test-match clips (CVAT task 11); then add `2026-12-12_ball-test` to `eval.datasets` and judge the path against v2 alone on them, fast clips most of all. Then decide whether the track stage runs the model over whole matches (about 2 h a match on the Mac, an estimate). Also: `saha eval` on the golden match (the captain reviews CVAT task 4 first); fast balls (overlapping tracks in the path, pseudo-labels, hard negatives: docs/ball-review.md).
- The website runs on demo data (ADR 0006): English by default, Turkish under `/tr`, `make dev` on port 3030.
- Five matches are ingested: four for training (`2026-12-09` was a test match until 2026-12-12), and `2026-10-21`, the golden match (`ml/configs/golden.yaml`). The first three use a white ball; `2026-12-09` and the golden match a yellow one (checked 2026-12-12), which no ball model has trained on yet. The yellow ball is common, so the captain chose to train on `2026-12-09` too: it left `test_matches`, and its 12 test clips stay held out (docs/evaluation.md). Never train or tune on the golden match. Its 12 clips (6 fast, 3 crowded, 3 open), `2026-12-12_ball-test`, are in CVAT (task 11), pre-filled from the detector's ball path at the captain's request (2026-12-12; 735 of 1,080 frames, none from a ball model), for the captain to review.

Update this section when a phase starts and when it ends.

## Commands

| Command | What it does |
|---|---|
| `make setup` | Installs Python (uv, in `ml/`) and JS (pnpm) dependencies, and creates `.env` |
| `make test` | Runs pytest, vitest and tsc |
| `make lint` / `make format` | Run ruff, eslint and prettier |
| `make contract` | Regenerates the JSON Schema and zod/TS from the Pydantic models |
| `make fixtures` | Rebuilds the three synthetic fixture matches |
| `make db-up` / `make db-down` / `make db-psql` | Start, stop or open the local Postgres 17 (docker compose) |
| `make dev` | Postgres, migrations, demo data, then the website at http://localhost:3030 |
| `make e2e` | Playwright browser tests of the website, at desktop and phone width |
| `make db-migrate` / `make db-seed` | Apply the web migrations / load the fixture matches (idempotent) |
| `make ingest URL=… MATCH=…` | Downloads a match into `data/videos/<id>/` (`video.mp4`, `proxy.mp4`, `video.json`) |
| `make coverage MATCH=…` | Coverage pass, then the review video at `data/matches/<id>/review/coverage.mp4` |
| `cd ml && uv run saha run-match <id> --stage detect --stage track [--start S --duration D]` | Detects (saved per minute, resumable) and tracks people over a match or an excerpt; a full match runs in Colab. `saha render tracks <id> [--start S --duration D]` draws the review video |
| `make sample-frames NAME=… COUNT=… HOLDOUT=…` | Picks varied frames to label into `data/datasets/`; `HOLDOUT` more go to `<name>-holdout`, labeled from scratch and never trained on. Golden labels: `saha sample-frames --name … --golden` (an even grid) |
| `cd ml && uv run saha ball sample-clips --name … --fast N --crowded N --open N --near N --foot N --holdout N [--match <id>]` | Picks 3-second clips from tracked matches for labeling the ball (one point per frame; from a test match, every clip goes to one held-out dataset; `foot` clips need `saha ball find-feet <run>` first, which runs a ball model over the training matches for moments where its dot is on a player's feet while the detector saw the ball elsewhere); `saha ball prefill <dataset> [--model <run>]` pre-fills them from the ball path (rebuilt with a ball model's dots, with `--model`) and the detector's confident sightings; `saha cvat push`/`pull` handle them (one CVAT job per clip) |
| `cd ml && uv run saha ball train <run> [--dataset …] [--resume <run>/<folder>]` / `saha ball eval [--model <run>] [--on validation]` | Trains the multi-frame ball model (WASB's network) on the labeled clips (`--dataset` picks other ones, e.g. to compare with less data; `--resume` continues a stopped run from its `last.pt`), in Colab with `notebooks/colab/train_ball.ipynb`; scores the ball path, the detector's ball and trained models on the held-out clips, plus the path rebuilt around each clip with and without the model's dots (report in `data/reports/ball/`); `--on validation` scores one model on its own validation clips instead, with its dots starting ball tracks and not, to choose the ball step's settings |
| `make cvat-up` / `make cvat-down` | Start or stop CVAT at http://localhost:8080; `saha cvat push <dataset> [--prefill]` uploads frames (and pre-filled boxes); `saha cvat pull <dataset>` saves the labels |
| `cd ml && uv sync --group train` | Adds RF-DETR's training code (for `saha detect train`, run in Colab); `make setup` installs the detector itself |
| `cd ml && uv run saha detect bakeoff [--only <name>]` | Scores the detectors in `configs/detect.yaml`, pretrained and fine-tuned, on the trial and held-out frames; report in `data/reports/detect/` |
| `cd ml && uv run saha detect train <run>` | Fine-tunes a detector on the labeled batch (`train` in `configs/detect.yaml`); weights in `models/<run>/<date>_<tag>/`. Runs in Colab with `notebooks/colab/train_detector.ipynb` |
| `cd ml && uv run saha detect prefill <dataset>` | Pre-fills a dataset's boxes and roles with the detector, to correct in CVAT; refuses held-out frames, and golden ones unless `--allow-golden`. Boxes clearly outside the boards are dropped; `saha detect drop-outside <dataset>` does that for a task already in CVAT |
| `cd ml && uv run saha progress` | Adds every measured result on disk (reports, training runs in `models/`, tracking runs) to the accuracy history and rewrites [docs/metrics.md](docs/metrics.md). Bakeoffs, `saha ball eval` and tracking runs do it themselves when they finish |
| `cd ml && uv run saha --help` | Shows the pipeline CLI |

## Layout

- `ml/saha_ml/schemas/`: the data contract, which is the source of truth.
- `ml/configs/`: YAML configs: pitch, rules, and one file per stage (`ingest`, `quality`, `sampler`, `golden`).
- `ml/saha_ml/<stage>/`: one package per pipeline stage. Most stay empty until their phase.
- `packages/contract/`: generated JSON Schema, zod validators and TS types, plus the synthetic fixture matches.
- `apps/web/`: the website and REST API (Next.js, Drizzle, Postgres). Reads go through `src/lib/queries.ts`; see [its README](apps/web/README.md).
- `docs/`: the brief, [project facts](docs/project-facts.md), [data contract](docs/data-contract.md), [storage](docs/storage.md), [licenses](docs/licenses.md), [ADRs](docs/adr/), and the [ball review](docs/ball-review.md) (results by clip type against published work, and what to improve).

## Rules

- **The repo is public.** No videos, frames, datasets, weights, real player data or secrets in git. Large files go in `data/` and `models/`, which are gitignored (see `docs/storage.md`).
- **Ask first** before:
  - GPU runs over about an hour;
  - paid services;
  - contract changes;
  - deleting data;
  - libraries with license implications.
- **Never invent numbers.** Anything not measured is `null` or "unavailable". Open questions are listed in `docs/project-facts.md`.
- **Keep every measured result** (captain's request, 2026-12-08), so progress shows: [docs/metrics.md](docs/metrics.md), written from `docs/metrics.jsonl`, one line per result, only ever added to. A new kind of evaluation (`saha eval` too) must add its results there. Commit both files after a run. Never edit either by hand.
- Thresholds and paths go in YAML configs, not in code.
- Never edit generated files by hand. Run `make contract` or `make fixtures` instead; tests fail when the generated files are stale.
- A new dependency needs a one-line reason in its commit and a row in `docs/licenses.md`.
- Use one branch per phase (`phase-<id>`), merged by pull request. Start each phase by restating its goal and "done when". End it with evidence.
