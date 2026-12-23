# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**M3 (pitch registration + minimap) started on 2026-12-14** on branch `phase-m3`. Phase 0, M1, W1 and M2 are merged into `main` (M2 in PR #5).

- **Goal:** place every detection on the pitch in meters, frame by frame, with a confidence. That takes:
  - a per-frame mapping from our own pitch keypoints;
  - a minimap video and a line-reprojection overlay;
  - per-player visibility %;
  - the on-turf filter, which drops spectators and people behind the boards.
- **Done when** (brief): reprojection error and visibility % are reported, the minimap looks plausible to the captain, and low-confidence frames are flagged.
- **Plan (proposed 2026-12-14; an ADR once the first labels confirm it):**
  - The phone sits on an auto-tracking gimbal at a fixed spot (near boards, halfway line). It turns and **zooms by itself** as it follows the ball (captain, 2026-12-14).
    - The camera movement shows this too: the scale holds while the camera is still and changes as it turns.
    - An earlier reading of the same numbers as "no zoom" was wrong.
  - So each frame's view is four numbers: three angles (pan, tilt, roll) and the zoom. Position and lens distortion are fixed per mounting: per match, and again after a halftime remount.
  - Two keypoints fix a frame in principle; a free homography needs four.
  - The steps: keypoint model → camera numbers → smoothing over time. Where too few points show, the measured camera movement (`camera/`, which includes the scale) carries them.
- **Markings seen in the footage, on both pitches:**
  - the halfway line and the centre circle;
  - a rectangular box in front of each goal;
  - a full-width line in each half;
  - short white dashes across the turf by the near boards.
  - a square at the far boards around the halfway line, with a short white line between it and the boards. The square is yellow on the flags pitch and white on the other (captain, 2026-12-15), and its crossing with the halfway line is `yellow_halfway_far` on both.
  - The flags pitch also has a yellow rectangle by the near boards at the bench end.
  - Open: what the dashes and the other yellow marks are.
  - The captain paced it heel to toe (2026-12-17): about 56 × 25 m, not the venue's 130×60 ft. The labeled frames agree. **These paced counts are what we use: no taping for now** (captain, 2026-12-22). See `configs/pitch/home_arena.yaml`.
- **Keypoint labels:**
  - The CVAT project **Pitch keypoints (M3)** has one point label per keypoint of `home_arena.yaml`. Rules are in docs/labeling.md, "Pitch keypoints".
  - `saha sample-frames --pitch` marks a dataset's kind, so push and pull go to that project.
  - x = 0 is the goal on the camera's left.
  - The centre circle's left and right points were dropped (nothing marks them): 23 keypoints.
  - First a trial of about 20 frames, as in M1 and M2, to time it and check the point list. Then the main batch (tasks 15 and 16, 80 frames, labeled by 2026-12-21), plus 48 golden frames for the reprojection error (task 17, docs/evaluation.md).
  - **Every labeling task is pre-filled for the captain to check, golden and held-out ones included** (captain, 2026-12-21). The golden pitch frames are pre-filled by hand, not by a model.
  - All pulled on 2026-12-21: trial 158 points, tasks 15 and 16 681, golden 426 (48 frames).
- **Keypoint model** (`saha pitch train`, `configs/keypoints.yaml`, `saha_ml/pitch/`):
  - A heatmap and an offset per keypoint, on an ImageNet-pretrained ResNet-50 from torchvision with a small feature pyramid; no new library.
  - It trains on 768×432 crops of the frame shrunk to 1280 wide, since a whole frame doesn't fit a GPU's memory, and is watched on whole frames.
  - Trained in Colab (`notebooks/colab/train_keypoints.ipynb`): on the Colab disk, and only the finished run (`best.pt` ≈ 100 MB, `train.json`) goes to Drive, as Drive has about 1 GB free (2026-12-21).
  - **`kp-r50-1280/2026-12-22_v1`** (Colab, 150 epochs, 22.5 min; weights on the Mac and in Drive): its own validation F1 94.1, median error 2.9 px (best epoch 96, threshold 0.20).
  - Golden frames (`saha pitch eval`, recorded 2026-12-22): recall 92.2, precision 92.7, median error 2.3 px; every frame has at least 4 right keypoints. Occluded points are the weak spot (59% found).
  - A check that uses no model found 4 golden points and 4 training points with the wrong side's name (docs/evaluation.md). They were renamed in CVAT (tasks 16 and 17, re-pulled 2026-12-22) and jobs 126–128 marked completed. The next training run gets the fixed v1-flags labels.
- **Camera fit** (`--stage pitch-keypoints --stage camera-fit`, `saha pitch eval-fit`; docs/evaluation.md):
  - Per mounting: the camera's position, its lens and the strip of turf the near boards hide (about 1.1 m). Lines meeting the near boards seem to end there, and the labels mark that spot.
  - Per frame: pan, tilt, roll and zoom. Where keypoints are few, the measured camera movement carries the camera, and frames carried over about 1 s are flagged.
  - Settings chosen on `2026-11-11`.
  - Golden (recorded 2026-12-22): position error median 0.18 m (p90 0.61), reprojection 3.3 px, 0.3% of frames flagged. Every paced proportion agrees with the footage within 1.4%.
  - The far square's side is fitted at 1.7–2.0 m from the far boards. The pitch config's `boundary_inset_m` is still the 0.5 placeholder; the captain paces it (row L of the measuring sheet).
  - Fitted on all five matches, one mounting each. On the flags pitch the near boards hide 0.7–0.85 m and the camera is 2.7–2.9 m up. `2026-12-09` (the camera often lost the ball) has 6.4% of frames flagged; the others 0–0.6%.
  - A remount needs two windows in a row that agree on a new spot (`remounts` in `fit.py`). Before that rule, one badly solved first or last window split off a few minutes as a remount (`2026-12-09`, `2026-12-02`).
- **Positions and the on-turf filter** (`--stage positions`, `configs/positions.yaml`; docs/evaluation.md):
  - People are placed by their feet. Where the feet are at the near boards or below the picture, the head decides (1.75 m up, 0.2 m or more in from the near boards). Feet past the far or end boards, or behind a rounded corner (radius 7.8 m, paced; standard arenas use 6.1–8.5 m), are kept only in a track that is mostly on the turf.
  - Chosen on the labeled detector frames of `2026-11-11` and `2026-12-02`, and checked on `2026-11-26`. Four labeled boxes of `2026-11-26` in `2026-12-04_detect-v1` are people behind the glass, outside the boards: label mistakes.
  - Golden (`saha eval`, 2026-12-22): people kept on the turf, recall 97.3 and precision 97.1 (before the filter: 97.3 and 94.8).
  - Each track is smoothed over time (a Kalman smoother: steps faster than 10 m/s go from 9.4% to 0.5% on `2026-11-11`). Feet inside a nearer player's box (9.5–11.6% of boxes, maybe hidden, placed too far) count 2 m more uncertain: speeds over 10 m/s 0.39% → 0.08%, and the most distance can be too high goes from 5–7% to about 2%. A track is cut where it jumps to another player (fast, and the dot and the head both move 3 m or more): 40–75 cuts a match, about 7 in 12 real swaps by eye; the rest are hidden feet. The tracker's number stays, with a `piece` (283, 283b on the minimap), and M4 names pieces. The ball is trusted only in a stretch of sightings whose median confidence is 0.5 or more (the camera looking for the ball picks up shoes and painted spots), and smoothed on the turf. A ball in the air, or lost for up to 4 s (often a high ball the camera didn't follow), is drawn on the straight line from where it was last on the turf to where it was next: a grey ring on the minimap when it wasn't seen. Where its landing isn't seen, the minimap draws the camera's line of sight to it, dashed: placing a flight from one camera was tried three ways and missed by more than leaving the ball where it was kicked (docs/evaluation.md).
- **Ball path fix** (track stage, 2026-12-23): around a kick, two ball tracks that overlap by a few frames used to lose the shorter one whole (18–33 stretches a match; golden 2:17–2:20). The earlier one is now cut where the next starts. Held-out clips: F1 85.9 → 88.1 with v3's dots, 82.3 → 84.3 alone; golden match ball 90.0 → 93.0 (docs/ball-review.md). All five matches re-tracked; people tracks unchanged.
- **Minimap** (`saha render minimap`): 5-minute excerpts for the captain to judge, at `data/matches/<id>/review/minimap_<start>s.mp4` for `2026-10-21` (from 120 s, with flagged frames), `2026-11-11` and `2026-12-02` (from 600 s).
- **Visibility** (positions stage, in the accuracy history): 59–66% of the 12 players are seen at a time (53% on `2026-12-09`), and 42–47% of the pitch is in the picture. The corners on the camera's side are seen least (16–36%). Per player waits for identities (M4).
- Next: the captain judges the minimap excerpts and paces row L. Then M3's evidence and its PR.

### M2 results (merged 2026-12-14)

- **Detector:** RF-DETR Large at 1280 px, fine-tuned on our labels (ADR 0007). Weights: `models/rfdetr-l-1280/2026-12-05_v1/` (on the Mac and in Drive). Ultralytics was removed.
- **Ball:**
  - The track stage links the detector's balls and a ball model's dots into one path (`track/ball.py`): short gaps filled, long ones `in_gap`.
  - The ball model is WASB's network trained on our clips, `wasb-1024/2026-12-13_v3` (`ball_model.run` in `track.yaml`). WASB's weights and every model trained from them stay private.
  - Its dots exist for the golden match and two excerpts: `2026-11-11` minutes 32–44 and `2026-12-09` minutes 0–14. The `ball-model` stage over the training matches can wait until their events are computed.
  - Fast balls are the weak spot (docs/ball-review.md).
- **People:**
  - BoT-SORT with camera-motion compensation (ADR 0008). The camera's movement is measured once per match into `data/matches/<id>/camera/`.
  - All five matches are tracked with it: 23–38% fewer tracks than ByteTrack.
  - Tracks still end when a player leaves the frame: re-identification is M4.
  - Earlier outputs are kept beside the current ones: `track_detector_only/` and `review/*_bytetrack.mp4`.
- **Golden match `2026-10-21`** (`saha eval`; CVAT task 4, reviewed by the captain):
  - Detector: person AP 99.6 (pretrained 85.1), goalkeeper 86.4, referee 85.7, ball 95.3.
  - People kept by the track stage: recall 97.3, precision 94.8.
  - The match ball per frame: F1 90.0 (the path with v3's dots).
  - The labels started from the detector's boxes, which favours it a little.
- **26 held-out ball clips** (`eval.datasets`): F1 85.9 for the path with v3's dots, 84.1 for v3 alone, 82.3 for the path alone.
- **CVAT tasks:**
  - 4: golden boxes.
  - 5–13: ball clips: trial (5–6), `ball-v1` (8 and 7, held out), `near` (9), `fast` (10), `test` (11, held out), `foot` (12), `yellow` (13).
- **Colab and Drive:** a private `My Drive/soccer-analysis/` folder holds `data/` and `models/`. Training uses `notebooks/colab/train_detector.ipynb` and `train_ball.ipynb`. Drive filled up once (2026-12-13), so after big copies check the DriveFS log for `QUOTA_EXCEEDED`.
- **Known gaps:**
  - People outside the boards are kept (M3's on-turf filter).
  - A referee in a kit colour the detector hasn't seen is called a player: the referee wore yellow on `2026-12-09` (M4's kit-colour clustering).
  - Swaps can't be measured until M4's identity labels.

### Settled

- **Rules** (captain, 2026-12-14; `configs/rules/halisaha_6v6.yaml`, docs/project-facts.md):
  - The ball stays in play off the boards.
  - The net is out: the other team kicks in from the spot.
  - Behind the goal: a corner if the defence touched it last, a goal kick if an attacker did. Past the curved corner points, it's a kick-in.
  - Subs are rolling.
  - A team 3 goals behind gets one extra player (at most 7 a side), and a blue card sends a player off for 2 minutes. So tracking takes everyone on the turf, never a fixed 6.
  - Penalties come only in tied playoff games, and aren't tracked.
  - The pitch is about 56 × 25 m (paced, 2026-12-17; docs/project-facts.md). No taping for now (captain, 2026-12-22), so meter-based stats stay "estimated scale".
  - **Both pitches are the same size** (captain, 2026-12-11, again 2026-12-17). One pitch config serves both; never treat them as different sizes.
- **Matches:**
  - Five are ingested: `2026-12-02`, `2026-11-26`, `2026-11-11` and `2026-12-09` for training, and `2026-10-21`, the golden match (`ml/configs/golden.yaml`).
  - The first three use a white ball; `2026-12-09` and the golden match a yellow one.
  - `2026-12-02`, `2026-11-26` and `2026-12-09` are on the pitch with the flags. `2026-11-11` and the golden match are on the other one.
  - **Never train or tune on the golden match.**
  - `2026-12-09` was a test match until 2026-12-12, so its 12 test clips (`2026-12-12_ball-test`, CVAT task 11) stay held out (docs/evaluation.md).
- **Website:** runs on demo data (ADR 0006). English by default, Turkish under `/tr`; `make dev` serves it on port 3030.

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
| `cd ml && uv run saha run-match <id> --stage detect --stage ball-model --stage track [--start S --duration D]` | Detects (saved per minute, resumable), runs the ball model in `track.yaml` (`ball_model.run`; also per minute) and tracks people (BoT-SORT, with the camera's movement measured once on the proxy) and the ball over a match or an excerpt; a full match's detection runs in Colab. `saha render tracks <id> [--start S --duration D]` draws the review video |
| `make sample-frames NAME=… COUNT=… HOLDOUT=…` | Picks varied frames to label into `data/datasets/`; `HOLDOUT` more go to `<name>-holdout`, labeled from scratch and never trained on. Golden labels: `saha sample-frames --name … --golden` (an even grid). `--pitch` makes frames for pitch keypoints, which `saha cvat push` sends to the pitch project |
| `cd ml && uv run saha ball sample-clips --name … --fast N --crowded N --open N --near N --foot N --holdout N [--match <id>]` | Picks 3-second clips from tracked matches for labeling the ball (one point per frame; from a test match, every clip goes to one held-out dataset; `foot` clips need `saha ball find-feet <run>` first, which runs a ball model over the training matches for moments where its dot is on a player's feet while the detector saw the ball elsewhere); `saha ball prefill <dataset> [--model <run>]` pre-fills them from the ball path (rebuilt with a ball model's dots, with `--model`) and the detector's confident sightings; `saha cvat push`/`pull` handle them (one CVAT job per clip) |
| `cd ml && uv run saha ball train <run> [--dataset …] [--resume <run>/<folder>]` / `saha ball eval [--model <run>] [--on validation]` | Trains the multi-frame ball model (WASB's network) on the labeled clips (`--dataset` picks other ones, e.g. to compare with less data; `--resume` continues a stopped run from its `last.pt`), in Colab with `notebooks/colab/train_ball.ipynb`; scores the ball path, the detector's ball and trained models on the held-out clips, plus the path rebuilt around each clip with and without the model's dots (report in `data/reports/ball/`); `--on validation` scores one model on its own validation clips instead, with its dots starting ball tracks and not, to choose the ball step's settings |
| `make cvat-up` / `make cvat-down` | Start or stop CVAT at http://localhost:8080; `saha cvat push <dataset> [--prefill]` uploads frames (and pre-filled boxes); `saha cvat pull <dataset>` saves the labels |
| `cd ml && uv run saha eval <match>` | Scores the pipeline on a golden match's reviewed boxes (`golden.yaml` `eval`): detectors, people kept by the track stage, the match ball per frame; report in `data/reports/eval/`, results in the accuracy history. Needs every CVAT job of the task marked completed before `saha cvat pull` |
| `cd ml && uv sync --group train` | Adds RF-DETR's training code (for `saha detect train`, run in Colab); `make setup` installs the detector itself |
| `cd ml && uv run saha detect bakeoff [--only <name>]` | Scores the detectors in `configs/detect.yaml`, pretrained and fine-tuned, on the trial and held-out frames; report in `data/reports/detect/` |
| `cd ml && uv run saha detect train <run>` | Fine-tunes a detector on the labeled batch (`train` in `configs/detect.yaml`); weights in `models/<run>/<date>_<tag>/`. Runs in Colab with `notebooks/colab/train_detector.ipynb` |
| `cd ml && uv run saha pitch train <run> [--epochs N] [--resume <run>/<folder>]` | Trains the pitch keypoint model (`train` in `configs/keypoints.yaml`) on the labeled keypoint frames, never golden ones; weights in `models/<run>/<date>_<tag>/`. Runs in Colab with `notebooks/colab/train_keypoints.ipynb` |
| `cd ml && uv run saha pitch eval <run>/<folder> [--match <id>]` | Scores a trained keypoint model on the golden match's pitch keypoints (`eval.pitch` in `configs/golden.yaml`) at the threshold it chose in training: recall, precision, error, frames with 2+ and 4+ right keypoints, and every frame drawn. Report in `data/reports/pitch/`, results in the accuracy history. Needs every CVAT job of the task marked completed before `saha cvat pull` |
| `cd ml && uv run saha run-match <id> --stage pitch-keypoints --stage camera-fit [--start S --duration D]` | Runs the keypoint model in `keypoints.yaml` (`run`) over a match, every 3rd frame, saved per minute and resumable (about 50 min a match on the Mac), then fits every frame's camera (`configs/camera_fit.yaml`): position, lens and the strip the near boards hide, per mounting; pan, tilt, roll and zoom per frame, carried by the measured camera movement where keypoints are few; a confidence and a flag per frame. Output in `data/matches/<id>/pitch_keypoints/` and `camera_fit/` |
| `cd ml && uv run saha pitch eval-fit <match> [--dataset <name>]` | Scores a match's camera fit on labeled keypoint frames: the golden match's own, or a training dataset as a development check. Position error in meters, reprojection error in pixels, a floor from refitting each frame to its other labels, every frame drawn. Report in `data/reports/camera_fit/`, results in the accuracy history |
| `cd ml && uv run saha run-match <id> --stage positions` | Places the track stage's people and the ball on the pitch in meters with the fitted cameras (`configs/positions.yaml`; seconds). People are placed by their feet, or by their head where the feet are at the near boards or out of frame, and only those on the turf are kept. Each track is smoothed over time, and cut into pieces where it jumps to another player; a ball in the air or lost (up to 4 s) is shown between where it was last on the turf and where it was next. Also measures visibility: players seen, pitch in the picture, `coverage.png`. Output in `data/matches/<id>/positions/`; visibility goes to the accuracy history, and `saha eval` scores the people kept on a golden match |
| `cd ml && uv run saha render minimap <id> [--start S --duration D]` | Review video of pitch registration: the fitted pitch lines on the video (red where flagged), and the pitch from above with the people kept (role colours), the people dropped (grey) and the ball (a grey ring where it was lost and bridged). Written to `data/matches/<id>/review/minimap*.mp4` |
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
