# 0007. Detector choice by measurement

- Status: Accepted. Both rounds are done: **RF-DETR Large at 1280 px, fine-tuned on our labels, is the detector** (2026-12-06). The ball also gets its own model, trained on our clips (see below)
- Date: 2026-12-04
- Supersedes steps 1–2 of [0002](0002-detector-licensing.md)

## Context

ADR 0002 asked the captain to choose between two paths: license this repository under AGPL-3.0 to use Ultralytics YOLO, or use a permissively licensed detector such as RF-DETR. The captain's answer (2026-12-04) was that licensing isn't a concern for now, and that we should go with the best-performing option.

Published benchmarks don't settle that question for us:

- They come from the vendors, and are measured on COCO or Roboflow's RF100-VL.
- None of them covers a 13 px ball in wide-angle indoor footage.

## Decision

**Pick the detector by measurement on our own labeled frames, in two rounds.** The golden matches are never used (`load_labeled_frames` refuses them).

1. **Round 1, pretrained COCO weights.** `saha detect bakeoff`, scored on the 24 trial frames. Done; results below.
2. **Round 2, fine-tuned.** Both families are trained on the same M2 labels and scored on held-out frames from the training matches. The winner is chosen on the criteria below. The M2 batch (2026-12-04) has two parts:
   - **Training:** `detect-v1`, 200 frames. RF-DETR-L 1280 pre-fills the boxes and the captain corrects them (`saha detect prefill`).
     - The detector also boxes people and balls outside the boards, which aren't labeled. Boxes clearly outside are dropped first (`drop_outside` in `configs/detect.yaml`): the feet are more than 100 px outside the visible pitch with little turf around them. A ball is dropped only if no pitch lies below it, because a ball held or in the air sits above the turf line.
     - Measured on the 64 frames labeled from scratch, the rule dropped 91 of 128 wrong person boxes and 1 of 7 wrong balls. It dropped none of the 504 real people or 34 real balls.
     - At 25 px it dropped more, but near the line are people the captain labels (a referee at the gate) and yellow balls held above the pitch.
     - The threshold was chosen on those test frames. That is acceptable here, because the rule only shapes pre-filled training labels, which the captain corrects anyway; models are never scored with it.
     - On `detect-v1` it removed 263 of the 2,082 pre-filled boxes (256 people, 7 balls) before correction.
     - **Role assist (2026-12-05).** The captain corrected frames 0–64 and asked for help with the rest. Their main changes were players to goalkeeper (42) and to referee (42), and gloves taken for balls.
       - For frames 65–199, a pre-filled `player` became `goalkeeper` or `referee` when at least 3 of the 5 labeled people with the most similar shirt colours (same match) agreed. At most 1 referee and 2 keepers per frame; the most confident are kept.
       - A ball at a goalkeeper's hands is deleted.
       - Testing on the 1,061 labeled people (trial, held-out and frames 0–64), with each frame's people hidden and predicted from the other frames:
         - goalkeepers: found 55 of 93, with 4 wrong calls;
         - referees: found 63 of 75, with 8 wrong calls;
         - gloves: the hands rule catches 4 of the 7 deleted balls, and would delete 1 of 84 real balls.
       - Applied: 71 keepers and 75 referees, no balls deleted. The captain reviews every frame.
       - The script and a record of every change (`assist.py` with `assist_people.py`, and `assist.json`) are kept with the dataset. It isn't part of the pipeline, because the fine-tuned detector predicts the roles itself.
       - Orange marks the referee in one match only: 88% of referees in 2026-11-11, but 0% in the other two.
   - **Test:** `detect-v1-holdout`, 40 frames picked in the same run and set aside at random, plus the 24 round-1 trial frames. All are labeled from scratch, because frames pre-filled by one model would tilt a test towards it. The trial frames also give a direct before-and-after against the round-1 table. No test frame is within 6 s of a training frame.
   - **Training** (`saha detect train <run>`, the `train` block in `configs/detect.yaml`):
     - Both families start from their COCO weights and learn four classes: player, goalkeeper, referee and ball.
     - 15% of each match's frames are set aside (seeded) to watch training and keep the best epoch. They are not the test.
     - Held-out, golden and scoring datasets are refused.
     - Runs in Colab (`notebooks/colab/train_detector.ipynb`), with a short timing run first.
   - **Scoring** (`saha detect bakeoff`, on the Mac, so the speeds compare with round 1):
     - All 64 test frames (the trial plus the held-out set).
     - Fine-tuned models are also scored per role.
     - Where a fine-tuned model gives one person two roles (boxes overlapping at IoU 0.7 or more), only its most confident role counts, as in the pipeline.
     - A model is refused on any dataset or frame it was trained or watched on.

   The criteria, in order:
   1. ball AP and recall, first;
   2. then person AP per class (player, goalkeeper, referee);
   3. then speed, as long as a match can be processed in Colab in reasonable time.

**Candidates:**

- Ultralytics **YOLO26** m, l and x (AGPL-3.0).
- **RF-DETR** Medium and Large (Apache-2.0).
- RF-DETR's XL, 2XL and small "plus" models are out. Their license (PML-1.0) requires a Roboflow platform plan and allows built-in usage tracking. Adding them needs the captain's OK, because it means an account with an outside service.

**Both libraries stayed in the `bakeoff` dependency group** until round 2 was done. The winner then moves to the main dependencies and the other is removed. Had Ultralytics won, this repository would have needed an AGPL-3.0 LICENSE file (ADR 0002). RF-DETR is Apache-2.0, so it doesn't.

**Privacy and hygiene:**

- Ultralytics' usage analytics are switched off (`sync=False`), and so are its runtime pip installs (`YOLO_AUTOINSTALL=false`).
- Weights live in `models/pretrained/` (gitignored).
- The detector sits behind `saha_ml.detect` (ADR 0002, step 3).

## Round 1 results (2026-12-04)

The test set was 24 frames from 2026-11-11, 2026-11-26 and 2026-12-02, with 202 people and 17 balls, on the Mac's GPU (MPS). The full report is in `data/reports/detect/` (gitignored).

| Candidate | Person AP | Ball AP | Ball recall (any) | Ball precision at 0.3 | ms / frame (Mac) |
|---|---:|---:|---:|---:|---:|
| yolo26x, 640 | 59.8 | 50.6 | 64.7 | 61.5 | 45 |
| yolo26x, 1280 | 64.0 | 72.3 | 82.4 | 76.9 | 167 |
| yolo26x, 640, tiled 3×2 | 47.7 | 76.0 | 94.1 | 63.2 | 415 |
| yolo26x, 1280, ball also from tiles | 64.0 | 80.5 | 94.1 | 68.8 | 1879 |
| rfdetr-L, 704 | 68.3 | 68.6 | 76.5 | 84.6 | 63 |
| **rfdetr-L, 1280** | **68.1** | **81.5** | **94.1** | **91.7** | **217** |
| rfdetr-L, 704, tiled 3×2 | 52.1 | 84.1 | 100.0 | 68.2 | 430 |
| rfdetr-L, 1280, ball also from tiles | 67.9 | 78.9 | 94.1 | 70.6 | 1553 |

Smaller sizes are in the report: yolo26m and yolo26l at 640, and rfdetr-M at 576. Each scored below the largest model of its family.

**What we read from it:**

- **People:** RF-DETR is ahead by 4–8 AP points at every input size. With 202 boxes, that gap is meaningful.
- **Ball:** RF-DETR is ahead or level at every like-for-like setting. With 17 balls, one ball is 5.9 points, so only large gaps count.
- **Input size matters most for the ball.** Going from the default size to 1280 px raises ball AP by 13–22 points for both families.
- **Tiling hurts people.** A player cut by a tile edge yields extra partial boxes. When tiling is used, people should come from the whole frame.
- **Two balls are missed by every candidate:** one against a player's foot near the camera, and one at a far player's feet. Fine-tuning has to fix cases like these.

So round 1 favours RF-DETR, with Large at 1280 px as the best single setup. These are COCO weights, though, and fine-tuning can change the order. Round 2 decides.

## Round 2 results (2026-12-06)

Both models were fine-tuned in Colab on an A100, from their COCO weights, on the same 170 frames, with the same 30 set aside to keep the best epoch.

- **RF-DETR Large:** 60 epochs, 37.6 min; best epoch 22.
- **YOLO26x:** 100 epochs, 21.4 min; best epoch 84.

The test was all 64 test frames: 514 people (431 players, 50 goalkeepers, 33 referees) and 46 balls, on the Mac. The report is `data/reports/detect/bakeoff_20261206T002029Z/`.

| Candidate | Person AP | Person precision at 0.3 | Ball AP | Balls found (any) | Balls at 0.3: found / wrong | ms / frame (Mac) |
|---|---:|---:|---:|---:|---:|---:|
| yolo26x-1280, pretrained | 71.0 | 69.6 | 68.8 | 38 | 31 / 13 | 217 |
| rfdetr-l-1280, pretrained | 78.4 | 65.9 | 77.6 | 43 | 34 / 7 | 249 |
| yolo26x-1280, fine-tuned | 85.3 | 88.2 | 82.8 | 39 | 38 / 1 | 215 |
| **rfdetr-l-1280, fine-tuned** | **86.7** | 88.0 | **85.5** | **42** | 36 / 4 | 253 |

Per role, fine-tuned (AP, then found of labeled):

| Candidate | Player | Goalkeeper | Referee |
|---|---|---|---|
| yolo26x-1280-ft | 85.7 (381 of 431) | 58.5 (35 of 50) | 79.2 (31 of 33) |
| **rfdetr-l-1280-ft** | **87.2** (389) | **61.3** (34) | **84.5** (30) |

**Decision: RF-DETR Large at 1280 px, fine-tuned.** It leads on both criteria that rank above speed:
1. **Ball:** higher AP, and it sees 3 more of the 46 balls at any confidence, which is what the tracker needs.
2. **People:** higher AP for players, goalkeepers and referees.

Each gap is a few boxes on its own, but they all point the same way, and the same order held in round 1. YOLO is about 15% faster on the Mac. Neither has been timed on a full match in Colab yet. At the 0.3 cut-off YOLO draws fewer wrong balls; cut-offs are tuned later, with the tracker.

**What fine-tuning changed:**
- Person precision went from 66–70% to 88%: the models mostly stopped boxing people outside the boards.
- Ball AP rose by 8–14 points.

**Still weak:**
- **Goalkeepers:** about 34 of 50 found. Keeper kits differ in every match, and the batch had about 120 keepers. Voting on the role over a whole track, and more keeper labels, should help.
- **The 24 trial frames** score far below the 40 held-out frames for every model, pretrained and fine-tuned (fine-tuned RF-DETR: person AP 72.9 vs 96.9). So the frames or their labels differ, not the models. To be looked at.

## A separate ball model (captain, 2026-12-04)

The captain chose a dedicated model for the ball, separate from the one for people. Ball specialists such as the TrackNet family, WASB and TOTNet read several consecutive frames at once and output a heatmap of where the ball is. Seeing motion helps with exactly the balls single-frame detectors miss: small, blurred, or half hidden.

**WASB's ready-made soccer model, tested on the same 24 frames (2026-12-04).** WASB is from BMVC 2023; its code is MIT and pinned in `configs/detect.yaml`. For each labeled frame, its neighbours were read from the video. They match the labeled JPEGs to within 1.3 grey levels on average.

| Candidate | Ball AP | Ball recall (any) | Ball recall at 0.3 | ms / frame (Mac) |
|---|---:|---:|---:|---:|
| wasb, 512 × 288 (its own setting), frames t-1..t+1 | 1.1 | 35.3 | 0.0 | 68 |
| wasb, 512 × 288, frames t-2..t | 3.7 | 35.3 | 5.9 | 68 |
| wasb, 1024 × 576, t-1..t+1 | 6.9 | 64.7 | 23.5 | 590 |
| wasb, 1536 × 864, t-1..t+1 | 0.9 | 70.6 | 11.8 | 1678 |

It doesn't transfer to our footage. It makes many confident false detections: at 1536 px, a median of 8.5 per frame above 0.3, and up to 76. On a frame with a clearly visible 25 px ball, its heatmap read 0.009 at the ball, and its strongest spot (0.39) was on the far wall.

The pre- and post-processing follow the authors' code: resize to 512 × 288, RGB, ImageNet normalisation, three frames stacked, sigmoid heatmaps, blob centres. So the cause is the training data, not the setup. Its soccer weights come from four fixed-camera clips of one outdoor stadium (D'Orazio et al., 2009), far from a wide-angle indoor arena with boards, glass and lights.

**Plan for the ball, so that a specialist is trained on our footage:**

1. **Fine-tune the single-frame detector** (round 2) on the M2 batch. People need it anyway, and it gives a strong ball baseline.
2. **Pre-fill the ball** on short clips of consecutive frames with that detector. The captain corrects the positions; a ball is one point per frame, faster than boxes.
3. **Train a multi-frame ball model on those clips.** We'd use WASB's network. Its repository has a trainer, but it is tied to its own datasets and to NVIDIA GPUs, so we write a small training loop that follows its setup (targets, loss, learning rate; `saha ball train`, 2026-12-08), with TOTNet's MIT-licensed trainer as a reference. Then compare it with the fine-tuned detector's ball on held-out frames.

The ball used downstream comes from whichever of the two scores better. The trackers and the event engine use the ball and people outputs together, as described in the brief, M2 step 3 and §7.

## Consequences

- The labels the captain draws in M2 serve both families. Nothing is labeled twice.
- Round 2 costs two training runs in Colab instead of one. Any run longer than about an hour is cleared with the captain first.
- Every candidate and threshold lives in `ml/configs/detect.yaml`, so re-running the comparison after new labels or library versions is one command.
