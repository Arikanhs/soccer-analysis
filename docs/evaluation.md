# Evaluation: the golden set

Every accuracy number we publish comes from matches labeled entirely by hand and kept out of training and tuning (brief §7.9 and §11). They're listed in `ml/configs/golden.yaml`, and `saha sample-frames` refuses to take training frames from them.

## Choosing the matches (Phase M1)

Pick 1–2 **typical** matches: our usual venue and camera spot, both full halves, normal lighting, kits that are easy to tell apart. A second match with similar kits, or a different venue, would be a useful extra check, but only once the first is done.

**Don't pick a match we have already worked on.** The coverage rules were adjusted after looking at 2026-12-02, and all three ingested matches feed the first labeling batches. The golden match should be a new one.

**Chosen: `2026-10-21`** (captain, 2026-12-03). A full recording (47:47, both halves) on the second pitch, with white and dark kits and a referee in purple. We play on both pitches, so a second golden match on the usual pitch (with the flags) is the natural next one, once the first has its M2 labels. Partial recordings (for example one cut short when the phone's battery ran out) don't qualify.

## What gets labeled, and when

The work is spread over the phases that need it. Nothing here has to happen at once.

| Phase | Labels | Used to measure |
|---|---|---|
| M2 | Boxes on 1 frame every 10 s (287 frames for 2026-10-21), same rules as [labeling.md](labeling.md) | Detection mAP per class and **ball recall** |
| M3 | Pitch keypoints on about 50 of those frames | Homography reprojection error (m) |
| M2–M4 | Tracks: who is who, on short clips | Tracking IDF1 / HOTA |
| M4 | Identity of every player in those frames | Identity accuracy |
| M5–M6 | Every touch, pass (✓/✗), shot, duel (outcome) and goal, with its time | Event precision and recall within a time tolerance, plus per-player count error on each priority stat |

How detections are matched to labels (IoU for people, centre distance for the ball) is set in `ml/configs/detect.yaml` (`eval`) and shared by the detector comparison and `saha eval`.

### M2 boxes: sampled on a grid, pre-filled (2026-12-06)

- `saha sample-frames --name golden-boxes --golden` takes every frame on the grid in `configs/golden.yaml` (`label_every_s`), not a "varied" pick. A plain sample measures the match as it is, not its unusual moments. For 2026-10-21 that is 287 frames, all of them good footage.
- **The captain chose to correct pre-filled boxes rather than draw all of them** (`saha detect prefill --allow-golden`). The boxes come from the round-2 winner, `rfdetr-l-1280-ft` (ADR 0007). `prefill.json` records this with `"golden": true`, and `saha eval` must say so in its report.
- **What that costs.** A box the detector missed, and the review also missed, isn't counted against the detector. A wrong box the review kept counts for it. So this detector's golden score can be slightly optimistic. Other models scored on the same labels don't get that benefit.
- **To keep the cost small**, review each frame in full, not only the pre-filled boxes:
  - look for anyone without a box, especially at the far boards and near the camera;
  - look for the ball everywhere, including in the air, at players' feet and against the boards;
  - check every role.
- No threshold is chosen on the golden match: the pre-fill cut-offs were set on the 64 test frames.

The frame interval and counts above are a starting plan, not measurements. The CVAT trial measured about 40–50 s a frame for boxes, so the M2 boxes for one golden match are roughly 3–4 hours of labeling, which can be spread over several sessions.

### Scoring the M2 boxes: `saha eval <match>`

When the review is done, mark the CVAT job **completed** (the job's menu, "Finish the job", or its state), then `saha cvat pull 2026-12-06_golden-boxes` and `saha eval 2026-10-21`. The pull records each job's state beside the export, and `saha eval` refuses labels pulled before every job was completed, so a half-reviewed pre-fill never reaches the accuracy history.

It scores, on the golden frames (`configs/golden.yaml`, `eval`):

- **Detection:** the pipeline's detector (`track.yaml`, `detect.candidate`) and the pretrained one it was fine-tuned from (`eval.baselines`), run on the frames as the detector comparison runs them: AP, recall and precision for people and the ball, and per role. This is M2's "clear improvement over pretrained".
- **The people the track stage keeps** at those frames, any role: recall and precision. People it keeps outside the boards count as wrong.
- **The ball per frame,** against the match ball only (`in_play`; a spare ball isn't the one the path should follow): the track stage's ball path, and, when it used a ball model's dots, the same ball step with the detector alone and the model's dots alone. This is M2's "ball recall is measured".

The report says the labels were pre-filled and by which detector. Identities, positions in meters and events have no labels yet, and the report lists them as not measured. Results go to `data/reports/eval/` and the accuracy history (the golden section of [metrics.md](metrics.md)). Nothing is chosen on these numbers.

### M3 pitch keypoints: 48 of the box frames, pre-filled by hand (2026-12-21)

- `saha sample-frames --name pitch-golden --golden --pitch` takes one frame every `pitch_label_every_s` (60 s, `configs/golden.yaml`) on the same grid as the boxes, so every keypoint frame is also a box frame. For 2026-10-21 that is 48 frames (`2026-12-21_pitch-golden`, CVAT task 17, jobs 126–128).
- **The captain chose to check pre-filled points rather than place them all** ("we don't do anything from scratch here", 2026-12-21), as for the boxes. The points were placed by hand from zoomed crops and snapped to the painted lines where the snapping could (Claude), not predicted by a keypoint model, so no model being scored started its own labels. `prefill_points.json` records this with `"golden": true`, and the reprojection-error report must say so.
- **What that costs.** A point the review leaves slightly off stays off, so the labels may lean towards where the pre-fill put them. Most rough points are within about 10 px; the snapping does nothing on frames whose points all sit on the halfway line.
- Review every frame in full: move each point onto its spot, add keypoints that were left out, and mark hidden ones occluded (docs/labeling.md, "Pitch keypoints").

### Scoring a keypoint model on them (`saha pitch eval`, 2026-12-22)

- `saha pitch eval <run>/<folder>` runs a trained keypoint model on every labeled frame (`eval.pitch` in `configs/golden.yaml`), whole, as its own validation sees frames. It keeps keypoints at the threshold the model chose on its own validation frames, so nothing is chosen on the golden frames.
- A keypoint is found within `match_px` (configs/keypoints.yaml, 20 px of the 1920×1080 video) of its label. Farther, it is both wrong and missed; one placed where nothing is labeled is wrong.
- It reports recall, precision, F1 and the error of the found points, for visible and occluded points apart, per keypoint and per frame. It also reports the frames with at least 2 and at least 4 right keypoints: the camera fit needs 2 once the mounting is known, and a free homography needs 4.
- Every frame is drawn with its labels and the model's points (`data/reports/pitch/<match>_<time>/overlays/`).
- Like `saha eval`, it refuses labels pulled before every CVAT job was marked completed, and refuses a model that trained on any frame of a golden or test match. Results go to the golden section of the accuracy history. Positions in meters (the reprojection error) come with the camera fit.
- **Wrong names found after the first scoring (2026-12-22).** A check that uses no model: per frame, a homography fitted to the frame's other labels predicts each label. Four golden points added during the review had the wrong side's name: `fwline_l_far` for `fwline_r_far` in f055800, f070200 and f077400, and `post_l_far` for `post_r_far` in f064800. Under the right name each fits within 4–8 px. Four training points in `2026-12-15_pitch-v1-flags` had the same kind of slip. Every frame was checked the same way, so the fix doesn't favour the model, though the first model scored had named those points right. At the captain's request, Claude renamed all eight in CVAT and marked the golden jobs completed (2026-12-22). The score was recorded after that; a dry run on the uncorrected labels gave recall 91.8 and precision 92.2.

### The camera fit on them (`saha pitch eval-fit`, 2026-12-22)

- The camera-fit stage (`saha run-match <id> --stage pitch-keypoints --stage camera-fit`, `configs/camera_fit.yaml`) gives every frame a camera from the keypoint model's points and the measured camera movement, never from these labels.
- `saha pitch eval-fit <match>` scores it on the golden keypoints, in two ways:
  - **Position error (m):** each label's pixel, through the frame's fitted camera onto the turf, against its pitch spot. That's how far off a player standing there would be placed.
  - **Reprojection error (px):** each labeled keypoint's pitch spot, through the camera, against its label.
- It also reports a floor: each label measured with the camera refitted to the frame's other labels, the mounting kept. What remains there comes from the camera model and the paced dimensions, not from the keypoint model.
- It splits the error by near and far half, and by frames flagged as unsure. Every labeled frame is drawn with the fitted pitch lines (`data/reports/camera_fit/<match>_<time>/overlays/`).
- **Where the camera sees a keypoint.** The phone stands behind the near boards, so they hide a strip of turf along them. A line that meets the near boards seems to end where it passes behind their top edge, and that's where the labels and the keypoint model put `fwline_l_near`, `fwline_r_near` and `halfway_near`. The strip is the same width all along the boards. On 2026-11-11 those points back-projected to 1.03–1.12 m in from the boards at every x, and they were about 120 px from a camera that took them as on the boards. So each mounting fits the strip, and scoring places those keypoints at that strip. Likewise the far square's side (`boundary_inset_m`), a placeholder in the pitch config, is fitted per mounting (`mounting.fitted_dims`) and reported in `camera_fit.json`.
- **The camera fit's settings are chosen on a training match, never on the golden one.** On 2026-11-11 (same pitch) that means two checks: its labeled training frames (`--dataset 2026-12-15_pitch-v1-other`, which flatter it, since the keypoint model trained on them), and blocks of keypoint frames held back to see how fast a carried camera drifts. The golden match is fitted and scored once, with the settings as they stand.
- **Results (2026-12-22)**, keypoints from `kp-r50-1280/2026-12-22_v1` (run on every 3rd frame), pitch `home_arena_v3` (paced):

  | | Labeled keypoints | Position error, median | p90 | Reprojection, median | Floor, median | Frames flagged |
  |---|--:|--:|--:|--:|--:|--:|
  | Golden `2026-10-21` (once, settings fixed) | 426 in 48 frames | 0.18 m | 0.61 m | 3.3 px | 0.21 m | 0.3% |
  | Training `2026-11-11`, v1-other (development) | 337 in 40 frames | 0.20 m | 0.57 m | 3.4 px | 0.24 m | 0.6% |

  - On golden, the near half comes out at 0.12 m and the far half at 0.21 m. No labeled golden frame was flagged.
  - Each match fitted as one mounting: the camera about 0.6–0.8 m behind the near boards, 2.8–3.1 m up, at the halfway line. The near boards hide 1.10–1.14 m of turf. The far square's side came out 1.77 m (golden) and 1.96 m (2026-11-11) in from the far boards; the pitch config's placeholder says 0.5 m.
  - Dimension check: with the width held, every paced proportion agrees with the footage within 1.4% (golden) and 0.2% (2026-11-11).
  - About 30% of frames fit on their own keypoints: the keypoint model runs on every 3rd frame, and 99.6% of those have 4 or more keypoints. The rest are carried by the camera movement over a third of a second at most.
- **A carried camera drifts** (`2026-11-11`, with 6 s of keypoints held back every 20 s). This sets `confidence.carry_scale_s`: frames are flagged from about 1 s carried.

  | Seconds carried | under 0.25 | 0.25–0.5 | 0.5–1 | 1–1.5 | 1.5–2 | 2–2.5 | 2.5–3.1 |
  |---|--:|--:|--:|--:|--:|--:|--:|
  | Position error, median (m) | 0.25 | 0.33 | 0.45 | 0.63 | 0.79 | 0.89 | 1.01 |
  | p90 (m) | 0.53 | 0.71 | 1.08 | 1.69 | 2.02 | 2.25 | 2.38 |

  The smoother's `motion_deg` made no difference between 0.04 and 0.16. The drift comes from the measured camera movement itself (about 6 px per second carried).

## Test matches

A test match gives held-out labels only: no model trains on it, so a held-out set can measure a match no model has seen. Unlike a golden match, it isn't labeled end to end. Test matches are listed under `test_matches` in `ml/configs/golden.yaml`.

- `saha ball sample-clips --match <id>` puts every clip from a test match in one held-out dataset (`"test_matches"` in its `dataset.json`). It's labeled from scratch, unless the captain chooses a pre-fill from the detector's ball path (`saha ball prefill --allow-holdout`, recorded in its `prefill.json`; never from a ball model's dots, which would favour that model). Ball and detector training refuse it, and `saha sample-frames` skips the match.
- **`2026-12-09`** was the first test match (2026-12-12). The camera lost the ball for long stretches, so open clips need the ball path to see the ball somewhere in the clip. Its 12 clips (`2026-12-12_ball-test`) stay held out. It's played with a yellow ball, like the golden match, while the three training matches use a white one. The yellow ball is common, so the same day the captain chose to train on the rest of the match too: it left `test_matches`, and clips at least `min_gap_s` from the test clips are sampled for training. A model trained before that (up to wasb-1024 v2) meets a new match and a new ball colour in those clips; a later one has seen the match, like the other held-out sets. Its clips are scored as their own held-out set.

## Rules

- Never sample training frames from a golden match. Never tune a threshold while looking at one.
- `saha eval --match <id>` (from M2) writes a markdown report. Keep every report, and re-run it after every model or rule change. Its numbers also go in the accuracy history ([metrics.md](metrics.md)), where the golden section is waiting for them.
- If a golden match gets used by mistake, say so, retire it from the golden set, and pick a new one. Don't quietly keep using it.
