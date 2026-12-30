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

### People on the turf (the positions stage, 2026-12-22)

- The positions stage (`saha run-match <id> --stage positions`, `configs/positions.yaml`) places the track stage's people on the pitch with the fitted camera and keeps those on the turf. The labels say who that is: the box labels mark only people inside the boards (docs/labeling.md), so a kept box nobody labeled is a spectator, a substitute or a wrong box.
- **Feet or head.** A person stands where the bottom of their box meets the turf. That fails in two places:
  - At the near boards, someone outside them, on the camera's side, has their feet right by the boards, and a player inside them has their feet hidden by the boards, which puts the bottom of the box at the edge of the strip the boards hide. Their places look the same.
  - Close to the camera, the feet are below the picture.

  In both cases the top of the box decides, taken to be a head 1.75 m up. The person is kept if that point is 0.2 m or more in from the near boards. Feet past the far or end boards are kept only in a track that is mostly on the turf: a player whose legs are hidden behind someone.
- **Chosen on training matches' labeled detector frames,** never golden ones (the people the track stage kept at those frames, matched to the labels by IoU, as `saha eval` does). Frames where under half the labels match a tracked box are left out: a few labeled frames of 2026-11-11 are out of step with the tracks.

  | Rule, on `2026-11-11` (102 frames, 813 labeled people) | Recall | Precision | Labeled people dropped | Unlabeled boxes dropped |
  |---|--:|--:|--:|--:|
  | Everyone the track stage keeps | 95.8 | 95.3 | | |
  | First try: tracks mostly on the turf, by the feet only | 92.6 | 96.5 | 26 | 11 |
  | Feet, or the head at the near boards and below the picture (chosen) | 95.7 | 96.2 | 1 | 7 |

  The first try dropped players standing at the near boards for a while and players by the camera, whose feet are out of frame. By the head, the labeled people at the near boards came out 0.4–1.4 m in from the boards, and 4 of the 5 unlabeled ones 0.2–0.7 m outside them. Below the picture the two overlap (0.2–0.5 m): someone leaning over the boards puts their head over the turf.

  The head's threshold was then checked on a match from the pitch with the flags, `2026-12-02` (80 frames, 635 labeled people): everyone the track stage keeps scores recall 96.9 and precision 96.2; with the head 0.3 m in, 96.1 and 96.5; with 0.2 m, 96.7 and 96.4 (chosen, the same as 0.3 on 2026-11-11). 0.0 kept 3 more people outside on 2026-11-11, and 0.4 dropped more players on both. Head heights of 1.6 and 1.9 m did no better.

  Most unlabeled boxes that stay (25 on 2026-11-11, 17 on 2026-12-02) are on the turf, where no rule about the boards can help. These training matches have few people at the boards, so the filter changes little there.

  On 2026-11-26 (680 labeled people) the head's threshold made no difference between 0.0 and 0.4: recall 97.4 → 96.5, precision 96.5 → 96.9. Four of the five labeled boxes it dropped are people behind the glass in the far-left corner, outside the boards (frames 15960, 34500, 57240 and 60960 of `2026-12-04_detect-v1`, checked by eye): labeling mistakes, and the filter is right about them.
- **Golden `2026-10-21`** (`saha eval`, once, settings fixed; 2026-12-22): the people the track stage keeps score recall 97.3 and precision 94.8; those kept on the turf, recall 97.3 and precision 97.1. It lost no labeled person at those frames. The golden match has more people at the boards than the training ones: 2.3% of its boxes are at the near boards and 4.5% below the picture, and 2.3% of its boxes are dropped (0.5–0.6% on the training matches).
- `saha render minimap <match>` draws the result for a look (`data/matches/<id>/review/`): the fitted lines on the video, and the pitch from above with the people kept, the people dropped and the ball.

### Smoothed tracks and the ball in the air (the positions stage, 2026-12-22)

- **Jumpy dots.** On `2026-11-11`, 9.4% of the frame-to-frame steps of the raw positions were faster than 10 m/s, which no player runs. They are each box's own, not the camera's: removing the move all dots share in a frame doesn't reduce them. Most come from far players (21% of steps for boxes under 80 px tall, 5% over 120 px), where a few pixels of the feet's edge (a foot lifted, someone in front) is half a metre. The camera and the boxes are in step: placing them with the camera of one frame earlier or later is worse.
- So each track is smoothed over time (a Kalman smoother, `smooth_*` in `configs/positions.yaml`). Each position counts by how precise it is there: the pitch distance of 1 pixel of its feet (or head) row, more for a head. A position far off the smoothed path counts less. The smoother's settings came out within about 1 cm of each other when blocks of 10 frames were hidden and predicted (median 11–14 cm, p90 43–51 cm on `2026-11-11` and `2026-12-02`). The chosen ones leave 0.5% (`2026-11-11`) and 0.3% (`2026-12-02`) of steps faster than 10 m/s. `people.parquet` keeps the raw positions beside the smoothed ones, with each one's uncertainty and the smoothed speed.
- **The ball in the air.** The ball is placed as if on the turf. A ball in the air is on the same line from the camera but higher, so it is placed too far away: on golden, 9.3% of its positions were past the boards. Now a ball past the boards, over the horizon, or rushing away faster than 35 m/s is marked in the air (7–14% of ball frames on the five matches). Across a stretch of at most 4 s in the air, it is shown on the straight line from where it left the turf to where it came back. That is enough for the minimap and for passes (where a pass starts and ends). The flight itself (height, where it really is above the pitch) needs a fit with gravity: later, when crosses and shots are counted.
- **A lost ball** (2026-12-22, after the captain watched the golden excerpt). High balls were still missing from the minimap most of the time: the camera often doesn't follow a high ball, so the track stage has no ball at all. On the golden excerpt (minutes 2–7), 38% of frames had no ball. Half of those stretches sit next to a ball in the air, most under 3 s. So a stretch where the ball is lost is bridged the same way, with the same 4 s limit chosen before (not tuned on golden): the straight line from where it was last on the turf to where it was next. The minimap draws it as a grey ring ("not seen"), so it doesn't pretend to know. `ball.parquet` now has a row per frame and a `seen` column.
  The ball is now shown in this share of each match's frames, and the share of frames that are lost and bridged:

  | Match | Ball seen | Shown | Lost and bridged |
  |---|--:|--:|--:|
  | `2026-10-21` (golden) | 64% | 70.5% | 12.4% |
  | `2026-11-11` | 60% | 71.6% | 15.5% |
  | `2026-11-26` | 61% | 74.4% | 14.6% |
  | `2026-12-02` | 49% | 63.7% | 16.2% |
  | `2026-12-09` | 47% | 55.2% | 11.3% |

  On the golden excerpt, the ball is shown in 74% of frames, up from 60%. Every stretch still without it is over 4 s, the longest 23 s: the camera lost the ball for long, or play stopped.
- **A ball where there is none, and a bouncing ball** (2026-12-23, the captain on the golden excerpt). At 2:09–2:14 the minimap followed a ball across the pitch while none was in the picture. The camera had lost the ball, and the track stage's ball path picked up a ball in the stands, a shoe and a painted spot on the turf for a few frames each, at low confidence; the bridging then joined them into a flight. And the ball's dot jumped about: 3–5 cm from frame to frame typically, up to about 20 cm (p90), with 3% of steps faster than 20 m/s.
  - **Only a confident stretch of sightings is trusted** (`ball_min_median_conf`: frames in a row with a ball, the median confidence of their detections at least 0.5). The real ball comes in long confident stretches (median 0.83–0.92 around that moment); the junk in short or weak ones (0.26–0.44, and the painted spot's 1.4 s at 0.35). A weak stretch counts as lost: not shown, and never an end of a bridge. Chosen on the labeled ball clips of the training matches (6,760 frames; not the held-out sets, not where the ball model trained on them): balls shown with none in the frame fell from 184 to 109, precision 89.5 to 91.7, recall 75.5 to 72.9.
  - **The ball on the turf is smoothed** like a player, with a velocity that can change far faster (a kick). Chosen like the players' by hiding blocks of 10 frames on `2026-11-11` and `2026-12-02`: the wiggle from frame to frame (p90) goes from 17–21 cm to 4.5 cm, and steps faster than 20 m/s from 3.1% to 0.7–1.3% (some are real shots).
  - On golden, 2:09–2:14 now shows no ball. Per match:

  | Match | Sighted by the track stage | Not trusted | Shown | Lost and bridged |
  |---|--:|--:|--:|--:|
  | `2026-10-21` (golden) | 64.0% | 3.0% | 65.5% | 10.3% |
  | `2026-11-11` | 60.0% | 1.7% | 69.5% | 14.8% |
  | `2026-11-26` | 61.8% | 2.8% | 67.1% | 10.1% |
  | `2026-12-02` | 49.3% | 3.7% | 56.6% | 12.5% |
  | `2026-12-09` | 47.9% | 1.9% | 51.3% | 9.2% |
- **A rolling ball dropped at a kick** (2026-12-23, the captain on the golden excerpt at 2:17–2:20). The track stage's ball path lost a 3 s roll that the detector and the ball model both saw, because two ball tracks overlapped by 5 frames at the kick. Fixed in the track stage (docs/ball-review.md: held-out F1 85.9 → 88.1, golden match ball 90.0 → 93.0). After re-tracking all five matches:

  | Match | Sighted by the track stage | Not trusted | Shown | Lost and bridged |
  |---|--:|--:|--:|--:|
  | `2026-10-21` (golden) | 66.4% | 2.9% | 67.4% | 9.7% |
  | `2026-11-11` | 62.5% | 1.6% | 71.4% | 14.1% |
  | `2026-11-26` | 62.9% | 2.8% | 67.7% | 9.5% |
  | `2026-12-02` | 50.3% | 3.8% | 56.8% | 11.8% |
  | `2026-12-09` | 49.7% | 1.8% | 51.8% | 7.8% |

- **A high ball whose landing isn't seen: tried and dropped** (2026-12-23, the captain on the golden excerpt at 0:57: a cross the detector and the ball model followed for 1 s at 0.6–0.77 before it left the picture, seen on the turf again 10.7 s later). Nothing is drawn while it is in the air, because a ball in the air is drawn only as a straight line to a landing seen within 4 s. We tried to work out where it is from where it left the turf and its sightings in the air, shown as a straight path seen from above:
  - three ways: gravity (one camera can't measure height, but gravity fixes it given the take-off), the same flight's horizontal part only, and the direction from the camera alone with a steady speed;
  - checked on the training matches' high balls whose landing was seen, against where the ball came down to a player (that player's position; the first sighting back on the turf is within 1.6–2.4 m of it, median).

  Every way did worse than leaving the ball where it was kicked: median 9.6–17 m from the first half of the sightings (as when the camera stops following), against 7.6–9.2 m. Using every sighting up to the landing, it was 7.6–12.6 m against 6.6–8.1 m. Clean lofted balls (take-off and landing 2 m or more inside the boards) were no better. The camera turns and zooms to follow the ball, so a few tenths of a degree of error in a frame is metres at 20–40 m, and a flight is seen for under a second. What is accurate is the direction from the camera to the ball.

  So the minimap draws that instead: while a ball in the air can't be drawn, its line of sight from the camera, dashed, over the pitch only, and no farther than where it meets the turf (`sight_*` in `ball.parquet`). The ball is somewhere on it. That's 1.5–5.8% of each match's frames (golden 5.8%, `2026-11-11` 3.5%, `2026-11-26` 1.9%, `2026-12-02` 1.5%, `2026-12-09` 4.0%).

### Rounded corners (the positions stage, 2026-12-22)

The pitch's corners are quarter circles (`corner_radius_m`, paced at about 7.8 m: the end boards start to curve about 8 foot-lengths past the post). Until now the positions stage and the minimap treated the pitch as a rectangle, so a corner looked like turf where there are boards, and movement along the curved boards looked odd on the minimap (the captain, 2026-12-22). At the diagonal, a 7.8 m corner's boards are 3.2 m in from where a square corner would be.

- **The radius.** Indoor soccer arenas and hockey rinks of about this size (180 × 80 to 200 × 85 ft; ours paces at 184 × 82 ft) round their corners at 20–28 ft (6.1–8.5 m). 28 ft is the usual one: the NHL's and Hockey Canada's, and the one recommended when an indoor soccer field fits a rink. The paced 7.8 m (25.6 ft) is between the two, closer to 28 ft. A 20 ft corner would start to curve 4.2 m past the post, about 13 foot-lengths, not the 8 paced.
- **What the footage says** (training matches only):
  - Where the turf meets the boards in the far corners, against the curve each radius draws: the corners are clearly curved (a square corner misses by 2–4 px, the best curves by 1–2). But from the camera's spot, at the halfway line, a far corner is seen almost along its diagonal: 6.1 m and 8.5 m curves are about 4 px apart there, and the answer moved between 4 and 8 m with how the boards' foot was found. The near corners are hidden by the camera's own side (bench, posts).
  - How close players get to each far corner, against how close they get to the straight far boards: 6.3–7.7 m on the closest corners, more where players rarely go deep. Players don't always reach the boards, so this reads high.
  - So the footage puts it between about 6 and 9 m. The paced 7.8 m stays. Between 6 and 8.5 m, the boards at the diagonal move by at most 0.7 m.
- **What changed:** "past the boards" now follows the rounded corners: for people (`outside`, more than `margin_m` past them; behind the near boards' straight part is still the near band's) and for the ball (in the air when more than `ball_margin_m` past them). The squares behind a corner don't count as pitch in "pitch in the picture". The minimap and the line overlay draw the rounded boards.
- **Results.** On the labeled detector frames, people on the turf stay the same on `2026-11-11` (95.7/96.2) and `2026-11-26` (96.5/96.9), and `2026-12-02` gains one box (recall 96.7 to 96.9). 0.0–0.1% of each match's boxes are now dropped behind a corner. Golden: 97.3/97.1, unchanged. Visibility moves by at most 1 point.

### A track that jumps to another player (the positions stage, 2026-12-23)

On the golden excerpt at 4:50 (the captain, 2026-12-23), track 283 walks towards the right goal and then rushes left at 17–20 m/s. The tracker lost that player behind a group (the box shrank to the head) and carried the track on to a white-shirt player about 10 m nearer. The smoother then turned the jump into a run. Stats per player (M5) would count that run as distance and a sprint, and M4 would name two people as one.

- **How often** (training matches only): on `2026-11-11`, 282 stretches of a track move faster than 10 m/s and end 3 m or more from where they started. By eye, on 16 picked at random, about 6–7 were swaps. The rest were the same player with hidden feet: feet behind someone, so the box ends higher and the player is placed too far away.
- **Telling them apart: the head.** Hidden feet move the dot but not the head, which is placed from the top of the box. The head's move (median over 0.5 s before against 0.5 s after) was 1.5–24 m for the swaps, most over 3 m, and 0.3–2.9 m for the same player. On 12 more cases with the head moving 2–4.5 m, 3 of the 5 at 3 m or more were swaps, against 1–2 of the 7 below.
- **The rule** (`split_*` in `configs/positions.yaml`, chosen on `2026-11-11`):
  - a stretch faster than 10 m/s;
  - the dot moves 3 m or more;
  - the head moves 3 m or more.

  The track is cut at the stretch's fastest frame and each piece is smoothed on its own. `people.parquet` keeps the tracker's number and adds a `piece` column, and the minimap names the pieces 283, 283b, 283c. M4 names pieces, not tracks.
- **Tried and dropped:** placing a player with hidden feet by the head instead. Neither test for hidden feet held up by eye:
  - a box shorter than 0.75 of the track's usual height: 11 of 12 were players bending, crouching or sitting;
  - feet inside a nearer person's box: about 5 of 12 were hidden, and it flags 10.9% of boxes.
- **Results:**

  | Match | Cuts | Tracks cut |
  |---|--:|--:|
  | `2026-10-21` (golden) | 75 | 67 |
  | `2026-11-11` | 75 | 63 |
  | `2026-11-26` | 54 | 50 |
  | `2026-12-02` | 40 | 39 |
  | `2026-12-09` | 67 | 61 |

  - Golden track 283 is cut at frame 12266. The fastest of its two pieces is 6.7 m/s.
  - By eye on `2026-12-02`, a match not used to choose the rule, 12 cuts picked at random: 7 clear swaps, 3 the same player with hidden feet, and 2 unclear. A needless cut costs little, since M4 joins pieces by kit and identity anyway. An uncut swap mixes two people's numbers.
  - Smoothed speeds of the people kept, after the cuts: on `2026-11-11` the 99th percentile is 7.1 m/s, the 99.9th 14.9, and 0.39% are over 10 m/s. On `2026-12-02` the figures are 6.7, 12.8 and 0.27%. Most of what is left is hidden feet.
- **Not caught:**
  - swaps between two players side by side, where the dot moves under 3 m;
  - swaps where the head moves under 3 m (1–2 of the 7 such cases above).

  Both wait for M4's identities.

### Feet hidden behind someone nearer (the positions stage, 2026-12-23)

When two players stand one behind the other as the camera sees them, the far one's feet can be hidden. Their box then ends above the feet, and the player is placed metres too far for a moment. The captain saw this on the minimap, and it inflates running distance and speed (M6).

- **Which boxes:** a box whose feet (the middle of its bottom edge) fall inside the box of someone nearer the camera in the same frame (`feet_hidden` in `people.parquet`): 9.5–11.6% of the kept boxes. By eye about half of them really are hidden (above); the rest are two players close together.
- **What they did** (training matches, before this change): those boxes carried 17.7% of the distance on `2026-11-11` (14.0% on `2026-12-02`), and 6.3% (5.4%) of them were faster than 7 m/s, against 0.3–0.4% of the others. If they moved like everyone else, distance was up to 7% (5%) too high.
- **The change:** a flagged position counts as `smooth_hidden_m` more uncertain, so the smoother leans on the frames around it. Nothing is moved: a flag on two players who are only close together costs little. Chosen on `2026-11-11` and `2026-12-02` from 0, 0.5, 1, 2 and 4 m:

  | `smooth_hidden_m` | Held out, feet showing: p90 (cm) | Flagged boxes over 7 m/s | Distance too high, at most | Dot vs head, worst 10% (m) |
  |---|--:|--:|--:|--:|
  | 0 | 35.1 / 33.4 | 7.05% / 6.13% | 7.1% / 5.2% | 1.80 / 1.74 |
  | 1 | 35.0 / 33.1 | 2.48% / 2.61% | 3.5% / 2.9% | 1.62 / 1.54 |
  | **2** | 35.0 / 33.1 | 1.29% / 1.84% | 2.3% / 2.1% | 1.53 / 1.46 |
  | 4 | 35.0 / 33.0 | 0.87% / 1.32% | 1.5% / 1.6% | 1.47 / 1.39 |

  (`2026-11-11` / `2026-12-02`.)

  - **Held out:** blocks of 10 frames of boxes whose feet show, 1 in 5, hidden and predicted from the rest. Within 1 s of a flagged box, the p90 goes from 45.9 to 45.0 cm and from 45.0 to 43.4.
  - **Dot vs head:** how far the dot is from the head-placed position, which hidden feet don't move, beyond the same player's usual gap.
  - **The cost:** where the head moves faster than 3 m/s, the dot's speed falls by 1.5–3.4% at 2 m and 2.7–5.9% at 4 m. Some of that is false speed removed, some may be real movement in a duel. 2 m takes most of the gain. It is also about how far a player 20 m from the camera (2.8 m up) is placed too far when the bottom 25 cm of the legs are hidden.
- **Swaps are still found on the plain smoothing.** With hidden feet weighed down, some real swaps were smoothed under 10 m/s: on `2026-12-02`, 2 of the 7 swaps checked above were no longer cut, while 2 of the 3 needless cuts went away too. A missed swap costs more than a needless cut, so the cuts are found as before, and each piece is then smoothed with the new weighting. Cut counts are unchanged (75, 75, 54, 40 and 67), and golden track 283 is still cut at frame 12266.
- **Results** (all five matches):

  | Match | Speeds over 10 m/s | 99.9th percentile (m/s) | Flagged boxes over 7 m/s | Other boxes over 7 m/s |
  |---|--:|--:|--:|--:|
  | `2026-10-21` (golden) | 0.04% | 8.2 | 0.96% | 0.16% |
  | `2026-11-11` | 0.08% (was 0.39%) | 9.4 (was 14.9) | 0.95% | 0.26% |
  | `2026-11-26` | 0.04% | 8.2 | 1.00% | 0.15% |
  | `2026-12-02` | 0.08% (was 0.27%) | 9.5 (was 12.8) | 1.29% | 0.31% |
  | `2026-12-09` | 0.13% | 10.8 | 1.15% | 0.42% |

  The total distance of everyone kept falls by about 6% on `2026-11-11` and 4% on `2026-12-02`.
- **Not fixed:** a player hidden for long, behind a group, is still smoothed from where their feet seem to be. And touches in a crowd are decided in the picture (M5), not from these positions.

### What the camera sees (the positions stage, no labels)

The brief's distance (4.3) depends on how much of the time each player is on screen. Per player needs identities (M4). Until then the positions stage measures the average over the players, which is the same number averaged: each frame's players and goalkeepers kept on the turf, at most the 12 on the pitch, over 12, averaged over the frames with a camera. It also measures how often each square metre of the pitch is in the picture (`positions/coverage.png`). The numbers are in the accuracy history ("What the camera sees").

| Match (pitch) | Players seen | With a good camera | Pitch in the picture | Least seen zone | Most seen zone |
|---|--:|--:|--:|---|---|
| `2026-10-21` (other, golden) | 64% | 64% | 43% | left third, near half: 16% | middle third, far half: 59% |
| `2026-11-11` (other) | 59% | 58% | 42% | right third, near half: 17% | left third, far half: 60% |
| `2026-11-26` (flags) | 66% | 66% | 46% | left third, near half: 24% | middle third, far half: 69% |
| `2026-12-02` (flags) | 63% | 63% | 47% | right third, near half: 27% | middle third, far half: 68% |
| `2026-12-09` (flags) | 53% | 51% | 36% | right third, near half: 4% | middle third, far half: 60% |

- About 6 in 10 players are on screen at a time, near the brief's example threshold of 60% for estimating a full match's distance. So per-player visibility will fall on both sides of it.
- `2026-12-09` is the match where the camera lost the ball for long stretches: 6.4% of its frames are flagged and 7.9% of its boxes are past the boards (people in the stands while it looked away), against about 1% elsewhere.
- The camera sees under half the pitch at a time. The corners on its own side are seen least: the camera stands at the halfway line and turns, so they leave the picture first.
- Caveats: the count depends on the detector and tracker (golden recall 97.3, so slightly low) and on roles (a referee taken for a player counts, as on `2026-12-09`). With an extra player (a team 3 goals behind) 13 are on the pitch, and the 12 here overstates visibility a little. Halftime and other breaks are counted like play.

### Teams from kit colours (the teams stage, M4, 2026-12-23)

M4 starts by telling the teams apart (`saha run-match <id> --stage teams`, `configs/teams.yaml`). Our kits are loose: one colour, not one shirt. On the training matches our team wore white shirts with orange numbers, plus a striped Argentina shirt, a white jacket with black stripes and plain T-shirts. The opponents wore black, black-and-gold stripes or yellow. The referee wore orange, yellow, black or neon green, and keepers wore green or a blue-and-white shirt. Settings were chosen on `2026-11-11`, `2026-12-02` and `2026-12-09`. `2026-11-26` was checked last, and its neon-green referee led to one more rule (the detector's referee calls, below). Golden was run with the settings fixed and not looked at.

- **Pieces, not boxes.** K-means on single boxes split shirts by light: a white shirt in shade came out as its own grey cluster, holding 19% of the boxes on `2026-11-11`, with every role mixed in. Each piece (the positions stage's cut tracks) instead takes the median over its boxes. Within a piece, shirt lightness varies a third to a half as much as between pieces: a standard deviation of 20–22 against 45–72, on OpenCV's 0–255 scale.
- **Palettes, not median colours.** A yellow player in front of the white boards came out white: the boards fill the shirt region around a thin or blurred player. Each match now gets a palette of 32 colours. Each box keeps a histogram of its shirt and shorts pixels over it (turf masked), and each team gets its own palette histogram. A box's team is the one whose palette best explains its pixels, so pixels both teams share, like the boards, weigh little.
- **Kits and teams:**
  - Pieces are grouped into 8 kits by histogram.
  - Team A's kit is the biggest one; team B's is the biggest kit at least 30 ΔE from it in shirt colour. Every other kit goes to the nearer team.
  - A referee kit is worn by about one person at a time (1.04–1.10 where it shows, against 1.4–2.5 for the teams' main kits), mostly near the halfway line. Either the detector mostly calls it the referee, or it is slow and far in colour from both teams. That rule found the yellow referee of `2026-12-09`, whom the detector called a player 83% of the time.
  - Any piece the detector mostly calls the referee is also the referee. Its referee calls were nearly always right by eye. On four training matches, the 12 biggest such pieces outside a referee kit were referees on each match, except on `2026-12-09`: two pieces of a man in a jacket at the boards, and one black-and-gold player. This catches close-ups by the camera, which have no colour of their own. It also catches `2026-11-26`'s neon-green referee, who shares a kit with our light-green keeper.
- **Halftime and keepers.** Each team plays nearer its own goal on average: team A's mean x minus team B's averages 2–6 m over a half (1-minute windows vary more). It flips sign once, at 19–24 min into the video on all five matches. A keeper is a piece the detector mostly calls the keeper, within 10 m of a goal line. It plays for the team defending that goal in that half. On the crop sheets (each team's 12 biggest keeper pieces), both keepers were on the right team on all four training matches. That includes `2026-12-02`, where both keepers' shirts are nearer white than yellow: our keeper's light green and the opponent's blue and white. A row holds 1–2 crops of an outfield player near the goal.

#### Swaps the motion cut missed

Along a piece, the boxes' colours showed the person changing partway. On `2026-11-11`, `2026-12-02` and `2026-12-09`, 14–15% of the pieces with 20 or more coloured boxes held runs of 10 or more boxes (about 2 s) of two teams. On 12 of them drawn over time, 9 were clear swaps: a white shirt → a black one, yellow → white, black → a white jacket. These are two players crossing side by side, under the 3 m jump the positions stage looks for. Mixed pieces would give one name to two people.

- **The cut:** a running majority of the boxes' teams over 5 coloured boxes. A run of 10 or more (about 2 s) of another team starts a new piece, and the cut stays only if the parts on its two sides end up in different teams. The teams stage's `boxes.parquet` holds the new pieces, and M4 names those.
- **What made it more precise** (by eye: 20 cuts drawn at random, 3 crops before and 3 after; "real" means another person):

  | Step | `2026-11-11` | `2026-12-02` | `2026-12-09` |
  |---|--:|--:|--:|
  | Median colour, nearest kit | 15 of 20 | 12 of 20 (2 unclear) | — |
  | + only boxes with feet on the turf, not squat (bent over), unsure boxes don't vote | 15 of 20 | 8 of 20 (1 unclear) | — |
  | + palettes | — | 15 of 19 (1 unclear) | — |
  | + keepers' boxes don't vote for the referee | 15 of 20 | — | 10 of 20 |
  | + keepers' boxes don't vote at all; a cut stays only if its two sides differ in team | — | — | 13 of 19 (1 unclear) |

  Each row is a new random draw, so rows compare only roughly. The 8 of 20 was a fresh draw too, and it showed the yellow-white problem plainly.
- **Needless cuts left:** blurred or bent-over players, a keeper's shirt wavering between kits, our white shirts' big orange numbers seen from behind, and the ambiguous white jacket. A needless cut costs little, since identity joins pieces again. A missed swap does not get fixed later.

#### Swaps where the detector's role changes

The captain's answers on `2026-11-11` (below) showed a second kind of swap: 3 of the 6 wrong pieces were a keeper or the referee swapped with someone in another shirt, often a teammate near the goal. The kit cut can't see these, because keepers' boxes don't vote and the referee's kit isn't a team.

- **The cut:** where the detector's call (player, goalkeeper or referee) changes for good: a running majority over 0.5 s, and runs of 2 s or more. It stays only where the parts on its two sides end up in different kits, or where one side has no colour. The detector often calls a keeper a player for a few seconds, but the shirt stays the same, so that isn't cut. A kit cut within a second of a role cut is the same swap.
- **The kit check matters.** Without it, the role cut broke 5 of the crops the captain had passed: a keeper's few seconds called a player or the referee became a piece of its own, and took a team from its shirt. With it, 4 of the 5 are right again. 48–99 role cuts a match stay out of 79–169 found.
- **Precision by eye** (20 cuts at random where the detector's call differs across the cut; "real" means another person):

  | Step | `2026-11-11` | `2026-11-26` | `2026-12-09` |
  |---|--:|--:|--:|
  | Every role change of 2 s | 15 of 20 (1 unclear) | — | — |
  | + only where the kits differ or one side has no colour | — | 16 of 20 (2 unclear) | 10 of 20 (1 unclear) |

  On `2026-12-09` most needless cuts are the referee beside a close-up of himself by the camera. The close-up has no colour, so the kit check can't drop the cut. As with kit cuts, a needless cut costs little.

#### The captain's answers on the crop sheets

The captain went through the crop sheets of the four training matches (2026-12-23), saying which kits are ours and which crops are wrong.

- **How they're kept:** per box (frame and track), not per piece or letter, since pieces and the letters A and B change between runs. They're in `data/matches/<id>/labels/teams.json`, never in git.
  - Crops the captain flagged are kept as said.
  - Crops in a row whose team the captain named, left as they were, count as confirmed.
  - Two of those were plainly wrong on their pieces: the neon referee in one of our kit rows on `2026-11-26`, and their dark-green keeper in our keeper's kit row on `2026-12-09`. They're kept as read by eye, for the captain to confirm.
  - Golden's answer (which kits are ours) is a fact about the match, never used to tune.
- **The teams stage scores itself** on these boxes at the end of each run (`team/check.py`, `labels_check` in `teams.json`), and the accuracy history keeps the result as a development check.
- **The sheet showed kits, not teams.** A kit row holds every piece in that shirt, keepers and the referee too. 4 of the 19 crops the captain flagged were already right in the output; for example, the opponent's blue-and-white keeper sat in our white kit row, but as their keeper. Each crop on the sheet is now tagged with its own piece's team and role.
- **Results** (the flagged crops are the hard ones by construction, so they're scored apart):

  | | Before role cuts | With role cuts |
  |---|--:|--:|
  | Flagged crops: team right | 9 of 17 | 11 of 17 |
  | Flagged crops: keeper or not right | 1 of 7 | 7 of 7 |
  | Flagged crops: "not the referee" right | 1 of 2 | 1 of 2 |
  | Shown, not flagged: team right | 430 of 430 | 429 of 430 |
  | Shown, not flagged: keeper or not right | 67 of 67 | 67 of 67 |
  | Read by eye: right | 2 of 3 | 3 of 3 |

- **Still wrong, and why:**
  - Short pieces holding two people, 2–4 s each side: under the kit cut's 2 s. On `2026-11-11` this is a player in the Argentina shirt and a black one, and on `2026-12-09` our white players and opponents in black and gold. Another, on `2026-12-09`, flipped team between runs as the kits regrouped.
  - Shirts nearer the other team: our player's Argentina shirt is read as the opponents' navy (`2026-11-11`), and the opponent's keeper in a mostly white shirt, called a player by the detector, is read as one of our white shirts (`2026-12-02`).
  - A white player bent over the whole piece (`2026-11-11`), and a blurred close-up the detector calls the referee (`2026-12-02`).
  - These need what a piece looks like beyond its shirt colour: re-identification, M4's step 2.

#### Team per piece, by eye

60 pieces per match, drawn in proportion to their boxes, one crop each. Crops that show two people, or no player, are left out.

| Match | Kits (A / B / referee) | Right | Wrong | No team (too few coloured boxes) |
|---|---|--:|--:|--:|
| `2026-11-11` | white / black / orange | 50 of 52 | 1 | 1 |
| `2026-12-02` | white / yellow / black | 57 of 59 | 1 | 1 |
| `2026-12-09` | black and gold / white / yellow | 59 of 60 | 0 | 1 |

166 of 171 are right (97%). These are training matches checked by eye, before the detector's referee calls were added (that rule changed none of the checked pieces' teams). Identity accuracy on golden, from labels the captain reviews, is M4's step 5.

#### Results

| Match | Kit cuts (found / kept) | Role cuts (found / kept) | Pieces | Halftime (video min) | Keeper pieces | Referee pieces from the detector | Kept boxes with a team |
|---|--:|--:|--:|--:|--:|--:|--:|
| `2026-10-21` (golden) | 244 / 188 | 169 / 99 | 2,038 | 23 | 189 | 75 | 96.7% |
| `2026-11-11` | 188 / 144 | 79 / 67 | 2,210 | 24 | 197 | 57 | 97.1% |
| `2026-11-26` | 192 / 132 | 94 / 61 | 1,572 | 19 | 174 | 89 | 98.8% |
| `2026-12-02` | 164 / 117 | 95 / 51 | 1,570 | 22 | 166 | 32 | 98.7% |
| `2026-12-09` | 184 / 112 | 144 / 48 | 1,731 | 21 | 94 | 44 | 97.6% |

- Teams A and B hold about the same number of boxes on every match (within 10%).
- The crop sheet `review/teams_kits.jpg` shows each kit and each team's keepers, each crop tagged with its piece's team and role (`teams_kits.json`: each crop number's box). The minimap colours people by team in their shirt colour, with a ring round a keeper.
- **Not done yet:**
  - Which team is ours: the captain has said for every match so far (white each time), kept with the labels; the identity stage, the numbers stage and the names use it. A match the captain hasn't answered for takes the team whose shirts are nearest our usual white (`our_usual_shirts_cielab` in `configs/teams.yaml`, the mean of our shirts on the four training matches); on all five matches that picks the team the captain named.
  - Swaps between two players of the same team, and the short mixed pieces above: these need appearance (M4's step 2).
  - `2026-12-09` had two referees (yellow and neon). Both are "referee".

### Who is who by look (the appearance and identity stages, M4, 2026-12-24)

M4's step 2. Players are often far away, running or turned, so a shirt number is rarely readable, and appearance is the main signal: `saha run-match <id> --stage appearance --stage identity` (`configs/identity.yaml`, `saha_ml/identity/`). Every setting was chosen on the four training matches. Golden was run with them fixed; only its review page was opened, to check that it renders.

- **Crops:** up to 12 per teams-stage piece, from the full 1080p video. The piece is split into 12 slices in time, and each slice gives its tallest box. A box qualifies if its feet are on the turf or hidden by the near boards, it is at least 60 px tall, and no more than 15% of it is covered by another person's box. That gives 15–19 thousand crops a match (95–118 MB), in about a minute.

#### The free check: no labels needed

Labels for who is who don't exist yet, but a match gives two kinds for free:
- **Same person:** two crops of one piece at least 2 s apart.
- **Two people:** two pieces of one team seen together for 1 s or more, with boxes apart (IoU under 0.3). Two tracks on one person overlap, so they don't count.

The scores are AUC, the share of same-person pairs found at 1% and 5% of two-people pairs let through, and rank-1: whether a piece's first third finds its own last third among the pieces of its team seen together with it. `saha identity bakeoff`, pooled over `2026-11-11`, `2026-11-26`, `2026-12-02` and `2026-12-09` (4,928 pieces for rank-1):

| Embedder | AUC | Found at 1% | Found at 5% | Rank-1 |
|---|--:|--:|--:|--:|
| Colour histograms (5 bands, turf masked) | 0.823 | 24.7% | 44.9% | 60.8% |
| SigLIP base (pretrained) | 0.766 | 15.2% | 33.0% | 52.4% |
| DINOv2 small (pretrained) | 0.705 | 11.2% | 25.1% | 42.2% |
| DINOv2 base (pretrained) | 0.685 | 9.7% | 23.0% | 35.8% |
| Colour + SigLIP, joined | 0.838 | 25.9% | 47.0% | 61.0% |
| **Head on colour + SigLIP, each match held out** | **0.913** | **36.9%** | **65.7%** | **81.7%** |

- The pretrained models trail a plain colour histogram. All of a team wears one shirt colour, so teammates differ mostly in small things: skin, hair, shorts, socks, shoes.
- **The head** (`saha identity train-head`) is a two-layer network on the frozen colour and SigLIP features. It is trained on the free labels with a masked contrastive loss:
  - crops of one piece are pulled together;
  - pieces known to be two people (seen together, or on two teams) are pushed apart;
  - pieces never seen together are left out, since they may be one player.

  It was trained four times, each time without one match, and scored on that match:

  | Held-out match | AUC: joined → head | Rank-1: joined → head |
  |---|--:|--:|
  | `2026-11-11` | 0.843 → 0.886 | 60.0% → 77.6% |
  | `2026-11-26` | 0.831 → 0.922 | 56.8% → 81.9% |
  | `2026-12-02` | 0.851 → 0.918 | 62.3% → 80.9% |
  | `2026-12-09` | 0.848 → 0.933 | 65.4% → 87.6% |

  Training takes about 2 minutes a head on the Mac. The head the stage uses, `models/identity-head/2026-12-24_v1/`, is trained on all four matches. On a training match, the stage uses the head trained without that match, so the checks there stay held out.
- **The check's bias:** a piece's crops share a moment, with the same light, place and distance from the camera. A feature that recognises the moment scores well here without recognising the person, and the head learns from exactly these pairs. The grouping check below, and later the captain's labels, measure people across pieces.

#### Swaps inside a piece, by look

The blocked pieces above showed swaps that got past both earlier cuts: two players side by side in one kit, or a short swap across kits. Each piece's crops, in time order, are split into a first and a last run where their looks differ most. The change is the lower of the two runs' mean similarity within, minus the mean similarity between them. The piece is cut if the change is 0.3 or more, with 2 or more crops a side, and up to 2 cuts a piece (`cut` in `configs/identity.yaml`).

- **The cut's frame:** between the two runs' crops, the frame where the piece's box is most covered by another person's (swaps happen as players cross), or halfway if it never is.
- **The parts:** a later part is numbered piece + 100 × its part. A part that looks more like the other team (by 0.05, against each team's mean look) moves to that team.
- **Choosing 0.3, by eye** (`2026-11-11`, 16 pieces drawn at random per band, before any cut): 11 of 16 were clearly two people at 0.3 or more, against about 4 of 16 between 0.2 and 0.3 (`2026-12-02`), where blurred crops set it off.
- **The cuts, by eye** (20 drawn at random, 3 crops before and 3 after):
  - `2026-11-11`: 16 of 20 are another person after the cut, several of them across teams, and one a referee before and a player after. The 4 needless cuts cost little, since grouping can join the parts again.
  - `2026-12-09`: 17 of 20, with 3 unclear.
- **Team moves:** on `2026-11-11`, 22 of 24 moved parts drawn are right, and 2 are unclear (a crop of the boards, a mixed crop). Moving to and from the referee was tried, for 1–5 parts a match. It didn't catch the one player → yellow referee cut seen on `2026-12-09`, so parts move only between A and B.

#### Grouping pieces into players

Per match and per team (A, B and the referee apart; keepers in their team), pieces are merged most alike first: average linkage on each piece's mean embedding. Two pieces are never merged when they:
- were seen together, or
- are too far apart to be one person: the distance between one's end and the other's start is more than 8 m/s × the time between them + 3 m.

Merging stops at a bar: a quantile (`link_quantile`) of the similarities between the team's pieces seen together, so each match sets its own bar. Groups are named A1, A2, … by screen time.

**The free grouping check** (`saha identity check-grouping`, the four training matches):
- **Rejoined:** every piece with 9 or more crops loses its middle third and becomes two pieces. Rejoined is the share whose two parts end up in one group again.
- **Wrongly joined:** half the pairs seen together are hidden from the grouping, and this is the share of them that end up in one group. Those pairs are two people that only their looks keep apart.

| Embedder | Bar | Rejoined | Wrongly joined | Groups per team |
|---|--:|--:|--:|--:|
| Colour | 0.7 | 41.6% | 3.2% | — |
| Colour + SigLIP | 0.9 | 35.3% | 1.6% | 79–184 |
| Colour + SigLIP | 0.7 | 46.0% | 3.0% | 36–65 |
| Colour + SigLIP | 0.5 | 48.9% | 3.6% | 23–33 |
| Head | 0.9 | 56.3% | 1.5% | 29–85 |
| Head | 0.7 | 59.8% | 1.9% | 20–40 |
| Head | 0.5 | 60.1% | 2.1% | 16–28 |
| **Head, after the cuts inside pieces** | **0.7** | **60.9%** | **2.0%** | **18–39** |

The stage uses the head at 0.7, after the cuts inside pieces. The check barely sees what the cuts fix, a piece holding two people, so the by-eye sheets above are the cuts' measure. Going down to 0.5 gives fewer groups and hardly more rejoined pieces, at the cost of more wrong merges. For the captain, moving a wrong piece out costs more than merging two groups.

- **Why rejoined stops near 60%:** before the cuts inside pieces, 644 of the 707 split pieces on `2026-11-11` that didn't rejoin were blocked: their two halves' groups hold two pieces seen together. A sheet of 13 of them showed two causes:
  - Some pieces already held two people, a swap the cuts missed: 3 clearly, a few more possibly. The check counts these as failures, though keeping their halves apart is right. This led to the cuts inside pieces.
  - Some groups mix teammates in look-alike dark shirts.
- **Tried and dropped:** a pass after the merges that moved each piece to the group it fits best, then merged groups again. It can undo early wrong merges, but on `2026-11-11` with colour at a 0.9 bar, rejoined fell from 27.9% to 25.1% and wrongly joined rose from 1.7% to 2.5%.

#### Results

| Match | Crops | Pieces cut by look (parts that moved team) | Pieces with crops | Groups (A / B / referee) | Kept boxes with a group |
|---|--:|--:|--:|--:|--:|
| `2026-10-21` (golden) | 18,085 | 55 (36) | 1,753 of 2,094 | 29 / 30 / 9 | 95.2% |
| `2026-11-11` | 19,154 | 69 (34) | 1,927 of 2,279 | 35 / 37 / 3 | 96.6% |
| `2026-11-26` | 15,027 | 52 (33) | 1,427 of 1,624 | 29 / 29 / 3 | 97.7% |
| `2026-12-02` | 14,986 | 39 (17) | 1,451 of 1,609 | 21 / 24 / 5 | 98.0% |
| `2026-12-09` | 15,392 | 42 (25) | 1,516 of 1,773 | 21 / 31 / 9 | 96.7% |

- Pieces without a crop are short, or always small or covered; their boxes have no group.
- **Review** (`saha review identities <match>`, served on localhost only): each team's groups as rows of crops, one per piece. The captain names our players, moves wrong pieces, merges groups that are one player, and puts pieces that hold two or more people in their own bin. Each row shows the row it looks most like among those it could still join (never one seen at the same time), with a one-click merge that keeps the bigger row; on `2026-11-11`, 48 of 62 rows have one. A small group's crops show that row, and "Move to" starts on it. Save writes `labels/identities.json` in the match folder (never in git). Golden's saved labels are what identity accuracy is scored on (`saha identity eval`): purity, completeness, and one-to-one accuracy over boxes. The bin's pieces are left out and counted.
- **Only our team is identified** (captain, 2026-12-24): the opponents' groups are neither named nor checked. The page opens on our team. Under it, **"Maybe ours"** lists rows filed under the opponents or the referee whose look (the embedder's, crops averaged) is nearer our team's mean look than the opponents', with the named row of ours each looks most like: a one-click move, or "not ours" (saved with the labels). The bar is `review.maybe_ours_margin: 0`, simply "nearer ours", not tuned.
- **Names across matches** (the gallery, `gallery` in `configs/identity.yaml`): every match's saved names give one mean look per player per match. Golden's names seed the other matches' suggestions (captain, 2026-12-24); a match's own names never suggest its own, so golden's suggestions come only from the training matches, and nothing trains or tunes on golden's names. Looks are compared in one space for all matches, by `gallery.embedder` (since 2026-12-24 the head taught with the captain's names, below): the head trained on all matches, or, when naming a match it was trained on, its copy trained without that match, for every match. So a training match is named by a head that never saw it or its names.
  - A group of our team with 6+ crops gets its most alike player's name if the similarity is 0.85 or more and beats every other player's by 0.15. A name can go to several groups (one player split by the grouping), but not to two seen together for more than 20% of the shorter one's frames: two of one player's groups on `2026-12-09` share 0.1–5% of their frames through a stray piece each, while teammates share the pitch most of the time.
  - The margin was chosen by eye on the training matches before any of their names existed. On `2026-11-11` at a margin of 0.03, one player got four groups: one right (their number readable) and three wrong, all at margins of 0.07–0.09. In our plain white kit the look doesn't carry from one match to the next.
  - At 0.15, 3–4 groups a match are named: the keeper's two groups (margins 0.68–0.80) and the distinctive shirts (0.17–0.25). By eye, 13 checked on the four matches are all right. Not measured until the training matches have names.
  - On the page, "Accept all suggested names" takes them; a row given a name another row has merges into it, and `saha identity eval` counts our team's rows with one name as one person.
  - **Measured** once two matches had names (2026-12-24), each named from the other only, as a new match would be: 15.4% of our players' boxes on `2026-11-11` get their right name from golden's names, and 11.8% on golden from `2026-11-11`'s (`named_accuracy`: unnamed boxes count as wrong). That is the keeper and the distinctive shirts; the rest still needs the captain, shirt numbers, or a look model trained on the same players across matches.

**On `2026-11-11`, our team** (a training match, 2026-12-24; the captain: 186 pieces moved, 19 merges, 11 names, 15 team changes, 11 pieces from "Maybe ours"): identity accuracy 43.9%, purity 90.2%, completeness 44.3% over 323,300 boxes; 17 people (11 named, and 6 small unnamed rows) in 41 pre-filled groups. Golden after one more move: 48.6%.

**On golden, our team** (`saha identity eval 2026-10-21`, 2026-12-24): the captain checked our team's pre-filled groups (116 corrections: 77 pieces moved, 13 merges, 7 names, 17 team changes, 2 new groups).

| Our team | Boxes | People | Pre-filled groups | Identity accuracy | Purity | Completeness |
|---|--:|--:|--:|--:|--:|--:|
| head, link quantile 0.7, cuts by look | 321,810 | 11 | 30 | 48.8% | 94.9% | 49.1% |

- The stage rarely puts two of our players in one group (purity 95%), but splits each into about 3 groups, so merging is most of the check. Fewer, bigger groups are the next thing to improve: motion linking, and the head retrained on cut pieces.
- The eval's headline is our team's. Scored over all teams it gives 75.1% (in the history too), but the opponents' and the referee's groups were left as pre-filled and score against themselves, so that figure isn't a measure.
- The labels favour the stage a little: they start from its groups.
- The first save scored 49.1% over 27 groups; moving more of our players out of the opponents' rows added their groups as the stage's mistakes. About 6 small rows under the opponents or the referee still look like ours (the keeper's colour among them), so the next eval will move a little.
- **Not done yet:**
  - names on the training matches (the gallery's first measured test); the plain white shirts need shirt numbers (step 3) or the captain;
  - shirt numbers (step 3);
  - a fine-tune on confirmed pieces, and the head retrained on the cut pieces (its training pairs still hold the swaps the cuts now find);
  - linking a piece to one that starts where it ended moments before.

### Shirt numbers (the numbers stage, M4 step 3, 2026-12-24)

`saha run-match <id> --stage numbers` (`configs/numbers.yaml`, `saha_ml/numbers/`) reads shirt numbers on the appearance stage's crops with PARSeq (Bautista and Atienza, ECCV 2022), the base model's pretrained weights, zero-shot.

- **Reading:** each crop (the box stretched to 224 × 112) is cut to two torso windows, each squeezed to the model's 32 × 128 input as its training words were; per crop the most confident read of one or two digits is kept. Our copy of the model code gives the same reads and confidences as the original on the same images. A lone digit with a lot of empty space around it is often read twice ("7" as "77"), with low confidence, so cutting close matters.
- **Windows and threshold,** chosen on `2026-11-11` with the captain's names and the roster's numbers (6,819 crops of named players with a number): at confidence 0.9, the middle torso alone read 2.4% of crops, 84% of them the player's number; the middle and upper windows 3.8%, 82%; the whole torso added 5.4%, 67%. Some "wrong" reads may be other shirts: numbers are worn only sometimes.
- **Confident reads per match:** `2026-11-11` 3.6% of crops, golden 2.2%, the other three 1.2–1.8%.
- **The vote** (per group of our team): the most read number with 5+ reads at 0.9 and half of the group's reads. On `2026-11-11`'s 37 groups (before the captain's fixes) it numbered 10, all with the number of the player most of the group is, 32% of our crops; 2 votes numbered 16 groups, 10 right.
- **From number to name:** the roster in `data/roster.json` (never in git). Numbers go before looks. A number two of our players share is named by look only if one wearer beats the other by the gallery's margin, else the page offers both. Players change shirts between matches, so a look from another match can't settle a shared number: on golden, before this rule, four groups of one player were all given the other wearer's name. A player's `also` in the roster lists numbers of other shirts they sometimes wear (a national team's 10 that two of ours own): they count as a wearer of it for the vote and the page's choices. Their `number` stays their own for the reader's labels and the report's "own number read".
- **Names given automatically, each labelled match named from the other one only** (`named_accuracy` of `saha identity eval`: our players' boxes whose group gets their right name; unnamed boxes count as wrong):

| Match | Looks only | Looks and numbers | Names given (right) | Offered as a choice |
|---|--:|--:|--:|--:|
| golden `2026-10-21` (test) | 11.8% | **23.8%** | 5 groups (4) | 4 groups |
| `2026-11-11` (the vote tuned here) | 15.4% | 43.2% | 12 groups (12) | 2 groups |

- The one wrong name on golden is a group three quarters one player and a quarter another, whose number was read: the captain's fix of the group fixes it.
- On `2026-11-26` (not labelled yet) the page opens with 8 suggested names: one by number alone, two shared numbers settled by look, and five by look.
- **Not done yet:** more reads per player (12 crops a piece now; reading more frames of each tall box would add votes), and the reader trained on our shirts (labels from the captain's names and the roster).

### A look model taught with the captain's names (M4, 2026-12-24)

**On `2026-11-26`, our team** (a training match, the third labelled; the captain: 55 pieces moved, 15 merges, 10 names, 6 team changes, 2 new groups): identity accuracy 62.0%, purity 96.0%, completeness 62.0% over 297,681 boxes; 14 people (10 named, and 4 small unnamed rows) in 29 pre-filled groups. A name typed in another spelling (lower case, say) counts as the roster's player.

The first head learned only from the free labels, which never say that two pieces are one person. With two training matches named, the head is retrained (`identity-head/2026-12-24_v2`, `head.names` in `configs/identity.yaml`) with half of its batches holding 10 of our named players, 3 pieces each from either match: the same name is one person, two names two people. That teaches what tells our players apart in one white kit, and across matches. Golden's names are never trained on.

- **Free check** (each training match left out, its names too): AUC 0.905, rank-1 81.8%, against 0.913 and 81.7% for the first head. Telling a piece's crops from its teammates' stays as good.
- **Names given automatically** (`named_accuracy`, each match named from the other two labelled matches, its own never; a training match by the copy of each head trained without it):

| Match | First head (free labels) | Head taught with names |
|---|--:|--:|
| golden `2026-10-21` (test, never trained on) | 23.8% | **32.8%** |
| `2026-11-11` | 37.7% | 46.1% |
| `2026-11-26` | 43.0% | 57.0% |

- Both use shirt numbers too, and the same bars (0.85 similarity, 0.15 margin). The first head often had the right player first too, but by margins too thin to trust in one kit; the new head opens those margins for the players it was taught.
- On `2026-11-26` every name given was right (14 groups); several left unnamed had the right player first by 0.10–0.12. A lower margin isn't safe: on `2026-11-11` the head without that match puts two players named only on golden (never trained on) 0.12–0.14 apart the wrong way. Players the head was never taught are the weak spot, so each newly named match helps.
- The stage still groups and cuts with the first head, so the saved labels (keyed by its pieces) stay valid.

### Shirt numbers on every box (M4, 2026-12-24)

The crops are 12 a piece, about a fifth of the boxes that could be cropped. The numbers stage now also reads every croppable box of our team (`boxes` in `configs/numbers.yaml`: every 6th frame, the body in the picture, not overlapping another person, 60 px or taller), straight from the video, with the windows cut from the box at full resolution. The votes count these reads where they exist.

- **Reads per match:** 31–39 thousand boxes of our team, 3.5–4.5 min each on the Mac. Confident reads: 2.5–3.8% of boxes, against 1.2–3.6% of crops (full resolution reads better): 2–5 times as many confident reads, though the crops' count includes the opponents.
- **The vote kept its settings** (0.9, 5 votes, half). On `2026-11-11` and `2026-11-26`, every wrong number at them was the keeper's green shirt read as an outfield player's number, or a mixed group reading the shared number (only offered as a choice). Groups numbered: 3 → 11 on `2026-11-26`; 10 → 12 on `2026-11-11`.
- **A number is a vote, not an answer** (as the brief says): if every wearer is in the gallery and the group clearly looks like someone else (margin 0.15, similarity 0.85 or more), the look names it. That is how the keeper's groups keep their name despite the shirt's number.
- **A shared number is settled by look only at the look's own bar** (similarity 0.85 or more to the chosen wearer, as well as the margin): a player in a shirt the gallery hasn't seen looks like neither wearer. This came from golden: in a shirt unlike their training-match one, a player sharing 10 got the other wearer's name on 3 groups at 0.73–0.78. The captain had said they sometimes wear another shirt. The training matches didn't change.
- **Names given automatically** (each match from the other two labelled matches; the head taught with names):

| Match | Numbers on crops | On every box | And the shared-number bar |
|---|--:|--:|--:|
| golden `2026-10-21` (test) | 32.8% | **45.2%** (blind) | 53.1% (after seeing golden's errors) |
| `2026-11-11` | 46.1% | 50.7% | 50.7% |
| `2026-11-26` | 57.0% | 78.5% | 78.5% |

- **Names given, right:** golden 13 of 13 groups (4 more offered as a choice of two); `2026-11-11` 15 of 16 (the miss: a mixed group of 480 boxes); `2026-11-26` 18 of 18.
- Golden's 53.1% is no longer a blind figure: the shared-number bar was added after its three wrong names were seen (it doesn't tune a number, and it leaves the training matches as they were). 45.2% is the blind one.
- **Left unnamed** are mostly players who wore no number that day and whom the head wasn't taught (two players named only on golden), and mixed groups.

### The number reader taught our shirts (M4, 2026-12-24)

PARSeq read our shirts zero-shot: on `2026-11-11` the numbers stage read the player's own number confidently on 1,009 boxes, and on 1,464 more with less confidence (0.3–0.9). `saha numbers train` (`saha_ml/numbers/tune.py`, `tune` in `configs/numbers.yaml`) teaches it our shirts without new labelling:

- **Labels from the captain's names and the roster.** On a training match with saved identities, every box the numbers stage reads is cached from the video (its top 70%, full resolution; about 1 min a match). The zero-shot reader scores each box: its own reads, and the probability of exactly the roster number of the player the captain named there. A box whose number is 0.6 or more likely on a window, with no other number read confidently, is labelled with it: 1,540 boxes on `2026-11-11` (6 numbers), 945 on `2026-11-26` (5). A decoy (another roster number, scored the same way) would pass on 52 boxes of each match, so few labels are wrong.
- **Keeping its general reading:** the zero-shot reader's confident reads of other text (not a number) are a third of each batch.
- **Training** is PARSeq's own (permuted targets), from the pretrained weights, with windows moved by up to 4% of the box and light changes of brightness, contrast and sharpness: 100 steps of 96, about 80 s on the Mac.
- **Short training is better:** 500 steps read our numbers everywhere (another number on 347 → 2,858 boxes of `2026-11-11`, more groups numbered wrong). Teacher share 0.5, label bars 0.3 or 0.6, and 250 steps at a lower rate gave alike results.
- **The bar moves to 0.95** for the taught reader (0.9 for the zero-shot one): at 0.9 its wrong reads grow about as fast as its right ones (2.4–3.2 times the zero-shot reader's), while at 0.95, 82–83% of its confident reads on named players with a number are their own number, against 68–75% for the zero-shot reader at 0.9.
- **Left out in turn** (taught on one labelled match, checked on the other; each reader at its own bar):

| Held-out match | Reader | Own number read, boxes | Another number, boxes | Groups numbered right | Wrong | Named boxes in groups numbered right |
|---|---|--:|--:|--:|--:|--:|
| `2026-11-11` | zero-shot | 1,034 | 347 | 9 | 3 | 41.7% |
| `2026-11-11` | taught on `2026-11-26` | **2,099** | 423 | **13** | 3 | **51.6%** |
| `2026-11-26` | zero-shot | 564 | 264 | 9 | 1 | 45.8% |
| `2026-11-26` | taught on `2026-11-11` | **1,482** | 322 | **13** | 2 | **60.4%** |

- **The groups numbered wrong** are mostly the keeper's: the green keeper's shirt reads 7, an outfield player's number (3 of the zero-shot reader's 4). The look overrides those (above). The copies left out know only 5–6 numbers (one match); the reader used on other matches is taught on both labelled matches.
- **Use:** `model.tuned` in `configs/numbers.yaml`; on a match it was taught on, the numbers stage reads with the copy taught without it, as the look head does. Confident reads of every box, each reader at its bar: 4.1–6.9% a match, against 2.5–3.8% zero-shot.
- **Names given automatically** (each match from the other two labelled matches, as above; the reader's settings were chosen on the two training matches, and golden was read once, at the end):

| Match | Zero-shot reader | Taught reader |
|---|--:|--:|
| golden `2026-10-21` (test) | 53.1% | **56.1%** |
| `2026-11-11` | 50.7% | **60.1%** |
| `2026-11-26` | 78.5% | **79.3%** |

- **Names given, right:** golden 14 of 14 groups (4 more offered as a choice of two); `2026-11-11` 18 of 19; `2026-11-26` 18 of 19. Both misses are groups mixing two or three of our players (on `2026-11-11` about four fifths one player; on `2026-11-26` about half one player and a quarter each of two others), each named after a smaller share.

### Each of our players (M4, 2026-12-25)

`saha identity players` (`saha_ml/identity/players.py`) scores the names suggested for the identity stage's groups against the captain's saves, player by player, on every match with saved identities. Each match is named from the others only, with the models taught without it, so the figures are what a new match gets. The report names players, so it stays in `data/reports/identity/` and never in git; here are only the totals.

- **Over the three checked matches** (golden, `2026-11-11`, `2026-11-26`; 13 players, 14–63 minutes each): our players' screen time is named right 65%, offered as a choice of two 7% (the shared number), named wrong 1%, left blank 27%. A name given is right 97% of the time.
- **By player:** the keeper, the distinctive shirts and well-read numbers are named 88–100% of their time; five players are named 0–46%, mostly left blank rather than named wrong: those seen on only one or two checked matches, or whose number is rarely read (1–3% of their read boxes).
- **Named wrong** comes from few pairs: one player's rows absorb three teammates (that name is right 75% of the time when given), and two others are mistaken for each other.
- **Rows:** each player is split into 2–4 of the stage's groups a match (the keeper 1–2), counting groups holding 5% or more of them (`players.row_min_share` in `configs/identity.yaml`).
- Per player the figures rest on 1–3 matches and a few groups each, so one group can move a player's share a lot.

### Teaching the models our players (M4, 2026-12-25)

`saha review teach` (`saha_ml/identity/teach.py`) asks the captain yes/no questions about pieces of matches nobody checked (`2026-12-02` and `2026-12-09`; never golden): per player, pieces that look like them or read their number, skipping pieces whose row is already named that player. Each answer is saved at once to that match's `labels/teach.json`.

- **Where answers go:** a yes piece is a named piece of that player for the look head (`head.names`), a look in the gallery and, if the player has a roster number, a label for the number reader. A no piece is a "not this player" pair for the head only. Unchecked matches are never scored.
- **Round 1:** 131 answers (24 yes, 107 no). Three players got no yes at all.
- **Golden leaked into round 1's questions.** The page picked questions in the gallery's space, and the gallery held golden's saved names. Replaying the picking (it reproduces all 131 questions) without golden's names, 39 questions wouldn't have been picked, 8 of them answered yes. Those answers are kept in `teach.json` under `picked_with_golden` (not asked again) and never taught. Golden is now left out of the page entirely: it doesn't pick, rank or show anything.
- **What that changed** (names given automatically on the three checked matches, each from the others; look head × the yes pieces in the gallery):

| Look head | Yes pieces in the gallery | golden | `2026-11-11` | `2026-11-26` |
|---|---|--:|--:|--:|
| v2 (names only) | none (before teaching) | 56.1% | 60.1% | 79.3% |
| v2 | all 24 | 69.2% | 60.0% | 79.3% |
| v3 (taught all answers) | all 24 | 75.5% | 60.5% | 82.7% |
| v2 | the 16 clean | 56.1% | 58.0% | 79.3% |
| v4 (taught the 92 clean answers) | the 16 clean | 56.1% | 52.2% | 82.7% |

  Golden's gain came from the 8 pieces picked with its own names: with the clean answers it stays at 56.1% under every head. The 75.5% first reported, and the per-player 73%, overstated it. On the training matches the clean yes pieces help `2026-11-26` (73.3% → 82.7% with v3 or v4) and v4 loses 6–8 points on `2026-11-11` whatever the gallery holds. Chosen on the two training matches: **v2 with the clean yes pieces** (`gallery.embedder: head-names`); v3 isn't used, v4 is kept as `head-clean` for the record. Free checks: v3 AUC 0.907, rank-1 83.2%; v4 0.911, 82.6%.
- **Per player after the fix** (`saha identity players`): named right 64% of our players' screen time, offered 6%, named wrong 2%, blank 28%; a name given is right 96% of the time. Before round 1: 65%, 7%, 1.5%, 27%, 97%.
- **The number reader retrained** with the yes pieces (`parseq-ours/2026-12-25_v2`, 235 more labels from `2026-12-09`, before the fix): left out in turn, its own number reads 2,095 and 1,414 (v1: 2,099 and 1,482), other numbers 423 and 299 (v1: 423 and 322), groups numbered right and wrong unchanged. A wash, so v1 (taught on the checked training matches only) stays and nothing is re-read.
- **The shared number 10** (captain, 2026-12-25: our players wear white shirts from other teams, and 10 is common on them): `common_numbers` in `configs/numbers.yaml`. A group's vote for 10 counts only if the group looks most like one of its wearers; otherwise its look alone names it. On the checked matches 16 of the 17 rows voted 10 were one of its two wearers. Measured with head v2 and round 1's yes pieces, ignoring 10 altogether dropped the share named right from 69.2% to 62.7% over the three matches (golden 69.2% → 58.8%, `2026-11-26` 79.3% → 69.8%, `2026-11-11` unchanged) and left one wearer unnamed (60% → 0% of their time); the rule changed nothing there, and keeps a teammate in another 10 shirt from going to its wearers.
- **Round 2** (2026-12-25): only players named right under 70% in the latest per-player report (`teach.focus_below`), up to 20 questions each (`teach.per_player`): 107 questions for 7 of the 8 such players. The eighth was seen only on golden, so the page has no look of them to search with. Every crop of a piece is shown (up to 12), and **a crop showing someone else can be removed** (a piece can hold a swap): a yes then teaches only the crops kept, the head also learns each removed crop as not that player, and the number reader drops the boxes nearer in time to a removed crop than to a kept one. Earlier yes answers are shown again so crops can be removed from them. Round 1 also showed that on `2026-12-02` someone else wears one of our players' numbers (7 pieces reading it, all answered no for that player), and that two other players' numbers are never read confidently on either match, so they may not have played them.
- **Round 2 results:** 135 answers (42 yes for 9 players, 28 crops removed from 9 pieces). With round 1's clean answers, 45 yes and 153 no pieces are taught (golden-picked ones left out), plus each removed crop as not that player. Head v5 (`identity-head/2026-12-25_v5`, `head-round2`): free check AUC 0.912, rank-1 82.1%. The number reader retrained with them (`parseq-ours/2026-12-25_v3`, 301 labels from the two unchecked matches) was another wash (left out: own number 2,147 and 1,428 boxes, v1 2,099 and 1,482; another number 419 and 313, v1 423 and 322; groups unchanged), so v1 stays. Chosen on the training matches only (names given right, `2026-11-11` / `2026-11-26`):

| Look head | Yes pieces as looks too (`gallery.taught`) | `2026-11-11` | `2026-11-26` | Mean |
|---|---|--:|--:|--:|
| v2 (`head-names`) | no | 60.1% | 79.3% | 69.7% |
| v2 | yes | 58.0% | 79.3% | 68.6% |
| v4 (`head-clean`) | no | 50.2% | 73.3% | 61.7% |
| v5 (`head-round2`) | yes | 60.5% | 82.7% | 71.6% |
| **v5** | **no** | 58.5% | **87.0%** | **72.8%** |

  The yes answers teach the head better than they serve as looks: as looks they add centroids that narrow the margin a name needs. Golden, scored once with the choice: **62.2%** named right (56.1% before teaching; identity accuracy unchanged, 48.6%). Per player over the three checked matches: named right 64% → **69%**, offered 6%, wrong 2%, blank 28% → 24%; a name given is right 97% of the time. Four of the eight players under 70% gained 7–23 points; the players with no or few yes answers (seen only on golden, or not found on the unchecked matches) didn't move, and one player is named after a teammate a little more (2% → 7% of their time).
- **Round 3** (2026-12-25): the captain chose the players (`saha review teach --player …`; names stay on the command line): the four missed most, and the two sharing 10, whom the captain wants named by look ("people change shirts"). 102 questions. For a shared number's wearers, the pieces that look most like each of them come first. A read number no longer picks a question where the piece clearly looks like someone else, as with the keeper's shirt reading an outfield player's number. 103 answers: 32 yes for 5 players, 71 no, and 21 crops removed from 3 pieces. The sixth player got only 2 questions and no yes: their number is never read on the unchecked matches.
- **Round 3 results:** head v6 (`identity-head/2026-12-25_v6`, `head-round3`) was taught the clean answers of rounds 1–3. Its free check is AUC 0.908 and rank-1 82.6%. On the training matches it did worse than v5: 70.8% (62.4% / 79.3%) with the yes pieces also used as looks, 67.1% (55.0% / 79.3%) without. A head's results also move with its training seed, so v5 and v6 were each trained twice more with other seeds. Names given right, gallery without taught looks:

| Look head | Seed | `2026-11-11` | `2026-11-26` | Mean |
|---|---|--:|--:|--:|
| v5 (rounds 1–2) | 0 | 58.5% | 87.0% | 72.8% |
| v5 | 1 | 58.5% | 87.0% | 72.8% |
| v5 | 2 | 60.0% | 77.0% | 68.5% |
| v6 (rounds 1–3) | 0 | 55.0% | 79.3% | 67.1% |
| v6 | 1 | 52.8% | 83.6% | 68.2% |
| v6 | 2 | 55.0% | 83.6% | 69.3% |
| **v5, mean of 3 seeds** | | **59.0%** | **83.7%** | **71.3%** |
| v6, mean of 3 seeds | | 54.3% | 82.1% | 68.2% |

  Averaged over seeds, v6 is 3 points under v5, more than the spread between v6's own seeds (2.1 points). So v5 stays. Golden isn't scored again, because nothing used to name it changed. The round-3 answers stay in `teach.json`, and the head after round 4 is compared with v5 the same way.
- **Round 4** (2026-12-25): the three players with the fewest examples, chosen by the captain. When players are named on the command line, rows already named that player are asked about too, up to `teach.per_group_asked` (6) pieces a row, and the page marks them "already named …: confirm". A confirmed piece is an example however it was named. 46 questions: 20, 20 and 6. One player's number is never read on either unchecked match, and the pieces that look like them match only weakly. They likely didn't play those matches, so their examples need a new match. Answers: 46 (40 yes, 6 no, 1 crop removed). The 40 yes rows were checked by eye on crop sheets before use: each player's rows show one person.
- **Fixing the examples themselves** (2026-12-25): the strip at the top of each player is one crop from each of their biggest named pieces, from the captain's names on the checked training matches and earlier yes answers. The captain saw other people in it. Any crop in the strip can now be removed. Its piece then opens below the strip, so the captain can remove its other wrong crops or answer that none of it is that player. On a checked match the fix is saved to that match's `labels/teach.json`, never to its `identities.json`: a crop removed is taught as not that player and dropped from the player's look in the gallery and from the number reader's labels, and a piece answered "no" goes the same way whole. `saha identity eval` and the per-player report still score the captain's saved names as they were.
- **Round 5** (open, 2026-12-25): every player (`saha review teach --all`), with rows already named them asked too: 212 questions on the two unchecked matches, plus the strips to clean. The captain asked not to retrain until more players are named (2026-12-25). More matches from the channel give questions through quick crops (below); `saha videos catalog` lists what each video is used for.
- **Quick crops** (2026-12-25; captain: "why are we running the whole match? there has to be a faster way for finding people"): the whole pipeline takes about 8 h a match on the Mac, since it tracks everyone in every frame. Finding examples of our players doesn't need that. `saha identity quick <match>` (`saha_ml/identity/quick.py`, `quick` in `configs/identity.yaml`) runs the detector on one frame a second, cuts out each person it is sure of (players and keepers, 0.5 or more, tall enough, clear of other boxes), and embeds them as the gallery does. The teaching page shows each player up to 3 rows of 12 crops that look most like them, each at least 3 s apart. The captain removes crops of someone else and answers for the rest. Answers are saved per crop (`labels/quick.json`), so they stay valid if the whole pipeline later runs on the match. A yes row's kept crops teach the look head as one person (many moments of one player); each removed crop, and each crop of a "no" row, teaches that it isn't that player. There is no on-turf filter (it needs the camera fit), so people at the boards and on the bench show too. The number reader and the gallery don't use quick answers yet.
  - **First try, `2026-09-23`:** 16,121 crops from 3,132 frames in 13 min, plus 3.5 min to embed. A player seen only on one checked match got rows at 0.79–0.84 similarity (the others 0.92–0.99), and the captain found none of them was that player: his look came from a match in other clothes. Two fixes followed. **More like these:** after an answer, the page asks for another row built from the crops the captain kept as that player on that match (same clothes and light), nearer one of those than to any crop said not to be them. **People in this match:** the match's crops grouped by look into 40 groups (k-means); clicking a group opens a row of its crops, so one click finds a player the rows missed. On `2026-09-23` most groups show one outfit, and one is a white shirt with that player's number.
  - The first page rejected every quick answer ("no questions on 2026-09-23"): its check for a known match ran before the quick answers' own. Nothing was saved. Fixed, with a test of the page's save step.
  - **Rows that never ended, of nearly the same pictures** (captain, 2026-12-25: "it keeps going for forever and brings the same pictures"). Every answer asked for another row, and the similarity bar (0.6) always finds more crops. Rows were only 3 s apart, so a player standing still showed the same picture again: on `2026-09-23`, 81% of one player's 492 kept crops were under 5 s from the next. Now every quick row (first rows, follow-ups, a picked person) is 15 s apart (`quick.min_gap_s`), and never within 15 s of a crop already kept as that player. Follow-ups come only after a yes, at most 5 (`quick.more_rows`), and one answered no or mostly removed stops them. Picking a person under "people in this match" starts them again. On the captain's answers so far (4 players on `2026-09-23`, 1 on `2026-12-23`), no follow-up crop is within 5 s of a kept one, against 8–17% before; the median is 57–242 s. A copy of the page, with its answers intercepted, stopped after 5 follow-ups, and after a no.
  - **A reload of the page showed it as it was when started** (captain, 2026-12-25: "did i lose my progress after the reload"). No answer was lost: each is saved at once, and 231 had been saved since that page started. But the page's list came from its start, so answered rows looked open again, and rows found while it ran were gone. The page now keeps both, so a reload shows where the captain left off: checked on a copy whose save step did nothing (2 answers, a crop removed and a follow-up row, all back after a reload).
- **Round 5 results** (2026-12-25; the captain: "this should be enough data"). Answers saved over rounds 1–5: 2026-12-02 407 (261 yes), 2026-12-09 377 (184 yes), the quick crops of 2026-09-23 342 rows (315 yes) and of 2026-12-23 104 (87 yes), and the 4 strip fixes on 2026-11-11. Head v7 (`identity-head/2026-12-25_v7`, `head-round5`) learned from all of them. Clean pieces of named players: 228 on 2026-12-02 and 144 on 2026-12-09 (v6: 30 and 45), plus 298 and 87 yes rows of quick crops. Free check: AUC 0.916, rank-1 84.1% (v5: 0.912, 82.1%). Names given right on the training matches, 3 seeds each:

| Look head | Yes pieces as looks too (`gallery.taught`) | `2026-11-11` | `2026-11-26` | Mean |
|---|---|--:|--:|--:|
| v5 (rounds 1–2), mean of 3 seeds | no | 59.0% | 83.7% | 71.3% |
| v7 (rounds 1–5, quick crops), seed 0 | no | 65.1% | 90.2% | 77.6% |
| v7, seed 1 | no | 60.9% | 90.2% | 75.5% |
| v7, seed 2 | no | 63.1% | 90.2% | 76.6% |
| v7, mean of 3 seeds | no | 63.0% | 90.2% | 76.6% |
| **v7, mean of 3 seeds** | **yes** | **65.8%** | **90.2%** | **78.0%** |

  Every v7 seed beats every v5 seed, by more than either head's spread over seeds (v5 4.3 points, v7 2.1). With five rounds of answers, the yes pieces now help as looks too: every seed gains 1–2 points, all of it on 2026-11-11. With v5 they cost 1.2 points. Adopted: v7 seed 0 (the default seed, as with v5), with `gallery.taught: true`. Golden, scored once with the choice: **78.2%** named right (62.2% with v5; identity accuracy unchanged, 48.6%). Per player over the three checked matches (`saha identity players`): named right 69% → **78%**, offered 6% → 1%, wrong 2%, blank 24% → 19%; a name given is right 97% of the time. The player found through the quick crops of 2026-09-23 went from never named to 27% named right. Seven others gained 4–30 points. One player fell from 89% to 66%: on 2026-11-26 their rows are now named after a teammate, whose name is right 75% of the time when given. That teammate and the player seen only on golden didn't move.
- **The player named least among those who still play** (captain, 2026-12-25: "we need to improve [him]"; another player no longer plays, and one came to 1–2 matches). Looked at on the training matches and the examples only, not golden's rows. Crop sheets of his examples show a white shirt with an orange 3 on five matches, and a national team's striped 10 on 2026-12-09. A teammate wears that shirt on three matches and a cream 10 on the other two. On 2026-11-26 his row reads 3 (47 of 57 confident votes) and is named right. On 2026-11-11 his main row also holds about 1,760 boxes of a teammate in white with a 7: it reads 7 11 times and 3 6 times, so no number wins. By look he is 0.88, against 0.85 and 0.84 for two other players in white, so no name. On his own boxes there the reader finds 3 86 times at 0.9, against 17 for 7. Adding that 10 to his roster entry (`also`) changes nothing on the training matches, where he wore 3. It only matters on the days he wears it, where the page will now offer him among the 10's wearers. The next step is examples: a teaching round on him, with quick crops of 2026-12-09, where the person in that shirt is him that day, and of 2026-12-16.
- **Round 6** (2026-12-25): that player only (`saha review teach --player …`), with quick crops of 2026-12-09 (12,105 crops) and 2026-12-16. On 2026-12-09 the "people in this match" grid showed the national team's striped shirt as one box; a teammate wore the cream 10 that day, so the box was him. 49 answers: 32 yes, 17 no. By eye, the yes rows are one person: the white 3 on 2026-12-02 and 2026-12-23, the striped 10 on 2026-12-09 and 2026-12-16.
- **Round 6 results.** Head v8 (rounds 1–6) didn't beat v7 on the training matches: 74.8% over 3 seeds, against 78.0%. The whole gap is one row of another player on 2026-11-26, which v7 names with margin 0.161 and v8 just under the 0.15 bar. The player himself didn't move (0% / 84%): he wore the white 3 on both training matches. So v7 stays. Quick crops kept as a player can also be looks (`gallery.quick`, one per player per quick match, compared in the space of the copy that never saw the match being named). That changed no name on the training matches, so it stays off. Held out, his 14 striped-shirt rows on 2026-12-16 were named right by v7 and by a v8 copy taught without 2026-12-16 (14 of 14; the teammate who wears that shirt at 0.68–0.69 at most). The rows were shown partly because they looked like him, so this flatters. Still, the shirt isn't what costs him on the checked matches.
- **Grouped by the taught head** (2026-12-25). What does cost him: on 2026-11-11 his main row also held a teammate in a white 7, so no number won the vote and no look stood out. The identity stage still cut and grouped with the first head (2026-12-24, `head`, no names). Pieces are now cut by `embedder` and grouped by `group_embedder`. Cuts stay the same, so the saved labels (kept per piece) stay valid: checked, the same pieces on all five matches, and the earlier outputs kept beside the current ones (`identity_grouped_by_head/`). Chosen on the training matches (our team):

| | `2026-11-11` | `2026-11-26` |
|---|--:|--:|
| Identity accuracy, grouped by `head` | 43.9% | 62.0% |
| Identity accuracy, grouped by `head-round5` (v7) | **63.0%** | **64.9%** |
| Our team's groups | 41 → 32 | 29 → 23 |
| Purity | 90.2% → 93.5% | 96.0% → 95.6% |
| Names given right | 67.1% → **79.2%** | 90.2% → 84.6% |

  The free grouping check agrees: split pieces rejoined 60.9% → 63.8%, hidden pairs wrongly joined 2.0% → 1.7%. On 2026-11-26 one row of another player is now blank on the same 0.15 knife edge, which explains most of the names drop. Listing his second shirt's 10 in the roster (`also`) cost 4 points on 2026-11-11 under the new grouping: a row mixing him and that shirt's other wearer became a three-way choice. His look already names him in that shirt, and a common number counts only where the look backs a wearer, so the entry was taken off (kept in his look note). **Golden, scored once:** identity accuracy **48.6% → 60.2%** (purity 97.0%, our team in 27 groups), names given right **78.2% → 96.5%**. Per player over the three checked matches: named right 78% → **87%**, offered 1%, wrong 2%, blank 19% → 10%; a name given is right 97% of the time. That player went from 46% to 80% (golden 89%, 2026-11-11 0% → 78%, 2026-11-26 84% → 70%).
- **Separation:** golden is the test: no question, gallery, head or reader that names it has seen its labels. `2026-11-11` and `2026-11-26` are both training data and development checks, each scored by models trained without it; questions are picked with their names, so their scores choose settings and golden's is the honest one.

### Clips of the matches not used yet (M4, 2026-12-26)

The look head knows our players mostly by their clothes: a player in a plain T-shirt on one match, after being taught hundreds of crops of him in the team shirt, was left blank there. The captain asked for many more examples in other shirts and looks, from the back and every angle ("the model is struggling when the players are backed"), without downloading whole matches: five 30 s clips of each match on the channel not used yet, one match left out for testing.

- **Clips** (`saha identity clips <match>`, `clips` in `identity.yaml`): yt-dlp downloads only the clips, cut at exact frames (re-encoded, about 20 MB each), starting at 10, 25, 40, 65 and 85% of the video (both halves). 10 matches, 9 at our pitch and 1 at another venue.
- **Each person followed through a clip:** the detector on every 3rd frame (10 a second; it runs about 4 frames a second on the Mac), and a cautious linker: a box joins a track where it overlaps where the track was heading, or its centre is within 0.4 box heights of it. A track ends rather than guess: two candidates within 0.15 of each other, a box another person's covers by more than `max_overlap` (those boxes never join or start a track), or 2 detected frames without it. On a first clip, the 12 longest tracks were each one person by eye, turning front, side and back. Most tracks are short (people overlap often), but 63% of the linked boxes are in tracks of 3 s or more.
- **Crops** every 0.4 s of a track, stored as quick crops with their clip and track, so the look head, the gallery and the teaching page use them as they use quick crops.
- **Free labels from the tracks** (`head.clip_tracks`): a track's crops are one person from every angle it turned to, and two tracks alive at once in a clip are two people, with no answer needed. Tracks the captain marks as holding two people are left out.
- **Naming** (`saha review clips`): per match, the tracks of 3 crops or more grouped into people by look (the identity stage's linkage, never two tracks alive at once), each group pre-named by the gallery where it clearly looks like one of our players (the gallery's bars), else offered the three players it looks most like and "not ours". Each track shows 8 crops as unlike each other as possible (farthest-first in the gallery's space). The captain names a group once and fixes single tracks. Every change saves to `labels/clips.json`; a match marked done becomes quick answers (one yes per player with all their tracks' crops, a no for the player a track was pre-named and isn't).
- **The test match: `2026-10-28`**, the captain's choice after naming all the clips (2026-12-26). `2026-08-26`, drawn at random first (seed 20261226), was never named. The test match's names only score the models (`saha identity eval-clips`: each track named as a new match's would be, from the gallery; shares of our players' crops named right, wrong and blank, and of strangers given one of our names). On `2026-08-26` neither team wears white (yellow shirts and bibs against black). Pre-filling "not ours" for groups that look under 0.5 like our players was turned off after seeing it: every group there, ours included, did.
- **Choosing, on development data only.** `2026-09-02`'s clips were held back as a development set (named by the captain, never taught while choosing), next to `2026-11-11` and `2026-11-26` (each named by the head copy taught without it, numbers included). Each recipe was trained with 3 seeds; per seed, every gallery setting was scored (similarity 0.75–0.85, margin 0.03–0.15, quick and clip looks in the gallery or not). The rule, fixed before looking: the highest mean share of our players named right over the three, with mean named wrong at most 3%, ties to the larger margin.

  | Recipe (mean of 3 seeds) | Bars | Named right: 11-11 / 11-26 / 09-02 clips | Mean right | Mean wrong |
  |---|---|---|--:|--:|
  | Head v7 (before) | 0.85 / 0.15 | 79.6 / 87.4 / 20.0% | 62.3% | 1.6% |
  | v7, best under the rule | 0.75 / 0.08, quick looks | 81.7 / 91.5 / 84.6% | 85.9% | 2.9% |
  | Names of the clips only, best under the rule | 0.75 / 0.12 | 81.0 / 87.0 / 41.5% | 69.9% | 3.0% |
  | **Names of the clips and the tracks (`clip_tracks`)** | **0.85 / 0.05** | **81.7 / 93.9 / 87.0%** | **87.5%** | **2.8%** |

  The margin was the blocker: with every player taught, v7 put the right player first for every one of our groups on `2026-09-02`'s clips, but the next player was within 0.06–0.14, under the 0.15 bar, so 80% were blank. The clip names alone made the look head worse at separating players (the best margin it passes the rule at is 0.12); the tracks' free labels (one person from every angle, two people when alive together) made it better. Quick and clip looks in the gallery didn't help under the rule (85.7% at best), so `gallery.quick` stays off. Strangers given one of our names on `2026-09-02`'s clips: 4.2% → 11.7%.
- **Kept: head v9** (`identity-head/2026-12-26_v9`, embedder `head-clips`, seed 0, every clip match but the test match taught): free check AUC 0.929, rank-1 83.9% (v7: 81.8%). `gallery.embedder: head-clips`, `min_similarity` 0.85, `min_margin` 0.05. The identity stage still cuts with v1 and groups with v7, so the saved labels stay valid; grouping with v9 isn't tried yet.
- **The test match, scored once** (`2026-10-28`'s clips, 120 of our tracks, 9 players): named right 71.2% → **78.7%**, named wrong 0.0% → **4.7%**, blank 28.8% → 16.7%; names given right 100% → 94.4%; strangers given one of our names 0.0% → 0.0%. Six players are named right on all their crops; one player's 50 crops are named after another (a pair mixed up on `2026-11-11` too), and two are blank (one was named right before). The 4.7% wrong is over the 3% the development rule allowed: it is reported, not tuned on.
- **Golden, scored once:** names given right 96.5% → **96.5%**. Every one of our 22 groups on golden was already named under the old bars, and the new ones give each the same name (checked group by group): golden's misses are groups holding two people (purity 97.0%). Identity accuracy is unchanged (60.2%: same groups).
- **The training matches** (each named by the copy taught without it): `2026-11-11` 79.6% → 81.7%, `2026-11-26` 84.6% → 93.7%. **Per player** (`saha identity players`, the three checked matches, each named from the other two): named right 87% → 91%, named wrong 2% → 4%, blank 10% → 6%; names given right 97% → 96%.
- **Every miss on the test match was a mixed row.** Of its 16 rows, two held two of our players each: 5 tracks of one player in a row of 15 of another's (the row took the bigger share's name: the 4.7% wrong), and two players about half and half (alike both, under the margin: the 16.7% blank). Each player's tracks alone clearly look like him in v9 (0.94–0.98, leads 0.16–0.30). Grouping by look alone joins tracks over the match's bar (0.48 there) unless they were seen together, and 30 s clips of short tracks rarely show two teammates together.

### Kept apart: two clearly different players are never one group (M4, 2026-12-26)

The captain, on the mixed rows: "I don't think there is any benefit to keeping them in one group". `group.apart` in `identity.yaml`: a piece of the identity stage (after its cuts), or a clip track, whose crops' mean look (in the gallery's space held out for the match, against the other matches' names) is most like one of our named players at `min_similarity` or more, beating the next player by `min_margin`, over `min_crops` crops or more, is that player clearly. Two pieces clearly two different players are never one group: a constraint like "seen together", also between the groups that hold them. The grouping's bar still comes from the pieces seen together only. Naming is unchanged.

- **Chosen on the development data only:** `2026-11-11` and `2026-11-26` regrouped (the real stage run into a scratch copy of each identity folder) and named, and `2026-09-02`'s clips (held back), with the three development heads of the clips' recipe (seeds 0–2); naming bars as kept (0.85 / 0.05). With the rule off, the copy reproduced the earlier development figures exactly. The same rule as before, fixed before looking: the highest mean named right, mean wrong at most 3%, ties to the larger margin. Every setting tried (similarity 0.80, 0.85, 0.90; margin 0.05, 0.10, 0.15; 3 or 6 crops) beat none, by 2.6 to 4.1 points.

  | Mean of 3 seeds | Named right: 11-11 / 11-26 / 09-02 clips | Mean right | Mean wrong | Purity of our groups: 11-11 / 11-26 | Strangers named (09-02 clips) |
  |---|---|--:|--:|---|--:|
  | None | 81.7 / 93.9 / 87.0% | 87.5% | 2.8% | 93.8 / 95.6% | 11.7% |
  | **0.90 / 0.05, 6 crops (kept)** | **87.1 / 96.8 / 90.9%** | **91.6%** | **1.5%** | **97.4 / 99.0%** | 9.1% |

  Identity accuracy barely moves (63.4 → 63.7% and 64.9 → 64.9%): a mixed group's minor player becomes a group of their own, which completeness counts as a split.
- **The identity stage re-run on all five matches** (3–5 s each; the pieces are the same, so the saved names stay valid; the groups before are kept in `data/matches/<id>/identity_before_apart/`).
- **The test match, scored once** (`2026-10-28`'s clips): named right 78.7% → **99.6%**, wrong 4.7% → **0.4%**, blank 16.7% → **0.0%**; strangers given one of our names 0.0% → 0.0%.
- **Golden, scored once:** names given right 96.5% → **96.1%**, wrong 1.6% → 1.6%, blank 2.0% → 2.3%; purity of our groups 97.0% → 97.6%, identity accuracy 60.2% → 59.2%. Two players gained (2,020 boxes), and one lost 3,012 boxes to a new row the gallery leaves blank; no name became wrong.
- **The training matches:** `2026-11-11` 81.7% → 87.0%, `2026-11-26` 93.7% → 96.8%. **Per player** (the three checked matches, each named from the other two): named right 91% → 93%, named wrong 4% → 2%, blank 6% → 5%; names given right 96% → 97%.

### Checking the saved names, photo by photo (M4, 2026-12-26 and 27)

The captain, on the mixed rows: "go over my selections ... let me correct them too", then "give me the ability to choose individual photos, remove them and add them to another group". `saha review check` lists names that are likely wrong, on the checked matches, the teaching answers and the quick answers:

- **The same name twice at one moment:** two pieces given the same name, on screen together with boxes apart (overlap under `group.max_common_iou`) for `check.min_together_s` or more and `check.min_together_share` or more of the shorter piece. One name is wrong, or the tracker followed one player twice ("same person": the item isn't listed again). On quick answers: two crops of one frame kept as the same player.
- **Looks like someone else:** a piece that clearly looks like another named player (`group.apart`'s bars, against a gallery without the match).
- **Found:** golden 20, `2026-11-11` 40, `2026-11-26` 44; teaching answers 8 (`2026-12-02`) and 4 (`2026-12-09`); quick answers 13 (`2026-09-23`); the clips' answers none.

**Single photos.** Each piece shows all its crops (12 at most). Selected photos move to another player, to the opponents or to "not sure" (taken from the player, given to no one), and can be moved back. On checked and teaching matches a move is saved in that match's `labels/teach.json` under `photos` (piece, crop frames, from, to; the latest move of a crop counts), and the crops also leave the piece's player as removed crops (as the teaching page's strip). On quick matches the crop is answered "no" for every player it was kept as, and "yes" for the new one.

- **What learns from them:** the look head (a piece's photos moved to a player, two or more, are that player; removed ones are NOT that player, as before) and the gallery (one more look per piece and player). The number reader only drops moved crops; it isn't taught the new names.
- **The eval:** each box takes the move of its piece's crop nearest in time (ties to the earlier crop). Moved to a player: that player, on our team; to the opponents or "not sure": unscored.
- **Tested on a copy of the labels** (two cards of `2026-11-11`, one teaching card, one quick card, a move and a move back): every answer saved as intended, earlier removed crops kept, and `2026-11-11`'s eval read 617 boxes moved (purity of our groups 97.3 → 97.4%, identity accuracy unchanged at 63.3%). The test result isn't in the accuracy history.

**Looked at by eye.** All 129 cards were looked at (crop sheets with each photo's nearest player): a fix suggested on 97, the same player twice on 21, not sure on 11. Most "together" cards are one piece that switches to another player for a few photos (a swap the cuts missed), so the fix is a few photos, not the piece. The suggestions (a note, piece names and photo moves) are kept in `data/reports/identity/check_suggestions.json` (`check.suggestions`; never in git: names), shown on each card with the photos outlined in red, and applied one card or one tab at a time. Nothing is applied until the captain does.

**The captain's fixes (2026-12-27).** 79 of the 97 suggested fixes were applied as suggested and 18 decided otherwise; none of the 21 tracker slips was marked "same person" (it changes no names). 11 whole pieces were moved, and 106 photo moves made on the checked and teaching matches. Re-scored with the same models on the fixed labels:

| Match | Names given right | Purity of our groups | Identity accuracy, our team |
|---|---|---|---|
| `2026-10-21` (golden) | 96.1 → 93.3% | 97.6 → 96.9% | 59.2 → 59.2% (11 → 12 people) |
| `2026-11-11` | 87.0 → 86.6% | 97.3 → 96.9% | 63.3 → 63.0% |
| `2026-11-26` | 96.8 → 94.7% | 99.1 → 97.9% | 64.9 → 65.3% |

Per player (the three checked matches, each named from the other two): named right 93% → 92%, wrong 2% → 3%, blank 5% → 5%, names given right 97% → 97%. The answer key changed, not the models: the old labels hid pieces holding two players, which the groups also mix. The look head isn't retrained on the fixed names yet.

### Every photo of each player (M4, 2026-12-27)

The captain: "group all training and test data of each individual player and show it to me, so I can see if anything is wrong". `saha review players` shows, per player, every photo labelled as them on every match, whatever its date: the training photos as the look head and the gallery take them (a checked match's named rows without removed or moved-away crops and pieces answered "no"; teaching answers given "yes" for one player only; quick crops kept as one player only, clips' names included; photos moved to the player on the check page), golden's saved names and the test match's clips (the answer key).

- **38,844 photos** of 13 players on 17 matches: training 29,703, golden 8,066, test 1,075.
- **Order and flags:** in each match's box, photos come least like the player first: their look (the gallery's space, its head trained on all matches) against the mean look of the player's training photos. A photo whose look is nearer another player's mean look by `check.unlike_margin` (0.05, the gallery's margin) or more is flagged with that player: 2,654 photos (6.8%; 3,768 or 9.7% with no margin). A hint only, not checked: in our plain white shirts many players look alike.
- **Fixes** are saved where each label lives: a checked or teaching match's `labels/teach.json` (`photos`, as on the check page), a quick or clips match's `labels/quick.json` (answers tagged `photo move`, which the clips page now keeps after its own when it saves), and a test match's `labels/clips.json` (`crops`: single photos named otherwise than their track; `saha identity eval-clips` now scores the test match photo by photo, identical without such photos).
- **Quick crops moved alone** to a player (one crop per answer) used to teach nothing: the look head took a yes answer only with two crops or more. They are now pooled per player and match into one piece.
- Tested on a copy of the labels (a photo of each kind moved to another player and back): every file as intended.
- **Re-scored after the captain's fixes there** (2026-12-27; the same models, the answer key changed: golden 106 photos, `2026-11-11` 148, `2026-11-26` 83, the test match 2 photos renamed):

| | Names given right (our players' time) | Purity of our groups |
|---|---|---|
| Golden `2026-10-21` | 93.3% → 93.7% | 96.9% → 97.3% |
| `2026-11-11` | 86.6% → 87.1% | 96.9% → 97.4% |
| `2026-11-26` | 94.7% → 96.5% | 97.9% → 98.0% |
| Test match `2026-10-28` (clips) | 99.6% → 99.6% (wrong 0.4%, blank 0%, strangers named 0%) | n/a |

  Per player over the three checked matches: named right 92% → 93%, wrong 3%, blank 5%, right when named 97%. On golden, the largest wrong case is one player's row (about 4 minutes) named after another by look (similarity 0.91); the rest are a teammate's seconds inside a row named after its main player. The blanks are mostly rows the stage filed under the opponents (never named) and a row mostly of one player.

### The look head retrained on the fixed names (M4, 2026-12-27)

After the captain's fixes on the check page and the players page, the look head was retrained and compared on the development data only, as v9 was chosen: `2026-11-11` and `2026-11-26` (each named by the head's copy without it) and `2026-09-02`'s clips (held back from the heads and the gallery), 3 seeds each, at today's naming bars (0.85 / 0.05). All are scored against today's labels, single photos moved included (on `2026-09-02`, a clip photo moved in the quick answers counts as moved).

- **A:** v9's recipe on the fixed names.
- **B:** A, with a player's pieces picked a different day first (`head.names.balance: day`; two heavily labelled days took more than half of a player's picks) and each clips day split into its tracks (`head.names.split_clip_tracks`; a clips day was one piece per player).

| Mean of 3 seeds | Named right: 11-11 / 11-26 / 09-02 clips | Mean right (seeds) | Mean wrong: 11-11 / 11-26 / 09-02 | Strangers named (09-02) | Free check AUC / rank-1 |
|---|---|---|---|--:|---|
| v9's development heads (names before the fixes) | 85.7 / 95.9 / 85.2% | 88.9% (90.8, 88.9, 87.1) | 1.0% (1.9 / 1.0 / 0.1) | 9.1% | 0.923 / 0.842 |
| A | 86.4 / 96.5 / 84.1% | 89.0% (91.4, 87.9, 87.8) | 1.0% (1.9 / 1.0 / 0.1) | 14.0% | 0.927 / 0.845 |
| B | 87.1 / 96.9 / 85.6% | 89.9% (88.1, 91.2, 90.4) | 2.1% (3.7 / 1.1 / 1.5) | 12.8% | 0.919 / 0.837 |

- **The fixed names change nothing measurable:** A is within 0.1 point of v9's recipe, and the seeds spread over 4 points. The fixes touched 1–3% of the photos taught; the names they give are read anyway by the gallery and the eval, without retraining.
- **B names a point more but doubles the wrong names** (1.0 → 2.1%, 4.5% on `2026-11-11` for two of the three seeds), and its free check is lower. Within the rule used for v9 (the highest mean right with mean wrong at most 3%) it would win, but by less than the spread between seeds, and not on every seed.
- **Kept: v9.** Neither recipe is adopted; golden and the test match aren't scored. Both settings stay in the code, off.

### How many labelled days the look head needs (M4, 2026-12-27)

A learning curve on the development data, scored as above (`2026-11-11` and `2026-11-26` by the head's copy without them, `2026-09-02`'s clips held back; bars 0.85 / 0.05; today's labels). v9's recipe was taught the captain's names from only 0, 3, 5 or 9 of the 14 labelled training days, picked at random per seed (3 seeds); the other days taught it nothing (no names, no clip tracks; `2026-08-26`'s unnamed clip tracks always kept). The 14-day point is A above.

**What was cut is only what the head is taught.** The gallery (the saved looks a new group is compared with) and the number votes still used every labelled day, so this measures how much naming the look model needs to learn from, not how many saved looks a new team would need. A new team's first matches would have fewer saved looks too, so for a new team this is optimistic.

| Days taught | Named right: 11-11 / 11-26 / 09-02 clips | Mean right (seeds) | Mean wrong | Strangers named (09-02) |
|---|---|---|--:|--:|
| 0 | 82.6 / 79.4 / 34.0% | 65.3% (68.7, 65.5, 61.8) | 0.9% | 13.6% |
| 3 | 81.2 / 89.8 / 75.3% | 82.1% (90.8, 81.1, 74.4) | 1.2% | 2.2% |
| 5 | 84.5 / 90.4 / 71.1% | 82.0% (87.3, 87.9, 70.8) | 1.5% | 7.2% |
| 9 | 85.1 / 94.4 / 85.4% | 88.3% (90.5, 91.7, 82.8) | 1.3% | 10.3% |
| 14 | 86.4 / 96.5 / 84.1% | 89.0% (91.4, 87.9, 87.8) | 1.0% | 14.0% |

- **The first few days do the most:** 0 → 3 days lifts the mean from 65% to 82%. On `2026-11-11` and `2026-11-26` the untaught head still names about 80% (numbers and saved looks do it); on `2026-09-02`'s clips, where only looks count, it names 34%.
- **By 9 days the curve is flat:** 9 and 14 days are within the spread between seeds (88.3% and 89.0%). More days mostly buy reliability: at 3–5 days the seeds spread over 16–17 points (which days were picked matters), at 14 over 4.
- **Days near the match matter more than the count:** on `2026-09-02`'s clips, every head taught `2026-09-09` (a week later) named 80–93% (12 heads, 14 days included), every head without it 38–71% (3 heads, with 3, 5 and 9 days). Players wear different clothes at different times, so a match is named best when one close in time was taught.
- **Wrong names stay at 1–1.5%** at every count. Strangers given one of our names on `2026-09-02`'s clips rise with the days taught, from 3 days on (2% → 14%); the untaught head names 14% too. One clips match, so this is a thing to watch, not a measure.
- `2026-11-11`'s score moves in steps of about 2 points (few groups). Nothing is adopted; golden and the test match aren't scored.

### Touches, passes and shots (the events stage, M5, 2026-12-27)

`saha run-match <id> --stage events` (`configs/events.yaml`, `saha_ml/events/`) runs rules on the positions stage's ball and people, with the teams stage's teams and sides and the identity stage's names (as a new match gets them, from the other matches only):

- **Touch:** a sharp change in the ball's velocity (4+ m/s) with a player within 1.5 m (a kick), or the ball staying within 1 m of one player for 0.6 s (a control). The referee nearest the ball means no touch. A sharp change near the boards with nobody in reach is a rebound.
- **Pass:** two touches in a row by different people, the ball travelling 3+ m and lost for at most 1 s. Complete to a teammate, intercepted by an opponent, out when the ball is lost near the boards.
- **Shot:** a kick at 8+ m/s toward the goal the team attacks, from within 25 m, aimed inside the mouth (±1 m). Saved (the keeper's touch next), blocked (an opponent's within 1 s), a goal to confirm (the ball reaching the goal line inside the mouth), else off target.
- **Possession:** each team's time from its touch to the next touch, at most 8 s, stopped where the ball is lost.
- **Heatmaps:** people's places every 6th frame in 1 m cells, turned so our team attacks the same way in both halves.

**How it's measured:** `saha review events <match>` opens four fixed minutes of a match, spread by time only (never picked by the predictions), pre-filled with the stage's touches. The captain deletes the wrong ones, adds the missed ones and sets team, player and action (pass, shot, other), plus "out" where the ball leaves play and "goal" where it goes in (`labels/events.json`). `saha events eval <match>` matches touches within 0.5 s and passes and shots within 0.7 s by the kick, one to one: precision, recall, team and player right on the touches found, pass outcome right (from the captain's next item), goals by their kick, and our possession share's error. Development: `2026-11-11` minutes 32–44, where the ball model ran. Golden: four minutes fixed on 2026-12-27 before any tuning, at 6:13, 16:40, 30:07 and 40:33 of the video.

**Before any labels** (counts, not accuracy):

| Match | Minutes | Touches | Passes (complete / intercepted / out) | Shots | Our possession | Ball known / on the turf |
|---|--:|--:|---|--:|--:|---|
| 2026-10-21 (golden) | 47.8 | 912 | 208 / 114 / 1 | 12 | 54.3% | 67% / 63% |
| 2026-11-11 | 51.1 | 920 | 228 / 94 / 2 | 7 | 51.0% | 71% / 67% |
| 2026-11-26 | 43.4 | 840 | 196 / 67 / 1 | 9 | 43.8% | 68% / 65% |
| 2026-12-02 | 45.5 | 736 | 173 / 70 / 0 | 9 | 54.8% | 57% / 55% |
| 2026-12-09 | 48.1 | 632 | 138 / 50 / 0 | 3 | 52.9% | 52% / 47% |

- By eye on contact sheets of `2026-11-11`'s development minutes, about 13 of 16 touches were plausible. The misses were a dead ball (the referee holding it, someone fetching it near the boards: the referee rule came from these) and players near the camera with their feet hidden.
- **Shots look badly undercounted:** 11 goals were scored on `2026-11-11` and the stage finds 7 shots. Shots are often in the air or at the far goal, where the ball is lost; the captain's shot labels will measure it, and the shot rule is the first to tune on them.
- The ball is unknown in 29–48% of a match's frames. The ball model's dots exist only for golden and `2026-11-11` minutes 32–44; elsewhere the ball is the detector's alone, which finds fewer touches (`2026-12-09`: 632).

#### Claude's first pass on the development minutes (2026-12-27)

While the captain was away, Claude labelled `2026-11-11`'s four development minutes itself, from still frames (`by: claude` in `labels/events.json`; the page shows those rows in purple, and the captain's "done" replaces Claude's). Claude looked at 188 moments: the stage's 92 touches, plus every weaker change in the ball's velocity that the stage skipped (5-frame strips, 0.4 s either side). Player names are scored only on rows the captain checked, so player accuracy stays empty until then. Golden's four minutes are untouched, left for the captain and scored once.

- 80 of the stage's 92 touches were real. All 12 false ones were in stopped play: an injury, a goal being fetched, the ball brought back from the bench gap, a free kick being set. Claude found 57 more real touches, mostly gentle dribble touches and touches near the camera.
- **Two rules tried** (`configs/events.yaml`; chosen on these minutes only):
  - **tiers (kept):** a gentler change (2+ m/s) counts with the feet within 0.8 m.
  - **stoppage (off since 2026-12-27, the captain: hard to trust):** no touches while the crowd is slow (the median speed of everyone but the referee, averaged over 4 s, under 1.1 m/s for 6 s or more, the last 1 s kept). It removed the dead-ball touches but also real ones. F1 moved only 75.4% → 76.5%, passes found fell 92.3% → 84.6%, and our possession share read 45.4% against 53.4% labelled (51.1% without it). Over the match it removed 98 of 1125 touches.
- A wider tier (8 m/s with 2.5 m reach) found more touches but hurt the team call (95.8%) and pass precision (58.5%), so it was kept off.

| Settings (development minutes, Claude's labels) | Touches right | Found | F1 | Team right | Passes right | Found | Outcome right |
|---|--:|--:|--:|--:|--:|--:|--:|
| Before | 88.0% | 58.7% | | 98.5% | 70.6% | 92.3% | 71.4% |
| Stoppage only | 97.4% | 54.3% | | | | | |
| Stoppage + tiers (2026-12-27, then turned off) | 95.7% | 63.8% | 76.5% | 98.6% | 73.3% | 84.6% | 69.2% |
| **Tiers only (kept)** | **86.8%** | **66.7%** | **75.4%** | **98.7%** | **68.6%** | **92.3%** | **71.4%** |

Both shots in those minutes were found. The three "events (development)" rows in the accuracy history are before, stoppage + tiers, and tiers only.

Golden's four minutes were pre-filled again from the stage with tiers (117 items, was 100), still untouched by anyone. The old pre-fill is kept in `labels/backup/`.

With tiers only (counts, not accuracy):

| Match | Touches | Passes (complete / intercepted / out) | Shots | Our possession |
|---|--:|---|--:|--:|
| 2026-10-21 (golden, run only) | 1097 | 210 / 114 / 1 | 12 | 54.3% |
| 2026-11-11 | 1125 | 230 / 98 / 1 | 7 | 51.6% |
| 2026-11-26 | 1018 | 198 / 67 / 1 | 9 | 43.8% |
| 2026-12-02 | 868 | 175 / 69 / 0 | 9 | 55.0% |
| 2026-12-09 | 825 | 140 / 48 / 0 | 3 | 52.5% |

**Goals are the big gap.** The video titles give the final scores: 46 goals over the five matches. The stage calls 1 shot a goal: most goals are in the air or at the far goal, where the ball is lost. Kickoffs after a goal (a still ball at the centre, both teams in their halves) found about 60% of them, too few to count. The arena's LED scoreboard is readable in wide shots and is the next idea (a first look below, under "Goals from the arena's scoreboard"); until then, the stats stage takes goals from the title.

#### The captain's check of the development minutes (2026-12-27)

The captain went through Claude's first pass on `2026-11-11`'s four minutes and marked all four done: 41 rows changed (team, player, action or time), 1 touch added, none deleted. The page had said to mark a goal as "out", so the labels gained a **goal** kind (`G` on the page, or Out/Goal on a selected out; the team that scored), and the captain's goal at 39:25 replaced Claude's "out". `saha events eval` now scores goals by their kick (the last labelled touch before the goal) against the stage's shots called a goal, and names on every row of a minute the captain marked done.

| Development minutes, tiers only | Touches right | Found | F1 | Team right | Player right | Passes right | Found | Outcome right | Shots right | Found | Goals found | Possession error |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Claude's labels | 86.8% | 66.7% | 75.4% | 98.7% | | 68.6% | 92.3% | 71.4% (14) | 2 of 2 | 2 of 2 | | 2.3 points |
| **The captain's** | **86.8%** | **66.2%** (92 of 139) | **75.1%** | **96.7%** (91) | **81.6%** (38) | **65.7%** | **92.0%** | **88.9%** (18) | **2 of 2** | **2 of 6** | **1 of 1** | **3.8 points** |

- Touches barely moved: the captain's check agreed with Claude's still frames on which moments were touches.
- **Names:** 7 of 38 named touches were wrong. 5 went to the right player under another player's name (the identity stage's naming as a new match gets it), 1 to an opponent in a tight spot, 1 to an unnamed piece. With the captain's saved identities for the match instead, 32 of 38 were right: they fix one player's three touches but leave other pieces unnamed.
- **Shots:** the captain marked 6, the stage found 2 (both real). 3 of the 4 missed were kicked into the air, and the shot rule reads the ball's path on the turf only; the 4th kick wasn't found as a touch. Too few to tune on; shots in the air are the gap, with goals.
- **The goal** was found, a shot aimed into the mouth whose ball reaches the goal line ("a goal to confirm").
- The labels backup before the goal change: `labels/backup/events_captain_2026-12-27_before_goal.json`.

#### Passes first, touches put aside (2026-12-27)

On golden the captain checked the stage's touches for team, name and action (17 rows changed), but added and deleted none: placing every touch and hunting for missed ones is too slow to do by hand, so "touches found" and "touches right" can't be measured there (they would read 100%). The captain put touches aside for now: **passes first**. `saha events eval` now leaves touches, shots, goals and possession unscored on a check that added and deleted nothing (team and player right are still given), and scores passes on their own.

**Where the passes went wrong** (`2026-11-11`'s four minutes, the captain's labels): passes to a teammate were 22 of 26 real, but "intercepted passes" only 2 of 9; the other 7 were a dribble or a duel lost, which one camera doesn't tell apart from a pass cut out. Two wrong passes to a teammate were a ball crawling at 1.4-2 m/s for 3-5 s; the slowest real pass averaged 3.9 m/s. The receiver standing close at the kick (a duel) didn't separate them, nor did the passer staying behind the ball.

**The rule now** (the captain's idea: who has the ball, then a teammate): a pass is the ball going from one player to a teammate, at least 3 m at a mean speed of 3+ m/s from the kick to their touch (`pass.min_speed_mps`). The ball going to the other team is a lost ball, not a pass (`pass.intercepted: false`); out of play stays a pass out. Possession and duels are unchanged. The stats stage then gives pass attempts as unavailable (the contract's `passes`: null) and `passes_completed` as passes to a teammate.

| `2026-11-11`, four minutes, the captain's labels | Passes right | Found | To a teammate: right | Found |
|---|--:|--:|--:|--:|
| Before (intercepted passes counted) | 65.7% | 92.0% | 71.4% | 83.3% (15 of 18) |
| **Teammate only, 3+ m/s** | **87.5%** | **84.0%** (21 of 25) | **78.9%** | **83.3%** (15 of 18) |

"Found" falls only by the 2 passes that reached an opponent, which aren't called passes any more. 25 labelled passes are few: a rough check, chosen on development minutes only.

Passes per match now (to a teammate, plus out): `2026-10-21` 190, `2026-11-11` 210, `2026-11-26` 185, `2026-12-02` 161, `2026-12-09` 126 (before: 325, 329, 266, 244, 188 with intercepted ones).

**The pass check:** `saha review passes <match>` (port 8772) shows only passes in the same four minutes, one row each with the passer's team, our player and where it went (teammate, opponent, out), saved to `labels/passes.json`. It starts from the passes in the captain's touch check where there is one (their fixes kept), else from the stage's. `saha events eval` scores passes on it once a minute is done. Golden's starts with 29 passes (20 to a teammate, 7 to an opponent, 2 unset), from the captain's touch check.

#### Golden's passes (2026-12-27)

The captain checked golden's four minutes on the pass page: 29 passes from their touch check, outcomes set, none added. Their notes, put into `labels/passes.json` (copies of each state in `labels/backup/`):

- A ball handed to the referee and an opponent's foot put on the ball while our player had it: not passes, deleted.
- Two passes that left the picture: where they went can't be seen, so they count as passes but not in where-it-went.
- **Who got it first decides**, a bad first touch included: a pass that reached the passer's teammate, who then lost it with a bad control, went to the passer's team; a pass that hit an opponent first went to the other team, even if the passer's team got it back.

The first save read the page's "teammate" and "opponent" from our side on the opponents' passes. On all 15 of our passes the outcome agreed with the team of the next touch in the captain's touch check; on 9 of their 11 it was the opposite. The captain confirmed it, and their 10 outcomes were flipped and checked again on the page, which now says it from our side ("one of us", "one of them", whoever passed). The first score is kept in the accuracy history; the answer key fixed is the one that counts.

| `2026-10-21` (golden), four minutes | Passes right | Found | To a teammate: right | Found | Where it went right |
|---|--:|--:|--:|--:|--:|
| First save (their passes read from our side) | 75.0% | 53.6% (15 of 28) | 45.0% | 75.0% (9 of 12) | 60.0% |
| **Answer key fixed** | **75.0%** | **55.6%** (15 of 27) | **75.0%** | **93.8%** (15 of 16) | **100%** (15) |
| For comparison: `2026-11-11` (development) | 87.5% | 84.0% (21 of 25) | 78.9% | 83.3% (15 of 18) | 93.8% |

- **Passes found** are low by design. Of the 12 not found, 7 went to the other team (lost balls, not passes, for the stage), 4 went where can't be seen (out of the picture, or the passer's team unset), and 1 reached a teammate.
- **The 5 wrong passes** were all touches the captain's touch check marked as not passes: two of the opponents' touches 0.3 s apart at the minute's end, one just before their shot, one of ours after a pass that left the picture, one with the team unset.
- **Bias:** the labels started from the stage's touches and none were added. That favours the stage a little, as golden's boxes did the detector.

#### The captain's names on checked matches (2026-12-27)

The website should show the names the captain checked (their request). With `names.checked` (`configs/events.yaml`), a match whose identities the captain saved (golden, `2026-11-11`, `2026-11-26`) takes their names and teams per piece, with single photos they moved; the other matches keep the names a new match gets. `events.json` and the eval report say which (`names`), and the history marks a score made with the captain's names.

| `2026-11-11` (development), four minutes | Touches right | Found | Team right | Player right | Passes right | Found | To a teammate: right | Found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Names as a new match gets them | 86.8% | 66.2% | 96.7% | 81.6% (38) | 87.5% | 84.0% | 78.9% | 83.3% |
| The captain's names and teams | 86.0% | 66.2% | 97.8% | 84.2% (38) | 83.3% | 80.0% | 78.9% | 83.3% |

- **Player right** moves little: most touches given to the wrong player of the right team are the rules choosing the wrong one of two players near the ball, not a wrong name.
- **Passes** change by one: the captain's teams moved a few pieces between the teams, and a pass needs both ends on one team.
- Golden isn't scored again with these names (it is scored once).

#### The captain's teaching answers on the other matches (2026-12-29)

A player of ours was missing from `2026-12-09`'s page, though the captain had answered yes to 10 of their pieces on the teaching page. Three rows looked most like them (similarity 0.91–0.94, over the 0.85 bar), but only 0.02–0.03 more than like a teammate, under the 0.05 lead. Their number was never read. So the rows stayed blank, and blank rows don't reach the site. On `2026-12-02` the same player had 0.6 min named, while 15.6 min of blank rows held the captain's yes answers for them. The captain chose to use the answers.

With `names.taught`, a match whose identities aren't checked takes the captain's teaching answers on it (`labels/teach.json`, the last answer per piece and player):
- a piece answered yes for one player is that player;
- a blank row whose answered pieces all say one player is that player;
- a piece answered no for its row's name loses the name.

A taught name can clash: one name on two people more than 2 m apart in one frame (closer is one person tracked twice). Then the less trusted piece loses the name if it clashes in 20% or more of its boxes, the share the gallery allows two rows seen together. Trust runs from a guess by look or number, through a row the answers name, to a piece the captain answered. Neither setting was tuned. `events.json` says `names: taught`.

| | Our named time | Clashes (two people, one name) | The missing player |
|---|--:|--:|--:|
| `2026-12-02` before | 149.7 min | 120 s | 0.6 min |
| `2026-12-02` with the answers | 163.3 min | 103 s | 14.4 min |
| `2026-12-09` before | 109.2 min | 27 s | 0 min |
| `2026-12-09` with the answers | 119.9 min | 38 s | 9.1 min |

- On `2026-12-09`, 24 of the 38 s are between two of the captain's own yes answers: two pieces answered yes for the same player, more than 2 m apart at once. One of the two holds someone else for part of its length (a piece's answer is given on up to 12 of its crops). Such pairs are kept: both are the captain's.
- Every player with saved names or yes answers on a match is now on its page. Nothing here is scored: there are no event labels on these two matches.

#### One person can't be in two places: naming biggest rows first, ruling players out (2026-12-29)

The captain's idea after the missing player: two people on screen at once can't be the same player, so a player already named on one of them is ruled out for the other. Two changes to the gallery's suggestions (`identity.yaml` `gallery`), chosen on the development matches:

- **`biggest_first`.** The look pass used to name the most similar group first. On `2026-12-02` a 0.6 min row looked a little more like the missing player (0.949) than their 8 min row (0.940). It took the name, and every row on screen with it was then refused it. Now the biggest groups (most crops) are named first.
- **`eliminate`.** A group still blank is then compared only with the players not named on a group seen together with it, with the same bars (0.85, a lead of 0.05). One group at a time, most similar first, since each name rules out more.

| Named right (wrong) | Both off | `biggest_first` | Both on |
|---|--:|--:|--:|
| `2026-11-11`, the captain's saved names | 87.1% (4.4%) | 87.1% (4.4%) | 87.1% (4.4%) |
| `2026-11-26`, the captain's saved names | 97.1% (0.3%) | 97.1% (0.3%) | 97.1% (0.3%) |
| `2026-12-02`, boxes of pieces the captain answered yes | 89.4% (0.5%) | 98.6% (0.5%) | 99.2% (0.5%) |
| `2026-12-09`, the same | 89.8% (0.0%) | 89.8% (0.0%) | 89.8% (0.0%) |

The teaching answers are a weaker answer key than saved names: their pieces were picked because the look or a read number pointed at the player. On `2026-12-09` the missing player's rows were never on screen with their look-alike's named row, so nothing was ruled out; the teaching answers name them there.

**Golden and the test match, once.** Golden first scored **84.6%** named right (was 93.7%). But the roster had changed in between: the captain said the missing player no longer wears 13. Taking the number away also took it from past matches, where it named their rows. The roster now has `number_until` (a number counts only on matches played before that date; `numbers/vote.py` `worn_on`), and with it golden scores **93.7%**, as before. The test match's clips: 99.6% right, 0.4% wrong, as before. Both are in the accuracy history, the 84.6% too.

#### Who passed (2026-12-28)

The site counts passes per player, so `saha events eval` now also scores the passer: our labelled passes with a name, found, credited to that player (`pass_player_right`). On the two checked matches (four minutes each; the stage given the captain's names, `names.checked`):

| Our team, passes to a teammate | `2026-10-21` (golden) | `2026-11-11` (development) | Both |
|---|--:|--:|--:|
| Real (the captain's) | 9 | 7 | 16 |
| Shown by the stage | 11 | 7 | 18 |
| Found | 9 | 5 | 14 (88%) |
| Found and credited to the right player | 9 | 4 | 13 (81%) |
| Shown that are real | 9 of 11 | 5 of 7 | 14 of 18 (78%) |

- Over all our named passes (lost balls and outs too, which the stage doesn't call passes): golden 9 found of 15, all 9 to the right player; `2026-11-11` 9 found of 12, 8 to the right player (one went to a row without a name).
- What goes wrong: 4 passes shown that the captain didn't call passes, 2 missed (5 s apart on `2026-11-11`), 1 credited to an unnamed row.
- **Small:** 16 passes. A share of 16 can be 15–20 points off; a longer check on a match nobody has looked at would say more.
- The site's counts cover only the footage where the ball's place is known (51–71% of each match), so a match's real total is higher than the count shown.

#### Passes and passers learned from the labels (Option A, 2026-12-28)

The captain asked whether a learned model beats the rules, with the labels we have. `saha events learn` (`saha_ml/events/learn.py`, `learn` in `configs/events.yaml`) trains two small models on the positions stage's tracks, with the events stage's touches as they are:

- **Passes:** every pair of linked touches by two teammates (the rules' candidates before their 3 m and 3 m/s bars), described by the ball between them (distance, time, speed, fastest, seen on the turf or in the air) and the two touches (velocity change, kick or control, distance to the feet, the next nearest player). A logistic regression (L2 1, standardized) says which are passes; a pass at probability 0.5+.
- **Who touched it:** every player within 3 m of the ball at a touch, described by distance (and past the nearest), how it changes 0.3 s before and after, whether they are behind the ball as it leaves, speed. A conditional logit picks one, instead of the nearest.

Trained on `2026-11-11`'s four checked minutes (each left out in turn to check), then on all four and scored once on golden's, settings fixed before. No new library (NumPy and SciPy).

| | Passes to a teammate: right | Found | Who touched it: right |
|---|--:|--:|--:|
| `2026-11-11`, rules (tuned on these minutes) | 78.9% | 83.3% | 86.5% (37) |
| `2026-11-11`, learned (each minute left out) | 68.8% | 61.1% | 86.5% (37) |
| **Golden, rules** | **75.0%** | **93.8%** (15 of 16) | **95.2%** (63) |
| Golden, learned | 73.7% | 87.5% (14 of 16) | 92.1% (63) |

- **Not better, with these labels.** The pass model learned from 26 pairs (15 passes); the kicker from 35 named touches. On golden it found one pass fewer and named two touches wrong that "nearest" got right.
- **What they learned makes sense:** a pass ends in a kick at the far end, travels further and faster; the kicker is the one the ball moves away from, who is behind it and was closing in. With a few hundred labelled passes they may beat the rules; the captain's pass checks would be their training data.
- The rules stay. `saha events learn` is kept to try again when there are more labels.

**Balls in the air and passes** (the same minutes): 16 of 52 labelled passes had the ball in the air or unseen for 30%+ of the 1.5 s after the kick. On `2026-11-11` 7 of the 20 found went through the air: the stage bridges the ball from the kick to the next touch (up to 4 s), which is enough for a pass. Of golden's passes to a teammate one was missed. Shots are different: 6 of the 8 labelled shots went into the air or out of sight right after the kick, and 3 of 8 were found.

#### The development minutes re-checked, and what is left (2026-12-29)

The captain asked how passes could reach 90%. Before changing anything, they went over `2026-11-11`'s four minutes again (Claude's first-pass notes there are from still frames) and corrected them. On the corrected labels: passes to a teammate right 78.9% → **75.0%**, found 83.3% → **78.9%** (15 of 19); touches named right 84.2% → 87.8% (41). A stricter answer key, the same stage.

What is left, every case looked at on the labels and the video:

| | Cases |
|---|---|
| **Shown, not a pass** (5) | an opponent's dribble given to two of their rows; touches that aren't there; a long kick upfield the captain calls not a pass; a dead ball sent back to the centre after a goal; a loose ball rolling out of a duel |
| **Missed** (4) | our keeper's three passes (a high ball never seen; a lofted kick out of the far goal; the ball in the keeper's hands, not on the turf); a receiver's touch at the near boards |

- **No rule change.** Each extra has its own cause, and no bar on what the stage measures (travel, time, speed, the kick's distance to the feet, the next nearest player, the share of the ball seen) separates the five from the 15 right ones: any bar that drops one is fitted to 19 passes. Golden is not used to choose rules, so the earlier ideas taken from golden's misses (two touches 0.3 s apart, a pass after the ball left the picture, a team not known) were dropped: none of them touches a `2026-11-11` error.
- **Keepers are the one pattern.** All three of our keeper's passes were missed, against 19–20 of the other 23 passes found. The touch rule reads changes of a ball on the turf, and a keeper's pass usually starts in the air (a kick from the hands, a throw, a lofted ball). The stage finds 21–37 keeper touches a match, both keepers together (3% of touches). A keeper *holding* the ball (its picture inside the keeper's box for 0.4 s+, then gone) was counted without labels: 9 times on `2026-11-11`, 6 with a keeper touch already and none of the three missed, so holds are not what is lost; the ball in the air is.
- **What it needs:** a longer check on a match nobody has tuned on (the pass page on `2026-11-26`), to see whether keepers' passes and the other cases repeat before a rule is written for them.

#### `2026-11-26`'s pass check, pre-filled (2026-12-29)

The pass page on `2026-11-26` (`saha review passes 2026-11-26`) is ready for the captain. It is pre-filled with the stage's passes, after the ball model ran over the whole match, and with Claude's first pass from still frames, as on the touch page:

- **The stage's 24 passes** in the four minutes each carry a note. None is plainly wrong; 4 are marked unsure:
  - a kick time;
  - who got the ball first;
  - a pass, or a loose ball out of a duel;
  - in a scramble at our goal, the keeper or a defender.
- **6 passes the stage missed** were added, 2 of them marked unsure. Claude looked frame by frame at every stretch with no stage touch. The 4 sure ones are all a keeper's pass:
  - their keeper's long ball out of their goal;
  - their keeper rolling it out;
  - our keeper rolling it out;
  - their keeper's pass from halfway.
- Nothing here is scored: these are Claude's notes, and only minutes the captain ticks count.

Keepers again: 4 of the 6 misses are a keeper's pass, as all 3 were on `2026-11-11`.

#### A keeper's release (2026-12-29; off until `2026-11-26` is checked)

A keeper's pass often starts in the hands or in the air. The touch rule reads a ball on the turf, so it sees nothing there. In the picture, though, the ball sits within about one box height of the keeper, then moves steadily away. This was the case at every keeper pass looked at (box heights are measured from the centre of the keeper's box).

**The rule** (`keeper_release` in `events.yaml`, `saha_ml/events/detect.py`):

- **A release** is the ball within 1 box height of the keeper, then seen 3 box heights away within 2 s, without coming back. It counts as a touch by the keeper at the last frame the ball was near, placed at the keeper's feet.
- **Not a release:** within 1 s of the keeper's own touch, or of anyone else's (a ball kicked past in front of the keeper).
- **The link to the next touch** allows the ball to be lost up to 4 s (a throw or a punt) instead of 1 s.

The settings were chosen on `2026-11-11` and `2026-11-26`, never on golden.

| `2026-11-11`'s checked minutes | Passes to a teammate right | found |
|---|--:|--:|
| The rules | 75.0% | 78.9% (15 of 19) |
| With releases | 76.2% | 84.2% (16 of 19) |

**On `2026-11-11`:**
- It finds our keeper's lofted kick at 38:56. That is one of the three keeper passes missed there, and it adds no wrong pass in those minutes.
- **Still missed:**
  - a high ball at 36:14: the ball was last near the keeper 0.9 s before the labelled kick, too far apart to match;
  - the ball in the keeper's hands at 42:13: it stays within 1–2 box heights for 5 s.

**On `2026-11-26`'s minutes** (against Claude's notes, which the captain hasn't checked):
- **Found:** our keeper rolling it out (6:07) and their keeper rolling it out (6:33). Claude had missed the second and added it after looking.
- **Not found:** their keeper's long ball (5:53).
- **Wrong:** one release isn't a pass (36:48). The ball went to an opponent, and the stage gave it to one of ours.
- **Changed timing:** in a scramble at our goal, it puts the kick 1.1 s after the stage's time, when Claude saw the ball come out (37:02).

**Over a whole match** it adds 11 keeper passes on each of the two matches.
- Claude looked at 10 of them: 5 clearly a keeper's pass, 3 likely, 2 not. The 2 were a ball kicked past in front of the keeper, and the ball going to an opponent.
- A 1 s guard around other players' touches, instead of 0.5 s, dropped 2 more wrong ones: a save, and a ball played across the keeper.

**Off by default.** Off, the stage gives exactly what it gave before (checked on `2026-11-26`). To try it, set `keeper_release.enabled: true`, run the events stage and `saha events eval`. Golden isn't scored with it: whether to keep it is decided on `2026-11-26`'s check.

#### Long balls (2026-12-29; off for now)

On `2026-11-11`'s checked minutes the captain didn't count two long kicks as passes, at 39:18 and 39:36. They are 2 of the stage's 5 wrong passes to a teammate there.

**The captain's rule** (2026-12-29): a long ball counts as a pass if it is seen reaching a teammate, but "sometimes it is hard to see as they go out of frame". The two cases differ:
- **39:18, a clearance upfield:** it took 4.2 s to arrive. The ball was seen in 7% of the last second before the teammate's touch, and the teammate's box is cut by the picture's edge. The landing isn't seen.
- **39:36, our keeper's kick:** the ball rolls back to the centre circle while players walk, and an opponent takes it there. A restart after their goal, not a pass: the scoreboard reader puts their fourth goal between 39:18 and 40:00. The rule below doesn't touch it.

**A first try, a flat 4 s cap** (`max_s`, replaced): it dropped both, at the cost of every long ball, seen or not.

**The landing check** (`pass.long_ball` in `events.yaml`): a ball taking over 3 s from the kick to the next touch is a pass only where its landing is seen. That means the ball seen, not filled in, in half or more of the second before the touch, and the receiver's box inside the picture.

| `2026-11-11`, checked minutes | Off | On |
|---|--:|--:|
| To a teammate right | 75.0% | 78.9% |
| To a teammate found | 78.9% (15 of 19) | 78.9% (15 of 19) |

- **Over whole matches** it drops 11 of 220 passes on `2026-11-11` and 3 of 196 on `2026-11-26`. None is inside `2026-11-26`'s check minutes.
- Claude looked at 6 of the drops in small frames and couldn't tell whether the landing could be seen.
- The bars are set by reasoning on one example. It stays off until more long balls are checked.

#### The ball model over every match (2026-12-28 and 29)

Until now the ball model's dots covered golden and two excerpts, `2026-11-11` minutes 32–44 and `2026-12-09` minutes 0–14. Elsewhere the ball path came from the detector alone. The ball model (`wasb-1024/2026-12-13_v3`) has now run over all of the four training matches, about 2 min of the Mac's GPU per match minute.
- `saha run-match <id> --stage track --ball-only` then rebuilds only the ball path. The people's tracks, and so the names saved on them, are kept.
- Then the positions, events, stats and publish stages run. A script checked that the people placed on the pitch came out the same, value for value.

| Match | Ball seen | Ball's place known (coverage) | Touches | Passes to a teammate | Shots |
|---|--:|--:|--:|--:|--:|
| 2026-11-26 | 55% → 63% | 68% → 72% | 1,019 → 1,076 | 187 → 196 | 9 → 7 |
| 2026-11-11 | 58% → 61% | 71% → 74% | 1,128 → 1,197 | 208 → 220 | 7 → 8 |
| 2026-12-02 | 43% → 52% | 57% → 64% | 868 → 959 | 161 → 178 | 9 → 7 |
| 2026-12-09 | 47% → 48% | 52% → 53% | 825 → 849 | 126 → 129 | 3 → 4 |
"Ball seen" is the share of frames with the ball on the track stage's path. Coverage is the share of frames where its place on the pitch is known, seen or bridged.

`2026-12-09` gains least: its first 14 minutes (29% of its frames) already had the model's dots, and the rest moved the ball seen by only 1 point.

**`2026-11-11`'s checked minutes don't change** (to a teammate right 75.0%, found 78.9%), since the ball model already ran there. The gain is elsewhere in the match, where no minute is checked yet. `2026-11-26`'s pass check will be the first score with the dots over a whole match.

#### Goals from the arena's scoreboard: a first look (2026-12-29; nothing built)

The arena's LED scoreboard shows both scores in red digits, plus the clock and the period. On the flags pitch it hangs at the top right of the picture; on the other pitch it sits at the top centre-left.

**How often it's in view on `2026-11-26`.** Claude matched a picture of the board against one proxy frame every 3 s (868 frames), at several sizes. Claude looked at 25 of those frames:
- at a match score of 0.8 or more, all 5 were the board;
- between 0.75 and 0.8, 3 of 4;
- below 0.75, the wall.

At 0.8 or more:
- The board is in view 27.1% of the time.
- The median gap between sightings is 3 s and the 90th percentile 26 s. The longest gap is 5.3 min, and three are over 2 min.

**Legible?** In the full video the digits are about 15 px tall. In the two frames Claude read closely, one on each pitch (`2026-11-26` and `2026-11-11`), the score, the clock and the period could be read by eye. When the camera pans fast the digits blur.

**On `2026-11-11`**, the other pitch, the board is in view 36.2% of the time (match score 0.7 or more). All 20 frames Claude looked at above that bar were the board, and all 5 below 0.7 were the wall.

**A prototype reader** (scratch code, not in the repo):
1. Each sighting's two scores are cut out where they sit on the board.
2. The zero-shot shirt-number reader (PARSeq) reads them.
3. Per side, the score's course is fitted: the non-decreasing steps that disagree least with the reads.

| Match | Sightings read | Reads off the course | Final score from the board | Title |
|---|--:|--:|--:|--:|
| 2026-11-11 | 370 | 48 | 4–7 | 4–7 |
| 2026-11-26 | 235 | 40 | 8–3 | 8–3 |

- Both final scores match the titles, all 22 goals counted, and our side is the board's left on both.
- 11 of the 22 score changes fall in a 3 s window between two sightings. The longest window is 5.3 min.
- The zero-shot reader's slips: 7 read as 1, 4 as 9, 0 as 1, and many digits left unread.
- **Not checked yet:** when each goal happened. The board changes some seconds after the goal; looking at two changes by eye from small frames didn't settle it.

**The idea:** a small reader for the red seven-segment digits, the board's place per pitch in a config, and each goal pinned to the moment before the board changes (the events stage's shot or the kickoff after it). Goals would then carry a time, and a scorer where the shot is seen. Not built; a next step if goals matter more than passes.

### Per-player and team numbers (the stats stage, M5, 2026-12-27)

`saha run-match <id> --stage stats` (`configs/stats.yaml`, `saha_ml/stats/`; a few seconds a match) turns the events stage's touches, passes and shots, the positions stage's people and the identity stage's names into the data contract's `StatsDoc` (`stats/stats.json`). It also writes the moments behind each number (`details.json`), the duels (`duels.parquet`) and a local page, `review/stats.html` (it names players, so never in git). Opponents aren't identified: team totals only.

- **Counts per named player of ours:** touches, passes and completed, shots and on target, saves (the keeper's touch on a saved shot), and duels.
- **Duels** (brief §4.0, a dribble and a tackle seen from two sides): a touch with an opponent within 1.75 m. Touches of one carrier against one defender within 2 s are one duel.
  - **The defender won:** the defender's team touches next, within 3 s. The touch that won it doesn't start a new duel.
  - **The carrier won:** the carrier's team touches next, or the carrier touches again, past the defender by 0.5 m toward the goal or 2.5 m clear of them.
  - **Contested:** anything else.
  - Claude looked at 12 duels on `2026-11-11` (4 of each outcome, spread over time). Each showed a carrier with an opponent a step or two away. Who won can't be told from five still frames: the outcomes are unchecked.
- **Running** (brief §4.3):
  - **seen:** the distance between consecutive frames of one track piece where the camera fit isn't flagged;
  - **at least:** seen, plus straight lines across gaps of up to 30 s within a half;
  - **time on the pitch:** sightings with no gap over 120 s (rolling subs);
  - **estimate:** the seen pace × time on the pitch, never below "at least", and only when the player was in view 60%+ of that time.
- **Speeds:**
  - Speeds are averaged over 0.5 s (sprints) and 1 s (top speed).
  - Frames placed without the feet are left out: on `2026-11-11` they were 30% of rows faster than 8 m/s, against 12% of all rows.
  - A frame over 10 m/s breaks the stretch. Before that, one 15–19 m/s jump averaged into a 9–10 m/s "top speed" for 3 of 10 players.
- **Sprints:** 6.5+ m/s for 1+ s, the brief's starting point.
- **Observed minutes** (the per-44 basis): minutes on the pitch while the ball's place was known, since no touch can be seen while it's lost. Per-44 rates are shown only from 10 observed minutes.
- **Goals:** from the video's title (the final score), and so marked.
- **Shots:** distance and the goal mouth's angle are kept. xG stays empty until there are enough of our own shots to fit one (brief: about 300).

| Match | Named players of ours | Duels (carrier won / defender won / contested) | Distance estimates | Pace when estimated | Top speed | Sprints (all players) |
|---|--:|---|--:|--:|--:|--:|
| 2026-10-21 (golden, run only) | 11 | 27 / 50 / 71 | 9 of 11 | 82–122 m/min | 20.9–25.9 km/h | 1 |
| 2026-11-11 | 10 | 21 / 33 / 52 | 6 of 10 | 86–126 m/min | 18.0–25.9 km/h | 2 |
| 2026-11-26 | 10 | 20 / 32 / 48 | 8 of 10 | 91–125 m/min | 18.0–25.9 km/h | 1 |
| 2026-12-02 | 10 | 19 / 22 / 52 | 6 of 10 | 99–131 m/min | 14.0–26.6 km/h | 6 |
| 2026-12-09 | 9 | 8 / 27 / 23 | 2 of 9 | 79–85 m/min | 18.7–24.8 km/h | 0 |

- None of these numbers is checked against labels yet: they are counts from the rules, for the captain to judge on the page.
- **Sprints are rare** at the brief's 6.5 m/s (0–6 a match for the whole team). Either amateurs on a 56 m pitch rarely hold that speed for a second, or the speeds read low. The bar is in `stats.yaml`, to set with the captain.
- **The sprint bar, looked at** (2026-12-29; the development matches, not golden). Here are our team's sprints at other bars: the 0.5 s average speed held at the bar or more for 1 s or more.

  | Match | Seen (player-minutes) | 5.0 m/s | 5.5 (now) | 6.0 | 6.5 (before) | 7.0 |
  |---|--:|--:|--:|--:|--:|--:|
  | 2026-11-11 | 172 | 29 | 10 | 5 | 2 | 0 |
  | 2026-11-26 | 160 | 40 | 18 | 8 | 1 | 0 |
  | 2026-12-02 | 149 | 41 | 26 | 11 | 6 | 0 |
  | 2026-12-09 | 103 | 20 | 9 | 2 | 0 | 0 |

  - **What they show:** Claude looked at 12 against the video: 9 at 5.5 m/s or more, 3 between 5.0 and 5.5. Each was a player running hard, none a tracking glitch: chasing a ball, a counter, a run past a defender.
  - **The speeds don't read low;** if anything, the top ones read high. A run toward the camera at the near boards read 7.9 m/s.
  - **What it means:** amateurs rarely hold 6.5 m/s for a second. 5.5 m/s (19.8 km/h) gives 9–26 sprints a match, and every one looked at was a real one.
  - **The captain set 5.5 m/s** (2026-12-29; `sprint_speed_mps` in `stats.yaml`), and all five matches were published again. Golden at the new bar: 15 sprints of our players.
- **Distances are on the paced pitch** (estimated scale), and players are in view only 26–79% of their time on the pitch, so the estimate is often withheld.

## Test matches

A test match gives held-out labels only: no model trains on it, so a held-out set can measure a match no model has seen. Unlike a golden match, it isn't labeled end to end. Test matches are listed under `test_matches` in `ml/configs/golden.yaml`.

- `saha ball sample-clips --match <id>` puts every clip from a test match in one held-out dataset (`"test_matches"` in its `dataset.json`). It's labeled from scratch, unless the captain chooses a pre-fill from the detector's ball path (`saha ball prefill --allow-holdout`, recorded in its `prefill.json`; never from a ball model's dots, which would favour that model). Ball and detector training refuse it, and `saha sample-frames` skips the match.
- **`2026-10-28`** (2026-12-26): the clips test match (the captain's choice; `2026-08-26` was drawn first and never named). The captain names the people in its five clips on `saha review clips`, and those names only score the look models (`saha identity eval-clips`); nothing teaches from it, and the gallery and the quick-crop answers leave it out.
- **`2026-12-09`** was the first test match (2026-12-12). The camera lost the ball for long stretches, so open clips need the ball path to see the ball somewhere in the clip. Its 12 clips (`2026-12-12_ball-test`) stay held out. It's played with a yellow ball, like the golden match, while the three training matches use a white one. The yellow ball is common, so the same day the captain chose to train on the rest of the match too: it left `test_matches`, and clips at least `min_gap_s` from the test clips are sampled for training. A model trained before that (up to wasb-1024 v2) meets a new match and a new ball colour in those clips; a later one has seen the match, like the other held-out sets. Its clips are scored as their own held-out set.

## Rules

- Never sample training frames from a golden match. Never tune a threshold while looking at one.
- `saha eval --match <id>` (from M2) writes a markdown report. Keep every report, and re-run it after every model or rule change. Its numbers also go in the accuracy history ([metrics.md](metrics.md)), where the golden section is waiting for them.
- If a golden match gets used by mistake, say so, retire it from the golden set, and pick a new one. Don't quietly keep using it.
