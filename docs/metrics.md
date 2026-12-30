# Accuracy over time

Every measured result, oldest first. Numbers only compare within one table: each table is one set of labels. Written by `saha progress` from [metrics.jsonl](metrics.jsonl), one line per result (where it came from, and when); never edit either by hand. Bold is the best in its column; percentages are of the labeled ones; dates are UTC.

## Golden match, end to end

The whole pipeline against the captain's labels of a match it never trained on (`saha eval`, and `saha pitch eval` for the pitch keypoints; configs/golden.yaml). Pitch keypoints are found within `match_px` (configs/keypoints.yaml) of their label; the camera fit needs 2 right ones in a frame once the mounting is known, 4 without it.

### 2026-10-21 (2026-12-06_golden-boxes): detection

Labeled: 287 frames, 2328 people, 172 balls.

| Date | Model | Person AP % | Person recall % | Person precision % | Player AP % | Goalkeeper AP % | Referee AP % | Ball AP % | Ball recall % | Ball precision % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-14 | rfdetr-l-1280 | 85.2 | **99.5** | 59.0 | – | – | – | 94.6 | 89.5 | 88.5 | the same 5 times |
| 2026-12-14 | rfdetr-l-1280-ft (`rfdetr-l-1280/2026-12-05_v1`) | **99.6** | 99.2 | 95.3 | 99.3 | 86.4 | 85.7 | **95.3** | **94.2** | **90.5** | the pipeline's detector; the labels started from its boxes: may score a little high; the same 5 times |
| 2026-12-14 | people kept by the track stage | – | 97.9 | 91.0 | – | – | – | – | – | – | any role; people outside the boards count as wrong |
| 2026-12-14 | people kept by the track stage | – | 97.3 | 94.8 | – | – | – | – | – | – | any role; people outside the boards count as wrong; the same 4 times |
| 2026-12-22 | people kept on the turf (positions stage) | – | 97.3 | **97.1** | – | – | – | – | – | – | any role; the track stage's people the M3 on-turf filter keeps; the same 3 times |

### 2026-10-21 (2026-12-06_golden-boxes): the match ball per frame

Labeled: ball in 172 of 287 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-14 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 91.3 | 88.7 | 90.0 | **0.1** | the track stage's ball (ball.parquet), seen or filled in; the same 4 times |
| 2026-12-14 | ball path | 93.0 | 87.4 | 90.1 | 0.1 | the same ball step with the detector alone, rebuilt now; the same 4 times |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 80.2 | **94.5** | 86.8 | 1.1 | the model's most confident dot per frame, at its threshold 0.4; the same 5 times |
| 2026-12-23 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 95.9 | 90.2 | 93.0 | 0.1 | the track stage's ball (ball.parquet), seen or filled in |
| 2026-12-23 | ball path | **97.1** | 89.3 | **93.0** | 0.1 | the same ball step with the detector alone, rebuilt now |

### 2026-10-21 (2026-12-21_pitch-golden): pitch keypoints

Labeled: 426 keypoints, 48 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Median error px | Frames with 2+ found % | Frames with 4+ found % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | kp-r50-1280 (`kp-r50-1280/2026-12-22_v1`) | 92.2 | 92.7 | 92.5 | 3.8 | 2.3 | 100.0 | 100.0 | 0.20 | at the threshold from its own validation; labels pre-filled by hand, not by a model, then checked by the captain |

### 2026-10-21 (2026-12-21_pitch-golden): positions on the pitch

Labeled: 426 keypoints, 48 frames.

| Date | Model | Median error px | Median position error m | 90th percentile position error m | Floor: median m | Match frames fit on their own keypoints % | Match frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | camera fit | 3.3 | 0.18 | 0.61 | 0.21 | 29.6 | 0.3 | keypoints from kp-r50-1280/2026-12-22_v1; pitch home_arena_v3 (paced) |

### 2026-10-21: the captain's identities

| Date | Model | Labeled | Identity accuracy % | Group purity % | Person completeness % | Our players named right % | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | identity stage (head) | 665054 boxes, 53 people | **75.4** | 97.4 | **75.6** | – | the captain's corrections: 92 actions; all teams, the unchecked ones included |
| 2026-12-24 | identity stage (head), our team | 320067 boxes, 11 people | 49.1 | 95.0 | 49.4 | – | the captain's corrections: 92 actions; our team: 11 people in 27 groups |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.9 | 94.9 | 49.1 | – | the captain's corrections: 116 actions; our team: 11 people in 30 groups |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 11.8 | the captain's corrections: 1 actions; our team: 11 people in 30 groups |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 15.9 | the captain's corrections: 1 actions; our team: 11 people in 30 groups |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 23.8 | the captain's corrections: 1 actions; our team: 11 people in 30 groups |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 23.8 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look and shirt number; the same 2 times |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 32.8 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-names) and shirt number |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 45.2 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-names) and shirt number on every box |
| 2026-12-24 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 53.1 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-names) and shirt number on every box |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 56.1 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 75.4 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-taught) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 56.1 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-clean) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 56.1 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 62.2 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-round2) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 321810 boxes, 11 people | 48.6 | 94.6 | 48.9 | 78.2 | the captain's corrections: 1 actions; our team: 11 people in 30 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head, grouped by head-round5), our team | 321810 boxes, 11 people | 60.2 | 97.0 | 60.2 | **96.5** | the captain's corrections: 1 actions; our team: 11 people in 27 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 321810 boxes, 11 people | 60.2 | 97.0 | 60.2 | **96.5** | the captain's corrections: 1 actions; our team: 11 people in 27 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 321810 boxes, 11 people | 59.2 | **97.6** | 59.2 | 96.1 | the captain's corrections: 1 actions; our team: 11 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 321414 boxes, 12 people | 59.2 | 96.9 | 59.2 | 93.3 | the captain's corrections: 3 actions; our team: 12 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 318324 boxes, 11 people | 59.5 | 97.3 | 59.5 | 93.8 | the captain's corrections: 3 actions; our team: 11 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-30 | identity stage (head, grouped by head-round5), our team | 318324 boxes, 11 people | 59.5 | 97.3 | 59.5 | 84.6 | the captain's corrections: 3 actions; our team: 11 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees; the biggest rows named first; a blank row compared only with players not on screen with it |
| 2026-12-30 | identity stage (head, grouped by head-round5), our team | 318324 boxes, 11 people | 59.5 | 97.3 | 59.5 | 93.8 | the captain's corrections: 3 actions; our team: 11 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees; the biggest rows named first; a blank row compared only with players not on screen with it |

### 2026-10-21: the captain's passes (touches checked for team and name only)

| Date | Model | Labeled | Touch team right % | Touch player right % | Pass precision % | Pass recall % | Pass outcome right % | To a teammate: right % | To a teammate: found % | Notes |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 4 minutes, 117 touches, 28 passes, 0 shots | 96.5 | 93.8 | 75.0 | 53.6 | 60.0 | 45.0 | 75.0 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 4 minutes, 117 touches, 27 passes, 0 shots | 96.5 | 93.8 | 75.0 | **55.6** | **100.0** | **75.0** | **93.8** | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |

### 2026-10-21: the captain's passes (touches checked for team and name only), the stage given the captain's names

Labeled: 4 minutes, 117 touches, 27 passes, 0 shots.

| Date | Model | Touch team right % | Touch player right % | Pass precision % | Pass recall % | Pass outcome right % | Pass player right % | To a teammate: right % | To a teammate: found % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-29 | events stage (rules on the ball path, configs/events.yaml) | 96.4 | 95.2 | 75.0 | 55.6 | 100.0 | 100.0 | 75.0 | 93.8 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |

### 2026-10-21: the captain's checked minutes

| Date | Model | Touch player right % | To a teammate: right % | To a teammate: found % | Notes |
|---|---|--:|--:|--:|---|
| 2026-12-29 | passes and passers learned (logistic regressions on the tracks, trained on 2026-11-11) | 92.1 | 73.7 | 87.5 | 63 named touches |
| 2026-12-29 | events stage rules (configs/events.yaml), same minutes | **95.2** | **75.0** | **93.8** | 63 named touches |

## Detector

`saha detect bakeoff` on labeled frames no model trained on (configs/detect.yaml, `bakeoff` and `eval`). Recall and precision are at the operating score.

### 2026-12-03_tool-trial

Labeled: 202 people, 17 balls.

| Date | Model | Ball AP % | Ball recall % | Ball precision % | Person AP % | Person recall % | Person precision % | ms/frame | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-04 | rfdetr-m-576 | 62.9 | 58.8 | 58.8 | 65.7 | 78.7 | 58.7 | 52 | the same 2 times |
| 2026-12-04 | yolo26m-640 | 44.4 | 41.2 | 46.7 | 60.3 | 77.2 | 64.2 | 20 |  |
| 2026-12-04 | yolo26l-640 | 49.8 | 52.9 | 56.2 | 58.1 | 73.3 | 61.9 | 23 |  |
| 2026-12-04 | yolo26x-640 | 50.6 | 47.1 | 61.5 | 59.8 | 76.7 | 62.5 | 45 |  |
| 2026-12-04 | yolo26x-1280 | 72.3 | 58.8 | 76.9 | 64.0 | **81.7** | 63.5 | 167 | the same 3 times |
| 2026-12-04 | yolo26x-tiled | 75.9 | 70.6 | 63.2 | 47.7 | 77.2 | 41.0 | 415 |  |
| 2026-12-04 | rfdetr-l-704 | 68.6 | 64.7 | 84.6 | 68.3 | 80.7 | 60.4 | 63 |  |
| 2026-12-04 | rfdetr-l-1280 | 81.5 | 64.7 | 91.7 | 68.1 | 81.2 | 60.3 | 217 | the same 3 times |
| 2026-12-04 | rfdetr-l-tiled | 84.1 | **88.2** | 68.2 | 52.1 | 77.2 | 38.1 | 430 |  |
| 2026-12-04 | yolo26x-1280-balltiles | 80.5 | 64.7 | 68.8 | 64.0 | **81.7** | 63.5 | 1879 |  |
| 2026-12-04 | rfdetr-l-1280-balltiles | 78.9 | 70.6 | 70.6 | 67.9 | 80.7 | 61.7 | 1553 |  |
| 2026-12-04 | wasb-512-centered | 1.1 | 0.0 | 0.0 | – | – | – | 68 |  |
| 2026-12-04 | wasb-512-past | 3.7 | 5.9 | 5.0 | – | – | – | 68 |  |
| 2026-12-04 | wasb-1024-centered | 6.9 | 23.5 | 2.0 | – | – | – | 590 |  |
| 2026-12-04 | wasb-1536-centered | 0.9 | 11.8 | 0.6 | – | – | – | 1678 |  |
| 2026-12-05 | yolo26x-1280-ft (`yolo26x-1280/2026-12-05_v1`) | 82.3 | 76.5 | **100.0** | 72.8 | 78.7 | **76.8** | 258 | the same 2 times |
| 2026-12-06 | rfdetr-l-1280-ft (`rfdetr-l-1280/2026-12-05_v1`) | **90.2** | 76.5 | **100.0** | **72.9** | 81.2 | 76.6 | 253 |  |

### 2026-12-04_detect-v1-holdout

Labeled: 312 people, 29 balls.

| Date | Model | Ball AP % | Ball recall % | Ball precision % | Person AP % | Person recall % | Person precision % | ms/frame | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-05 | yolo26x-1280 | 68.0 | 72.4 | 67.7 | 77.4 | 96.5 | 73.4 | 230 | the same 2 times |
| 2026-12-05 | rfdetr-l-1280 | 76.2 | 79.3 | 79.3 | 85.6 | **96.8** | 69.4 | 267 | the same 2 times |
| 2026-12-05 | yolo26x-1280-ft (`yolo26x-1280/2026-12-05_v1`) | 83.2 | **86.2** | **96.2** | 94.6 | 95.2 | **95.8** | 258 | the same 2 times |
| 2026-12-06 | rfdetr-l-1280-ft (`rfdetr-l-1280/2026-12-05_v1`) | **83.5** | 79.3 | 85.2 | **96.9** | 95.2 | **95.8** | 253 |  |

### 2026-12-03_tool-trial + 2026-12-04_detect-v1-holdout

Labeled: 514 people, 46 balls.

| Date | Model | Ball AP % | Ball recall % | Ball precision % | Person AP % | Person recall % | Person precision % | Player AP % | Goalkeeper AP % | Referee AP % | ms/frame | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-05 | yolo26x-1280 | 68.8 | 67.4 | 70.5 | 71.0 | **90.7** | 69.5 | – | – | – | 230 | the same 2 times |
| 2026-12-05 | rfdetr-l-1280 | 77.6 | 73.9 | 82.9 | 78.4 | **90.7** | 65.9 | – | – | – | 267 | the same 2 times |
| 2026-12-05 | yolo26x-1280-ft (`yolo26x-1280/2026-12-05_v1`) | 82.8 | **82.6** | **97.4** | 85.4 | 88.7 | **88.2** | 85.7 | 58.5 | 79.2 | 258 | the same 2 times |
| 2026-12-06 | rfdetr-l-1280-ft (`rfdetr-l-1280/2026-12-05_v1`) | **85.5** | 78.3 | 90.0 | **86.7** | 89.7 | 88.0 | **87.2** | **61.3** | **84.5** | 253 |  |

## Ball

`saha ball eval` on the held-out clips, scored per frame (configs/ball.yaml). The path is the track stage's ball; the detector is its most confident ball box per frame. The path rebuilt around each clip is the same ball step run on a few seconds around each clip, and path + <model> that step with the model's dots as well.

### 2026-12-07_ball-trial-holdout

Labeled: ball in 148 of 180 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-08 | ball path | **60.8** | 88.2 | 72.0 | 1.8 | 0.0 | **100.0** | 0.00 | the same 10 times |
| 2026-12-08 | detector alone | 36.5 | **93.1** | 52.4 | 1.5 | 0.0 | 60.0 | 0.35 | the same 14 times |
| 2026-12-10 | wasb-512/2026-12-09_v1 | 39.9 | 57.8 | 47.2 | 1.4 | 0.0 | 65.6 | 0.25 |  |
| 2026-12-10 | wasb-512/2026-12-10_v2 | 47.3 | 79.5 | 59.3 | 2.2 | 3.5 | 75.6 | 0.35 | the same 2 times |
| 2026-12-10 | path, rebuilt around each clip | **60.8** | 88.2 | 72.0 | 1.8 | 0.0 | **100.0** | 0.00 | the same 10 times |
| 2026-12-10 | path + wasb-512/2026-12-10_v2 (`wasb-512/2026-12-10_v2`) | 59.5 | 74.6 | 66.2 | 2.1 | 0.0 | 97.8 | 0.00 |  |
| 2026-12-12 | wasb-1024/2026-12-12_v1c | 48.0 | 80.7 | 60.2 | 1.5 | 3.5 | 76.7 | 0.40 | the same 2 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v1c (`wasb-1024/2026-12-12_v1c`) | **60.8** | 88.2 | 72.0 | 1.9 | 0.0 | **100.0** | 0.00 | the same 2 times |
| 2026-12-12 | wasb-1024/2026-12-12_v2 | 51.3 | 78.3 | 62.0 | 1.7 | **5.2** | 81.1 | 0.35 | the same 4 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | **60.8** | 88.2 | 72.0 | 2.0 | 0.0 | **100.0** | 0.00 |  |
| 2026-12-13 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | **60.8** | 75.6 | 67.4 | 2.0 | 0.0 | **100.0** | 0.00 | the same 3 times |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 51.3 | 85.4 | 64.1 | **1.4** | 0.0 | 84.4 | 0.40 | the same 5 times |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **60.8** | 91.8 | **73.2** | 1.8 | 0.0 | **100.0** | 0.00 | the same 5 times |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | **60.8** | 88.2 | 72.0 | 1.8 | 0.0 | **100.0** | 0.00 | the same 2 times |
| 2026-12-29 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | **60.8** | 91.8 | **73.2** | 1.6 | 0.0 | **100.0** | 0.00 | the same 2 times |
| 2026-12-30 | wasb-1024/2026-12-29_v4-last | 52.0 | 87.5 | 65.2 | 1.4 | 0.0 | 85.6 | 0.40 |  |
| 2026-12-30 | path + wasb-1024/2026-12-29_v4-last (`wasb-1024/2026-12-29_v4-last`) | **60.8** | 88.2 | 72.0 | 1.8 | 0.0 | **100.0** | 0.00 |  |

### 2026-12-07_ball-trial-holdout + 2026-12-08_ball-v1-holdout

Labeled: ball in 998 of 1260 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Open clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-09 | ball path | 67.5 | 90.7 | 77.4 | 0.8 | 43.9 | 73.5 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 8 times |
| 2026-12-09 | detector alone | 59.8 | **96.5** | 73.8 | **0.2** | 47.5 | 49.9 | 91.4 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 8 times |
| 2026-12-10 | wasb-512/2026-12-09_v1 | 58.0 | 83.5 | 68.5 | 1.8 | 48.2 | 68.9 | 52.9 | 0.25 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-10 | wasb-512/2026-12-10_v2 | 63.1 | 90.3 | 74.3 | 2.0 | 50.3 | 64.1 | 77.8 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-10 | path, rebuilt around each clip | 67.5 | 90.7 | 77.4 | 0.8 | 43.9 | 73.5 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 5 times |
| 2026-12-10 | path + wasb-512/2026-12-10_v2 (`wasb-512/2026-12-10_v2`) | 71.1 | 85.3 | 77.6 | 0.9 | 46.9 | 76.9 | **92.6** | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-12 | wasb-1024/2026-12-12_v1c | 70.6 | 90.1 | 79.2 | 1.7 | 55.2 | 74.0 | 84.8 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v1c (`wasb-1024/2026-12-12_v1c`) | 74.8 | 87.2 | 80.5 | 0.9 | **60.7** | 77.6 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | wasb-1024/2026-12-12_v2 | 73.9 | 93.1 | 82.3 | 1.7 | 60.1 | 76.9 | 86.4 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 70.4 | 88.6 | 78.5 | 0.9 | 44.8 | 78.3 | 90.3 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-13 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 74.8 | 90.3 | 81.8 | 0.8 | 50.9 | 82.4 | **92.6** | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 75.6 | 94.3 | 83.9 | 1.7 | 57.4 | **84.3** | 84.8 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **76.2** | 94.1 | **84.2** | 0.7 | 55.8 | 83.1 | 91.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |

### 2026-12-08_ball-v1-holdout

Labeled: ball in 850 of 1080 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Open clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-09 | ball path | 68.7 | 91.1 | 78.3 | 0.6 | 53.4 | 66.1 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 9 times |
| 2026-12-09 | detector alone | 63.9 | **96.8** | 77.0 | **0.1** | 57.8 | 47.1 | 91.4 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 13 times |
| 2026-12-10 | wasb-512/2026-12-09_v1 | 61.2 | 88.0 | 72.2 | 1.9 | 58.6 | 69.8 | 52.9 | 0.25 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-10 | wasb-512/2026-12-10_v2 | 65.9 | 91.8 | 76.7 | 2.0 | 60.5 | 60.9 | 77.8 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-10 | path, rebuilt around each clip | 68.7 | 91.1 | 78.3 | 0.6 | 53.4 | 66.1 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 7 times |
| 2026-12-10 | path + wasb-512/2026-12-10_v2 (`wasb-512/2026-12-10_v2`) | 73.2 | 87.1 | 79.5 | 0.7 | 57.1 | 71.1 | 92.6 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-12 | wasb-1024/2026-12-12_v1c | 74.6 | 91.3 | 82.1 | 1.7 | 66.4 | 73.2 | 84.8 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v1c (`wasb-1024/2026-12-12_v1c`) | 77.2 | 87.1 | 81.8 | 0.8 | 73.9 | 71.4 | 87.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | wasb-1024/2026-12-12_v2 | 77.8 | 95.1 | 85.6 | 1.7 | 72.0 | 75.7 | 86.4 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 4 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 72.1 | 88.7 | 79.6 | 0.7 | 54.5 | 72.3 | 90.3 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-13 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 77.2 | 92.8 | 84.3 | 0.6 | 61.9 | 77.5 | 92.6 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 79.9 | 95.4 | 86.9 | 1.8 | 69.8 | 84.3 | 84.8 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 5 times |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | 78.9 | 94.4 | 86.0 | 0.6 | 67.9 | 78.5 | 91.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | 75.6 | 94.0 | 83.8 | 0.7 | 58.2 | 81.2 | 86.8 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | 83.1 | 93.4 | 87.9 | 0.7 | 76.1 | 81.2 | 92.6 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-23 | path, rebuilt around each clip | 76.6 | 89.8 | 82.7 | 0.7 | 72.8 | 65.8 | **94.2** | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-23 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **88.8** | 92.6 | **90.7** | 0.7 | **85.8** | **89.5** | 91.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 86.4 | 94.7 | 90.3 | 0.6 | 85.1 | 83.7 | 91.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-30 | wasb-1024/2026-12-29_v4-last | 79.2 | 95.1 | 86.4 | 1.7 | 68.7 | 84.3 | 83.7 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | path + wasb-1024/2026-12-29_v4-last (`wasb-1024/2026-12-29_v4-last`) | 87.6 | 92.4 | 90.0 | 0.7 | 84.3 | 87.7 | 91.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high |

### 2026-12-07_ball-trial-holdout + 2026-12-08_ball-v1-holdout + 2026-12-12_ball-test

Labeled: ball in 1718 of 2340 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Open clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-14 | ball path | 76.3 | 89.4 | 82.3 | 0.5 | 57.9 | 78.8 | 92.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | detector alone | 69.3 | **95.0** | 80.1 | **0.2** | 59.2 | 62.3 | 89.9 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-14 | path, rebuilt around each clip | 76.3 | 89.4 | 82.3 | 0.5 | 57.9 | 78.8 | 92.9 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-14 | wasb-1024/2026-12-12_v2 | 70.0 | 86.6 | 77.4 | 1.7 | 54.5 | 72.4 | 83.7 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 78.5 | 85.5 | 81.9 | 0.6 | 55.8 | 84.4 | 95.2 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 76.7 | 93.0 | 84.1 | 1.7 | 62.8 | 79.9 | 87.5 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 3 times |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | 81.8 | 90.3 | 85.9 | 0.5 | 67.3 | 83.9 | 95.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | 79.3 | 90.2 | 84.4 | 0.5 | 61.0 | 84.4 | 92.3 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | 83.0 | 90.1 | 86.4 | 0.5 | 69.9 | 84.4 | 95.4 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-23 | path, rebuilt around each clip | 80.2 | 88.8 | 84.3 | 0.6 | 67.5 | 78.7 | **96.2** | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-23 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **86.6** | 89.6 | **88.1** | 0.6 | **75.8** | **89.1** | 95.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |

### 2026-12-12_ball-test

Labeled: ball in 720 of 1080 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Open clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-14 | ball path | 88.5 | 88.0 | **88.2** | 0.3 | 79.1 | 87.2 | 98.3 | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | detector alone | 82.4 | **93.7** | 87.7 | **0.1** | 76.7 | 81.6 | 88.3 | 0.35 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 5 times |
| 2026-12-14 | path, rebuilt around each clip | 88.5 | 88.0 | **88.2** | 0.3 | 79.1 | 87.2 | 98.3 | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 5 times |
| 2026-12-14 | wasb-1024/2026-12-12_v2 | 64.7 | 78.1 | 70.8 | 1.7 | 46.1 | 65.4 | 80.8 | 0.35 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 83.8 | 80.3 | 82.0 | 0.3 | 63.3 | **87.6** | 97.9 | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 78.2 | 91.4 | 84.3 | 1.6 | 71.2 | 72.9 | 90.4 | 0.40 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 4 times |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | 89.6 | 86.2 | 87.9 | 0.3 | 84.7 | 85.0 | **99.2** | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-23 | path (2026-11-11: wasb-1024/2026-12-13_v3, 2026-11-26: detector alone, 2026-12-02: detector alone, 2026-12-09: wasb-1024/2026-12-13_v3) (`wasb-1024/2026-12-13_v3`) | 87.5 | 86.9 | 87.2 | 0.2 | 80.9 | 83.1 | 98.3 | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-23 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | 89.3 | 86.1 | 87.7 | 0.2 | 83.7 | 85.0 | **99.2** | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 88.5 | 85.9 | 87.1 | 0.2 | 83.3 | 83.1 | **99.2** | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-30 | wasb-1024/2026-12-29_v4-last | 82.1 | 92.6 | 87.0 | 1.6 | 78.6 | 75.2 | 92.9 | 0.40 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | path + wasb-1024/2026-12-29_v4-last (`wasb-1024/2026-12-29_v4-last`) | **91.0** | 85.5 | 88.2 | 0.3 | **86.1** | **87.6** | **99.2** | 0.00 | 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high |

### 2026-12-07_ball-trial-holdout + 2026-12-08_ball-v1-holdout + 2026-12-12_ball-test + 2026-12-29_ball-air-holdout

Labeled: ball in 2081 of 2880 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Fast clips recall % | Crowded clips recall % | Open clips recall % | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-29 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 81.1 | 90.6 | 85.6 | 0.5 | 75.2 | 85.6 | 95.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | detector alone | 64.6 | **95.2** | 77.0 | **0.2** | 59.2 | 62.3 | 89.9 | 0.35 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | path, rebuilt around each clip | 74.6 | 87.1 | 80.4 | 0.6 | 67.5 | 78.7 | **96.2** | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | wasb-1024/2026-12-13_v3 | 72.8 | 92.9 | 81.7 | 1.6 | 62.8 | 79.9 | 87.5 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-29 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **82.8** | 90.0 | **86.3** | 0.6 | 75.8 | 89.1 | 95.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | wasb-1024/2026-12-29_v4-last | 74.2 | 93.3 | 82.7 | 1.6 | 65.2 | 80.9 | 88.1 | 0.40 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | path + wasb-1024/2026-12-29_v4-last (`wasb-1024/2026-12-29_v4-last`) | **82.8** | 89.5 | 86.0 | 0.6 | **76.0** | **89.3** | 95.0 | 0.00 | 2026-12-08_ball-v1-holdout was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-test was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |

### 2026-12-29_ball-air-holdout

Labeled: ball in 363 of 540 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-29 | path with wasb-1024/2026-12-13_v3's dots (`wasb-1024/2026-12-13_v3`) | 62.3 | 91.5 | 74.1 | 0.5 | 0.00 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | detector alone | 42.4 | **96.2** | 58.9 | **0.1** | 0.35 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | path, rebuilt around each clip | 47.9 | 75.6 | 58.7 | 0.4 | 0.00 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-29 | wasb-1024/2026-12-13_v3 | 54.3 | 92.5 | 68.4 | 1.5 | 0.40 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-29 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **64.7** | 92.5 | **76.2** | 0.5 | 0.00 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | wasb-1024/2026-12-29_v4-last | 55.6 | 92.2 | 69.4 | 1.5 | 0.40 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-30 | path + wasb-1024/2026-12-29_v4-last (`wasb-1024/2026-12-29_v4-last`) | 64.2 | 92.8 | 75.9 | 0.6 | 0.00 | 2026-12-29_ball-air-holdout was labeled from a pre-fill: the path and the detector may score a little high |

## Detector training: its own validation

Each training run's best score on a slice of its own training labels, logged while training: a guide, not a test.

### own validation slice of 2026-12-04_detect-v1

Labeled: 30 frames.

| Date | Model | Best val mAP50 % | Best val mAP50-95 % | Notes |
|---|---|--:|--:|---|
| 2026-12-05 | yolo26x-1280 (`yolo26x-1280/2026-12-05_v1`) | 92.4 | 83.2 |  |
| 2026-12-06 | rfdetr-l-1280 (`rfdetr-l-1280/2026-12-05_v1`) | **96.2** | **89.6** |  |

## Ball model training: its own validation

Each training run's score on clips set aside from its own training labels, at the threshold it chose there, and (`saha ball eval --on validation`) the ball path with and without the model's dots on the same clips, where the ball step's settings are chosen: a guide, not a test.

### own validation slice of 2026-12-07_ball-trial

Labeled: ball in 27 of 90 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-08 | wasb-512 (`wasb-512/2026-12-08_mac-timing`) | 22.2 | 35.3 | 27.3 | 2.4 | 0.50 | stopped after 2 of 30 epochs |

### own validation slice of 2026-12-07_ball-trial + 2026-12-08_ball-v1

Labeled: ball in 463 of 630 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-09 | wasb-512 (`wasb-512/2026-12-09_timing`) | 27.9 | 58.6 | 37.8 | 3.7 | 0.40 | stopped after 2 of 30 epochs |
| 2026-12-09 | wasb-512 (`wasb-512/2026-12-09_v1`) | **41.7** | **76.9** | **54.1** | **2.5** | 0.25 |  |

### own validation slice of 2026-12-07_ball-trial + 2026-12-08_ball-v1 + 2026-12-09_ball-near

Labeled: ball in 607 of 720 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-10 | wasb-512 (`wasb-512/2026-12-10_v2`) | 54.7 | 88.5 | 67.6 | 2.2 | 0.35 |  |
| 2026-12-10 | path, rebuilt around each clip | 77.8 | 91.5 | 84.1 | **0.5** | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.35, continue them from 0.35 (`wasb-512/2026-12-10_v2`) | 80.7 | 83.5 | 82.1 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.35, continue them from 0.2 (`wasb-512/2026-12-10_v2`) | **82.5** | 81.6 | 82.1 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.5, continue them from 0.35 (`wasb-512/2026-12-10_v2`) | 80.4 | 85.6 | 82.9 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.5, continue them from 0.2 (`wasb-512/2026-12-10_v2`) | 82.2 | 83.4 | 82.8 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.6, continue them from 0.35 (`wasb-512/2026-12-10_v2`) | 80.9 | 88.6 | 84.6 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.7, continue them from 0.35 (`wasb-512/2026-12-10_v2`) | 80.7 | 90.9 | 85.5 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.7, continue them from 0.2 (`wasb-512/2026-12-10_v2`) | 82.4 | 91.4 | 86.7 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots start tracks from 0.8, continue them from 0.35 (`wasb-512/2026-12-10_v2`) | 82.2 | **92.8** | **87.2** | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots continue tracks from 0.35, never start them (`wasb-512/2026-12-10_v2`) | 82.2 | **92.8** | **87.2** | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-10 | path + wasb-512/2026-12-10_v2: dots continue tracks from 0.2, never start them (`wasb-512/2026-12-10_v2`) | 82.4 | 91.4 | 86.7 | 0.7 | – | the ball step run on 2 s around each clip |
| 2026-12-11 | wasb-1024 (`wasb-1024/2026-12-11_v1b`) | 57.3 | 83.7 | 68.0 | 2.2 | 0.30 | stopped after at least 16 of 30 epochs (Colab), so before the learning-rate drops at 20 and 25; best.pt is from epoch 16 and the run wrote no train.json; scored on the Mac; threshold chosen on these clips, as training does |
| 2026-12-12 | wasb-1024 (`wasb-1024/2026-12-12_v1c`) | 58.7 | 87.5 | 70.2 | 1.7 | 0.40 | went on at epoch 20 from wasb-1024/2026-12-11_v1b/best.pt (epoch 16), with a fresh optimizer |

### own validation slice of 2026-12-07_ball-trial + 2026-12-08_ball-v1 + 2026-12-09_ball-near + 2026-12-11_ball-fast

Labeled: ball in 823 of 900 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-12 | wasb-1024 (`wasb-1024/2026-12-12_v2`) | 79.0 | 91.5 | 84.8 | 1.6 | 0.35 | cut off, and continued from its last epoch at epoch 17 |
| 2026-12-12 | ball path | 79.2 | 94.1 | 86.0 | 0.6 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | detector alone | 67.8 | **98.8** | 80.4 | **0.1** | 0.35 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | path, rebuilt around each clip | 83.2 | 94.7 | 88.6 | 0.5 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | wasb-1024/2026-12-12_v2 | 78.7 | 91.3 | 84.5 | 1.9 | 0.35 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; the same 2 times |
| 2026-12-12 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | 88.8 | 94.4 | 91.5 | 0.6 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-12 | path + wasb-1024/2026-12-12_v2, its dots also start tracks (`wasb-1024/2026-12-12_v2`) | 89.8 | 88.6 | 89.2 | 0.7 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-13 | path + wasb-1024/2026-12-12_v2 (`wasb-1024/2026-12-12_v2`) | **91.5** | 95.7 | **93.5** | 0.7 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-13 | path + wasb-1024/2026-12-12_v2, its dots only continue tracks (`wasb-1024/2026-12-12_v2`) | 88.5 | 95.5 | 91.9 | 0.6 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high |

### own validation slice of 2026-12-07_ball-trial + 2026-12-08_ball-v1 + 2026-12-09_ball-near + 2026-12-11_ball-fast + 2026-12-12_ball-foot + 2026-12-12_ball-yellow

Labeled: ball in 696 of 1260 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-14 | wasb-1024 (`wasb-1024/2026-12-13_v3`) | 72.8 | 92.0 | 81.3 | 1.8 | 0.40 | cut off, and continued from its last epoch at epoch 12, 25 |
| 2026-12-14 | ball path | 66.7 | 76.7 | 71.3 | 0.3 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | detector alone | 71.0 | **97.4** | **82.1** | **0.2** | 0.35 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path, rebuilt around each clip | 68.7 | 82.1 | 74.8 | 0.3 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | wasb-1024/2026-12-13_v3 | 72.7 | 91.2 | 80.9 | 2.1 | 0.40 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3 (`wasb-1024/2026-12-13_v3`) | **74.7** | 83.9 | 79.0 | 0.4 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |
| 2026-12-14 | path + wasb-1024/2026-12-13_v3, its dots only continue tracks (`wasb-1024/2026-12-13_v3`) | 74.4 | 85.9 | 79.8 | 0.3 | 0.00 | 2026-12-07_ball-trial was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-08_ball-v1 was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-09_ball-near was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-11_ball-fast was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-foot was labeled from a pre-fill: the path and the detector may score a little high; 2026-12-12_ball-yellow was labeled from a pre-fill: the path and the detector may score a little high |

### own validation slice of 2026-12-07_ball-trial + 2026-12-08_ball-v1 + 2026-12-09_ball-near + 2026-12-11_ball-fast + 2026-12-12_ball-foot + 2026-12-12_ball-yellow + 2026-12-29_ball-air

Labeled: ball in 926 of 1530 frames.

| Date | Model | Recall % | Precision % | F1 % | Error px | Threshold | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-30 | wasb-1024 (`wasb-1024/2026-12-29_v4`) | **74.1** | 90.1 | **81.3** | 1.8 | 0.35 | went on at epoch 21 from wasb-1024/2026-12-13_v3/best.pt (epoch 25), with a fresh optimizer; no epoch beat the weights it started from: its best.pt is wasb-1024/2026-12-13_v3/best.pt |
| 2026-12-30 | wasb-1024 (`wasb-1024/2026-12-29_v4-last`) | 73.2 | **90.6** | 81.0 | **1.8** | 0.40 | went on at epoch 21 from wasb-1024/2026-12-13_v3/best.pt (epoch 25), with a fresh optimizer; the last epoch (30) of wasb-1024/2026-12-29_v4, taken as a model whatever it scored on validation |

## Pitch keypoint training: its own validation

Each `saha pitch train` run's score on frames set aside from its own training labels (configs/keypoints.yaml), per keypoint in each frame, at the threshold it chose there: a guide, not a test. A keypoint is found within `match_px` of its label.

### own validation slice of 2026-12-14_pitch-trial + 2026-12-15_pitch-v1-flags + 2026-12-15_pitch-v1-other

| Date | Model | Labeled | Recall % | Precision % | F1 % | Error px | Median error px | Threshold | Notes |
|---|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | kp-r50-1280 (`kp-r50-1280/2026-12-21_smoke`) | 27 keypoints, 3 frames | 0.0 | – | 0.0 | – | – | 0.05 | stopped after 2 of 150 epochs; a quick check, limited to 16 |
| 2026-12-22 | kp-r50-1280 (`kp-r50-1280/2026-12-21_learn`) | 51 keypoints, 6 frames | 82.3 | **95.5** | 88.4 | **3.6** | 3.2 | 0.30 | stopped after 40 of 150 epochs; a quick check, limited to 32 |
| 2026-12-22 | kp-r50-1280 (`kp-r50-1280/2026-12-22_v1`) | 135 keypoints, 16 frames | **94.1** | 94.1 | **94.1** | 4.4 | **2.9** | 0.20 |  |

## Camera fit on labeled training frames: a development check

`saha pitch eval-fit <match> --dataset <labeled frames>` on a training match, where the camera fit's settings are chosen. Position error: a label's pixel through the fitted camera onto the turf, against its pitch spot. Floor: the same with the camera refitted to the frame's other labels. The keypoint model trained on some of these frames: a guide, not a test.

### 2026-11-11 (2026-12-15_pitch-v1-other): positions on the pitch

Labeled: 337 keypoints, 40 frames.

| Date | Model | Median position error m | 90th percentile position error m | Floor: median m | Match frames fit on their own keypoints % | Match frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-22 | camera fit | 0.20 | 0.57 | 0.24 | 26.6 | 0.6 | keypoints from kp-r50-1280/2026-12-22_v1; pitch home_arena_v3 (paced); the keypoint model trained on some of these frames: a guide only |

## Tracking runs

Counts from `saha run-match --stage track`. No labels are involved, so these are not accuracy: longer tracklets and more frames with a ball are only hints.

### 2026-12-02

Processed: 81855 frames.

| Date | Model | Tracklets | Median tracklet s | People per frame (median) | Ball seen % | Ball placed % | New tracks a second, camera still | New tracks a second, fast pan | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-07 | rfdetr-l-1280-ft | 1988 | 6.7 | 9 | 41.8 | 49.3 | – | – |  |
| 2026-12-14 | rfdetr-l-1280-ft | 1403 | 9.5 | 8 | 41.8 | 49.3 | 0.36 | 1.78 | BoT-SORT with camera-motion compensation |
| 2026-12-23 | rfdetr-l-1280-ft | 1403 | 9.5 | 8 | 42.6 | 50.3 | 0.36 | 1.78 | BoT-SORT with camera-motion compensation |
| 2026-12-29 | rfdetr-l-1280-ft | 1403 | 9.5 | 8 | 52.3 | 56.7 | 0.36 | 1.78 | BoT-SORT with camera-motion compensation; ball path rebuilt on the people tracked 2026-12-23T21:01:36+00:00; ball with wasb-1024/2026-12-13_v3's dots |

### 2026-11-11

Processed: 91928 frames.

| Date | Model | Tracklets | Median tracklet s | People per frame (median) | Ball seen % | Ball placed % | New tracks a second, camera still | New tracks a second, fast pan | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-08 | rfdetr-l-1280-ft | 3157 | 4 | 8 | 54.4 | 62.7 | – | – |  |
| 2026-12-14 | rfdetr-l-1280-ft | 3157 | 4 | 8 | 55.4 | 60.0 | – | – | ball with wasb-1024/2026-12-13_v3's dots on 21600 of 91928 frames |
| 2026-12-14 | rfdetr-l-1280-ft | 1969 | 7.3 | 8 | 55.4 | 60.0 | 0.38 | 1.83 | BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots on 21600 of 91928 frames |
| 2026-12-23 | rfdetr-l-1280-ft | 1969 | 7.3 | 8 | 57.8 | 62.5 | 0.38 | 1.83 | BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots on 21600 of 91928 frames |
| 2026-12-29 | rfdetr-l-1280-ft | 1969 | 7.3 | 8 | 61.0 | 65.5 | 0.38 | 1.83 | BoT-SORT with camera-motion compensation; ball path rebuilt on the people tracked 2026-12-23T20:58:21+00:00; ball with wasb-1024/2026-12-13_v3's dots |

### 2026-11-26

Processed: 78067 frames.

| Date | Model | Tracklets | Median tracklet s | People per frame (median) | Ball seen % | Ball placed % | New tracks a second, camera still | New tracks a second, fast pan | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-08 | rfdetr-l-1280-ft | 2034 | 6.3 | 9 | 53.4 | 61.8 | – | – |  |
| 2026-12-14 | rfdetr-l-1280-ft | 1369 | 10.6 | 9 | 53.4 | 61.8 | 0.39 | 1.93 | BoT-SORT with camera-motion compensation |
| 2026-12-23 | rfdetr-l-1280-ft | 1369 | 10.6 | 9 | 54.7 | 62.9 | 0.39 | 1.93 | BoT-SORT with camera-motion compensation |
| 2026-12-29 | rfdetr-l-1280-ft | 1369 | 10.6 | 9 | 63.1 | 67.3 | 0.39 | 1.93 | BoT-SORT with camera-motion compensation; ball path rebuilt on the people tracked 2026-12-23T21:01:00+00:00; ball with wasb-1024/2026-12-13_v3's dots |

### 2026-10-21

Processed: 85996 frames.

| Date | Model | Tracklets | Median tracklet s | People per frame (median) | Ball seen % | Ball placed % | New tracks a second, camera still | New tracks a second, fast pan | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-09 | rfdetr-l-1280-ft | 2349 | 6.2 | 9 | 58.6 | 66.1 | – | – | golden match: looked at, never tuned on |
| 2026-12-14 | rfdetr-l-1280-ft | 2349 | 6.2 | 9 | 59.8 | 64.0 | – | – | golden match: looked at, never tuned on; ball with wasb-1024/2026-12-13_v3's dots |
| 2026-12-14 | rfdetr-l-1280-ft | 1768 | 7.9 | 8 | 59.8 | 64.0 | 0.39 | 1.66 | golden match: looked at, never tuned on; BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots |
| 2026-12-23 | rfdetr-l-1280-ft | 1768 | 7.9 | 8 | 62.2 | 66.4 | 0.39 | 1.66 | golden match: looked at, never tuned on; BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots |

### 2026-12-09

Processed: 86494 frames.

| Date | Model | Tracklets | Median tracklet s | People per frame (median) | Ball seen % | Ball placed % | New tracks a second, camera still | New tracks a second, fast pan | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-13 | rfdetr-l-1280-ft | 2372 | 5.2 | 7 | 44.2 | 49.9 | – | – |  |
| 2026-12-14 | rfdetr-l-1280-ft | 2372 | 5.2 | 7 | 44.7 | 47.9 | – | – | ball with wasb-1024/2026-12-13_v3's dots on 25200 of 86494 frames |
| 2026-12-14 | rfdetr-l-1280-ft | 1823 | 6 | 7 | 44.7 | 47.9 | 0.45 | 1.69 | BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots on 25200 of 86494 frames |
| 2026-12-23 | rfdetr-l-1280-ft | 1823 | 6 | 7 | 46.5 | 49.7 | 0.45 | 1.69 | BoT-SORT with camera-motion compensation; ball with wasb-1024/2026-12-13_v3's dots on 25200 of 86494 frames |
| 2026-12-29 | rfdetr-l-1280-ft | 1823 | 6 | 7 | 47.7 | 51.0 | 0.45 | 1.69 | BoT-SORT with camera-motion compensation; ball path rebuilt on the people tracked 2026-12-23T21:00:04+00:00; ball with wasb-1024/2026-12-13_v3's dots |

## What the camera sees

From the positions stage (`saha run-match --stage positions`), per match; no labels, so a measure, not accuracy. Players seen: each frame's players and goalkeepers kept on the turf, at most the 12 on the pitch, over 12: the average of the players' visibility (per player needs identities, M4); with a good camera, flagged frames count as unseen. Pitch in the picture: the share of the pitch's square metres in the picture, averaged over frames; least seen zone: the lowest of the six (thirds x halves). Kept: the track stage's people the stage keeps on the turf.

### 2026-11-11

Processed: 91928 frames.

| Date | Model | Players seen % | Players seen, good camera % | Pitch in the picture % | Least seen zone % | People kept on the turf % | Frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | positions stage | 58.8 | 58.5 | 41.8 | 17.4 | 99.4 | 0.6 | least seen: the right third, near half; the same 3 times |
| 2026-12-23 | positions stage | 58.8 | 58.5 | 42.3 | 18.0 | 99.4 | 0.6 | least seen: the right third, near half; the same 7 times |

### 2026-12-02

Processed: 81855 frames.

| Date | Model | Players seen % | Players seen, good camera % | Pitch in the picture % | Least seen zone % | People kept on the turf % | Frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | positions stage | 62.9 | 62.9 | 46.9 | 27.3 | 99.4 | 0.0 | least seen: the right third, near half |
| 2026-12-22 | positions stage | 62.9 | 62.9 | 46.8 | 27.2 | 99.4 | 0.0 | least seen: the right third, near half; the same 3 times |
| 2026-12-23 | positions stage | 62.9 | 62.9 | 47.3 | 28.1 | 99.4 | 0.0 | least seen: the right third, near half; the same 7 times |

### 2026-11-26

Processed: 78067 frames.

| Date | Model | Players seen % | Players seen, good camera % | Pitch in the picture % | Least seen zone % | People kept on the turf % | Frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | positions stage | 66.1 | 66.1 | 45.6 | 23.7 | 99.5 | 0.0 | least seen: the left third, near half; the same 3 times |
| 2026-12-23 | positions stage | 66.1 | 66.1 | 46.2 | 24.3 | 99.4 | 0.0 | least seen: the left third, near half; the same 7 times |

### 2026-10-21

Processed: 85996 frames.

| Date | Model | Players seen % | Players seen, good camera % | Pitch in the picture % | Least seen zone % | People kept on the turf % | Frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | positions stage | 64.1 | 64.0 | 42.9 | 16.4 | 97.7 | 0.3 | golden match: looked at, never tuned on; least seen: the left third, near half; the same 3 times |
| 2026-12-23 | positions stage | 64.1 | 64.0 | 43.3 | 17.3 | 97.7 | 0.3 | golden match: looked at, never tuned on; least seen: the left third, near half; the same 6 times |

### 2026-12-09

Processed: 86494 frames.

| Date | Model | Players seen % | Players seen, good camera % | Pitch in the picture % | Least seen zone % | People kept on the turf % | Frames flagged % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-22 | positions stage | 53.3 | 50.9 | 35.6 | 3.5 | 92.8 | 6.4 | least seen: the right third, near half; the same 3 times |
| 2026-12-23 | positions stage | 53.3 | 50.9 | 36.0 | 3.7 | 92.8 | 6.4 | least seen: the right third, near half; the same 7 times |

## Teams on the captain's crop-sheet answers: a development check

The teams stage (`saha run-match <id> --stage teams`) on the boxes behind the crops the captain answered about, on training matches where its settings are chosen (data/matches/<id>/labels/teams.json, team/check.py): a guide, not a test. Flagged: the crops the captain said were wrong on an earlier sheet, the hard ones by construction. The rest were shown in a row whose team the captain named and left as they were, or read by eye where the captain passed a crop that was plainly wrong.

### 2026-11-11: the captain's crop-sheet answers of 2026-12-23

Labeled: 114 boxes.

| Date | Model | Team right % | Flagged crops: team right % | Boxes with a team said | Boxes with keeper or not said | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 97.4 | 40.0 | 114 | 0 | still wrong: crops 45, 51, 55 |

### 2026-11-26: the captain's crop-sheet answers of 2026-12-23

Labeled: 97 boxes.

| Date | Model | Team right % | Flagged crops: team right % | Keeper or not right % | Flagged crops: keeper or not right % | Boxes with a team said | Boxes with keeper or not said | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 100.0 | 100.0 | 100.0 | 100.0 | 96 | 24 |  |

### 2026-12-02: the captain's crop-sheet answers of 2026-12-23

Labeled: 120 boxes.

| Date | Model | Team right % | Flagged crops: team right % | Keeper or not right % | Flagged crops: keeper or not right % | Boxes with a team said | Boxes with keeper or not said | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 99.2 | 80.0 | 100.0 | 100.0 | 119 | 25 | still wrong: crops 16, 58 |

### 2026-12-09: the captain's crop-sheet answers of 2026-12-23

Labeled: 120 boxes.

| Date | Model | Team right % | Flagged crops: team right % | Keeper or not right % | Flagged crops: keeper or not right % | Boxes with a team said | Boxes with keeper or not said | Notes |
|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 97.5 | 60.0 | 100.0 | 100.0 | 120 | 26 | still wrong: crops 38, 68, 93 |

## Teams stage runs

Counts from `saha run-match --stage teams`. No labels are involved, so these are a measure, not accuracy. Cuts: pieces cut where a tracker swap shows in the kit colour or in the detector's role.

### 2026-12-02

| Date | Model | Pieces | Cuts: kit | Cuts: detector's role | Keeper pieces | Referee pieces from the detector | Kept boxes with a team % | Halftime (video min) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-23 | teams stage | 1570 | 117 | 51 | 166 | 32 | 98.7 | 22 | the same 2 times |

### 2026-11-11

| Date | Model | Pieces | Cuts: kit | Cuts: detector's role | Keeper pieces | Referee pieces from the detector | Kept boxes with a team % | Halftime (video min) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-23 | teams stage | 2210 | 144 | 67 | 197 | 57 | 97.1 | 24 | the same 2 times |

### 2026-11-26

| Date | Model | Pieces | Cuts: kit | Cuts: detector's role | Keeper pieces | Referee pieces from the detector | Kept boxes with a team % | Halftime (video min) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-23 | teams stage | 1572 | 132 | 61 | 174 | 89 | 98.8 | 19 | the same 2 times |

### 2026-12-09

| Date | Model | Pieces | Cuts: kit | Cuts: detector's role | Keeper pieces | Referee pieces from the detector | Kept boxes with a team % | Halftime (video min) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 1731 | 112 | 48 | 94 | 44 | 97.6 | 21 | the same 2 times |

### 2026-10-21

| Date | Model | Pieces | Cuts: kit | Cuts: detector's role | Keeper pieces | Referee pieces from the detector | Kept boxes with a team % | Halftime (video min) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-24 | teams stage | 2038 | 188 | 99 | 189 | 75 | 96.7 | 23 | golden match: looked at, never tuned on |

## Who is who on training matches: development checks without labels

Free checks (configs/identity.yaml), where the identity settings are chosen: a guide, not a test. Free check (`saha identity bakeoff`): crops of one piece 2 s or more apart are one person, pieces of one team seen together are two; AUC is the chance a same-person pair is more alike than a two-people pair, and rank-1 how often a piece's first third finds its last third among the pieces of its team seen together with it. Free grouping check (`saha identity check-grouping`): long pieces lose their middle third and are split in two (rejoined: the two parts end up in one group), and half the pairs seen together are hidden from the grouping (two people joined: they end up in one group anyway).

### free check: 2026-11-11

Labeled: 262429 pairs, 1454 pieces.

| Date | Model | AUC % | Same person found at 1% false % | Same person found at 5% false % | Rank-1 % | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | colour | 81.7 | 21.4 | 41.3 | 56.0 |  |
| 2026-12-24 | dinov2-small (facebook/dinov2-small) | 72.5 | 12.2 | 27.5 | 44.8 |  |
| 2026-12-24 | dinov2-base (facebook/dinov2-base) | 69.8 | 10.8 | 24.6 | 37.2 |  |
| 2026-12-24 | siglip-base (google/siglip-base-patch16-224) | 79.1 | 17.9 | 36.4 | 57.0 |  |
| 2026-12-24 | colour+siglip | 84.3 | 25.3 | 46.9 | 60.0 |  |
| 2026-12-24 | colour2+siglip | 83.5 | 24.4 | 45.3 | 58.3 |  |
| 2026-12-24 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-24_v1`) | 88.6 | 32.3 | 58.2 | 77.6 | the same 2 times |
| 2026-12-24 | colour + siglip-base joined (the head's input) | 84.3 | 25.3 | 46.9 | 60.0 | the same 43 times |
| 2026-12-24 | head on colour + siglip-base and the captain's names on 2 matches, trained without the match (`identity-head/2026-12-24_v2`) | 90.4 | 35.6 | 64.4 | 80.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v3`) | 91.0 | 36.3 | 65.4 | 82.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v4`) | 91.2 | 38.0 | 66.5 | 82.9 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5`) | 90.5 | 36.7 | 65.0 | 81.0 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6`) | 91.0 | 37.9 | 65.7 | 81.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s1`) | 90.9 | 37.5 | 66.4 | 82.0 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s1`) | 91.1 | 38.0 | 66.4 | 82.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s2`) | 90.3 | 36.4 | 64.0 | 80.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s2`) | 91.3 | 37.8 | 66.5 | 81.0 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7`) | 92.4 | 38.1 | 70.8 | 85.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s1`) | 91.6 | 35.2 | 66.2 | 84.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s2`) | 92.2 | 36.5 | 69.1 | 84.3 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8`) | 92.1 | 37.4 | 68.8 | 85.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s1`) | 92.8 | 39.0 | 70.8 | 85.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s2`) | 91.3 | 34.6 | 66.2 | 84.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 7 matches, trained without the match (`identity-head/2026-12-25_v8x1216`) | 90.5 | 31.7 | 62.0 | 85.1 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n0`) | 92.7 | 37.4 | 70.4 | 84.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t0`) | 93.3 | 41.9 | 74.4 | 85.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n1`) | 92.3 | 37.5 | 68.7 | 84.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t1`) | 93.0 | 40.6 | 72.7 | 86.0 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n2`) | 92.1 | 36.5 | 68.2 | 85.3 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t2`) | 93.4 | 43.0 | 73.9 | 85.3 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 16 matches, trained without the match (`identity-head/2026-12-26_v9`) | 93.3 | 42.1 | 72.7 | 85.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a0`) | 93.6 | 43.8 | 75.0 | 86.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b0`) | 93.2 | 44.4 | 74.7 | 86.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a1`) | 93.3 | 43.7 | 74.8 | 85.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b1`) | 92.8 | 39.6 | 71.1 | 85.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a2`) | 93.4 | **45.7** | **75.7** | 85.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b2`) | 93.4 | 40.3 | 72.8 | 86.2 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d0`) | 90.7 | 39.0 | 66.3 | 80.4 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d1`) | 90.0 | 34.7 | 62.0 | 79.4 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d2`) | 90.2 | 36.8 | 63.4 | 80.1 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d0`) | 92.8 | 39.8 | 73.0 | 85.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d1`) | 92.6 | 40.9 | 71.0 | 83.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d2`) | 90.8 | 38.1 | 64.9 | 83.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d0`) | 92.3 | 38.0 | 68.6 | 85.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d1`) | 92.9 | 39.6 | 71.8 | 85.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d2`) | 92.3 | 39.9 | 69.3 | 84.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d0`) | 93.5 | 40.3 | 73.1 | 85.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d1`) | **93.6** | 43.6 | 75.5 | **86.4** |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d2`) | 91.9 | 36.4 | 66.4 | 84.2 |  |

### free check: 2026-11-26

Labeled: 253201 pairs, 1184 pieces.

| Date | Model | AUC % | Same person found at 1% false % | Same person found at 5% false % | Rank-1 % | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | colour | 82.7 | 24.2 | 44.5 | 59.8 |  |
| 2026-12-24 | dinov2-small (facebook/dinov2-small) | 69.1 | 10.4 | 23.8 | 35.8 |  |
| 2026-12-24 | dinov2-base (facebook/dinov2-base) | 67.3 | 8.6 | 21.8 | 31.0 |  |
| 2026-12-24 | siglip-base (google/siglip-base-patch16-224) | 74.6 | 13.0 | 29.8 | 44.3 |  |
| 2026-12-24 | colour+siglip | 83.1 | 24.3 | 44.8 | 56.8 |  |
| 2026-12-24 | colour2+siglip | 83.4 | 24.9 | 45.4 | 58.0 |  |
| 2026-12-24 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-24_v1`) | 92.2 | 38.5 | 69.2 | 81.9 | the same 2 times |
| 2026-12-24 | colour + siglip-base joined (the head's input) | 83.1 | 24.3 | 44.7 | 56.8 | the same 43 times |
| 2026-12-24 | head on colour + siglip-base and the captain's names on 2 matches, trained without the match (`identity-head/2026-12-24_v2`) | 90.5 | 31.4 | 60.4 | 80.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v3`) | 90.5 | 30.8 | 60.1 | 81.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v4`) | 90.4 | 30.2 | 59.7 | 80.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5`) | 91.5 | 36.2 | 66.5 | 80.2 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6`) | 90.8 | 30.9 | 61.1 | 80.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s1`) | 90.9 | 31.8 | 61.2 | 80.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s1`) | 91.2 | 30.2 | 61.4 | 79.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s2`) | 91.5 | 35.1 | 65.4 | 80.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s2`) | 91.8 | 32.2 | 64.4 | 81.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7`) | 91.9 | 31.9 | 64.5 | 80.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s1`) | 91.4 | 31.6 | 62.8 | 81.0 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s2`) | 91.3 | 31.8 | 63.3 | 81.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8`) | 91.5 | 30.5 | 62.6 | 80.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s1`) | 91.7 | 34.0 | 65.5 | **82.1** |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s2`) | 91.6 | 30.9 | 62.9 | 81.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 7 matches, trained without the match (`identity-head/2026-12-25_v8x1216`) | 91.6 | 32.4 | 64.3 | 80.6 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n0`) | 92.7 | 34.9 | 67.9 | 81.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t0`) | 93.6 | 41.0 | **73.5** | 81.3 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n1`) | 92.5 | 37.1 | 68.0 | 81.2 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t1`) | 93.1 | 40.3 | 70.9 | 80.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n2`) | 92.5 | 35.7 | 67.9 | 80.9 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t2`) | 93.0 | 37.8 | 70.6 | 81.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 16 matches, trained without the match (`identity-head/2026-12-26_v9`) | **93.6** | 37.4 | 72.6 | 81.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a0`) | 93.5 | 40.4 | 73.1 | 82.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b0`) | 92.4 | 38.9 | 68.1 | 80.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a1`) | 93.3 | 39.4 | 71.2 | 81.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b1`) | 92.2 | 33.6 | 64.8 | 81.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a2`) | 93.3 | 37.7 | 71.0 | **82.1** |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b2`) | 91.0 | 39.4 | 65.5 | 81.2 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d0`) | 92.1 | 38.0 | 68.5 | 81.2 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d1`) | 91.2 | 32.2 | 63.0 | 80.5 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d2`) | 91.9 | 38.5 | 68.9 | 80.5 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d0`) | 92.6 | 33.1 | 66.4 | 80.1 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d1`) | 89.7 | 20.9 | 53.5 | 81.5 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d2`) | 90.7 | 30.6 | 60.6 | 80.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d0`) | 93.1 | 36.7 | 69.9 | 79.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d1`) | 90.1 | 24.5 | 56.4 | 79.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d2`) | 92.5 | 34.1 | 68.2 | 80.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d0`) | 92.7 | 35.1 | 67.6 | 80.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d1`) | 88.9 | 25.8 | 52.0 | 80.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d2`) | 93.0 | **41.2** | 70.8 | 81.9 |  |

### free check: 2026-12-02

Labeled: 251981 pairs, 1165 pieces.

| Date | Model | AUC % | Same person found at 1% false % | Same person found at 5% false % | Rank-1 % | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | colour | 84.7 | 27.3 | 48.8 | 62.7 |  |
| 2026-12-24 | dinov2-small (facebook/dinov2-small) | 70.7 | 11.1 | 24.7 | 41.4 |  |
| 2026-12-24 | dinov2-base (facebook/dinov2-base) | 68.4 | 9.0 | 21.8 | 34.6 |  |
| 2026-12-24 | siglip-base (google/siglip-base-patch16-224) | 76.0 | 14.4 | 31.8 | 51.4 |  |
| 2026-12-24 | colour+siglip | 85.1 | 27.5 | 49.7 | 62.3 |  |
| 2026-12-24 | colour2+siglip | 85.5 | 28.3 | 50.5 | 61.9 |  |
| 2026-12-24 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-24_v1`) | 91.8 | 39.0 | 67.2 | 80.9 | the same 2 times |
| 2026-12-24 | colour + siglip-base joined (the head's input) | 85.1 | 27.5 | 49.7 | 62.3 | the same 43 times |
| 2026-12-24 | head on colour + siglip-base and the captain's names on 2 matches, trained without the match (`identity-head/2026-12-24_v2`) | 91.8 | **39.7** | 66.5 | 80.0 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v3`) | 92.0 | 39.4 | 67.8 | 82.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v4`) | 92.2 | 37.3 | 67.2 | 80.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5`) | 91.2 | 35.7 | 64.7 | 80.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6`) | 91.3 | 37.2 | 66.7 | 82.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s1`) | 92.0 | 39.1 | 68.0 | 82.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s1`) | 91.1 | 35.2 | 65.4 | 81.2 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s2`) | 91.5 | 33.7 | 65.1 | 81.3 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s2`) | 92.1 | 37.6 | **68.8** | 82.2 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7`) | 91.2 | 33.5 | 62.3 | 82.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s1`) | 90.6 | 31.1 | 58.0 | 81.3 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s2`) | 90.5 | 31.9 | 61.6 | 80.9 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8`) | 90.9 | 33.0 | 62.5 | 82.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s1`) | 90.5 | 32.1 | 60.1 | 81.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s2`) | 90.4 | 32.8 | 59.4 | 81.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 7 matches, trained without the match (`identity-head/2026-12-25_v8x1216`) | 90.7 | 31.9 | 59.1 | 79.9 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n0`) | 91.4 | 33.3 | 63.2 | 81.2 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t0`) | 90.9 | 35.5 | 62.8 | 81.9 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n1`) | 90.9 | 34.1 | 61.1 | 80.9 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t1`) | 91.4 | 34.6 | 62.6 | 82.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n2`) | 91.7 | 35.2 | 65.0 | 81.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t2`) | 90.9 | 32.8 | 61.5 | 81.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 16 matches, trained without the match (`identity-head/2026-12-26_v9`) | 91.5 | 35.9 | 65.3 | 81.5 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a0`) | 91.3 | 34.2 | 62.9 | 83.1 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b0`) | 89.8 | 29.4 | 56.9 | 80.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a1`) | 91.4 | 32.7 | 62.7 | 82.2 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b1`) | 90.4 | 34.7 | 62.0 | 80.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a2`) | 90.8 | 33.8 | 61.2 | 81.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b2`) | 91.1 | 35.6 | 63.4 | 80.9 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d0`) | 90.8 | 35.3 | 63.8 | 81.4 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d1`) | 91.5 | 39.0 | 66.9 | 81.1 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d2`) | 89.9 | 35.4 | 61.6 | 81.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d0`) | 91.0 | 31.8 | 61.6 | 81.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d1`) | **92.2** | 37.3 | 66.7 | **83.4** |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d2`) | 90.8 | 36.3 | 64.1 | 80.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d0`) | 90.7 | 33.9 | 61.5 | 80.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d1`) | 91.3 | 31.9 | 61.9 | 81.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d2`) | 91.2 | 33.7 | 63.3 | 81.5 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d0`) | 91.3 | 35.1 | 62.7 | 80.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d1`) | 89.8 | 28.3 | 55.7 | 79.2 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d2`) | 90.6 | 31.7 | 60.7 | 79.0 |  |

### free check: 2026-12-09

Labeled: 248671 pairs, 1125 pieces.

| Date | Model | AUC % | Same person found at 1% false % | Same person found at 5% false % | Rank-1 % | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | colour | 84.7 | 28.6 | 49.8 | 65.9 |  |
| 2026-12-24 | dinov2-small (facebook/dinov2-small) | 69.7 | 11.3 | 24.9 | 46.4 |  |
| 2026-12-24 | dinov2-base (facebook/dinov2-base) | 68.0 | 10.4 | 23.7 | 40.1 |  |
| 2026-12-24 | siglip-base (google/siglip-base-patch16-224) | 76.3 | 16.5 | 34.5 | 56.0 |  |
| 2026-12-24 | colour+siglip | 84.8 | 29.0 | 50.5 | 65.4 |  |
| 2026-12-24 | colour2+siglip | 85.3 | 30.1 | 51.0 | 65.9 |  |
| 2026-12-24 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-24_v1`) | 93.3 | 43.5 | **74.0** | 87.6 | the same 2 times |
| 2026-12-24 | colour + siglip-base joined (the head's input) | 84.8 | 29.0 | 50.5 | 65.4 | the same 43 times |
| 2026-12-24 | head on colour + siglip-base and the captain's names on 2 matches, trained without the match (`identity-head/2026-12-24_v2`) | 92.7 | 39.6 | 70.6 | 86.3 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v3`) | 92.3 | 37.8 | 67.5 | 87.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v4`) | 93.3 | 45.3 | 73.6 | 86.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5`) | 93.0 | 40.6 | 71.0 | 87.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6`) | 93.2 | 38.3 | 70.2 | 86.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s1`) | 93.5 | 42.4 | 72.1 | 86.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s1`) | 92.7 | 36.2 | 67.5 | 86.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s2`) | 93.0 | 45.2 | 73.3 | 86.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s2`) | 93.1 | 40.1 | 70.4 | 86.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7`) | 93.0 | 41.3 | 71.0 | 87.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s1`) | 92.8 | 38.8 | 69.6 | 86.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s2`) | 92.8 | 41.3 | 70.8 | 86.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8`) | 92.6 | 37.5 | 67.3 | 86.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s1`) | 93.2 | 40.4 | 71.1 | 87.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s2`) | 93.6 | 41.0 | 72.9 | 86.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 7 matches, trained without the match (`identity-head/2026-12-25_v8x1216`) | 93.1 | 39.5 | 70.9 | 86.5 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n0`) | 93.1 | 38.8 | 70.1 | 86.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t0`) | 93.4 | 41.2 | 72.0 | 87.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n1`) | 93.0 | 36.8 | 69.0 | 87.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t1`) | 93.3 | 41.8 | 70.9 | 87.8 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n2`) | 93.2 | 40.1 | 70.5 | 86.1 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t2`) | 92.7 | 38.1 | 68.0 | 87.6 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 16 matches, trained without the match (`identity-head/2026-12-26_v9`) | 93.6 | 41.6 | 72.8 | 87.1 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a0`) | 93.3 | 40.5 | 71.4 | 87.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b0`) | 93.0 | 37.8 | 69.1 | **88.0** |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a1`) | **93.7** | 42.7 | 72.8 | 87.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b1`) | 92.5 | 36.3 | 67.0 | 85.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a2`) | 93.3 | 43.0 | 72.0 | 87.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b2`) | 93.1 | 42.1 | 71.7 | 87.5 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d0`) | 92.9 | 45.0 | 72.6 | 86.7 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d1`) | 92.5 | 43.3 | 71.3 | 86.8 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d2`) | 92.5 | **47.0** | 73.2 | 86.2 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d0`) | 91.4 | 33.1 | 62.4 | 86.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d1`) | 92.4 | 36.6 | 67.3 | 86.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d2`) | 92.6 | 42.8 | 70.9 | 85.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d0`) | 92.6 | 41.9 | 70.0 | 85.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d1`) | 91.8 | 35.0 | 64.1 | 86.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d2`) | 93.2 | 39.0 | 69.4 | 86.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d0`) | 92.7 | 35.6 | 67.5 | 86.5 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d1`) | 93.1 | 43.4 | 72.2 | 86.7 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d2`) | 93.3 | 40.9 | 71.7 | 87.9 |  |

### free check: 4 training matches together

Labeled: 1016282 pairs, 4928 pieces.

| Date | Model | AUC % | Same person found at 1% false % | Same person found at 5% false % | Rank-1 % | Notes |
|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | colour | 82.3 | 24.8 | 44.9 | 60.8 |  |
| 2026-12-24 | dinov2-small (facebook/dinov2-small) | 70.5 | 11.2 | 25.1 | 42.2 |  |
| 2026-12-24 | dinov2-base (facebook/dinov2-base) | 68.5 | 9.7 | 23.1 | 35.8 |  |
| 2026-12-24 | siglip-base (google/siglip-base-patch16-224) | 76.6 | 15.2 | 33.0 | 52.4 |  |
| 2026-12-24 | colour+siglip | 83.8 | 25.9 | 47.0 | 61.0 |  |
| 2026-12-24 | colour2+siglip | 83.6 | 26.2 | 47.1 | 60.8 |  |
| 2026-12-24 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-24_v1`) | 91.3 | 36.9 | 65.7 | 81.7 | the same 2 times |
| 2026-12-24 | colour + siglip-base joined (the head's input) | 83.8 | 25.9 | 47.0 | 61.0 | the same 43 times |
| 2026-12-24 | head on colour + siglip-base and the captain's names on 2 matches, trained without the match (`identity-head/2026-12-24_v2`) | 90.5 | 34.7 | 63.0 | 81.8 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v3`) | 90.8 | 33.3 | 62.3 | 83.2 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v4`) | 91.1 | 35.2 | 63.9 | 82.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5`) | 91.2 | 36.7 | 65.9 | 82.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6`) | 90.8 | 34.2 | 63.4 | 82.6 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s1`) | 91.2 | 35.5 | 64.5 | 82.9 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s1`) | 90.8 | 32.6 | 62.9 | 82.5 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v5s2`) | 91.3 | 37.2 | 66.3 | 81.9 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 4 matches, trained without the match (`identity-head/2026-12-25_v6s2`) | 91.5 | 35.4 | 65.5 | 82.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7`) | 91.6 | 34.5 | 65.1 | 84.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s1`) | 91.4 | 33.5 | 63.6 | 83.4 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 6 matches, trained without the match (`identity-head/2026-12-25_v7s2`) | 91.6 | 34.7 | 65.9 | 83.3 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8`) | 90.7 | 31.4 | 61.3 | 83.9 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s1`) | 91.6 | 34.6 | 64.8 | 84.1 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 8 matches, trained without the match (`identity-head/2026-12-25_v8s2`) | 91.3 | 33.8 | 64.3 | 83.7 |  |
| 2026-12-25 | head on colour + siglip-base and the captain's names on 7 matches, trained without the match (`identity-head/2026-12-25_v8x1216`) | 91.0 | 33.4 | 63.0 | 83.1 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n0`) | 92.0 | 35.0 | 66.6 | 83.6 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t0`) | 92.8 | 39.6 | 70.1 | 84.2 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n1`) | 91.7 | 35.1 | 65.1 | 83.7 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t1`) | 92.5 | 39.0 | 68.7 | 84.4 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9n2`) | 92.2 | 36.2 | 67.3 | 83.6 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-26_dev9t2`) | 91.6 | 35.5 | 64.6 | 84.1 |  |
| 2026-12-26 | head on colour + siglip-base and the captain's names on 16 matches, trained without the match (`identity-head/2026-12-26_v9`) | **92.9** | 39.2 | **70.8** | 83.9 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a0`) | 92.7 | 39.0 | 69.3 | **84.8** |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b0`) | 91.8 | 35.6 | 65.7 | 83.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a1`) | 92.8 | 38.9 | 69.9 | 84.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b1`) | 91.8 | 35.4 | 65.5 | 83.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10a2`) | 92.6 | **40.0** | 69.5 | 84.2 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 15 matches, trained without the match (`identity-head/2026-12-27_dev10b2`) | 92.1 | 39.1 | 68.0 | 84.0 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d0`) | 91.1 | 38.7 | 66.4 | 82.2 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d1`) | 90.9 | 35.9 | 64.6 | 81.7 |  |
| 2026-12-27 | head on colour + siglip-base, trained without the match (`identity-head/2026-12-27_lc0d2`) | 90.9 | 38.2 | 65.8 | 82.0 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d0`) | 91.2 | 31.8 | 62.0 | 83.3 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d1`) | 91.3 | 29.8 | 62.7 | 83.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 3 matches, trained without the match (`identity-head/2026-12-27_lc3d2`) | 91.0 | 35.1 | 64.0 | 82.8 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d0`) | 92.0 | 37.4 | 66.9 | 83.1 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d1`) | 91.5 | 31.7 | 63.3 | 83.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 5 matches, trained without the match (`identity-head/2026-12-27_lc5d2`) | 92.1 | 36.1 | 66.8 | 83.2 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d0`) | 92.4 | 36.4 | 67.4 | 83.6 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d1`) | 90.9 | 29.3 | 58.9 | 83.4 |  |
| 2026-12-27 | head on colour + siglip-base and the captain's names on 9 matches, trained without the match (`identity-head/2026-12-27_lc9d2`) | 92.2 | 37.3 | 67.3 | 83.3 |  |

### free grouping check: 2026-11-11

| Date | Model | Labeled | Split pieces rejoined % | Two people joined % | Groups, team A | Groups, team B | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | head, bar at the 0.7 quantile | 1368 split pieces, 2824 hidden pairs | 51.1 | 2.2 | 34 | 40 |  |
| 2026-12-24 | colour+siglip, bar at the 0.7 quantile | 1368 split pieces, 2824 hidden pairs | 40.6 | 3.4 | 46 | 65 |  |
| 2026-12-24 | colour, bar at the 0.7 quantile | 1368 split pieces, 2824 hidden pairs | 32.9 | 3.2 | 46 | 61 |  |
| 2026-12-24 | head, bar at the 0.7 quantile | 1338 split pieces, 2927 hidden pairs | 52.9 | 2.0 | 36 | 39 | the same 2 times |
| 2026-12-25 | head-round2, bar at the 0.7 quantile | 1330 split pieces, 2967 hidden pairs | 54.7 | 1.7 | 32 | 28 |  |
| 2026-12-25 | head-round5, bar at the 0.7 quantile | 1334 split pieces, 2934 hidden pairs | **64.6** | **1.6** | 25 | 24 |  |

### free grouping check: 2026-11-26

| Date | Model | Labeled | Split pieces rejoined % | Two people joined % | Groups, team A | Groups, team B | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | head, bar at the 0.7 quantile | 1133 split pieces, 2566 hidden pairs | 61.4 | 1.7 | 25 | 32 |  |
| 2026-12-24 | colour+siglip, bar at the 0.7 quantile | 1133 split pieces, 2566 hidden pairs | 45.0 | 2.6 | 45 | 52 |  |
| 2026-12-24 | colour, bar at the 0.7 quantile | 1133 split pieces, 2566 hidden pairs | 43.7 | 3.0 | 41 | 44 |  |
| 2026-12-24 | head, bar at the 0.7 quantile | 1117 split pieces, 2623 hidden pairs | 61.5 | 1.7 | 25 | 27 | the same 2 times |
| 2026-12-25 | head-round2, bar at the 0.7 quantile | 1116 split pieces, 2614 hidden pairs | **62.4** | **1.5** | 23 | 30 |  |
| 2026-12-25 | head-round5, bar at the 0.7 quantile | 1117 split pieces, 2618 hidden pairs | 59.8 | 1.7 | 20 | 30 |  |

### free grouping check: 2026-12-02

| Date | Model | Labeled | Split pieces rejoined % | Two people joined % | Groups, team A | Groups, team B | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | head, bar at the 0.7 quantile | 1111 split pieces, 2413 hidden pairs | 60.9 | 1.7 | 24 | 23 |  |
| 2026-12-24 | colour+siglip, bar at the 0.7 quantile | 1111 split pieces, 2413 hidden pairs | 50.1 | 2.8 | 55 | 36 |  |
| 2026-12-24 | colour, bar at the 0.7 quantile | 1111 split pieces, 2413 hidden pairs | 45.7 | 2.6 | 47 | 30 |  |
| 2026-12-24 | head, bar at the 0.7 quantile | 1088 split pieces, 2472 hidden pairs | **64.0** | 2.3 | 20 | 25 | the same 2 times |
| 2026-12-25 | head-round2, bar at the 0.7 quantile | 1095 split pieces, 2468 hidden pairs | 60.2 | 1.8 | 21 | 26 |  |
| 2026-12-25 | head-round5, bar at the 0.7 quantile | 1091 split pieces, 2466 hidden pairs | 60.1 | **1.7** | 20 | 34 |  |

### free grouping check: 2026-12-09

| Date | Model | Labeled | Split pieces rejoined % | Two people joined % | Groups, team A | Groups, team B | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | head, bar at the 0.7 quantile | 1070 split pieces, 1973 hidden pairs | 67.9 | 2.1 | 20 | 26 |  |
| 2026-12-24 | colour+siglip, bar at the 0.7 quantile | 1070 split pieces, 1973 hidden pairs | 49.6 | 3.4 | 47 | 57 |  |
| 2026-12-24 | colour, bar at the 0.7 quantile | 1070 split pieces, 1973 hidden pairs | 46.3 | 4.1 | 45 | 46 |  |
| 2026-12-24 | head, bar at the 0.7 quantile | 1054 split pieces, 2014 hidden pairs | 67.2 | 2.2 | 18 | 32 | the same 2 times |
| 2026-12-25 | head-round2, bar at the 0.7 quantile | 1058 split pieces, 2008 hidden pairs | 70.3 | 2.1 | 18 | 28 |  |
| 2026-12-25 | head-round5, bar at the 0.7 quantile | 1063 split pieces, 2012 hidden pairs | **70.8** | **1.8** | 18 | 31 |  |

### free grouping check: 4 training matches together

| Date | Model | Labeled | Split pieces rejoined % | Two people joined % | Notes |
|---|---|---|--:|--:|---|
| 2026-12-24 | head, bar at the 0.7 quantile | 4682 split pieces, 9776 hidden pairs | 59.8 | 1.9 |  |
| 2026-12-24 | colour+siglip, bar at the 0.7 quantile | 4682 split pieces, 9776 hidden pairs | 46.0 | 3.0 |  |
| 2026-12-24 | colour, bar at the 0.7 quantile | 4682 split pieces, 9776 hidden pairs | 41.6 | 3.2 |  |
| 2026-12-24 | head, bar at the 0.7 quantile | 4597 split pieces, 10036 hidden pairs | 60.9 | 2.0 | the same 2 times |
| 2026-12-25 | head-round2, bar at the 0.7 quantile | 4599 split pieces, 10057 hidden pairs | 61.5 | 1.8 |  |
| 2026-12-25 | head-round5, bar at the 0.7 quantile | 4605 split pieces, 10030 hidden pairs | **63.8** | **1.7** |  |

### 2026-11-11: the captain's identities

| Date | Model | Labeled | Identity accuracy % | Group purity % | Person completeness % | Our players named right % | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 15.4 | the captain's corrections: 244 actions; our team: 17 people in 41 groups |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 47.4 | the captain's corrections: 244 actions; our team: 17 people in 41 groups |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 43.1 | the captain's corrections: 244 actions; our team: 17 people in 41 groups |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 43.1 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look and shirt number |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 46.1 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-names) and shirt number |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 37.7 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head) and shirt number |
| 2026-12-24 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 50.6 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-names) and shirt number on every box; the same 2 times |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 60.1 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 60.5 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-taught) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 52.2 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-clean) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 58.0 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 58.5 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-round2) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 323300 boxes, 17 people | 43.9 | 90.2 | 44.3 | 67.1 | the captain's corrections: 244 actions; our team: 17 people in 41 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head, grouped by head-round5), our team | 323300 boxes, 17 people | 63.0 | 93.5 | 63.0 | 75.1 | the captain's corrections: 244 actions; our team: 17 people in 32 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head, grouped by head-round5), our team | 323300 boxes, 17 people | 63.0 | 93.5 | 63.0 | 79.2 | the captain's corrections: 244 actions; our team: 17 people in 32 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 323300 boxes, 17 people | **63.4** | 93.8 | **63.4** | 79.6 | the captain's corrections: 4 actions; our team: 17 people in 32 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 323300 boxes, 17 people | **63.4** | 93.8 | **63.4** | 81.7 | the captain's corrections: 4 actions; our team: 17 people in 32 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 323300 boxes, 17 people | 63.3 | 97.3 | 63.3 | 87.0 | the captain's corrections: 4 actions; our team: 17 people in 35 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 322262 boxes, 17 people | 63.0 | 96.9 | 63.0 | 86.6 | the captain's corrections: 7 actions; our team: 17 people in 35 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 317460 boxes, 17 people | **63.4** | **97.4** | **63.4** | **87.1** | the captain's corrections: 7 actions; our team: 17 people in 35 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-30 | identity stage (head, grouped by head-round5), our team | 317460 boxes, 17 people | **63.4** | **97.4** | **63.4** | **87.1** | the captain's corrections: 7 actions; our team: 17 people in 35 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees; the biggest rows named first; a blank row compared only with players not on screen with it |

### 2026-11-26: the captain's identities

| Date | Model | Labeled | Identity accuracy % | Group purity % | Person completeness % | Our players named right % | Notes |
|---|---|---|--:|--:|--:|--:|---|
| 2026-12-24 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 37.6 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look and shirt number |
| 2026-12-24 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 57.0 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-names) and shirt number |
| 2026-12-24 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 43.0 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head) and shirt number |
| 2026-12-24 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 78.5 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-names) and shirt number on every box; the same 2 times |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 79.3 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 82.7 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-taught) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 82.7 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-clean) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 79.3 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-names) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 87.0 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-round2) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head), our team | 297681 boxes, 14 people | 62.0 | 96.0 | 62.0 | 90.2 | the captain's corrections: 88 actions; our team: 14 people in 29 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-25 | identity stage (head, grouped by head-round5), our team | 297681 boxes, 14 people | 64.9 | 95.6 | 65.0 | 84.6 | the captain's corrections: 88 actions; our team: 14 people in 23 groups; names by look (head-round5) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees; the same 2 times |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 297681 boxes, 14 people | 64.9 | 95.6 | 65.0 | 93.7 | the captain's corrections: 88 actions; our team: 14 people in 23 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-26 | identity stage (head, grouped by head-round5), our team | 297681 boxes, 14 people | 64.9 | **99.1** | 65.0 | **96.8** | the captain's corrections: 88 actions; our team: 14 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 296030 boxes, 14 people | 65.3 | 97.9 | 65.3 | 94.7 | the captain's corrections: 94 actions; our team: 14 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-27 | identity stage (head, grouped by head-round5), our team | 293035 boxes, 14 people | **65.4** | 98.0 | **65.5** | 96.5 | the captain's corrections: 94 actions; our team: 14 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees |
| 2026-12-30 | identity stage (head, grouped by head-round5), our team | 293035 boxes, 14 people | **65.4** | 98.0 | **65.5** | 96.5 | the captain's corrections: 94 actions; our team: 14 people in 28 groups; names by look (head-clips) and shirt number on every box, the reader taught our shirts; 10 only where the look agrees; the biggest rows named first; a blank row compared only with players not on screen with it |

### shirt numbers on 2026-11-11's boxes of named players

Labeled: 38485 boxes, 32 groups.

| Date | Model | Own number read, boxes | Own number read % | Another number read, boxes | Read on players without one, boxes | Groups numbered right | Groups numbered wrong | Named boxes in groups numbered right % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v1`) | 2099 | 6.6 | 423 | 167 | **13** | 3 | **51.6** | confident at 0.95 |
| 2026-12-25 | PARSeq zero-shot | 1034 | 3.2 | 347 | 145 | 9 | 3 | 41.7 | confident at 0.9; the same 3 times |
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v2`) | 2095 | 6.6 | 423 | 172 | **13** | 3 | **51.6** | confident at 0.95 |
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v3`) | **2147** | **6.7** | 419 | 168 | **13** | 3 | **51.6** | confident at 0.95 |

### shirt numbers on 2026-11-26's boxes of named players

Labeled: 36039 boxes, 24 groups.

| Date | Model | Own number read, boxes | Own number read % | Another number read, boxes | Read on players without one, boxes | Groups numbered right | Groups numbered wrong | Named boxes in groups numbered right % | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v1`) | **1482** | **5.4** | 322 | 187 | **13** | 2 | **60.4** | confident at 0.95 |
| 2026-12-25 | PARSeq zero-shot | 564 | 2.1 | 264 | 138 | 9 | **1** | 45.8 | confident at 0.9; the same 3 times |
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v2`) | 1414 | 5.2 | 299 | 152 | **13** | 2 | **60.4** | confident at 0.95 |
| 2026-12-25 | PARSeq taught our shirts with the captain's names, without the match (`parseq-ours/2026-12-25_v3`) | 1428 | 5.2 | 313 | 171 | **13** | 2 | **60.4** | confident at 0.95 |

## Touches, passes and shots on training matches

`saha events eval` against the captain's touches in a few fixed minutes of a match (`saha review events`), where the events settings are chosen (configs/events.yaml): a guide, not a test. A touch is found if the stage has one within the tolerance; passes and shots by the kick's time; team and player on the touches found; a pass's outcome from the captain's next touch or out. Possession error: our share of the labelled minutes, the stage's against the captain's, in points.

### 2026-11-11: Claude's first pass at the touches (still frames)

Labeled: 4 minutes, 138 touches, 26 passes, 2 shots.

| Date | Model | Touch precision % | Touch recall % | Touch F1 % | Touch team right % | Pass precision % | Pass recall % | Pass outcome right % | Shot precision % | Shot recall % | Possession error (points) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 88.0 | 58.7 | 70.4 | 98.5 | 70.6 | **92.3** | **71.4** | 100.0 | 100.0 | 2.4 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | **95.7** | 63.8 | **76.5** | 98.6 | **73.3** | 84.6 | 69.2 | 100.0 | 100.0 | 8.0 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 86.8 | **66.7** | 75.4 | **98.7** | 68.6 | **92.3** | **71.4** | 100.0 | 100.0 | **2.3** | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |

### 2026-11-11: the captain's touches

Labeled: 4 minutes, 139 touches, 25 passes, 6 shots, 1 goals.

| Date | Model | Touch precision % | Touch recall % | Touch F1 % | Touch team right % | Touch player right % | Pass precision % | Pass recall % | Pass outcome right % | To a teammate: right % | To a teammate: found % | Shot precision % | Shot recall % | Goal precision % | Goal recall % | Possession error (points) | Notes |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 86.8 | 66.2 | 75.1 | 96.7 | 81.6 | 65.7 | **92.0** | 88.9 | – | – | 100.0 | 33.3 | 100.0 | 100.0 | 3.8 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 86.8 | 66.2 | 75.1 | 96.7 | 81.6 | 65.7 | **92.0** | 88.9 | 71.4 | 83.3 | 100.0 | 33.3 | 100.0 | 100.0 | 3.8 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 86.8 | 66.2 | 75.1 | 96.7 | 81.6 | **87.5** | 84.0 | **93.8** | **79.0** | 83.3 | 100.0 | 33.3 | 100.0 | 100.0 | 3.8 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |

### 2026-11-11: the captain's touches, the stage given the captain's names

| Date | Model | Labeled | Touch precision % | Touch recall % | Touch F1 % | Touch team right % | Touch player right % | Pass precision % | Pass recall % | Pass outcome right % | Pass player right % | To a teammate: right % | To a teammate: found % | Shot precision % | Shot recall % | Goal precision % | Goal recall % | Possession error (points) | Notes |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 2026-12-28 | events stage (rules on the ball path, configs/events.yaml) | 4 minutes, 139 touches, 25 passes, 6 shots, 1 goals | 86.0 | 66.2 | 74.8 | **97.8** | 84.2 | **83.3** | **80.0** | 100.0 | – | **79.0** | **83.3** | 100.0 | 33.3 | 100.0 | 100.0 | **3.6** | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-29 | events stage (rules on the ball path, configs/events.yaml) | 4 minutes, 139 touches, 25 passes, 6 shots, 1 goals | 86.0 | 66.2 | 74.8 | **97.8** | 84.2 | **83.3** | **80.0** | 100.0 | 88.9 | **79.0** | **83.3** | 100.0 | 33.3 | 100.0 | 100.0 | **3.6** | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little |
| 2026-12-29 | events stage (rules on the ball path, configs/events.yaml) | 4 minutes, 139 touches, 26 passes, 6 shots, 1 goals | 86.0 | 66.2 | 74.8 | 96.7 | **87.8** | 79.2 | 73.1 | 100.0 | 88.9 | 75.0 | 79.0 | 100.0 | 33.3 | 100.0 | 100.0 | 4.5 | matched within 0.5 s (touches), 0.7 s (passes, shots); the labels started from the stage's own touches, which favours it a little; the same 2 times |

### 2026-11-11: the captain's checked minutes, each left out in turn

| Date | Model | Touch player right % | To a teammate: right % | To a teammate: found % | Notes |
|---|---|--:|--:|--:|---|
| 2026-12-29 | passes and passers learned (logistic regressions on the tracks, trained on 2026-11-11) | 86.5 | 68.8 | 61.1 | 37 named touches; the same 2 times |
| 2026-12-29 | events stage rules (configs/events.yaml), same minutes | 86.5 | **79.0** | **83.3** | 37 named touches; the same 2 times |

## Labeling helpers

How often the dots placed before the captain's review were right, checked against the captain's labels.

### 2026-12-07_ball-trial

| Date | Model | Dots | Right | Right % | Median error px | Left unsure | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-09 | detector's own ball dots, score at least 0.25 | 33 | 21 | 63.6 | – | – | right = within 12 px of the captain's label |
| 2026-12-09 | detector's own ball dots, score at least 0.5 (used) | 24 | 19 | 79.2 | – | – | right = within 12 px of the captain's label |
| 2026-12-09 | dots placed by eye (Claude) | 25 | 22 | **88.0** | 2.9 | 11 | right = within 12 px of the captain's label; 1 dot further off, 2 where no ball was labeled |

### 2026-12-09_ball-near

| Date | Model | Dots | Right | Right % | Median error px | Left unsure | Notes |
|---|---|--:|--:|--:|--:|--:|---|
| 2026-12-10 | dots placed by eye (Claude) | 90 | 88 | 97.8 | **0.0** | 9 | right = within 12 px of the captain's label; 2 further off, 0 where no ball was labeled |
| 2026-12-10 | detector's own ball dots, score at least 0.5 (used) | 35 | 29 | 82.9 | 3.0 | – | right = within 12 px of the captain's label; 6 further off, 0 where no ball was labeled |
| 2026-12-10 | ball path's own sightings | 660 | 657 | 99.6 | **0.0** | – | right = within 12 px of the captain's label; 3 further off, 0 where no ball was labeled |
| 2026-12-10 | no-ball answers by eye (Claude) | 141 | 141 | **100.0** | – | – | answers, not dots: right = the captain also left the frame without a ball |
