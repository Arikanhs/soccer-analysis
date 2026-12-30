# Finding the ball: where it stands (2026-12-13)

A snapshot, to keep the per-clip-type numbers and the comparison with published work in one place. The running record of every result is [metrics.md](metrics.md), written by `saha progress`.

**What was measured:** the 14 held-out ball clips (5 crowded, 5 fast, 4 open; 1,260 frames, the ball labeled in 998), never trained on. Reports: `data/reports/ball/eval_2026-12-12T204525Z.json` (v2), `eval_2026-12-14T033824Z.json` (v3). The held-out set has no near-camera clips, so near balls have no row of their own.

- **Recall:** of the balls the captain labeled, the share where the method put its dot within 12 px (of the 1080p video) of the label.
- **Precision:** of the dots the method placed, the share on the ball. A dot is wrong if it's on something else, in a frame with no visible ball, or more than 12 px from the label.
- **F1:** both in one number (their harmonic mean).

## Results by clip type

### Balls in the air: v4 (`wasb-1024/2026-12-29_v4`, 2026-12-29), not kept

The captain saw the ball model miss balls in the air, and no clip kind aimed at them. `air` clips are moments where the positions stage saw the ball high (placed 3+ m past the boards or over the horizon), then lost it. 15 were picked to train on and 6 held out, all corrected by the captain. The 6 held-out clips were pre-filled with v2's dots and short gaps filled, so the path, the detector and v2 may score a little high on them, as on the earlier pre-filled sets. 5 training clips were never saved in CVAT and are left out, leaving 10: 7 to train on and 3 for validation.

- **Training:** v3 continued at epoch 21 of its schedule with the air clips (`--start-from`; 83 training clips, 17 for validation, 14 of them v3's), 10 epochs, 192.5 min in Colab. The captain chose this over an 11 h retrain.
- **Validation:** no epoch beat v3's 81.3 F1 (epochs 21–30: 79.5–81.0), so the run's `best.pt` is v3's weights byte for byte. 3 air clips in 17 can't show what the new clips taught. So before any held-out result, the last epoch was taken as v4 (`saha ball last-epoch`, `wasb-1024/2026-12-29_v4-last`; validation F1 81.0 at threshold 0.4).
- **Held out:** all 32 clips (2,081 balls labeled, 363 of them in the 6 air clips). v3's rows come from the baseline run on the same clips and labels (`eval_2026-12-29T225016Z.json`), v4's from `eval_2026-12-30T042307Z.json`. Balls found per clip kind:

| Method | Air (363) | Crowded (681) | Fast (541) | Open (496) | Wrong dots | Recall % | Precision % | F1 % |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| Detector alone | 154 | 424 | 320 | 446 | 68 | 64.6 | 95.2 | 77.0 |
| v3 alone | 197 | 544 | 340 | 434 | 115 | 72.8 | 92.9 | 81.7 |
| v4 alone | 202 | 551 | 353 | 437 | 110 | 74.2 | 93.3 | 82.7 |
| Path + v3's dots | 235 | 607 | 410 | 471 | 191 | 82.8 | 90.0 | 86.3 |
| Path + v4's dots | 233 | 608 | 411 | 471 | 202 | 82.8 | 89.5 | 86.0 |

- **Verdict: kept off.** Alone, v4 finds 28 more balls (5 in the air, 13 fast) with 5 fewer wrong dots. With the path, which the pipeline uses, the gain is gone: the same 1,723 balls found, 11 more wrong dots, 2 fewer in the air. `track.yaml` stays on v3 and the matches aren't rerun.
- **Why, likely:** 7 air clips are 8% of the training clips, seen for 10 epochs at the schedule's low learning rates. Balls in the air stay the weak kind: the path with v3's dots finds 64.7% of them, against 75.8% of fast balls and 95.0% in open play.
- **To retry with:** the 5 unsaved clips checked, more air clips, and air clips weighted up in training. That's another Colab run of about 3½ h going on from v3, or 11 h from scratch.

### wasb-1024 v3 (`wasb-1024/2026-12-13_v3`)

v2's recipe, trained on 20 more clips: 15 `foot` clips (moments where v2 put its dot on a player's feet while the detector saw the ball elsewhere) and 9 from the yellow-ball match `2026-12-09`. 76 training clips from 4 matches; best epoch 25 of 30.

| Clip type | Clips | Balls labeled | Found | Missed | Dots placed | Wrong dots | Recall % | Precision % | F1 % |
| --------- | ----- | ------------- | ----- | ------ | ----------- | ---------- | -------- | ----------- | ---- |
| Crowded   | 5     | 415           | 350   | 65     | 366         | 16         | 84.3     | 95.6        | 89.6 |
| Fast      | 5     | 326           | 187   | 139    | 214         | 27         | 57.4     | 87.4        | 69.3 |
| Open      | 4     | 257           | 218   | 39     | 221         | 3          | 84.8     | 98.6        | 91.2 |
| **All**   | 14    | 998           | 755   | 243    | 801         | 46         | 75.6     | 94.3        | 83.9 |

**The foot clips worked.** Sorted by a scratch script (its count of wrong dots differs by one from the report's), v2 alone put 45 of its 56 wrong dots on a player's feet, 29 of them while the ball was visible elsewhere; v3 alone, 33 of 45, and 16 with the ball elsewhere. With the path: 24 on feet of 80 wrong for v2, 12 of 48 for v3. Fast balls didn't improve (recall 57.4 against 60.1; one clip swings it).

**Validation clips disagree with the held-out ones.** On v3's 14 validation clips (redrawn when the clips were added), the detector alone scored best (F1 82.1; v3 alone 80.9, the path with v3's dots 79.0, with its dots only continuing 79.7), the opposite of v2's validation clips (the path with v2's dots 93.5, v2 alone 84.5, the detector 80.4). Sets this small (14 clips, 2 to 7 of a kind) can't choose the path's settings reliably, so they stay as chosen on v2's.

### The yellow-ball test clips (`2026-12-12_ball-test`)

12 clips from `2026-12-09` (3 crowded, 6 fast, 3 open; 1,080 frames, the ball in 720), the first match with a yellow ball. v2 never saw a yellow ball; v3 trained on 12 other clips from that match, at least 6 s away. Report: `eval_2026-12-14T041150Z.json`. Recall % / precision % (F1 %):

| Method                        | Crowded            | Fast               | Open                | All                |
| ----------------------------- | ------------------ | ------------------ | ------------------- | ------------------ |
| Ball path (the pipeline today) | 87.2 / 99.6 (93.0) | 79.1 / 66.4 (72.2) | 98.3 / 100.0 (99.2) | 88.5 / 88.0 (88.2) |
| Detector alone                | 81.6 / 100.0 (89.9) | 76.7 / 82.1 (79.3) | 88.3 / 98.1 (93.0) | 82.4 / 93.7 (87.7) |
| wasb-1024 v2 alone            | 65.4 / 85.3 (74.0) | 46.1 / 54.4 (49.9) | 80.8 / 91.5 (85.8)  | 64.7 / 78.1 (70.8) |
| Ball path + v2's dots         | 87.6 / 95.1 (91.2) | 63.3 / 52.1 (57.1) | 97.9 / 95.5 (96.7)  | 83.8 / 80.3 (82.0) |
| **wasb-1024 v3 alone**        | 72.9 / 96.0 (82.9) | 71.2 / 81.8 (76.1) | 90.4 / 95.2 (92.7)  | 78.2 / 91.4 (84.3) |
| **Ball path + v3's dots**     | 85.0 / 97.4 (90.8) | 84.7 / 66.2 (74.3) | 99.2 / 98.3 (98.8)  | 89.6 / 86.2 (87.9) |

- **Training on the yellow ball worked:** the model alone went from 70.8 to 84.3.
- **The path and the detector score high here:** the clips were labeled from the detector's path (the captain's choice), and two of them needed no change. So the path's 88.2 against v3's 84.3 doesn't show the path is better on these clips; the models get no such help.
- **Fast clips are where the path places wrong dots:** 86 of its 87 wrong dots, and 93 of the path + v3's 103. Most are filled frames the captain removed.

**All 26 held-out clips together** (the 14 above and these 12; 1,718 balls): the path with v3's dots 85.9 (recall 81.8, precision 90.3), v3 alone 84.1 (76.7, 93.0), the path alone 82.3, the detector alone 80.1, v2 alone 77.4, the path with v2's dots 81.9.

### A fix in joining ball tracks (2026-12-23)

The captain saw the golden minimap lose the ball for 3 s at 2:17–2:20 while it rolled across the pitch in plain sight; the detector (0.8–0.9) and v3 (0.87–0.98) both had it. At the kick that ended the roll, the old ball track picked up 5 more sightings after the new track started, and the path only joined tracks that don't overlap in time: it kept the longer one and dropped the roll whole. That happened 18–33 times a match (1–2.5% of the path's ball frames). Now a track that runs on past the start of the next one is cut there, if the ball could get from where it is then to where the next starts (the same rule as any join; no new setting).

On all 26 held-out clips (1,718 balls; nothing chosen on them): the path with v3's dots 85.9 → **88.1** (recall 81.8 → 86.6, precision 90.3 → 89.6), the path alone 82.3 → **84.3** (76.3 → 80.2, 89.4 → 88.8). Fast balls gain most: recall with v3's dots 67.3 → 75.8 (alone 57.9 → 67.5); crowded 83.9 → 89.1. On golden's labeled frames, the match ball: 90.0 → 93.0 with v3's dots (recall 91.3 → 95.9, precision 88.7 → 90.2), 90.1 → 93.0 with the detector alone.

### wasb-1024 v2 (`wasb-1024/2026-12-12_v2`)

| Clip type | Clips | Balls labeled | Found | Missed | Dots placed | Wrong dots | Recall % | Precision % | F1 % |
| --------- | ----- | ------------- | ----- | ------ | ----------- | ---------- | -------- | ----------- | ---- |
| Crowded   | 5     | 415           | 319   | 96     | 330         | 11         | 76.9     | 96.7        | 85.6 |
| Fast      | 5     | 326           | 196   | 130    | 221         | 25         | 60.1     | 88.7        | 71.7 |
| Open      | 4     | 257           | 222   | 35     | 241         | 19         | 86.4     | 92.1        | 89.2 |
| **All**   | 14    | 998           | 737   | 261    | 792         | 55         | 73.9     | 93.1        | 82.3 |

### Every method: recall % / precision % (F1 %)

| Method                                     | Crowded            | Fast               | Open               | All                |
| ------------------------------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| Ball path (the pipeline today)             | 73.5 / 93.3 (82.2) | 43.9 / 79.9 (56.6) | 87.9 / 95.4 (91.5) | 67.5 / 90.7 (77.4) |
| Detector alone                             | 49.9 / 95.0 (65.4) | 47.5 / 93.9 (63.1) | 91.4 / 99.6 (95.3) | 59.8 / 96.5 (73.8) |
| wasb-1024 v1c alone                        | 74.0 / 93.6 (82.6) | 55.2 / 81.8 (65.9) | 84.8 / 93.2 (88.8) | 70.6 / 90.1 (79.2) |
| Ball path + v1c's dots                     | 77.6 / 93.6 (84.9) | 60.7 / 72.3 (66.0) | 87.9 / 95.4 (91.5) | 74.8 / 87.2 (80.5) |
| **wasb-1024 v2 alone**                     | 76.9 / 96.7 (85.6) | 60.1 / 88.7 (71.7) | 86.4 / 92.1 (89.2) | 73.9 / 93.1 (82.3) |
| Ball path + v2's dots (only continuing)    | 78.3 / 95.3 (86.0) | 44.8 / 72.3 (55.3) | 90.3 / 92.8 (91.5) | 70.4 / 88.6 (78.5) |
| Ball path + v2's dots (new rules, below)   | 82.4 / 99.1 (90.0) | 50.9 / 72.8 (59.9) | 92.6 / 94.1 (93.3) | 74.8 / 90.3 (81.8) |
| **wasb-1024 v3 alone**                     | 84.3 / 95.6 (89.6) | 57.4 / 87.4 (69.3) | 84.8 / 98.6 (91.2) | 75.6 / 94.3 (83.9) |
| **Ball path + v3's dots (new rules)**      | 83.1 / 98.6 (90.2) | 55.8 / 85.0 (67.4) | 91.0 / 95.5 (93.2) | 76.2 / 94.1 (84.2) |

The ball path is the detector's ball sightings linked into tracks (`track/ball.py`); "+ dots" is that step with a ball model's dots as candidates too, which may only continue the detector's tracks (`ball.model_starts_tracks: false`, chosen on v2's validation clips: F1 91.5 against 89.2 when they may start tracks). In one fast clip that rule drops 46 right dots in a row, which is most of the fast-clip gap between v2 alone and the path with its dots.

**New rules** (2026-12-12, report `eval_2026-12-13T032822Z.json`): a model's dots of at least 0.5 may start tracks (`ball.model_start_score`), and with a model's dots gaps are filled only inside one track (`ball.model_fill_between_tracks: false`). Chosen on v2's validation clips (F1 93.5, against 91.9 with its dots only continuing and 91.5 before), then scored once on these. It beats v2 alone on crowded and open play but still trails it on fast balls: tracks in the path may not overlap in time, so a model track that overlaps a detector track by a few frames is dropped (two of the five fast clips). Cutting a track where the next one starts scored lower on validation (92.9, in a scratch script), so it was left out.

## Is it good enough?

**Against published results: close when the ball is on the ground, well behind on fast balls.**

| Work                                   | Sport and footage                                                                             | F1 %                          |
| -------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------- |
| WASB (Tarashima et al., BMVC 2023)     | Soccer: one professional match, fixed cameras, 1080p 25 fps; trained on 4 clips of that match | 88.3 (hit within 4 px)        |
| WASB                                   | Tennis / badminton / volleyball / basketball                                                  | 94.0 / 91.6 / 86.5 / 80.6     |
| TrackNetV3 (MMAsia 2023)               | Badminton shuttlecock, broadcast                                                              | 98.6 (precision 97.8, recall 99.3) |
| Ours, wasb-1024 v2                     | Amateur indoor 6v6, auto-panning camera, 3 matches, 56 training clips (about 5,000 frames)    | 82.3 (crowded 85.6, open 89.2, fast 71.7; hit within 12 px) |
| **Ours, wasb-1024 v3**                 | The same, 4 matches (one with a yellow ball), 76 training clips (about 6,800 frames)          | 83.9 (crowded 89.6, open 91.2, fast 69.3; hit within 12 px); with the path 84.2 |

The comparison is rough. Their soccer test is easier: fixed cameras, the same match in training and test, more than twice our training frames. Their hit radius is stricter (4 px against our 12; our found dots average 1.7 px from the label, so most would count at 4 px too, but that hasn't been measured). On crowded and open play we're in the range published systems reach on easier footage. On fast balls (F1 69 to 72) there is clear room: published numbers for soccer and racket sports run from 88 to 99 overall.

**Against what the stats need: a proxy, not the answer.** Touches and possession need the ball near feet, mostly crowded and open play, where v3 and the path with its dots find 83 to 91% of the balls with 95 to 99% precision. Passes and shots need the kick and the arrival more than every frame in flight: the path fills gaps up to 0.5 s. A wrong dot is worse than a missed one, since it can turn into a touch or a pass that never happened. Whether the ball is good enough is only settled by event accuracy on the golden match: touches from M5, passes and shots from M6.

**Verdict:** not yet good enough on fast balls, and the pipeline doesn't use the model yet. With v3 the path and the model are level overall (84.2 against 83.9): the path helps in open play and loses on fast balls.

## What could improve it, in order

1. **A smarter ball path** (no labeling, no GPU). Partly done (2026-12-12): confident model dots start tracks, gaps filled inside a track (above); fast balls still trail v2 alone. Keep several candidates per frame from both the detector and the model, and choose the best path through them over a window, by dynamic programming or a graph, instead of committing frame by frame; let a long, confident run of model dots start a track. Established in the literature: global optimization over ball candidates (Maksai et al., CVPR 2016), path optimization over candidate trajectories (the three-level scheme patent), beam search over a ball's motion modes (Vorobev et al., 2025). TrackNetV3's rectification module is a learned version (a second network that repairs the trajectory). Aim: the combined path beats both v2 alone on fast clips and the path in open play. Choose its settings on validation clips; judge it on the held-out ones.
2. **A bigger held-out set, labeled from scratch.** Not an improvement in itself, but every choice above needs it: there are 5 fast held-out clips, and one clip swings the result.
3. **Pseudo-labels from unlabeled video** (semi-supervised training; Vandeghen et al., CVPRW 2022). About 66 labeled clips (3.3 minutes) against 2 h 20 min of video in the three training matches, almost all unlabeled. Run the model and path over the training matches, keep only confident, consistent tracks, and train on them, weighted by confidence. About 2 h a match on the Mac (an estimate), plus a Colab run. The risk is learning its own mistakes; the held-out clips show whether it helped.
4. **Hard negatives.** Partly done (2026-12-13): 15 `foot` clips, in v3 (above). Clips where the model's dots are wrong (shoes, spectators, the clock), pre-filled for a quick review. Shoes are also WASB's own failure case in soccer. Raises precision more than recall.
5. **Score every frame three times** (WASB's "Step=1": each frame is read in all three positions of the 3-frame window and the results pooled). In the paper this raised soccer AP from 83.6 to 86.2, at about 2.4 times the compute. No training; it can be tried in `saha ball eval` first.
6. **Training tricks for occlusion and blur.** TOTNet (2025) pastes occluders over the ball while training, weights the loss by visibility and reads more frames; on occluded table-tennis balls it reports the position error (RMSE) falling from 37.3 to 7.2 against WASB. BlurBall (2025) labels a blurred ball at the centre of its streak, which is already our rule (labeling.md). More input frames need a change to the network.
7. **Motion cues** (TrackNetV4: frame differences as attention). Our camera pans, so differences light up the whole picture; it would need the frames aligned first. Lowest priority.

More labeled `fast` clips still help: 10 of them took fast-clip recall from 55.2 to 60.1. But items 1 and 3 add more for less of the captain's time.

## Sources

- Tarashima et al., [Widely Applicable Strong Baseline for Sports Ball Detection and Tracking](https://arxiv.org/abs/2311.05237), BMVC 2023 ([code](https://github.com/nttcom/WASB-SBDT)): Table 1 (datasets), Table 2 (results, τ = 4 px), §3.3 (online tracking), §5.5 and Appendix B (limitations, failure cases).
- [TrackNetV3: enhancing shuttlecock tracking with augmentations and trajectory rectification](https://people.cs.nycu.edu.tw/~yushuen/data/TrackNetV3.pdf), ACM MMAsia 2023 ([code](https://github.imc.re/qaz812345/TrackNetV3)).
- Raj, Wang and Gedeon, [TrackNetV4: motion attention maps](https://arxiv.org/abs/2409.14543v1), ICASSP 2025.
- [TOTNet: occlusion-aware temporal tracking](https://arxiv.org/html/2508.09650v1), 2025.
- Gossard et al., [BlurBall: joint ball and motion blur estimation](https://arxiv.org/html/2509.18387v2), 2025.
- Vandeghen, Cioppa and Van Droogenbroeck, [Semi-supervised training to improve player and ball detection in soccer](https://arxiv.org/abs/2204.06859), CVPRW 2022 ([code](https://github.com/rvandeghen/SST)).
- Maksai et al., [What players do with the ball: a physically constrained interaction modeling](https://openaccess.thecvf.com/content_cvpr_2016/papers/Maksai_What_Players_Do_CVPR_2016_paper.pdf), CVPR 2016.
- [Three-level scheme for efficient ball tracking](https://patents.google.com/patent/US8184855), US patent 8,184,855.
- Vorobev et al., [Real-time localization of a soccer ball from a single camera](https://arxiv.org/abs/2506.07981v1), 2025.
- [A comprehensive review of ball detection techniques in sports](https://peerj.com/articles/cs-3079), PeerJ Computer Science, 2025.
