# 0008. People tracker: BoT-SORT with camera-motion compensation

- Status: Accepted
- Date: 2026-12-14

## Context

The camera turns to follow the ball. When it pans, every box on screen slides sideways at once, even a player standing still. The M2 tracker (ByteTrack, from the `trackers` package) predicts each player's next box from their movement on screen. During a pan that prediction stays behind, stops overlapping the player's new box, and the track ends. When the player is detected again they get a new number.

The captain saw this in the review videos (2026-12-14): numbers change when the camera turns. Measured on 2026-12-09 minutes 0–14, ByteTrack started 0.63 new tracks a second with the camera still and 2.45 in fast pans (the picture moving over 15 video pixels a frame, 3% of the time).

Two different breaks need two different fixes:

- **A player who stays in view through a pan.** Camera-motion compensation fixes this: tell the tracker how the camera moved.
- **A player who leaves the frame and comes back.** No tracker can bridge that, because nobody knows where the player went. That needs re-identification by look and shirt number (Phase M4).

## Decision

**Track people with BoT-SORT and camera-motion compensation**, both from the `trackers` package (already a dependency, Apache-2.0).

- **The camera's movement is measured once per match** (`ml/saha_ml/track/camera.py`), on the 360p proxy, which has the same frames and times as the video. The package's estimator follows corners from frame to frame and fits one movement with a robust fit, which ignores things that move on their own, such as players. That gives one 2×3 transform per frame, in video pixels. It is saved in `data/matches/<id>/camera/` and takes about 5 ms a frame on the Mac (7–8 minutes a match when the Mac isn't busy).
- **Before matching, BoT-SORT moves each track's predicted box by that movement.** The tracker gets the measured transform for each frame (its `cmc_transform`), composed over skipped frames.
- **The matching rule is ByteTrack's own**, so compensation is the only change: an overlap (IoU) of at least 0.1 in all three of BoT-SORT's matching steps. The first step weighs it by the detection's score. BoT-SORT's own defaults (0.2, 0.5 and 0.3) gave more tracks than ByteTrack on the same excerpt (996 against 806).
- **ByteTrack stays selectable** (`track.tracker: bytetrack` in `track.yaml`).

### Measured

On the 2026-12-09 excerpt above (a training match), only the tracker changes:

| Tracker | Tracks | Mean length | New tracks a second, still / slow / pan / fast pan |
|---|--:|--:|---|
| ByteTrack (M2 baseline) | 806 | 9.0 s | 0.63 / 0.84 / 1.59 / 2.45 |
| BoT-SORT, same matching rule, no compensation | 774 | 8.9 s | 0.59 / 0.74 / 1.49 / 3.10 |
| BoT-SORT with compensation | 603 | 11.4 s | 0.57 / 0.64 / 1.05 / 1.38 |

The camera-speed bins are each second's mean movement, in video pixels a frame: still below 2, slow 2–6, pan 6–15, fast pan 15 and over.

Over whole matches (`saha run-match <id> --stage track`, ByteTrack run again for a like-for-like baseline; both in docs/metrics.md):

| Match | Tracks | Median track | New tracks a second, camera still | New tracks a second, fast pan |
|---|---|---|---|---|
| 2026-11-11 | 3,157 → 1,969 (−38%) | 4.0 → 7.3 s | 0.54 → 0.38 | 3.94 → 1.83 |
| 2026-11-26 | 2,034 → 1,369 (−33%) | 6.3 → 10.6 s | 0.53 → 0.39 | 3.41 → 1.93 |
| 2026-12-02 | 1,988 → 1,403 (−29%) | 6.7 → 9.5 s | 0.50 → 0.36 | 2.56 → 1.78 |
| 2026-12-09 | 2,372 → 1,823 (−23%) | 5.2 → 6.0 s | 0.50 → 0.45 | 2.81 → 1.69 |
| 2026-10-21 (golden: looked at, never tuned on) | 2,349 → 1,768 (−25%) | 6.2 → 7.9 s | 0.54 → 0.39 | 1.94 → 1.66 |

The ByteTrack runs reproduced the earlier track counts exactly. Their camera-speed figures are from this run's log: the history keeps a match's latest `track.json`, which was the BoT-SORT run's.

On the golden match's 287 labeled frames (`saha eval`, looked at only), the boxes the track stage keeps went from 2,503 to 2,391 against 2,328 labeled people: 12 fewer right (recall 97.9 → 97.3) and 100 fewer wrong (precision 91.0 → 94.8). Most wrong boxes are people outside the boards. That fits people per frame (median) falling by one on two matches (9 → 8). The ball path doesn't use the people tracker, so it is the same.

## Consequences

- **Fewer, longer tracks** for M4 to join into players: more frames to read a shirt number from and to learn a player's look, and less for the captain to review.
- **Swaps can't be measured yet.** Identity labels come in M4, and then IDF1 will tell whether the longer tracks also hold the right person. Compensation makes predictions more accurate, so it shouldn't add swaps, but that is reasoning, not a measurement.
- **A track still ends when a player leaves the frame or is hidden for over a second** (`lost_buffer_s`). That is re-identification's job (M4).
- **The movement is a 2D approximation:** the corners it follows are mostly on the walls and boards. M3's pitch registration will give the camera's view of the pitch in every frame, and tracking on the pitch itself could then replace it.
- **Revisit** if M4's identity labels show more swaps with BoT-SORT than with ByteTrack, or when M3 gives pitch positions for every frame.
