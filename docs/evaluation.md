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
| M2 | Boxes on 1 frame every 10 s (about 265 frames for 44 min), same rules as [labeling.md](labeling.md) | Detection mAP per class and **ball recall** |
| M3 | Pitch keypoints on about 50 of those frames | Homography reprojection error (m) |
| M2–M4 | Tracks: who is who, on short clips | Tracking IDF1 / HOTA |
| M4 | Identity of every player in those frames | Identity accuracy |
| M5–M6 | Every touch, pass (✓/✗), shot, duel (outcome) and goal, with its time | Event precision and recall within a time tolerance, plus per-player count error on each priority stat |

How detections are matched to labels (IoU for people, centre distance for the ball) is set in `ml/configs/detect.yaml` (`eval`) and shared by the detector comparison and `saha eval`.

The frame interval and counts above are a starting plan, not measurements. The CVAT trial measured about 40–50 s a frame for boxes, so the M2 boxes for one golden match are roughly 3–4 hours of labeling, which can be spread over several sessions.

## Rules

- Never sample training frames from a golden match. Never tune a threshold while looking at one.
- `saha eval --match <id>` (from M2) writes a markdown report. Keep every report, and re-run it after every model or rule change.
- If a golden match gets used by mistake, say so, retire it from the golden set, and pick a new one. Don't quietly keep using it.
