# 0009. Pitch registration: a fixed mounting and four numbers per frame

- Status: Accepted
- Date: 2026-12-23

## Context

M3 places every detection on the pitch in meters, frame by frame. The usual way is a free homography per frame from four or more pitch keypoints. Our footage makes that fragile:

- The phone sits on an auto-tracking gimbal at one spot (behind the near boards, at the halfway line). It turns and zooms by itself as it follows the ball (captain, 2026-12-14).
- Our pitch has few markings, and a zoomed-in frame often shows only two or three of them.
- The near boards hide a strip of turf along them, so lines meeting the near boards seem to end before the boards.

## Decision

**Model the camera, not each frame's homography.**

- **Per mounting:** the camera's position, its lens (two distortion terms) and the strip the near boards hide. These are solved once from the frames with the most keypoints. A remount (the phone put back, e.g. at halftime) needs two windows in a row that agree on a new spot.
- **Per frame:** pan, tilt, roll and zoom only. Two keypoints fix a frame, where a free homography needs four.
- **Keypoints:** our own 23-point schema (`configs/pitch/home_arena.yaml`), with a heatmap model (`kp-r50-1280`, ResNet-50 from torchvision; no new library). It runs on every 3rd frame.
- **Between keypoint frames,** and where too few show, the camera movement measured for tracking (ADR 0008, which includes the scale) carries the camera. A smoother joins the two. Frames carried for about 1 s or more are flagged as low confidence.
- **Settings are chosen on training matches;** the golden match is fitted and scored once.

## Consequences

Measured (docs/evaluation.md):

- **Golden match, 426 labeled keypoints in 48 frames:** position error median 0.18 m (p90 0.61), reprojection 3.3 px; 0.3% of frames flagged. Training matches: 0–0.6% flagged, except `2026-12-09` (the camera often lost the ball) at 6.4%.
- **The footage checks the pacing:** with the width held, every paced proportion agrees within 1.4%.
- **One mounting per match** on all five; the camera is 2.7–3.1 m up.

What this means:

- **Any pixel on the turf has a place.** The positions stage builds on it: the on-turf filter (people kept on the turf: precision 94.8 → 97.1 on golden), smoothing and visibility.
- **A carried camera drifts:** about 0.45 m median after 0.5–1 s, 1 m after 3 s. Long stretches without keypoints (the camera off the pitch, looking for the ball) are flagged, not trusted.
- **A ball in the air can't be placed from one camera:** the direction is known, the distance isn't (tried three ways, docs/evaluation.md). The minimap shows its line of sight.
- **The paced dimensions** (no taping, captain 2026-12-22) set the scale, so meter-based stats stay "estimated scale".
- **Revisit** if the gimbal or the spot changes (a camera that moves along the boards breaks "one position per mounting"), or if a second camera is added.
