# Project facts

The facts the build relies on: the brief's Section 3 answers, plus what has been confirmed since. When an answer changes, update the row and its date.

## Confirmed

| Topic | Fact | Source |
|---|---|---|
| Format | 6v6: 5 outfield players + 1 goalkeeper. The number changes during a match: a team 3 goals behind brings on one extra player (never two), and a blue card sends a player off for 2 minutes, leaving the team a player down. So everyone on the turf inside the boards is tracked, and nothing assumes 6: at most 7 per team (the brief's cap of 6 no longer holds) | Brief §3; captain, 2026-12-14 |
| Match length | 2 × 22-minute halves. Rate stats are per 44 minutes | Brief §3 |
| Restarts | Kick-ins, no throw-ins. A kick-in pass counts as a pass | Brief §3 |
| Boards and net | The ball is in play off the boards (`ball_off_wall_in_play: true`), so a pass off the boards is a pass (`via_wall`). The ball touching the net, above the boards or behind a goal, is out: the other team restarts with a kick from where it touched the net | Captain, 2026-12-13 |
| Corners and goal kicks | The ball into the net behind a goal line, between the goal and the corner point (where the rounded corner starts): a corner if the goalkeeper or a defender touched it last; the goalkeeper's ball (`goal_kick`) if an attacker did. Past the corner point it's a kick-in from where it went out. Corners matter little for stats. The fixtures don't model corners | Captain, 2026-12-13 |
| Offside | None | Captain, 2026-12-03 |
| Substitutions | Rolling | Captain, 2026-12-14 |
| Penalties | A playoff game that ends in a tie goes to penalties (no extra time). Not tracked in the app for now | Captain, 2026-12-14 |
| Venue | Almost always the same venue and camera spot. US-style indoor arena: artificial turf, dasher boards (plexiglass on one side), netting above | Brief §3 |
| Shirts | Numbered. A few players wear a different T-shirt of the same colour | Brief §3 |
| Roster | Fixed, about 10–20 people. Opponents change every game; for them "Opponent #7 in this match" is enough | Brief §2 |
| Camera | Auto-follows the ball and sometimes loses it (brief): a phone on an auto-tracking gimbal (the logo bottom right). In the footage: low at the near-side boards, level with the halfway line, wide-angle, pans left and right. It keeps most of the pitch in view, even when it has lost the ball. **It zooms in and out by itself** as it follows the ball | Brief §2–3; footage of 3 matches, 2026-12-03; zoom: captain, 2026-12-14 |
| Camera model | A phone on an auto-tracking mount, probably an XbotGo Falcon (its logo is in the corner of every video; the mount model is to confirm) | Footage; captain, 2026-12-03 |
| Footage | 10+ matches on YouTube, **one video per match** | Brief §3; captain, 2026-12-03 |
| Latest match video | 2026-12-02 quarter-final, id `yTW5cxUMdMc`: public, embeddable, 1920×1080, 30 fps, 45:29 long | yt-dlp metadata, 2026-12-03 |
| Videos | One continuous recording per match, with a wall clock burned in (bottom left). Halftime is inside the video; there are no edits. A recording can end early when the phone's battery runs out (the 2026-10-28 video is 26½ minutes). At halftime the person recording may take the phone off the mount and put it back to adjust it. The coverage pass flags those seconds as cut or off-pitch; that's expected and can be ignored | Footage of 3 matches; captain, 2026-12-03 |
| Video quality | YouTube's best is H.264 1080p at 30 fps, about 3 Mbps. Its HLS and DASH copies are bit-identical, and ingest copies it without re-encoding | yt-dlp formats and a frame comparison, 2026-12-03 |
| Original camera files | Not accessible for now, so we ingest from YouTube | Captain, 2026-12-03 |
| Ingested so far | `2026-12-02` (45:29), `2026-11-26` (43:22; folder named after the upload date, as the title has no date) and `2026-11-11` (51:04) for training; `2026-10-21` (47:47) as the golden match. All public and embeddable | `saha ingest`, 2026-12-03 |
| Pitches | Same building, two pitches, and we play on both. `2026-12-02` and `2026-11-26` are on the one with the flags (flags, blue-trimmed boards). `2026-11-11` is on the other (red-trimmed boards, no flags), and at halftime (about 25 minutes in) the phone was taken off the mount and put back. `2026-10-21` is on the other one too. `2026-12-09` is on the one with the flags (footage, 2026-12-14). Both are the same size, so one pitch config covers both unless their markings differ | Footage; captain, 2026-12-03 and 2026-12-11 |
| Second camera, GPS | None. Distance comes from the ball-following camera only | Brief §3 |
| Compute | MacBook Pro (Apple Silicon) for development; Google Colab subscription for GPU work | Brief §3 |
| Detection speed | The fine-tuned RF-DETR Large at 1280 px on every frame: 203–208 ms a frame on the Mac's GPU (MPS), so the 45½-minute `2026-12-02` took 4.4 hours; 272–275 ms a frame in a 2-minute Colab test (GPU model not recorded). Tracking then takes minutes, the full review video 6 minutes. `2026-11-11` (51 minutes): 213–217 ms a frame, 5.3 hours with tracking, and 7.5 minutes for the video. `2026-11-26` (43 minutes): 202–241 ms a frame (slower while other work shared the Mac), 4.6 hours in all, 6 minutes for the video. `2026-10-21` (48 minutes): 202–211 ms a frame, 4.9 hours with tracking | `saha run-match`, `saha render tracks`, 2026-12-06 to 2026-12-08 |
| Website | Shows stats only and embeds YouTube for moments. Hosts no video | Brief §3 |
| Commercial use | Not yet, so Ultralytics (AGPL-3.0) is acceptable for now (ADR 0002) | Brief §3 |
| Repository | Public on GitHub, no license yet (all rights reserved) | Captain, 2026-12-03 |
| Labeling tool | CVAT, self-hosted on the Mac (ADR 0005) | Captain, 2026-12-03 |
| Golden match | `2026-10-21`: never used for training or tuning (`ml/configs/golden.yaml`, `docs/evaluation.md`) | Captain, 2026-12-03 |
| Labeling speed | Round-1 boxes, trial of 24 frames: 215 boxes (about 9 a frame), 25 minutes of active time. The first frame took 8.5 minutes (learning the tool); after it, a median of 40 s a frame (mean 50 s) | CVAT event log, 2026-12-03 |
| Ball clip labeling speed | Trial of 8 three-second clips (90 frames each), active time per clip. From scratch: 14.9 minutes for the first (learning the tool), 5.9 for the second. Pre-filled from the ball path: 1.3 to 5.6 minutes, 20.8 minutes for all 6 (mean 3.5) | CVAT event log, 2026-12-08 |
| Ball model training speed | WASB's network at 512 px, from the authors' soccer weights, on the Mac's GPU (MPS): 2.2 and 3.7 minutes an epoch for 440 three-frame windows (5 trial clips), checking 1 clip each epoch. The main batch has about 8 times as many windows, so a 30-epoch run would take very roughly 9–14 hours here (an estimate, not measured): it goes to Colab | `saha ball train wasb-512 --epochs 2 --device mps`, 2026-12-08 |
| UI languages | English (default) and Turkish, under `/tr`. This changes the brief, which had Turkish as the default | Captain, 2026-12-03 |
| Team name | Given by the captain. Kept out of the public repo: the site reads it from `TEAM_NAME` in `.env` (ADR 0006). The fixtures say "Demo FC" | Captain, 2026-12-03 |

## Pitch dimensions: paced, and that's what we use

**Both pitches in the building are the same size** (captain, 2026-12-11, and again 2026-12-17: settled, one set of numbers for both). Stored in `ml/configs/pitch/home_arena.yaml` (`home_arena_v3`) with `measured: false`. The captain walked the distances heel to toe and counted foot-lengths (reported 2026-12-17), so `paced` values are a few % off:

| Dimension | Value | Source |
|---|---|---|
| Length (between the straight boards) | 56.16 m (about 184 ft) | Paced: halfway to each goal line, 90 + 90 foot-lengths |
| Width | 24.96 m (about 82 ft) | Paced: 80 foot-lengths along the halfway line |
| Goal width | 4.37 m | Paced: 14, inside of post to post |
| Crossbar height | 2.3 m (2.2–2.4 m) | Photo estimate |
| Centre circle radius | 4.52 m (4.37–4.68 m) | Paced: 14–15 from the centre spot |
| Penalty area | 7.49 m deep, 9.36 m wide | Paced: 24 and 30. Halfway to the box (66–67) and box corner to post (about 8) agree |
| Full-width line | 13.96 m from each goal line | Paced: 44.5–45, the middle of each half |
| Corners | Radius about 7.8 m | Rough: the end boards curve from about 8 past the post. Where the side boards start to curve isn't paced. Standard arenas and rinks of this size (180 × 80 to 200 × 85 ft) use 20–28 ft (6.1–8.5 m), 28 ft the usual; the footage puts it between about 6 and 9 m (docs/evaluation.md) |
| Yellow line inset | 0.5 m | Placeholder |

The paced counts agree with each other: the goal is centred (33 + 14 + 33 = 80) and the box is 8 wider than the goal on each side. They also fit the labeled keypoints (2026-12-17, 33 frames): a homography per frame misses by a median 2.5 px, against 7–12 px with the old figures. Along each axis the frames give the same proportions within their error. A camera with square pixels gives the same length-to-width ratio on the flags pitch (median 1.01×). Detector boxes on those frames make players a median 1.76 m tall on the flags pitch. With the venue's earlier figure of about 130 × 60 ft, they came out 1.33 m, so that figure was about 30% short.

Frames from the pitch without the flags fit a little worse: players come out 1.9–2.0 m, and the length-to-width check gives 0.91–0.96. The pitches are the same size, so that points at those labels (mostly an unchecked pre-fill) or the camera there, not at the pitch.

The camera fit (2026-12-22) on two whole matches from the pitch without the flags agrees with the paced proportions within 1.4% (golden `2026-10-21`) and 0.2% (`2026-11-11`), the width held (docs/evaluation.md). It also puts the far square's side 1.77 m and 1.96 m in from the far boards. The config's `boundary_inset_m` is still a 0.5 m placeholder: the camera fit estimates it itself and leaves the config alone.

**No taping for now** (captain, 2026-12-22): the paced counts are what we use, and meter-based stats stay labeled "estimated scale" (brief). Should the pitch ever be measured, once is enough, since both pitches are the same size: length and width inside the boards, centre circle radius, distance from each goal line to the full-width line in that half, penalty area shape and size, goal width and height, the yellow line's distance from the boards, and corner shape (where each rounded corner starts along the end and side boards: the corner points that separate corners from kick-ins). Every distance and speed scales with these: a pitch 10% bigger than configured reads 10% short. Counts (passes, shots, dribbles, tackles) don't depend on them.

## Open questions

Each is asked before the phase it blocks. Until then, the default applies and nothing pretends to know the answer.

| Question | Blocks | Until answered |
|---|---|---|
| Do the original camera files still exist? They are sharper than YouTube's copy | Nothing now (not accessible for now) | Ingest from YouTube |
| Are all match videos public or unlisted (embeddable)? | W2 (YouTube moments) | `saha ingest` checks each one; the four so far are public and embeddable |
| Kickoff time of each half in each video. The videos run 43–51 minutes and include halftime, so kickoffs can't be inferred from the length. The burned-in clock can help | M2 onward (match time to YouTube time); not needed for M1 | The fixture uses made-up offsets |
| Roster: usual positions. Names and shirt numbers are answered (M4: `data/roster.json`, never in git); numbers do change, since players wear other shirts and two of ours share one | W3 (real data) | The fixture uses invented names; positions unknown |
| M4 leftovers: a rostered player not found on golden (did they play?), a 7 on the keeper's green shirt?, `2026-11-26` kit 6 (white) ours? | Nothing now (identity accuracy is reported without them) | Listed in CLAUDE.md, "Needed from the captain" |
| Camera model: is it an XbotGo Falcon? | Nothing (nice to know) | |
