# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**Phase M5 open (2026-12-27), branch `phase-m5`:** touches and possession, with passes, shots and heatmaps brought forward from M6 (captain, 2026-12-27). Phase 0, M1, W1, M2, M3 and M4 are merged into `main` (M4 in PR #7).

- **Goal** (brief §10): touch rules and possession chains (wall rebounds, kick-ins), thresholds in YAML, unit tests on made-up plays; scored against golden's touches; published so real touch maps and heatmaps show on the website.
- **Done when:** a real player's touch map shows up on their profile (done 2026-12-27, local site; taken off the site 2026-12-28, see below), and touch precision/recall is reported. **Touches put aside for now** (captain, 2026-12-27: checking every touch is too slow): passes first, checked and scored on their own.
- **Where it stands** (2026-12-27):
  - **Events:** the events stage runs on all five matches (`--stage events`, about 40 s each; docs/evaluation.md "Touches, passes and shots").
  - **Development minutes** (`2026-11-11`, four minutes): Claude's first pass from still frames, then the captain's check (2026-12-27, all four done). Gentle dribble touches count; a stopped-play rule was tried and turned off (captain: hard to trust). On the captain's labels: touches right 86.8%, found 66.2%; team right 96.7%, player right 81.6% (38; mostly naming errors on the right player); passes right 65.7%, found 92.0%, outcome right 88.9%; shots found 2 of 6 (3 missed were in the air); the goal found. The labels gained a goal kind (`G` on the page).
  - **Passes** (2026-12-27, the captain's idea): the ball reaching a teammate, kicked away (3+ m at 3+ m/s); to the other team it's a lost ball, not a pass (7 of 9 "intercepted passes" were dribbles or duels lost). On `2026-11-11`: passes right 65.7% → 87.5%, found 92.0% → 84.0%; to a teammate right 78.9%, found 83.3%. **Golden** (the captain's pass check, 2026-12-27): to a teammate right 75.0%, found 93.8% (15 of 16), where it went right 100% (15); all passes found 55.6% (the other 12: 7 lost balls, by design, 4 where it went can't be seen, 1 missed). Stats give pass attempts as unavailable. `saha review passes <match>` checks passes alone (`labels/passes.json`).
  - **Passes toward 90%** (the captain's goal, 2026-12-28; docs/evaluation.md from "The development minutes re-checked"):
    - `2026-11-11` re-checked by the captain (2026-12-28): to a teammate right 75.0%, found 78.9%; no rule change helped, and most misses are keepers' throws and roll-outs.
    - **A keeper's release** (`keeper_release` in `events.yaml`, **off**): the ball leaving a keeper's hands in the picture counts as their touch. On `2026-11-11` found 78.9% → 84.2%, right 75.0% → 76.2%; about 11 more passes a match. Golden not scored with it; kept or dropped on `2026-11-26`'s check.
    - **`2026-11-26`'s pass check is ready:** `saha review passes 2026-11-26`, pre-filled with Claude's first pass (30 rows, 6 marked unsure, 6 added by Claude), waiting for the captain.
    - **The ball model on every match** (2026-12-28/29): `--stage track --ball-only` rebuilds the ball path and keeps the people's tracks (so the names), then positions, events, stats and publish. `2026-11-26`: ball's place known 68% → 72%, passes to a teammate 187 → 196; `2026-11-11`: 71% → 74%, 208 → 220 (its checked minutes already had the dots: unchanged). `2026-12-02`: 57% → 64%, 161 → 178; `2026-12-09`: 52% → 53%, 126 → 129 (its first 14 minutes already had the dots).
  - **Stats:** the stats stage (`--stage stats`, docs/evaluation.md "Per-player and team numbers") turns the events into the contract's `StatsDoc`: counts, duels, running, per 44 observed minutes. Each match gets a local page, `data/matches/<id>/review/stats.html`, with moments linked to YouTube. Nothing in it is checked yet.
  - **Sprints:** the bar is 5.5 m/s (the captain, 2026-12-29; was 6.5, which found 0–6 a match): 9–26 of our players' sprints a match.
  - **Balls in the air** (the captain, 2026-12-29: the ball model misses them; no clip kind aimed at them before): `--air` clips, the ball seen high (placed 3+ m past the boards or over the horizon), then lost. 15 to train on (CVAT task 18, pre-filled with v3's dots) and 6 held out (task 19, pre-filled with v2's dots and short gaps filled), corrected by the captain (2026-12-29; where a frame has two balls, the one the captain added wins). 5 training clips were never saved, so they're left out. **v4**: v3 continued with the air clips (`--start-from`, epochs 21–30 of its schedule, about 3½ h in Colab; the captain chose it over an 11 h retrain), then scored against v3 on every held-out clip.
  - **Goals:** the video's title gives the score. The stage recognises 1 of 46 goals. Shots are undercounted.
    - **The arena's scoreboard** (a first look, 2026-12-29; nothing built): in view 27% (`2026-11-26`) and 36% (`2026-11-11`) of the time. A scratch prototype (the zero-shot number reader, then a non-decreasing fit) got both final scores right (4–7, 8–3). Goal times aren't checked yet.
  - **Website (W3's publishing, 2026-12-27, the captain's request):** `saha publish <match>...` turns a processed match into the contract's files (`data/matches/<id>/publish/`, checked with `check_bundle`) and sends them to the local site (`make dev`). All five matches are published, so the site is in real mode.
    - **Match page:** a running table (distance on camera, the estimate where in view 60%+, in view, top speed, sprints) and heatmaps: our team, the ball, and each player on one shared scale (the 95th percentile of their cells, so the keeper's time in goal doesn't pale the rest). A player's name opens their panel for that match under their lineup row (`?player=<ref>`; the captain: not the profile): numbers, running and heatmap.
    - **Player profile:** running totals and per match, a heatmap over their matches or one (`?match=<id>`).
    - **Touches off the site** (the captain, 2026-12-28: "really inaccurate"; a third are missed): no touch counts, touch maps or touch row; touches stay inside the pipeline (passes, possession and duels are built on them) and in the API.
    - **Learned passes (Option A, 2026-12-28):** `saha events learn` trains a pass model and a who-touched-it model on the labels; with 4 labelled minutes they don't beat the rules (golden: passes found 87.5% vs 93.8%, who touched it 92.1% vs 95.2%). The rules stay; to retry with more pass checks.
    - **Passes** show as one count, those that reached a teammate (the captain: attempts can't be seen, so no "85/—"); pass accuracy is left out where attempts are unknown.
    - **Maps:** an arrow under each pitch shows the way we attack; two looks to compare, plain (pale pitch, green heat) and turf (green pitch, red to purple heat), switched beside the "Heatmap" title (the team map on the match page) and remembered in a cookie.
    - `make e2e` uses its own database (the site's name + `_e2e`), so published real matches don't change what it sees.
    - **What goes in:** the captain's checked names on golden, `2026-11-11` and `2026-11-26` (`names.checked` in `events.yaml`; 11-11's touches go to the right player 84.2%, was 81.6%), names as a new match gets them on `2026-12-02` and `2026-12-09`; distance is labelled "on camera" (the captain's wording); coverage is where the ball's place is known (51–71% a match), and the 8–18 events a match in lost footage are left out; opponents aren't named; the score from the title, unconfirmed.
    - The demo roster's players are hidden once real matches exist (a `synthetic` column on the site's players, migration 0001).
  - **Still to do:**
    - a long ball counts as a pass where it is seen reaching a teammate (the captain, 2026-12-29). The landing check (`pass.long_ball`, off) is right 75.0% → 78.9% on `2026-11-11` and drops 3–11 passes a match; it needs more checked long balls.

- **Needed from the captain (open since M4):**
  - golden: about 6 small rows under "Maybe ours" on `saha review identities 2026-10-21` (the keeper's colour among them), then `saha identity eval 2026-10-21`;
  - one rostered player wasn't found on golden: did they play, and how do they look? Two players' numbers are never read on `2026-12-02` or `2026-12-09` (did they play?); on `2026-12-02` someone else wears one of our players' numbers;
  - is there a 7 on the keeper's green shirt? Is `2026-11-26` kit 6 (white) ours? The crops `2026-11-26` #73 (the referee) and `2026-12-09` #73 (their keeper);
  - our kit in a new match only if it isn't white (a new match takes the team in white as ours).
- **Carried over:**
  - from M3: retraining the keypoint model on the 8 renamed labels; `boundary_inset_m` (row L of the measuring sheet, optional);
  - per-player visibility (identities now exist);
  - from M4: grouping rows with v9 (the stage groups with v7); strangers given our names on clips of other teams; a fresh test match nobody has looked at; a review page that opens on only the rows that need the captain (blank rows, "Maybe ours", names barely chosen); motion linking of pieces; the number reader retrained on the teaching answers (v2 and v3 were washes); the whole-pipeline run of `2026-12-23` (about 7 h; captain: not now).
- **The captain doesn't want to label every match** (2026-12-24): names are filled automatically (numbers and looks), and only unsure rows are checked. A new match needs nothing to be usable, or a couple of minutes for its 2–6 blank rows, which also add looks for the next match (clothes change over the season).

### M4 results (merged 2026-12-27, PR #7)

- **Goal:** know who is who: a team per track piece (ours, theirs, the referee), the keepers, and our players' names. **Opponents aren't identified** (captain, 2026-12-23 and 2026-12-24): identity accuracy is our team's.
- **Done when** (brief): identity accuracy reported on golden, and the captain can fix the remaining errors in a few minutes per match. **Met:** see the figures below; a new match leaves 2–6 rows of our team blank (golden 2 of 25, `2026-11-11` 6 of 31, `2026-11-26` 4 of 27), the rest named.
- **The report:** `data/reports/final/2026-12-27_identity/index.html` (also `report.md`; copied to the private Drive folder; never git: names and frames). Every figure in it is read from results files by its `scripts/report.py`, which also holds the development scripts (`train.py`, `sweep.py`, `train_lc.py`, `patch.py`) and their results (`data/`). The earlier all-models report: `data/reports/final/2026-12-25_models/`.
- **Final figures** (2026-12-27, the captain's latest labels; each match named from the other matches only, as a new match opens):
  - **golden `2026-10-21`:** our players' time named right **93.7%**, wrong 4.1%, blank 2.2%; purity of our rows 97.3%, identity accuracy 59.4% (each player is split into 2–3 rows that carry the same name);
  - **test match `2026-10-28`** (five 30 s clips, 1,073 photos of 9 players): **99.6%** right, 0.4% wrong, 0% blank, strangers named 0%. Small, easier than a full match, and the "kept apart" idea came from its misses: golden is the better guide;
  - training matches: `2026-11-11` 87.1%, `2026-11-26` 96.5%;
  - per player over the three checked matches: named right 93%, wrong 3%, blank 5%; a name given is right 97% of the time. One player is 0% on `2026-11-11` (his rows there are named after a teammate or blank) and 100% on golden and the test match.
- **Progress on golden** (names given right, each step scored once): by look from one other match 11.8% → shirt numbers 23.8% → look head taught names 32.8% → numbers on every box 53.1% → reader taught our shirts 56.1% → teaching rounds (v5) 62.2% → rounds 1–5 (v7) 78.2% → rows grouped by v7 96.5% → v9 with clips 96.5% → mixed rows kept apart 96.1% → re-scored on the captain's fixes 93.3% and 93.7% (stricter answer key, same models). Test match: 71.2% → 78.7% (v9) → 99.6% (kept apart).
- **The pipeline:**
  - **Teams** (`--stage teams`, `configs/teams.yaml`, `saha_ml/team/`; docs/evaluation.md "Teams from kit colours"): per-box shirt and shorts palette histograms, pieces grouped into 8 kits; team A the biggest kit, team B the biggest 30+ ΔE away; the referee a kit worn by one person at a time near halfway, or the detector's call; keepers by the goal they defend, halftime where the teams' mean x flips. Pieces cut where the kit changes for about 2 s (swaps across teams) or the detector's role changes for 2 s+ (keeper or referee swapped with a teammate). By eye 97% on the right team; the captain's crop answers in `labels/teams.json` score each run. Ours: the captain's answer, else the team nearest our usual white (`our_usual_shirts_cielab`).
  - **Appearance and identity** (`--stage appearance --stage identity`, `configs/identity.yaml`, `saha_ml/identity/`; docs/evaluation.md "Who is who by look" and after): up to 12 crops a piece; a look head on frozen colour histograms + SigLIP base (Apache-2.0). Pieces cut where their look changes by 0.3+ (head **v1**, `identity-head/2026-12-24_v1`, kept so saved labels stay valid); rows grouped per team by average linkage with head **v7** (`group_embedder: head-round5`), never across "seen together", "too far to reach", or two pieces that each clearly look like a different named player (`group.apart`: 0.90+, lead 0.05+, 6+ crops).
  - **Names** (`gallery`): every match's saved names (golden's too, never its own) suggested on the other matches' rows of our team with head **v9** (`identity-head/2026-12-26_v9`, `head-clips`) at similarity 0.85+ and a lead of 0.05+; a name never on two rows seen together for 20%+ of the shorter. **Shirt numbers** (`--stage numbers`, `configs/numbers.yaml`; PARSeq base, Apache-2.0, code in `saha_ml/numbers/parseq/`): every crop and every croppable box of our team read by the reader taught our shirts (`parseq-ours/2026-12-25_v1`, bar 0.95); a row takes its most read number (5+ reads, half its reads) through the roster; a clear look overrides a number; a shared number is settled by look (0.85+) or offered as a choice; 10 (common on other teams' shirts) counts only if the row looks most like a 10 wearer (`common_numbers`).
  - On a training match every model is the copy trained without it.
- **Labels and pages** (all local, saved where each label lives; never write a labels file while its page runs):
  - `saha review identities <match>`: name, move, merge, bin two-people pieces; "Maybe ours"; one-click merges → `labels/identities.json`. Checked: golden, `2026-11-11`, `2026-11-26`.
  - `saha review teach [--player … | --all]`: yes/no questions about pieces of `2026-12-02` and `2026-12-09` and quick crops → `labels/teach.json`, `labels/quick.json`. Rounds 1–5: 784 piece answers (445 yes) and 446 quick-crop rows (402 yes); round 6: 49 answers. Golden is never used to pick, rank or show anything (it leaked into round 1: those 39 answers stay under `picked_with_golden`, never taught).
  - `saha identity quick <match>`: detector on one frame a second (about 15 min a match), crops to teach from.
  - `saha identity clips` / `saha review clips`: five 30 s clips of 10 channel matches not used yet, each person followed by a cautious linker, named per track → `labels/clips.json` (the test match's are the answer key only).
  - `saha review check`: names likely wrong (same name on screen twice, pieces that look like another player), single photos movable (`labels/teach.json` `photos`); Claude's suggestions on all 129 cards (`data/reports/identity/check_suggestions.json`); the captain applied 79 of 97 as suggested.
  - `saha review players`: every labelled photo of each player on every match (38,432 after the fixes: training 29,387, golden 7,972, test 1,073), least like the player first, photos movable.
  - The roster is `data/roster.json` (13 players, numbers where worn, a few looks; never git). Labels are backed up to the private Drive folder.
- **Kept off (tried, didn't help):** heads v3, v6 and v8 and taught rounds 3 and 6 as chosen models; number readers v2 and v3; `gallery.quick`; the roster's second-shirt number for one player; the look head retrained on the fixed names (89.0% vs 88.9% on development data) and its day-balanced variant (`head.names.balance`, `split_clip_tracks`: +0.9 points but wrong names 1.0% → 2.1%).
- **How much data** (docs/evaluation.md "How many labelled days the look head needs"; development data, 3 seeds): taught 0, 3, 5, 9 or 14 labelled days, mean named right 65%, 82%, 82%, 88%, 89%, wrong 1–1.5%: flat by 9 days, and a labelled match close in time matters more than the count (clothes change over the season). Only the head's teaching was cut, so optimistic for a new team.
- **Models** (on the Mac): `models/identity-head/` (v1, v7, v9 and the development runs), `models/parseq/` (hash checked), `models/parseq-ours/2026-12-25_v1/`.

### M3 results (merged 2026-12-23, PR #6)

- **Pitch** (`configs/pitch/home_arena.yaml`):
  - About 56 × 25 m, paced heel to toe (2026-12-17), not the venue's 130 × 60 ft. **No taping for now** (captain, 2026-12-22).
  - Rounded corners, radius 7.8 m (paced; standard arenas use 6.1–8.5 m).
  - Markings on both pitches:
    - the halfway line and the centre circle;
    - a box in front of each goal;
    - a full-width line in each half;
    - short dashes by the near boards;
    - a square at the far boards on the halfway line, with a short white line to the boards. It is yellow on the flags pitch and white on the other, and its crossing with the halfway line is `yellow_halfway_far` on both.
  - The flags pitch also has a yellow rectangle by the near boards at the bench end.
  - Open: what the dashes and the other yellow marks are.
- **Keypoint labels:**
  - The CVAT project **Pitch keypoints (M3)** has 23 points; rules are in docs/labeling.md, and x = 0 is the goal on the camera's left. `saha sample-frames --pitch` makes frames for it.
  - Training frames: a trial plus tasks 15 and 16 (80 frames). Golden: 48 frames (task 17), pre-filled by hand.
  - **Every labeling task is pre-filled for the captain to check, golden and held-out ones included** (captain, 2026-12-21).
- **Keypoint model** `kp-r50-1280/2026-12-22_v1` (`saha pitch train`, `configs/keypoints.yaml`):
  - ResNet-50 heatmaps from torchvision, trained in Colab in 22.5 min. The weights are on the Mac and in Drive; only finished runs go to Drive, which has about 1 GB free.
  - Golden: recall 92.2, precision 92.7, median error 2.3 px. Occluded points are the weak spot.
  - Not yet retrained on the 8 renamed labels (tasks 16 and 17).
- **Camera fit** (ADR 0009, `configs/camera_fit.yaml`, `saha pitch eval-fit`):
  - **Per mounting:** the camera's position, its lens and the strip the near boards hide (0.7–1.1 m).
  - **Per frame:** pan, tilt, roll and zoom. The camera movement carries the camera between keypoint frames, and a frame carried about 1 s or more is flagged.
  - **Golden:** position error median 0.18 m (p90 0.61), reprojection 3.3 px, 0.3% of frames flagged. On the training matches 0–0.6%, except `2026-12-09` at 6.4%.
  - A remount needs two windows in a row that agree on a new spot.
  - The far square's side is fitted at 1.7–2.0 m from the far boards; `boundary_inset_m` is still the 0.5 placeholder.
- **Positions** (`--stage positions`, `configs/positions.yaml`, docs/evaluation.md):
  - **Placement and the on-turf filter:** people are placed by their feet, or by their head at the near boards or with the feet out of frame. On golden, people on the turf: recall 97.3, precision 97.1 (94.8 before the filter).
  - **Smoothing:** each track gets a robust Kalman smoother. Feet inside a nearer player's box count 2 m more uncertain, which leaves 0.08% of speeds over 10 m/s.
  - **Track cuts:** a track is cut where it jumps to another player (fast, and the dot and the head both move 3 m or more): 40–75 cuts a match, about 7 in 12 real swaps by eye. The `piece` column (283, 283b on the minimap) holds the pieces, and **M4 names pieces, not tracks**.
  - **The ball:**
    - Trusted only in a stretch of sightings with median confidence 0.5 or more, and smoothed on the turf.
    - Bridged in a straight line across up to 4 s in the air or lost, drawn as a grey ring when unseen.
    - A ball in the air whose landing isn't seen shows the camera's line of sight to it, dashed. Placing it from one camera was tried three ways and failed.
- **Ball path fix** (track stage): two ball tracks overlapping at a kick no longer lose one. Held-out clips F1 85.9 → 88.1, golden match ball 90.0 → 93.0 (docs/ball-review.md).
- **Visibility** (in the accuracy history):
  - 59–66% of the 12 players are on screen at a time (53% on `2026-12-09`).
  - 42–47% of the pitch is in the picture, the corners on the camera's side least.
- **Minimap** (`saha render minimap`): excerpts at `data/matches/<id>/review/minimap_<start>s.mp4` (golden from 120 s; `2026-11-11` and `2026-12-02` from 600 s). The captain's verdict: "not perfect but also not bad" (2026-12-23).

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
  - Five are ingested: `2026-12-02`, `2026-11-26`, `2026-11-11` and `2026-12-09` for training, and `2026-10-21`, the golden match (`ml/configs/golden.yaml`). Other channel matches have only quick crops or clips (M4; `saha videos catalog` lists every video and its use).
  - The first three use a white ball; `2026-12-09` and the golden match a yellow one.
  - `2026-12-02`, `2026-11-26` and `2026-12-09` are on the pitch with the flags. `2026-11-11` and the golden match are on the other one.
  - **Never train or tune on the golden match.**
  - `2026-12-09` was a test match until 2026-12-12, so its 12 test clips (`2026-12-12_ball-test`, CVAT task 11) stay held out (docs/evaluation.md).
  - **`2026-10-28` is the identity test match** (captain, 2026-12-26): only its five clips are used, named by the captain, never taught or tuned on, like golden.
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
| `cd ml && uv run saha run-match <id> --stage detect --stage ball-model --stage track [--start S --duration D]` | Detects (saved per minute, resumable), runs the ball model in `track.yaml` (`ball_model.run`; also per minute) and tracks people (BoT-SORT, with the camera's movement measured once on the proxy) and the ball over a match or an excerpt; a full match's detection runs in Colab. `--stage track --ball-only` rebuilds only the ball path (new ball-model dots on a tracked match), keeping the people's tracks and so the names saved on them. `saha render tracks <id> [--start S --duration D]` draws the review video |
| `make sample-frames NAME=… COUNT=… HOLDOUT=…` | Picks varied frames to label into `data/datasets/`; `HOLDOUT` more go to `<name>-holdout`, labeled from scratch and never trained on. Golden labels: `saha sample-frames --name … --golden` (an even grid). `--pitch` makes frames for pitch keypoints, which `saha cvat push` sends to the pitch project |
| `cd ml && uv run saha ball sample-clips --name … --fast N --crowded N --open N --near N --foot N --air N --holdout N [--match <id>]` | Picks 3-second clips from tracked matches for labeling the ball (one point per frame; `air` clips need the positions stage: the ball seen high, then lost; from a test match, every clip goes to one held-out dataset; `foot` clips need `saha ball find-feet <run>` first, which runs a ball model over the training matches for moments where its dot is on a player's feet while the detector saw the ball elsewhere); `saha ball prefill <dataset> [--model <run>]` pre-fills them from the ball path (rebuilt with a ball model's dots, with `--model`) and the detector's confident sightings; `saha cvat push`/`pull` handle them (one CVAT job per clip) |
| `cd ml && uv run saha ball train <run> [--dataset …] [--resume <run>/<folder>] [--start-from <run>/<folder> --from-epoch N]` / `saha ball eval [--model <run>] [--on validation]` | Trains the multi-frame ball model (WASB's network) on the labeled clips (`--dataset` picks other ones, e.g. to compare with less data; `--resume` continues a stopped run from its `last.pt`; `--start-from` goes on from a finished run with more data, keeping its validation clips; clips whose CVAT job was never saved are left out), in Colab with `notebooks/colab/train_ball.ipynb`; scores the ball path, the detector's ball and trained models on the held-out clips, plus the path rebuilt around each clip with and without the model's dots (report in `data/reports/ball/`); `--on validation` scores one model on its own validation clips instead, with its dots starting ball tracks and not, to choose the ball step's settings |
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
| `cd ml && uv run saha run-match <id> --stage teams` | Which team each track piece plays for (`configs/teams.yaml`; about 30 s a match): shirt and shorts colours read on the proxy (turf masked), a palette histogram per box, pieces grouped into kits, the kits named team A, team B or the referee; a piece cut where its kit or the detector's role changes (a swap); keepers by the goal they defend, with halftime found from the teams' sides. Output in `data/matches/<id>/teams/` (`pieces.parquet`, `boxes.parquet`, `teams.json`) and `review/teams_kits.jpg` (numbered crops tagged with team and role; `teams_kits.json` maps numbers to boxes); scored on the captain's answers in `labels/teams.json` where there are some, into the accuracy history; the minimap then colours people by team |
| `cd ml && uv run saha run-match <id> --stage numbers` | Shirt numbers on the appearance stage's crops and on every croppable box of our team from the video (`configs/numbers.yaml`; PARSeq taught our shirts where `model.tuned` is set, about 5–6 min a match): per crop and per box the most confident 1–2 digit read (`identity/numbers.parquet`, `numbers_boxes.parquet`, `numbers.json`). The review page's suggested names use them: a group's most read number (on every box where read), through the roster in `data/roster.json` |
| `cd ml && uv run saha run-match <id> --stage appearance --stage identity` | Who is who by look (`configs/identity.yaml`): crops of each teams-stage piece from the full video (`identity/crops.parquet`, about 1 min), embeddings by `embedder` (cached per match in `identity/embeddings/`), pieces cut where their look changes (a swap; `cut`), then grouped into players per team, never across "seen together" or "too far to reach" (`identity/pieces.parquet`, `boxes.parquet`, `groups.json`) |
| `cd ml && uv run saha run-match <id> --stage events` | Touches, passes, shots, possession and heatmaps by rules on the positions stage's ball and people (`configs/events.yaml`, about 40 s a match): touches where the ball's velocity changes sharply with a player in reach, or it stays at one player's feet; passes where the ball goes from one player to a teammate, kicked away (to the other team it's a lost ball, not a pass); shots toward the goal; rebounds off the boards; heatmaps turned so we attack the same way in both halves. Names as a new match gets them, or the captain's where they checked the match (`names.checked`). Output in `data/matches/<id>/events/` (`touches.parquet`, `events.parquet`, `rebounds.parquet`, `heatmaps.npz`, `events.json`; never in git: names) |
| `cd ml && uv run saha run-match <id> --stage stats` | Per-player and team numbers (`configs/stats.yaml`, a few seconds a match) from the events stage, the positions and the names: counts (touches, passes, shots, saves), duels (a touch with an opponent within reach; who touches next decides it), running (seen, at least, an estimate when in view 60%+), top speed and sprints, per 44 observed minutes (on the pitch with the ball's place known); goals from the video's title. Output in `data/matches/<id>/stats/` (`stats.json`, the contract's `StatsDoc`; `details.json`, the moments behind each number; `duels.parquet`) and `review/stats.html` (tables, heatmaps, touch maps, moments linked to YouTube; never in git: names) |
| `cd ml && uv run saha publish <match>... [--url URL] [--dry-run]` | Publishes processed matches to the website (`configs/publish.yaml`; the events and stats stages first): roster, match, events, stats and positions as the data contract's files in `data/matches/<id>/publish/` (never in git: names), checked with `check_bundle`, then sent to `POST /api/v1/import` with `SAHA_IMPORT_TOKEN` and `TEAM_NAME` from the root `.env` (the roster with the first match). Our players' ids are their names' slugs; opponent and stage from the video's title; coverage where the ball's place is known; positions at 2 per second in the frame where we attack toward +x. About 5 s a match |
| `cd ml && uv run saha review passes <match> [--port 8772]` | Passes alone in the touch check's four minutes: one row per pass (the kick), with the passer's team, our player and who got it first (one of us, one of them, out: said from our side; a bad first touch still counts for the one who touched it); delete, add (`P`), set. Starts from the passes in the captain's touch check where there is one, else the stage's; saved to `labels/passes.json`, which `saha events eval` then scores passes on |
| `cd ml && uv run saha events learn [--dev-only]` | Option A: passes and who touched the ball learned from the captain's labels (`learn` in `configs/events.yaml`; logistic regressions on the tracks, NumPy and SciPy) instead of the rules' bars and "the nearest player": trained on the development matches' checked minutes (each left out in turn), then scored once on golden against the rules (`--dev-only`: golden not scored); report in `data/reports/events/learn_*`, into the accuracy history |
| `cd ml && uv run saha review events <match> [--port 8771]` / `saha events eval <match>` | A local page with the video and four fixed minutes of the match (`review` in `events.yaml`: spread by time only), pre-filled with the events stage's touches: delete, add, set team, player and action (pass, shot, other), mark "out"; every change saved to `labels/events.json`, a minute marked done scored. `eval`: touches matched within 0.5 s, passes and shots by the kick's time, precision and recall, team and player right, pass outcome right, possession error; report in `data/reports/events/`, into the accuracy history |
| `cd ml && uv run saha numbers train <run> [--match …]` | Training matches with the captain's names only, never golden: teaches the shirt-number reader our shirts (`tune` in `configs/numbers.yaml`). Labels come from the names and the roster where the zero-shot reader finds the number likely; torsos cached per box from the video (`identity/number_torsos.parquet`). Each match left out in turn and checked, then taught on all (`models/<run>/<date>_<tag>/`: `reader.pt`, `reader_without_<match>.pt`); into the accuracy history. `model.tuned` in `numbers.yaml` makes the numbers stage use it |
| `cd ml && uv run saha identity bakeoff [--only <embedder>]` / `check-grouping [--embedder …]` / `train-head <run>` | Training matches only: embedders on the free check (crops of one piece vs pieces seen together; report in `data/reports/identity/`); the free grouping check (split pieces rejoined, hidden pairs wrongly joined); the head on frozen features, trained leaving each match out, then on all (`models/<run>/<date>_<tag>/`). All go to the accuracy history |
| `cd ml && uv run saha identity quick <match> [--force]` | Finds our players fast, without the whole pipeline: the detector on one frame every `quick.every_s` seconds, each confident player or keeper cut out and embedded (`data/matches/<id>/quick/`; about 15 min a match). The teaching page (`saha review teach`) then shows each player rows of the crops that look most like them; answers go to `labels/quick.json` and teach the look head. Never golden |
| `cd ml && uv run saha identity clips <match>... [--download-only] [--force]` | More shirts, looks and angles from the channel's matches not used yet: a few 30 s clips of each (`clips` in `identity.yaml`) downloaded to `data/videos/<id>/clips/`, each person followed through a clip (the detector on every 3rd frame, a cautious linker), crops every 0.4 s stored as quick crops with their track (`data/matches/<id>/quick/`; about 10 min a match). Golden never; a test match (`test_matches` in `golden.yaml`) gets crops but never teaches |
| `cd ml && uv run saha review check [<match>] [--port 8768]` | A local page of names that are likely wrong: the captain's saved names on every checked match (golden too: label fixes, decided by the captain), the teaching answers and the quick answers. Two pieces (or crops of one frame) given the same name on screen at the same moment, boxes apart, for 1 s+ and 20%+ of the shorter (`check` in `identity.yaml`; one name is wrong, or the tracker followed one player twice: "same person"), and pieces that clearly look like another player (`group.apart`'s bars). A whole piece renamed, sent to the opponents or put under two people; single photos selected and moved to another player, the opponents or "not sure" (`labels/teach.json` `photos`; quick crops as quick answers); suggested fixes from `check.suggestions` shown on each card and applied in one click. Saved at once (`labels/identities.json`, piece moves logged in `labels/check.json`). Refuses to save while `saha review identities` runs on that match |
| `cd ml && uv run saha review players [--port 8770]` | Every photo of each of our players on every match, whatever its date: the training photos (checked matches' names with the strip fixes and moved photos, teaching answers, quick answers, clips' names), golden's names and the test match's clips (the answer key, never taught). One box per match, least like the player first (against the mean look of their training photos, in the gallery's space); a photo that looks more like another player by `check.unlike_margin` or more is flagged with that player (a hint). Photos picked (click, shift-click a run, double-click a whole piece or track) and moved to another player, the opponents or "not sure", saved where each label lives (`labels/teach.json` `photos`, `labels/quick.json`, a test match's `labels/clips.json` `crops`). Refuses to save while another review page runs |
| `cd ml && uv run saha review clips [--port 8767]` / `saha identity eval-clips <match>` | A local page naming the clips' people: per match, tracks grouped into people by look and pre-named where the gallery is sure; every change saved to `labels/clips.json`; a match marked done becomes quick answers that teach the look head and the gallery. `eval-clips`: a named clips match (the test match) named as a new match's would be, against the captain's names; report in `data/reports/identity/clips_eval_*`, into the accuracy history |
| `cd ml && uv run saha videos catalog [--channel URL]` | Every video on our channel and what it is used for (test, training checked, training unchecked, being processed, not used), derived from `golden.yaml` and the data: stages run, labels saved, the date played (from the title or description). Written to `data/videos/catalog.md` and `catalog.json` (never in git: titles name the team); the channel is remembered there, and notes typed in `catalog.json` are kept |
| `cd ml && uv run saha review identities <match> [--port 8765]` / `saha review teach` / `saha identity eval <match>` / `saha identity players [--match …]` | A local page to name and fix the identity stage's groups; Save writes `data/matches/<id>/labels/identities.json`. Then identity accuracy against those labels (purity, completeness, one-to-one), golden into the accuracy history. `teach [--player NAME ... | --all]` (port 8766): per player named right under `teach.focus_below` (the latest `players` report) or each `--player` (names on the command line, never in a config), yes/no questions about pieces of unchecked matches that may be them, by look or a read number (golden never picks, ranks or shows anything); every crop shown, and one showing someone else can be removed before a yes; each answer is saved at once to that match's `labels/teach.json`, and the look head, the gallery and the number reader learn from them (retrain to use). `players`: per player of our team on every match with saved identities, each named from the others only: named right, offered, named wrong, blank, right when named, rows, number reads, who they're mistaken for (`data/reports/identity/players_<time>/`, never in git: it names players) |
| `cd ml && uv run saha render identities <id> --start S [--duration 60]` | Review video of who is who as a new match gets it: each box named from the other matches only, before any fixing, coloured against the captain's saves (green right, yellow a choice including the right one, red wrong or one of ours put on the other team, grey no name, white unchecked), with the running tally on top. Written to `data/matches/<id>/review/identities_<start>s.mp4`, never in git (player names) |
| `cd ml && uv run saha render events <id> [--start S --duration D]` | The events stage's view beside the footage: left the video with the people it uses (team colours, our names) and the ball, right the pitch from above with touches (a ring) and passes (an arrow), below the events as they come. Coloured against the captain's labels where checked: green right, red extra, cyan right moment but wrong player, orange missed. Without a range, the checked minutes (`data/matches/<id>/review/events_checked.mp4`, about 45 s to render 4 minutes; never in git: names) |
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
