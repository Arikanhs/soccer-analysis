# PROJECT BRIEF — 6v6 Soccer Video Analytics (ML + Web)

> **For the human:** Save this file as `docs/PROJECT_BRIEF.md` in an empty repo, open the folder in VS Code, and send Claude Code the kickoff message from the chat. Section 3 already has your answers. Claude will ask about the few items still open.

---

## 1. Who you are and how we work

You are the lead engineer on this project, working with me (the team captain/product owner) in VS Code. You own both the **ML pipeline** (Python) and the **website** (TypeScript). A **mobile app** comes later and must reuse the same API.

Working agreement:
- **Work phase by phase** (Section 10). At the start of each phase, restate the goal, list the tasks, and say what "done" looks like. At the end, show me evidence (test output, metrics, screenshots, a rendered overlay video) and wait for my OK before moving on.
- **Ask before** anything expensive or hard to undo: long GPU training runs, adding paid services, changing the data contract, deleting data, or picking a library with license implications.
- **Never invent numbers.** If a metric wasn't measured, say so. If a stat can't be computed reliably from our footage, mark it as unavailable. Don't fill it with a guess.
- **Keep `CLAUDE.md` short and current** (commands, structure, conventions, current phase). Put long design notes in `docs/` and decisions in `docs/adr/NNNN-title.md`.
- **Videos, frames, datasets, and model weights never go into git.** Use `data/` and `models/` (gitignored) and document where they live.
- Commit at the end of each meaningful step with a clear message. Use a branch per phase if I've set up a remote.
- Prefer simple, boring, well-documented tools. This is a small team project, not a research lab.

---

## 2. Product context

- We're an **amateur soccer team in a Turkish community**. We play **6v6 tournament games**: 5 outfield players + 1 goalkeeper per team, Turkish "halı saha" style (artificial turf, small pitch enclosed by **walls with nets on top**, **kick-ins** instead of throw-ins). Matches are **2 × 22-minute halves**, almost always at **the same venue with the camera in the same spot**.
- Our **roster is fixed** (the same ~10–20 people), and players wear **numbered shirts**. A few wear a different T-shirt of the same colour, but they're still easy to tell apart. Opponents change every game. We only need *team-level* identity for opponents ("Opponent #7 in this match"), not names.
- We **record every game** with a camera that **auto-follows the ball** (it pans/zooms). It **sometimes loses the ball**, so some footage shows the wrong area, is blurry, or misses the action. The system must detect these segments and **handle missing data honestly**.
- The recordings are on **YouTube** (10+ matches so far).
- Compute: a **MacBook Pro** for development and a **Google Colab subscription** for GPU work.
- The website **shows stats only. It doesn't host video.** Where it helps to show a moment, it **embeds the match's YouTube video** and jumps to the timestamp.
- Inspiration: **Akıllı Saha** (https://akillisaha.ai/en/): turf-pitch recording with an auto-director camera, player profiles with goals, assists, speed, sprints, distance, passes, shots, duels, and an overall rating.
- Features I specifically want first (from reference screenshots):
  1. **Touch map ("Topla buluştuğu alanlar", where the player met the ball):** a top-down pitch with a dot for every ball touch by a player.
  2. **Radar chart per player:** 6–8 axes, each a **percentile** (0–100) against a comparison group, with a table of the values above it and the option to **overlay two players** (or a player vs. the team average).
- **My most important stats** are passes (successful/failed), dribbles, shots, running distance, defensive tackles, and times dribbled past. See Section 4.0. Everything else should be explored after these work.
- UI languages: **Turkish and English** (Turkish default). Build i18n in from day one.

---

## 3. Project facts (my answers) and what they mean

| # | Topic | My answer | What it means for the build |
|---|-------|-----------|-----------------------------|
| 1 | Camera / match length | 2 × 22 min halves. Camera model unknown | Read resolution/FPS from the video metadata at ingest. Rate stats are **per 44 minutes** (one full match) |
| 2 | Camera position | Usually the same spot, same venue | One pitch config + a keypoint model trained mostly on this pitch covers nearly everything. Support extra venue configs, but don't optimize for them |
| 3 | Format | 6v6 (5 + GK) | At most 6 per team on the pitch. Use it as a hard constraint in identity assignment |
| 4 | Rules | Kick-ins; walls with nets on top | No throw-ins. Out of play → kick-in restart (a kick-in pass counts as a pass) |
| 5 | Shirts | Numbered; a few wear a different same-colour T-shirt | **Shirt-number recognition is the primary ID method**, with appearance re-ID as backup. Team assignment must be colour-based, not exact-kit-based |
| 6 | Footage | 10+ matches on YouTube | Ingest with `yt-dlp`. About 7+ hours of footage, enough to start. 1–2 matches become the golden eval set |
| 7 | Compute | MacBook Pro + Google Colab | Dev and short clips on the Mac (PyTorch MPS). Training and full-match processing on Colab GPUs |
| 8 | Hosting | No video on the website, stats only | Website stores stats only and embeds YouTube for moments. No video storage, no upload pipeline, no GPU server |
| 9 | Commercial | Not yet | Ultralytics (AGPL-3.0) is fine for now. Revisit if this changes (7.10) |
| 10 | Second wide camera | No | Distance and off-ball stats come from the ball-following camera only (4.3) |
| 11 | GPS watches | No | Same as above |

**Still open (ask me in Phase 0):**
- **Exact pitch measurements (DEFERRED; don't block on this).** Start with the estimate below in the pitch config, flagged `measured: false`. Count stats (passes, shots, dribbles, tackles, dribbled past) and the shape of touch/pass maps don't depend on exact meters. Meter-based stats (running distance, speed, sprints, xG distance) stay labeled "estimated scale" until the real numbers are in. Changing the config later only means re-running the cheap stages (homography → events → stats) on cached detections, with no retraining. Rough estimate from venue photos (using a crossbar height of ~2.2–2.4 m, since a 186 cm player has to reach up to touch it): about **50 m long × 29 m wide (≈165 × 95 ft)**, plausible range 46–57 m × 26–33 m. The goal looks about 4.3–4.6 m wide (≈14–15 ft) and the center circle radius about 5–6 m. It's a US-style arena with dasher boards (plexiglass on one side) and netting above. Before running distance goes live (Phase M6), get real measurements (tape/measuring wheel or the front desk) for: length and width inside the boards, center circle radius, distance from each goal line to the full-width line in each half, penalty area shape and size, goal width × height, the yellow line's distance from the boards, and corner shape. Every distance and speed stat scales with these numbers (pitch 10% bigger than configured → distances read 10% low).
- Is the ball **still in play when it bounces off the wall/net**? Are there corners? Confirm no offside.
- Is each match **one YouTube video or one per half**? Are the videos public, unlisted, or private? (Private videos can't be embedded for teammates.) Do the **original camera files** still exist? They'd be better quality than YouTube's compression.
- Camera model (nice to know, not required).
- Roster: names, shirt numbers, usual positions, and whether numbers ever change.

---

## 4. Stats catalog — what we compute, how, and how hard it is

### 4.0 PRIORITY STATS (build these first, optimize these hardest)

| Priority stat | Notes |
|---------------|-------|
| **Passes: successful and failed** (+ Cmp%) | Per player, with pass map (start→end arrows, green/red) |
| **Dribbles: attempted and successful** | Attacker beats a defender 1v1 and keeps the ball |
| **Shots** (+ on target, goals, xG later) | With shot map |
| **Running distance** (+ sprints, top speed) | Hardest on the list: one ball-following camera, no GPS, no second camera (see 4.3) |
| **Defensive tackles: attempted and won** | Defender wins the ball from a carrier |
| **Dribbled past** (times a defender got beaten) | The defender's side of a successful dribble |

**Key design insight: dribbles and tackles are the same event seen from two sides.** Build one **duel engine**:
1. **Detect duel candidates** from tracking: a ball carrier and an opponent within ~1.5–2 m (config) while the ball is close to the carrier.
2. **Decide the outcome** from possession before/after plus relative positions:
   - Carrier keeps the ball and ends up past the defender → attacker *dribble won*, defender *dribbled past*.
   - Defender gains possession (or kicks it away to a teammate or out) → defender *tackle won*, attacker *dribble lost / dispossessed*.
   - Ball loose, neither keeps it → *contested / neutral*.
   - Whistle/stop → *possible foul* (human review).
3. **Learned duel-outcome classifier** (small video-clip model on ~2–3 s windows) for the ambiguous cases once we have a few hundred human-verified duels. Rules first, model second.
4. Every duel goes in the event review tool with its YouTube timestamp, so I can confirm/fix fast. Duel labels get extra labeling priority.

Passes and shots come from the possession chain (7.7). Distance comes from 4.3.

### 4.1 Principles
- **Pitch coordinates:** all positions are in **meters on our pitch** (origin at a corner, length along x), plus a normalized 0–1 version. Each team's attacking direction is normalized left→right per half, so the side switch at halftime has to be detected or entered.
- **Small-pitch redefinitions:** pro-football thresholds (e.g. "10 yards") don't transfer. Use **relative** thresholds stored in config:
  - *Final third / attacking zone* = the last 1/3 of pitch length.
  - *Box touches* = touches inside the penalty area (or a configurable "danger zone" if our pitch has no marked box).
  - *Progressive pass/carry* = moves the ball **≥ 25% of the pitch length** toward the opponent goal, or into the box. Tune with me.
- **Walls:** once I confirm the rule, handle ball-off-the-wall situations explicitly. A ball played off the wall to a teammate (a "wall pass") or back to yourself needs a defined meaning in the pass logic, written in config.
- **Coverage-aware stats (critical):** every match gets a **coverage score**, the share of play time where the ball and the relevant players were actually trackable. Store per-player **observed minutes**. Show rate stats **per 44 observed minutes** (one full match). Never extrapolate events into lost-footage segments. In the UI, show coverage next to the stats (e.g. "based on 31 of 44 min").
- **Every event has `confidence` and `source` (`auto` | `human`) and `verified` flags.** Human corrections always win and become training data.
- **Rare, high-value events get manual entry.** A 2-minute post-match "match sheet" covers final score, scorers (pre-filled by the model, confirmed by a human), cards, penalties, and halftime side switch. That beats training a model on 3 examples a season.

### 4.2 Tiers

**Difficulty** is for our setup: one auto-following camera, YouTube-compressed footage, small pitch.

**Tier A — MVP (needs detection + tracking + identity + touch detection)** (⭐ = priority stat)

| Stat | How | Difficulty |
|------|-----|-----------|
| Touches + **touch map** | ball–player proximity in pitch coords + ball velocity change | Medium (the foundation for everything else) |
| Possession % (team) and ball involvement (player) | possession chains built from touches | Easy once touches work |
| ⭐ Passes successful / failed / Cmp% + pass map | consecutive touches: same team = success, other team or out = failed | Medium |
| ⭐ Shots + shot map | touch followed by fast ball movement toward the goal area | Medium |
| ⭐ Dribbles attempted / successful | duel engine (4.0) | Hard (rules + review first, learned classifier later) |
| ⭐ Tackles attempted / won | duel engine (4.0) | Medium–hard |
| ⭐ Dribbled past | duel engine (4.0) | Hard (mirror of dribbles) |
| ⭐ Running distance, sprints, top speed | see 4.3 | Hard: video only, partial by nature |
| Goals | ball enters goal region + **human confirm** in match sheet | Easy with confirm |
| Goals against, clean sheets | derived from goals | Trivial |
| Heatmap (positions while visible) | tracked positions, coverage-weighted | Easy (partial by nature) |

**Tier B — v2 (needs reliable event chains)**

| Stat | How | Difficulty |
|------|-----|-----------|
| Assists | last completed pass before a goal (from event chain) | Easy once passes and goals exist |
| Key passes, SCA, GCA | walk back the event chain from shots/goals | Easy once events exist |
| Shots on target | ball trajectory ends in goal frame or with a keeper save | Medium–hard (monocular depth near goal) |
| Saves, Save % | shot on target ending with a GK touch | Medium |
| xG | logistic model on distance, angle, shot type, pressure, scaled to our goal size; refit on our own shots once we have ~300+ | Medium (the model is easy, good labels are the work) |
| xA / xAG | xG of the shot that a pass assisted | Easy once xG exists |
| Progressive passes / carries, passes into final third / box | geometry on event chain | Easy once tracking is solid |
| Interceptions, recoveries | possession-change type (pass cut vs. loose ball) | Medium |
| Duels won (ground, overall) | sum of duel-engine outcomes | Easy once the duel engine exists |

**Tier C — later, partial, or manual**

| Stat | Why it's hard | Plan |
|------|---------------|------|
| Pressures / pressures won | needs defenders tracked around ball | Feasible near the ball since the camera follows it. v3 |
| Blocks | very fast, often occluded | Learned event model (Phase M8) |
| Through balls | needs defender line positions | v3, if tracking quality allows |
| GK sweeper actions | GK touch outside box | Easy once GK identity + box geometry are solid |
| Fouls committed/drawn | needs a learned model and many labels; whistle audio can help | Manual or human-tagged first, learned model much later |
| Yellow/red cards, penalties | rare | Manual match sheet |
| Corners, kick-ins | restart detection (ball out → restart) | Medium |
| PSxG | needs ball placement in the goal mouth (3D) | Skip for now |
| Aerial duels, crosses, clearances | rare and low value on a small walled pitch; ball height is ambiguous from one camera | Skip, or fold into "duels" |
| Offsides | none in our games (confirm) | Drop |

### 4.3 Running distance (video only)
We have one ball-following camera, no GPS, and no second camera. The camera only sees players near the ball, so some off-ball running is invisible, and camera shake inflates speed. On a small 6v6 pitch, though, the camera may see most players most of the time. **Measure that first** (per-player visibility % in Phase M3) before designing the UI.
- **Visible distance:** integrate smoothed pitch positions over frames where the player is tracked with good homography confidence.
- **Bridged gaps → minimum distance:** when a player leaves the frame and comes back, add the straight-line distance between the exit and re-entry points, since they ran *at least* that far. Visible + bridged = an honest **lower bound**.
- **Estimated full-match distance:** extrapolate from the observed pace only when visibility is above a threshold (e.g. 60%, config), and label it "estimated".
- **Speed:** smooth over ~0.5–1 s and cap at physical limits (~10 m/s). Sprint = sustained speed above a threshold for > 1 s. Start around 6.5 m/s; amateurs may need a lower value, so tune it with me.
- **UI:** show something like "≥ 3.1 km (est. 3.8 km), 72% visible", never a single unqualified number.
- **Optional one-time calibration:** in one game, a few players carry a phone running a GPS app in a pocket or armband, so we can measure the video estimate's error. Ask me before relying on it.

### 4.4 Radar charts
- **Outfield radar (7 axes, each a percentile):** Finishing (goals/44, xG/44, SoT%), Creativity (assists/44, key passes/44, xA/44), Passing (passes/44, Cmp%, progressive passes/44), Ball carrying (progressive carries/44, dribbles won/44), Defending (tackles won + interceptions + recoveries /44, low dribbled-past rate), Involvement (touches/44, possession share), Work rate (distance/44 and sprints/44, shown only when visibility is high enough).
- **Goalkeeper radar:** Save %, goals prevented (xG faced − GA), distribution Cmp%, sweeper actions/44, clean sheet %, involvement.
- **Comparison groups:** teammates (season), all our-team appearances (career), and the player's own previous seasons. Require a **minimum observed-minutes threshold** before showing a percentile, and show the raw values on hover.
- Each axis is a composite of its components' percentiles. Keep the formulas in one config file so we can tune them.
- Later: **"similar player"** (cosine similarity on percentile vectors) and an **overall rating** like Akıllı Saha's OVR.

---

## 5. System architecture

Processing happens **offline** on the Mac or in Colab. The website only receives **finished results**. There's no video hosting and no server-side ML.

```
repo/
├── CLAUDE.md                  # short, always-current guide for Claude Code
├── docs/                      # this brief, ADRs, data contract, labeling guide, runbooks
├── ml/                        # Python package `saha_ml` (rename as you like)
│   ├── saha_ml/
│   │   ├── ingest/            # yt-dlp download, ffmpeg normalize, metadata, frame sampling
│   │   ├── quality/           # bad-footage / coverage segmentation
│   │   ├── detect/            # players, GK, referee, ball
│   │   ├── track/             # multi-object tracking, ball trajectory + gap handling
│   │   ├── pitch/             # keypoints → homography → pitch coords
│   │   ├── team/              # team assignment (colour-based)
│   │   ├── identity/          # shirt numbers, re-ID, roster assignment
│   │   ├── events/            # touches → possession → passes, shots, duels (rules first, learned later)
│   │   ├── stats/             # aggregation, per-44, percentiles, radar, xG, distance
│   │   ├── review/            # local review tools (identities, events) served on localhost
│   │   ├── render/            # debug overlays, minimap video
│   │   ├── publish/           # push processed results to the website API
│   │   ├── schemas/           # Pydantic data contract (source of truth)
│   │   └── cli.py             # saha ingest | run-match | review | publish | train | eval
│   ├── configs/               # YAML: pitch, thresholds, models, radar formulas
│   ├── training/              # training + eval scripts per model
│   └── tests/
├── notebooks/colab/           # thin Colab wrappers: clone repo, mount Drive, run the CLI on GPU
├── apps/
│   └── web/                   # Next.js: website + REST API route handlers (reused by the future mobile app)
├── packages/
│   └── contract/              # JSON Schema generated from Pydantic → TS types + zod validators
├── data/                      # gitignored: downloaded videos, frames, datasets
└── models/                    # gitignored: weights
```

**Rules:**
- **API-first.** Website pages read through a documented REST API (OpenAPI), so a future **Expo / React Native** app can reuse it unchanged.
- **One CLI, two machines.** The same `saha` commands run on the Mac (MPS) and in Colab (CUDA). Device auto-select: `cuda → mps → cpu`.
- **Datasets and weights live in a Google Drive folder** (mounted in Colab, synced on the Mac), versioned by dated folder names. Add DVC later only if needed.
- **Colab disconnects**, so full-match processing must be **chunked and resumable** (process by segments, write checkpoints, skip completed chunks on rerun).

**Default stack (propose changes via ADR if you disagree):**
- Python 3.12, `uv`, `ruff`, `pytest`, `typer` CLI, Pydantic v2.
- CV: `ultralytics` (YOLO26, or YOLO11 as the mature fallback), `supervision`, OpenCV, PyTorch. `roboflow/sports` is a reference for pitch keypoints, team classification, and the minimap.
- Ingest: `yt-dlp` + `ffmpeg`.
- Annotation: Roboflow (browser-based, easy from Mac and Colab) or CVAT / Label Studio. Pick one with me in Phase M1.
- Experiment tracking: CSV + plots to start. MLflow later if needed.
- Web: Next.js (App Router), TypeScript strict, Tailwind, shadcn/ui, `next-intl` (tr/en), TanStack Query, D3 or custom SVG for pitch visuals and the radar, Drizzle or Prisma + Postgres. Video moments use the **YouTube IFrame Player API**. Vitest + Playwright.
- Hosting: Vercel (or similar) hobby tier + a managed Postgres free tier (Neon or Supabase). No video storage.
- Local review tools: a small localhost web app launched by `saha review`, reading local video and frames.

---

## 6. Data contract (define in Phase 0; the web builds against it with fixtures)

Source of truth: Pydantic models in `ml/saha_ml/schemas/`, exported to JSON Schema, generated into `packages/contract` (TS types + zod). Per processed match:

- `match.json`: id, date, venue, opponent, score, our team side per half, fps, duration, pitch config id, pipeline version, **YouTube video id(s) and the offset per half** (maps match time → YouTube time).
- `quality.parquet`: segments `{t_start, t_end, status: good | ball_lost | off_pitch | blurry | replay_or_cut, confidence}` and the overall coverage %.
- `tracks.parquet`: per frame per detection `{frame, t, track_id, team, role (player|gk|ref|other), player_id?, shirt_number?, bbox, pitch_x, pitch_y, conf, id_conf}`.
- `ball.parquet`: `{frame, t, img_x, img_y, pitch_x, pitch_y, conf, interpolated: bool, in_gap: bool}`.
- `events.json`: `{id, type, subtype, t, youtube_t, frame, team, player_id?, opponent_player_ref?, x, y, end_x?, end_y?, outcome, related_event_ids, xg?, confidence, source: auto|human, verified}`. Duel events reference both players.
- `stats.json`: per player per match, raw counts + per-44 + observed minutes + distance (visible / minimum / estimated + visibility %), plus team stats.

**Only `match.json`, `events.json`, `stats.json`, and a downsampled positions file (e.g. 5 fps, for heatmaps/minimap) are published to the website.** Full tracks and video stay on the Mac / Drive.

Version the contract (`schema_version`). Any breaking change needs an ADR and a migration.

---

## 7. ML pipeline design

### 7.1 Ingest
- `saha ingest <youtube-url>`: download with `yt-dlp` at the best available quality (private/unlisted videos may need browser cookies). Record the YouTube id.
- YouTube compression blurs the small, fast ball. **If original camera files exist, prefer them** and keep the YouTube id only for linking.
- Normalize with ffmpeg (constant FPS, known resolution), extract metadata, and create low-res proxies for fast iteration on the Mac.
- Sample frames for labeling with **diversity**: different matches, lighting, zoom levels, crowded goalmouth scenes, ball-in-air frames, balls near the walls.

### 7.2 Quality / coverage segmentation
Flag segments where the camera lost the ball or the pitch: no pitch keypoints found, heavy motion blur, very few players visible, ball not detected for > N seconds. Start rule-based; train a small frame classifier later if needed. **Every downstream stage must respect these segments.**

### 7.3 Detection
Classes: `player`, `goalkeeper`, `referee`, `ball`. Start from a pretrained detector + public soccer datasets (e.g. Roboflow Universe soccer player/ball sets), then **fine-tune on our own labeled frames**. Our turf, walls, lighting, and camera are the domain that matters.
- Ball: small and fast. Use higher input resolution and/or tiled inference (SAHI-style), optionally a dedicated ball model. Add a temporal filter (Kalman) and only **interpolate short gaps** (configurable, ~≤ 0.5–1 s). Longer gaps get marked `in_gap`.
- Track mAP per class, and especially **ball recall**, on a held-out match.

### 7.4 Tracking
ByteTrack or BoT-SORT (via `supervision`/`ultralytics`) for short-term tracklets. Accept that tracklets will break when the camera pans and players leave the frame. **Identity is solved at the tracklet level** (7.6), not by the tracker.

### 7.5 Pitch registration (moving camera, fixed venue)
The camera pans and zooms, so compute a **homography per frame**. It's almost always the same venue and camera spot, which makes this much easier: one pitch config and a keypoint model trained mostly on this pitch.
- Define a **custom keypoint schema for our pitch** (corners, halfway line ends, center spot/circle points, the ends of the full-width line in each half, penalty area points, goal posts, the yellow line along the boards, and where lines meet the boards). The 32-point 11v11 schema won't match a halı saha layout.
- Train the keypoint model on ~200–400 labeled frames (estimate; adjust with real results), fit the homography with RANSAC, and smooth it over time. When too few keypoints are visible, propagate from the last good frame with optical flow and lower the confidence.
- Validate by reprojecting pitch lines onto video (debug overlay) and checking that stationary things stay stationary.
- Output **per-player visibility %** per match (needed for 4.3).

### 7.6 Team + player identity
- **Team:** colour/embedding clustering per match (e.g. SigLIP crops → UMAP → KMeans, as in `roboflow/sports`), with keepers assigned by position/colour. Some of our players wear a different T-shirt of the same colour, so cluster on colour, not exact kit.
- **Our players → names, layered:**
  1. **Shirt numbers (primary).** Detect + recognize the number per crop, then **majority-vote over the tracklet**. Numbers aren't always visible (players turn, get occluded, face the camera), so voting across many frames matters.
  2. **Appearance re-ID (backup)** for tracklets where no number was read: embeddings fine-tuned on *our* crops (e.g. OSNet via torchreid, or a CLIP/SigLIP-based embedder) with a per-player gallery updated each match.
  3. **Constraints:** each roster player appears at most once per frame, and at most 6 per team are on the pitch. Use Hungarian assignment of tracklets → players with the known lineup and track-overlap constraints.
  4. **Human-in-the-loop review:** local tool (`saha review identities`) listing tracklets (thumbnail strip + suggested name + confidence) for one-click confirm/fix. Confirmed labels feed back into training (**active learning**).
- Report identity accuracy on a fully hand-labeled evaluation match.

### 7.7 Touches, possession, and events
- **v1: rule-based engine on tracking data** (fast to build, explainable, tunable). Touch = ball within R m of a player's feet point + ball velocity/direction change. Then possession chains → passes (successful/failed), shots, goals (confirmed), saves, the **duel engine** (4.0), interceptions, recoveries, carries, wall rebounds, and kick-in restarts. All thresholds live in YAML.
- **v2: learned temporal event spotting** once we have enough human-verified events from our own matches. Use the SoccerNet ball-action-spotting family (e.g. T-DEED-style models) as reference. Even on pro broadcast data these models are far from perfect, so keep human review.
- Goals and other rare events always go through confirmation.

### 7.8 Stats + xG
Aggregate per player/match/season. Compute per-44 using observed minutes, distance per 4.3, percentiles within comparison groups, and radar composites (Section 4.4). Start xG as a simple geometric logistic model, then refit on our own shots once there are enough.

### 7.9 Evaluation (required, not optional)
- Hold out **at least 1–2 fully hand-labeled matches** as the "golden set" (boxes on sampled frames, identities, and all events, especially passes, duels, and shots).
- Track per stage: detection mAP + ball recall, keypoint/homography reprojection error (m), tracking IDF1/HOTA, identity accuracy, event precision/recall with a time tolerance, and per-player count error for each **priority stat**.
- `saha eval --match <id>` produces a markdown report. Re-run it after every model change and keep the history.

### 7.10 Licensing and compute
- **Ultralytics YOLO is AGPL-3.0.** That's fine while this is private and non-commercial (Q9). If that changes, switch to an Ultralytics enterprise license or a permissively licensed detector (e.g. RF-DETR, Apache-2.0). Record this in an ADR.
- Check the license of every pretrained model and dataset before using it, and note it in `docs/licenses.md`.
- **Mac:** development, tests, short clips, review tools, and small inference runs (MPS). Keep small runs under a few minutes.
- **Colab:** training and full-match processing. Each task gets a notebook in `notebooks/colab/` that clones the repo, mounts Drive, installs with `uv`, and runs one `saha` command. Ask me before any run expected to take more than ~1 GPU-hour.

---

## 8. Website features

**For logged-in team members:**
- **Matches list** → **Match page**: score, team stats, lineup, a coverage bar showing lost-footage segments, an **event timeline** where clicking an event plays that moment in an **embedded YouTube player**, and a minimap replay (top-down dots).
- **Player profile**: **priority stats card** (passes ✓/✗, dribbles, shots, distance, tackles, dribbled past), radar chart (percentiles + raw values table), **touch map**, pass map, duel map, heatmap, shot map (dot size = xG), per-match trend lines, and recent matches. Each number links to the list of moments behind it, which plays in the YouTube embed.
- **Compare**: overlay two players' radars, side-by-side stats table.
- **Leaderboards**: goals, assists, passes, dribbles, tackles, distance, etc., with minimum-minutes filters.
- **Player highlights** (later): a playlist of a player's moments, played as a sequence of YouTube timestamps. No video hosting.

**Admin:**
- Published matches list (results arrive via `saha publish`), with re-publish and versioning.
- **Match sheet** (score, scorers, cards, penalties, side switch).
- **Event review** (YouTube embed jumps to each event; accept/edit/delete/add). Edits recompute stats and are exported back as training data.
- Roster management (players, shirt numbers, positions, photos, consent).

**Runs locally on the Mac, not on the website:** identity review (it needs video frames).

**Cross-cutting:** Turkish/English, mobile-responsive (most of us will open it on phones), auth with `admin` and `player` roles, private by default. Players must consent to being in the system, and a player can ask to have their data removed.

**Visual components to build as reusable, well-tested pieces:** `<Pitch>` (SVG, drawn from our pitch config in meters, orientation-aware), `<TouchMap>`, `<PassMap>`, `<DuelMap>`, `<Heatmap>`, `<ShotMap>`, `<RadarChart>` (multi-series overlay, percentile axes 0–100), `<EventTimeline>`, `<CoverageBar>`, `<YouTubeMoment>` (seek/play a timestamp range).

---

## 9. Conventions
- Configs in YAML validated by Pydantic. No hard-coded paths or thresholds in code.
- Seeds fixed for training. Every model artifact is saved with its config, dataset version, git hash, and eval report.
- Python: type hints, `ruff`, `pytest` (unit tests on event and duel rules with synthetic tracking data are a must). TS: strict, ESLint, Prettier, Vitest; Playwright for key pages.
- `make` (or `just`) targets: `setup`, `dev`, `test`, `lint`, `ingest`, `run-match`, `review`, `publish`, `eval`.
- Every pipeline stage can run alone on cached inputs (so we can iterate on events without re-running detection).
- Logs are human-readable. Long jobs show progress.

---

## 10. Step-by-step implementation plan

Two tracks run in parallel: **ML (M)** and **Web (W)**. They meet at the data contract. The web starts on **fixture data** that follows the contract and switches to real results once the ML track publishes them.

### Phase 0 — Foundations (both tracks)
1. Ask me the **still-open** questions in Section 3 and record all facts in `docs/project-facts.md`.
2. Scaffold the monorepo (Section 5), `CLAUDE.md`, `.gitignore`, Makefile/justfile, and a docker-compose with Postgres for local web dev.
3. Write ADRs: stack choice, detector licensing (7.10), Mac + Colab workflow, website hosting, annotation tool.
4. Write the **data contract** (Section 6) as Pydantic models, export JSON Schema, and generate `packages/contract`.
5. Create a **realistic fixture match** (6v6, 2 × 22 min, with priority-stat events and a real YouTube id) that the web can use right away.
6. Define our **pitch config** (dimensions, goal size, box, walls, keypoint schema) in YAML, using the estimated values from Section 3 with `measured: false`.
**Done when:** `make setup && make test` passes on my Mac, local Postgres runs, fixtures validate against the schema.

### Phase W1 — Web skeleton
1. Next.js app with i18n (tr default, en), layout, nav, auth stub with roles.
2. REST API route handlers (matches, players, events, stats, plus an authenticated import endpoint for `saha publish`) backed by Postgres with migrations, seeded from fixtures. Document it with OpenAPI.
3. Matches list + match page shell + player profile shell.
**Done when:** I can click through matches and players on fixture data, in Turkish and English, on desktop and phone width.

### Phase W2 — The signature visuals (on fixtures)
1. `<Pitch>` drawn from the pitch config; `<TouchMap>` ("Topla buluştuğu alanlar"); `<PassMap>` (successful/failed arrows); `<DuelMap>` (dribbles/tackles won/lost as markers).
2. **Priority stats card** on the player profile. Each value opens the list of moments behind it, played in `<YouTubeMoment>`.
3. `<RadarChart>` with two-series overlay + values table; compare page.
4. `<Heatmap>`, `<ShotMap>`, `<CoverageBar>`, `<EventTimeline>` synced to the YouTube embed.
**Done when:** I approve screenshots of each component. Components have tests and a demo page.

### Phase M1 — Data and labeling setup
1. `saha ingest <youtube-url>` for 2–3 matches (download, normalize, proxies, metadata). Add a Colab notebook template that runs any `saha` command on GPU with Drive mounted.
2. Frame sampler with diversity. Set up the annotation tool. Write labeling guidelines in `docs/labeling.md` (class definitions, ball rules, occlusion, shirt numbers).
3. Pick the **golden evaluation match(es)** and plan how we label them.
4. First rule-based **quality/coverage** pass. Render a video with segments color-coded so I can check it.
**Done when:** the labeling tool is running with guidelines, and I've reviewed the coverage overlay on one match.

### Phase M2 — Detection + tracking baseline
1. Run a pretrained detector on our footage and produce an overlay video + baseline metrics.
2. I label a first batch of frames (you tell me how many and which), then you fine-tune in Colab (players/GK/ref/ball) and compare against the baseline.
3. Ball pipeline: tiling/high-res, Kalman smoothing, short-gap interpolation, `in_gap` marking.
4. Tracker integration and tracklet export. Chunked, resumable full-match processing in Colab.
**Done when:** eval report shows clear improvement over pretrained, ball recall is measured, and the overlay video looks right to me.

### Phase M3 — Pitch registration + minimap
1. Label pitch keypoints with our custom schema and train the keypoint model.
2. Per-frame homography, temporal smoothing, fallback propagation, confidence.
3. Render a **minimap video** (top-down dots synced with the original) and a line-reprojection debug overlay.
4. Report **per-player visibility %** for a full match. This decides how we present distance.
**Done when:** reprojection error and visibility % are reported, the minimap looks plausible to me, and low-confidence frames are flagged.

### Phase M4 — Teams + identity
1. Colour-based team clustering per match + GK assignment.
2. **Shirt-number recognition** with tracklet voting.
3. Re-ID backup for tracklets with no readable number, plus constrained assignment (≤ 6 per team).
4. **Local identity review tool** (`saha review identities`); corrections exported as training data.
5. Report identity accuracy on the golden match.
**Done when:** identity accuracy is reported, and I can fix the remaining errors in a few minutes per match.

### Phase W3 — Publishing real matches
1. `saha publish --match <id>`: validate against the contract and push to the import endpoint (idempotent, versioned).
2. Match page and player profiles render real published data with YouTube moments.
**Done when:** a real processed match appears on the website.

### Phase M5 — Touches and possession (first real touch maps)
1. Touch detection rules + possession chains, including wall rebounds and kick-in restarts. Thresholds in YAML, unit tests on synthetic scenarios.
2. Evaluate against golden-match touches.
3. Publish so **real touch maps and heatmaps** appear on the website.
**Done when:** a real player's touch map shows up on their profile and touch precision/recall is reported.

### Phase M6 — PRIORITY STATS v1 (passes, shots, dribbles, tackles, dribbled past, distance)
1. **Passes** (successful/failed) and **shots** from possession chains, plus goals (with confirm) and saves.
2. **Duel engine** (Section 4.0): candidate detection and rule-based outcome → dribbles attempted/successful, tackles attempted/won, dribbled past. Unit tests on synthetic duel scenarios.
3. **Running distance v1** (Section 4.3): visible distance, bridged minimum, estimated full-match (when visibility allows), sprints, top speed, all clearly labeled.
4. Stats aggregation: per-44 on observed minutes, percentiles, radar composites. Basic geometric xG.
5. Eval report on the six priority stats vs. golden match: precision/recall per event type and count error per player.
**Done when:** the six priority stats are live on the site with documented accuracy, every number is traceable to YouTube moments, and coverage is shown.

### Phase W4 — Event review + match sheet
1. Admin event review: the YouTube embed jumps to each event; edit/add/delete/verify. Duels and passes come first in the review queue.
2. Post-match **match sheet** form. Recompute stats on every edit. Export corrections back to the ML dataset.
**Done when:** a full match can be reviewed and corrected in about 15 minutes, and the stats update.

### Phase M6b — Duel accuracy + distance refinement
1. Once we have a few hundred verified duels, train the **duel-outcome classifier** and compare it against the rules on the golden set.
2. Tune distance smoothing and sprint thresholds. If we did the optional GPS-phone calibration game, report the video estimate's error.
**Done when:** duel accuracy improved with evidence, and the distance error is known or clearly flagged as unknown.

### Phase M7 — Explore the rest: Tier B stats + active learning loop
1. Assists, key passes, SCA/GCA, progressive actions, interceptions/recoveries, xA, GK stats.
2. Retraining loop: human corrections → dataset versions → retrain in Colab → eval → promote only if metrics improve.
**Done when:** Tier B stats are live with documented accuracy, and retraining is one command/notebook.

### Phase M8 — Learned event model + Tier C (when we have enough verified matches)
1. Train a temporal event-spotting model on our verified events and compare it to the rule engine on the golden set. Use whichever is better per event type.
2. Pressures, blocks, through balls, and any remaining Tier C stats the evidence says we can measure.
**Done when:** the learned model beats rules on at least some event types with measured evidence.

### Phase W5 — Polish and deploy
1. Leaderboards, player highlights playlists, similar-player, overall rating.
2. Production deploy (hosted Next.js + managed Postgres), backups, basic monitoring.
3. Privacy: consent flags, data deletion.
**Done when:** the team uses it after a real tournament match.

### Phase 9 — Mobile app (later)
Expo / React Native using the same REST API and `packages/contract`. Start with match list, player profile (priority stats, radar, touch map), and a notification when a new match is published.

---

## 11. Don'ts
- Don't build the whole thing at once. Get one stage working end-to-end on one match before generalizing.
- Don't silently drop or interpolate across long gaps in footage.
- Don't tune thresholds on the golden evaluation match (that's cheating; use other matches).
- Don't add a dependency without a one-line reason in the commit, and check its license.
- Don't upload or host match video anywhere new. Link to YouTube.
- Don't start a phase without restating its goal and "done when", and don't end one without evidence.
