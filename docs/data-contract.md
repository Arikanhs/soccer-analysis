# Data contract

What the ML pipeline publishes and what the website (and later the mobile app) reads. Schema version **0.1.0**.

- **Source of truth:** the Pydantic models in `ml/saha_ml/schemas/`.
- **Generated, never edited by hand:** JSON Schema in `packages/contract/schema/`; zod validators and TypeScript types in `packages/contract/src/generated/contract.ts`. After changing a model, run `make contract`. `make test` fails if the generated files are stale.
- **Fixture matches:** `packages/contract/fixtures/`, rebuilt by `make fixtures`: three synthetic matches (`synthetic: true`) with a shared made-up roster. They link to our real 2026-12-02 video, but their events don't match that footage.
- **Validation:** `uv run saha contract validate <match folder>` checks every file against its schema, then the cross-file rules described below.

## Files

| File | Published | Contents |
|---|---|---|
| `roster.json` | yes | Our players: id, display name, shirt number, positions. Real names live only in the website database. |
| `match.json` | yes | Date, opponent, score, periods (YouTube id and offset), source video, pitch geometry, participants, coverage segments, pipeline info |
| `events.json` | yes | Every event, ordered by `(period, t)` |
| `stats.json` | yes | Per-player and per-team stats, plus the thresholds used |
| `positions.json` | yes | Downsampled positions for heatmaps and the minimap |
| `quality.parquet`, `tracks.parquet`, `ball.parquet` | no | Internal pipeline files that stay on the Mac or Drive. Row schemas are in `schemas/internal.py`; their times are video seconds. `quality_samples.parquet` holds the coverage pass's per-sample measures, for tuning. |

## Conventions

**Null** means "not measured" or "not reliable for this match". It never stands in for zero and is never a guess.

**Identity.** Each of our players has a stable roster `player_id` (`pl07`). Within a match, every player is a participant with a `ref`: `us:<player_id>` for our players and `opp:<shirt>` for opponents (`opp:u1` when the number is unreadable). Events and stats refer to refs, and `match.json` lists them. If a player can't be identified, the event has `player: null` and still counts toward the team total.

**Time.** Every event has a `period` (1 or 2, with up to 5 allowed for extra time) and `t`, the seconds since that period's kickoff. `youtube_t = period.youtube_offset_s + t` is the exact moment in that period's YouTube video (`period.youtube_id`). `t_end` marks the end of actions that take time: when a pass arrives, or when a carry or duel ends. `frame` traces the event back to the processed video.

**Coordinates.** Positions are in meters on our pitch, with the origin at a corner, x along the length and y across the width. **Everything is in the our-attack frame: we attack toward +x in every period** (x = 0 is our goal line). This keeps a player's touches from both halves on one map, with the halftime switch already removed. `match.json` records which way we actually attacked in the venue's raw coordinates (`our_direction` per period). To show something from the opponent's side, use `mirror()`. For 0–1 fractions of the pitch, use `normalize()`. Both are exported from `@saha/contract`. Pitch dimensions are in `match.json` under `pitch`, along with the `measured` flag.

**Coverage.** `match.json` splits every period into back-to-back segments: `good`, `ball_lost`, `off_pitch`, `blurry` or `replay_or_cut`. Until the ball detector exists (M2), `ball_lost` is never produced and `good` means "the pitch is in view and clear": our camera keeps the pitch in view even when it has lost the ball. **Automatic events can only exist in `good` footage**, and validation enforces this. Anything the camera missed can only come from a person. For example, a goal entered from the match sheet has `source: human` and no location.

**Trust.** Every event has a `confidence` (0–1), a `source` (`auto` or `human`) and a `verified` flag. Human-entered events are always verified, and human corrections override automatic ones.

**Synthetic data.** `match.json` has `synthetic: true` for fixtures and demo data. Never mix these into real stats; the production import endpoint should reject them.

## Events

| type | subtype | outcome | Notes |
|---|---|---|---|
| `touch` | – | – | Every ball touch: the touch map ("Topla buluştuğu alanlar") |
| `pass` | `open_play`, or the restart: `kick_off`, `kick_in`, `corner`, `goal_kick`, `free_kick`, `penalty` | `complete`, `intercepted`, `out` | `recipient` is the intended teammate, when known. Cmp% = complete ÷ all passes |
| `carry` | same as pass | – | From (x, y) to (end_x, end_y) |
| `shot` | same as pass | `goal`, `saved`, `off_target`, `blocked`, `woodwork` | On target = goal or saved. Has `xg` |
| `own_goal` | – | – | Counts for the other team |
| `save` | – | – | By the goalkeeper; linked to the shot |
| `duel` | `ground`, `aerial` | `attacker_won`, `defender_won`, `contested`, `foul` | `player` is the ball carrier, `opponent` is the defender, `team` is the carrier's team |
| `interception`, `recovery`, `block`, `clearance` | – | – | |
| `foul` | – | – | `opponent` is the player who was fouled |
| `card` | `yellow`, `red` | – | From the match sheet |

A restart isn't a separate event. It is the subtype of the pass or shot that restarts play. `via_wall` marks a ball played off the boards, where it stays in play (the net above them is out; captain, 2026-12-13). The fixtures don't set it. `related_event_ids` link events together, for example a pass to its touch or a save to its shot.

### Duels: a dribble and a tackle are the same event

| Outcome | Ball carrier gets | Defender gets |
|---|---|---|
| `attacker_won` | dribble, dribble won | tackle, dribbled past |
| `defender_won` | dribble | tackle, tackle won |
| `contested` | dribble | tackle |
| `foul` | dribble | tackle (plus a `foul` event, for review) |

The executable version of this table is `ml/saha_ml/stats/counts.py`.

## Stats

`stats.json` holds the following per player, per match:

- `counts`: touches, passes, passes_completed, shots, shots_on_target, goals, dribbles, dribbles_won, tackles, tackles_won, dribbled_past, saves.
- `per44`: the same stats per 44 observed minutes. Null when the player was observed for less than `settings.rate_min_observed_min`.
- `observed_min`: minutes the player was on the pitch while the footage was good. This is the basis for every rate.
- `distance`:
  - `visible_m`: distance covered while in view.
  - `minimum_m`: `visible_m` plus straight lines across the gaps. The player ran at least this far.
  - `estimated_m`: observed pace × time on the pitch. Only given when `visibility_pct` is at least `settings.distance_estimate_min_visibility_pct`.
  - `scale`: `estimated` until the pitch is measured.

  Always show distance with its qualifiers, e.g. "≥ 3.1 km (est. 3.8 km), 72% visible", never as one bare number.

Team entries hold totals (including unidentified players), goals (which must equal the score) and possession % over good footage.

For season numbers, sum the counts and the observed minutes, then divide. Don't average per-match rates.

## Positions

`positions.json` has an `fps`, then for each period an `n_samples` and a list of `tracks`. A track covers one participant (or `ball`) over a run of samples. Value `j` of a track is sample `start + j`, at time `t0 + (start + j) / fps`. A player gets one track for each spell on the pitch, and `x`/`y` are null while they are out of view.

## Versioning

`schema_version` is a literal (`0.1.0`), and the validators reject every other value. To change the contract: bump the version, then run `make contract` and `make fixtures`. A breaking change also needs an ADR and a migration for matches already published. Ask the captain before changing the contract (brief §1).

## Differences from brief Section 6

These were decided while defining the contract in Phase 0 and are open to change at review.

1. **One coordinate frame for everything** (we attack toward +x), instead of normalizing per team. The maps on a player's profile then never need rotating.
2. **Normalized 0–1 coordinates are computed by `normalize()`, not stored,** so the two versions can never disagree.
3. **Coverage segments are published in `match.json`**, because the coverage bar needs them. `quality.parquet` stays internal.
4. **New fields and files:** `roster.json` (the fixtures need names), the `positions.json` layout, the `synthetic` flag, `period` with per-period `t`, `t_end` and `recipient`.
5. **`player_id` / `opponent_player_ref` became participant refs** (`player`, `recipient`, `opponent`), so our players and opponents are referenced the same way.
6. **Restarts are subtypes, not separate events.**
