# Project facts

The facts the build relies on: the brief's Section 3 answers, plus what has been confirmed since. When an answer changes, update the row and its date.

## Confirmed

| Topic | Fact | Source |
|---|---|---|
| Format | 6v6: 5 outfield players + 1 goalkeeper. Never more than 6 per team on the pitch | Brief §3 |
| Match length | 2 × 22-minute halves. Rate stats are per 44 minutes | Brief §3 |
| Restarts | Kick-ins, no throw-ins. A kick-in pass counts as a pass | Brief §3 |
| Offside | None | Captain, 2026-12-03 |
| Venue | Almost always the same venue and camera spot. US-style indoor arena: artificial turf, dasher boards (plexiglass on one side), netting above | Brief §3 |
| Shirts | Numbered. A few players wear a different T-shirt of the same colour | Brief §3 |
| Roster | Fixed, about 10–20 people. Opponents change every game; for them "Opponent #7 in this match" is enough | Brief §2 |
| Camera | Auto-follows the ball (pans and zooms) and sometimes loses it. Model unknown | Brief §2–3 |
| Footage | 10+ matches on YouTube, **one video per match** | Brief §3; captain, 2026-12-03 |
| Latest match video | 2026-12-02 quarter-final, id `yTW5cxUMdMc`: public, embeddable, 1920×1080, 30 fps, 45:29 long | yt-dlp metadata, 2026-12-03 |
| Second camera, GPS | None. Distance comes from the ball-following camera only | Brief §3 |
| Compute | MacBook Pro (Apple Silicon) for development; Google Colab subscription for GPU work | Brief §3 |
| Website | Shows stats only and embeds YouTube for moments. Hosts no video | Brief §3 |
| Commercial use | Not yet, so Ultralytics (AGPL-3.0) is acceptable for now (ADR 0002) | Brief §3 |
| Repository | Public on GitHub, no license yet (all rights reserved) | Captain, 2026-12-03 |
| UI languages | Turkish (default) and English | Brief §2 |

## Pitch dimensions: estimates, not measured

From venue photos, using a crossbar of about 2.2–2.4 m as the scale. Stored in `ml/configs/pitch/home_arena.yaml` with `measured: false`:

| Dimension | Estimate | Plausible range |
|---|---|---|
| Length (inside the boards) | 50 m | 46–57 m |
| Width | 29 m | 26–33 m |
| Goal width | 4.45 m | 4.3–4.6 m |
| Crossbar height | 2.3 m | 2.2–2.4 m |
| Centre circle radius | 5.5 m | 5–6 m |

The penalty area, full-width lines, yellow line and corner shape are **placeholders**, not estimates. They only exist so the pitch can be drawn.

**Measure before Phase M6** (when running distance goes live): length and width inside the boards, centre circle radius, distance from each goal line to the full-width line in that half, penalty area shape and size, goal width and height, the yellow line's distance from the boards, and corner shape. Every distance and speed scales with these: a pitch 10% bigger than configured reads 10% short. Counts (passes, shots, dribbles, tackles) don't depend on them.

## Open questions

Each is asked before the phase it blocks. Until then, the default applies and nothing pretends to know the answer.

| Question | Blocks | Until answered |
|---|---|---|
| Is the ball still in play when it bounces off the boards or the net? | M5 (pass logic, wall passes) | `via_wall` is never set; `ball_off_wall_in_play: null` |
| Are there corners? | M5 (restart detection) | `corner: null`; the fixture uses kick-ins instead |
| Do the original camera files still exist? They are sharper than YouTube's copy | M1 (ingest source) | Ingest from YouTube |
| Are all match videos public or unlisted (embeddable)? | W2 (YouTube moments) | Checked for the latest match only |
| Kickoff time of each half in each video | M1 (match time to YouTube time) | The fixture uses made-up offsets |
| Roster: names, shirt numbers, usual positions. Do numbers ever change? | M4 (identity), W3 (real data) | The fixture uses invented names |
| Rolling substitutions? | M4 (who is on the pitch) | The fixture assumes rolling subs |
| Knockout games: extra time? Penalty shootouts? | M6 (periods, stats) | The contract allows up to 5 periods; shootouts aren't modelled |
| Team name to show on the website | W1 | "Demo FC" in the fixture |
| Camera model | Nothing (nice to know) | |
