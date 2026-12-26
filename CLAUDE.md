# CLAUDE.md

Video analytics for our amateur 6v6 (halı saha) team. An offline ML pipeline (`ml/`, Python) turns match videos into events and stats, and a website (`apps/web/`, TypeScript) shows them. **The spec and the plan are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** Read it before starting a phase.

## Current phase

**M4 (teams + identity) started on 2026-12-23** on branch `phase-m4`. Phase 0, M1, W1, M2 and M3 are merged into `main` (M3 in PR #6).

- **Goal:** know who is who. Each track piece gets a team (ours, the opponent's, or the referee), the goalkeepers are found, and our players get their names. **Opponents aren't identified for now** (captain, 2026-12-23, again 2026-12-24): only our players are grouped, named and checked, and identity accuracy is our team's.
- **Done when** (brief): identity accuracy is reported on the golden match, and the captain can fix the remaining errors in a few minutes per match.
- **Plan (proposed 2026-12-23; brief §7.6):**
  1. **Teams:** cluster kit colours per match on each person's shirt (turf masked) and vote per track piece. Goalkeepers by position and colour, the referee as their own colour. This fixes M2's yellow referee and M3's role flicker. OpenCV's k-means, so no new library.
  2. **Re-identification by look is the main signal** (captain, 2026-12-23): players are often far, running, or turned away, so numbers are rarely readable. Each piece gets an appearance embedding. Pieces are grouped into players per match under constraints: two pieces seen at the same time are two people, the team must match, and at most 7 a side. The captain names a group once, and a gallery carries the names to the next match. A fine-tune on confirmed pieces comes later. First, compare embedders on a free check: frames of one piece are the same person, and pieces seen together in a team are different people.
  3. **Shirt numbers** are an extra vote where one is readable. Only 30% of player boxes are 150 px or taller (2026-11-11), and many of our shirts have no number. Two of our players wear the same number on different shirts (captain, 2026-12-24), so a number is a vote alongside the look, never an answer alone. A recognition model may bring a license to check (ask first).
  4. **`saha review identities`:** a local page listing pieces (thumbnails, suggested name, confidence) to confirm or fix. Corrections are saved as training data.
  5. **Identity accuracy on golden:** its pieces are labeled through that tool, pre-filled for the captain to check.
- **The final model report (promised 2026-12-25, delivered the same day):** `data/reports/final/2026-12-25_models/index.html` (never git: frames and names). It covers people detection, the ball, player identification, teams and the pitch, each with its latest measured figures and pictures of a right call and the mistakes on golden. It also has three 30 s identity videos, one per checked match, chosen only so that together they show all 13 rostered players (`saha render identities`). By eye, on 8 of the 17 golden frames where the ball path places a ball that isn't labeled, the yellow ball is there: the labels likely missed it, so golden ball precision (90.2%) understates. The labels are left as they are unless the captain re-checks those frames.
- **Needed from the captain:**
  - golden: our team was checked and saved (2026-12-24). Left: about 6 small rows (1–2 pieces each) under the page's new "Maybe ours" (`cd ml && uv run saha review identities 2026-10-21`), then `saha identity eval 2026-10-21` again;
  - one rostered player wasn't found on golden: did they play, and how do they look?
  - golden had all our players that day (captain, 2026-12-24). `2026-11-11` and `2026-11-26` are checked too (11 and 10 of our players named). **The captain doesn't want to label every match** (2026-12-24): the aim is names filled automatically (numbers and looks), with only unsure rows to check. No more full checks are asked for now; the next matches open pre-named;
  - our kit in a new match only if it isn't white (a new match takes the team in white as ours);
  - open on the crop sheets: is `2026-11-26` kit 6 (white, not in the captain's list) ours? And the two crops read by eye: `2026-11-26` #73 (the referee) and `2026-12-09` #73 (their keeper).
- **Carried over from M3:**
  - per-player visibility, which needs identities;
  - swaps between players side by side (across teams: step 1; within a team and short ones: step 2's cuts by look);
  - retraining the keypoint model on the 8 renamed labels;
  - `boundary_inset_m` (row L of the measuring sheet, optional).
- **Step 1 done (2026-12-23): the teams stage** (`--stage teams`, `configs/teams.yaml`, `saha_ml/team/`; docs/evaluation.md "Teams from kit colours"):
  - **Kits per piece, not per box:** each box's shirt and shorts pixels go into a palette histogram, and pieces are grouped into 8 kits. Team A is the biggest kit, team B the biggest kit 30+ ΔE away, and the rest go to the nearer team.
  - **The referee:** a kit worn by one person at a time near the halfway line, or any piece the detector mostly calls the referee.
  - **Keepers:** a piece the detector mostly calls the keeper, near a goal. It plays for the team defending that goal in that half; halftime is found where the teams' mean x flips sign (19–24 min on all five matches).
  - **Swaps across teams:** a piece is cut where its kit changes for about 2 s, which catches swaps the motion cut missed. 112–188 cuts a match; by eye 13–15 of about 20 are real swaps.
  - **Role cuts:** a piece is also cut where the detector's call (player, keeper, referee) changes for 2 s or more, if the two sides' kits differ or one side has no colour. This catches a keeper or the referee swapped with a teammate near the goal. 48–99 cuts a match; by eye 16 of 20 are real swaps on `2026-11-26`, 10 of 20 on `2026-12-09` (the referee's colourless close-ups).
  - **The unit M4 names is now the teams stage's piece** (`teams/boxes.parquet`, one row per people row).
  - **By eye** (training matches, 60 pieces each): 166 of 171 on the right team (97%).
  - **The captain's answers** on the four training matches' crop sheets (2026-12-23) are kept per box in `data/matches/<id>/labels/teams.json`. Each teams run scores itself on them (`labels_check` in `teams.json`, and the accuracy history):
    - with role cuts, the 17 flagged team crops went from 9 to 11 right, and the 7 "not a keeper" crops from 1 to 7;
    - the 430 shown and not flagged went from 430 to 429 right;
    - the 6 still wrong are short mixed pieces and odd shirts, left for re-identification.
  - **Review:** the minimap colours people by team. `review/teams_kits.jpg` holds a crop sheet per kit, each crop tagged with its own piece's team and role.
  - **Which team is ours:** the captain says, white on every match so far, kept with the labels. A match without the captain's answer takes the team nearest our usual white shirts (`our_usual_shirts_cielab` in `teams.yaml`; right on all five), so a new match opens pre-named.
- **Step 2 built (2026-12-24): appearance and grouping** (`--stage appearance --stage identity`, `configs/identity.yaml`, `saha_ml/identity/`; docs/evaluation.md "Who is who by look"):
  - **Crops:** up to 12 per piece from the full video, spread over its time (15–19 thousand a match, about 1 min).
  - **The embedder:** a head on frozen colour histograms + SigLIP base (Apache-2.0, via `transformers`), trained on free labels (crops of one piece: one person; pieces of one team seen together: two). `models/identity-head/2026-12-24_v1/`; on a training match the stage uses the head trained without it.
  - **Free check, each match held out:** AUC 0.913 and rank-1 81.7%, against 0.838 and 61.0% for the features joined. Colour alone beat every pretrained model (DINOv2 small and base, SigLIP).
  - **Swaps inside pieces, by look:** a piece is cut where its crops' look changes by 0.3 or more (2 or more crops a side), at the frame where another person covers its box most. A part that looks like the other team moves. 39–69 cuts a match; by eye 16 of 20 (`2026-11-11`) and 17 of 20 (`2026-12-09`) are real swaps, many across teams; team moves 22 of 24 right. A later part is numbered piece + 100 × its part.
  - **Grouping:** average linkage per team, never across "seen together" or "too far to reach in time". The bar is the 0.7 quantile of seen-together similarities. Free check: 60.9% of split pieces rejoined, 2.0% of hidden two-people pairs wrongly joined. 21–37 groups per team on the five matches.
  - **Review page** `saha review identities <match>` (localhost): name, move, merge, and a bin for pieces holding two people; each row suggests the row it looks most like that it could still join (one-click merge). Save writes `labels/identities.json`. Pre-filled on all five matches, golden too. It opens on our team; **"Maybe ours"** lists rows filed under the opponents or the referee that look nearer our team than theirs, each with the named player it looks most like (one-click move, or "not ours", saved).
  - **The roster** is in `data/roster.json` (2026-12-24, never in git): 13 players, with shirt numbers where worn (only sometimes) and a few looks (a keeper's colour, distinctive shirts).
  - **Identity accuracy on golden, our team** (2026-12-24, the captain's check of the pre-filled groups, 116 corrections, then one more move): 48.6%, purity 94.6%, completeness 48.8%; 11 people were in 30 groups. The stage rarely mixes our players but splits each into about 3 groups. The all-teams figure (75.1%) scores the unchecked opponents' groups against themselves, so it isn't a measure. About 6 small rows under the opponents or the referee still look like ours (the keeper's colour among them): not yet in the labels.
  - **Gallery** (`gallery` in `identity.yaml`): every match's saved names, golden's too (captain, 2026-12-24: "let's find people from the rest of the games"), are suggested on the other matches' groups of our team; a match's own names never suggest its own. Looks compare across matches with the head trained on all of them. A name can go on several rows (a split player), never on two seen together for more than 20% of the shorter one's frames, and only where one player clearly stands out (margin 0.15): in our plain white kit the right and wrong rows score alike (0.07–0.09 on `2026-11-11`). So it finds the keeper and the distinctive shirts: 3–4 rows a match, 13 checked by eye, all right. On the page, "Accept all" takes them, and rows given the same name merge (the eval scores them as one person). The plain white shirts need numbers (step 3) or the captain. **Measured** (2026-12-24, each labelled match named from the other one only): 15.4% of our players' boxes named right on `2026-11-11` (from golden), 11.8% on golden (from `2026-11-11`).
  - **Open:** the head retrained on the cut pieces; motion linking of pieces; a part that is the referee stays with its team.
- **Step 3 built (2026-12-24): shirt numbers** (`--stage numbers`, `configs/numbers.yaml`, `saha_ml/numbers/`; docs/evaluation.md "Shirt numbers"; the captain agreed to PARSeq, 2026-12-24):
  - **The reader:** PARSeq base (Apache-2.0; its model code copied into `saha_ml/numbers/parseq/` with LICENSE and NOTICE, output identical to the original's; weights in `models/parseq/`, hash checked) on two torso windows of every crop, about 70–90 s a match. Per crop the most confident 1–2 digit read. Zero-shot, no training on our footage yet.
  - **The vote:** a group of our team takes its most read number with 5+ reads at confidence 0.9 and half its reads; the roster names it. A shared number (two of our players wear 10) is named by look only if one wearer clearly stands out, else the page offers the wearers as one-click choices.
  - **Names given automatically, each labelled match named from the other only** (the share of our players' boxes named right): golden 11.8% by look alone → **23.8%** with numbers (never tuned on); `2026-11-11` 15.4% → 43.2% (the vote was tuned there). Names given were right in 16 of 17 groups; the miss is a group mostly of one player holding another's pieces.
  - **Open:** more reads per player (12 crops a piece now; golden reads 2.2% of crops confidently, `2026-11-11` 3.6%), and the reader trained on our shirts with labels from names and the roster.
- **The look model taught with names (2026-12-24;** docs/evaluation.md "A look model taught with the captain's names"):
  - `2026-11-26` checked by the captain: our team 62.0% identity accuracy, purity 96.0%, completeness 62.0% (14 people in 29 groups).
  - **Head v2** (`identity-head/2026-12-24_v2`, `head.names`): half its batches are named players from `2026-11-11` and `2026-11-26` (same name one person, two names two people), never golden. Free check unchanged (AUC 0.905, rank-1 81.8%).
  - **Names use it** (`gallery.embedder: head-names`); the stage still cuts and groups with v1, so saved labels (keyed by its pieces) stay valid. A training match is named in the space of the copy trained without it, for every match.
  - **Names given automatically,** each match from the other two labelled ones: golden 23.8% → **32.8%**; `2026-11-11` 37.7% → 46.1%; `2026-11-26` 43.0% → 57.0%. Same bars (0.85, margin 0.15): lower margins name players never taught (only on golden) wrongly.
  - Typed names take the roster's spelling (`saha_ml/identity/roster.py`).
- **Numbers on every box (2026-12-24;** docs/evaluation.md "Shirt numbers on every box"): the numbers stage also reads every croppable box of our team at full resolution (`boxes` in `numbers.yaml`; 31–39 thousand a match, about 4 min), 2–5× the confident reads; the vote kept its settings.
  - A clear look overrides a number (the keeper's shirt reads an outfield player's number), and a shared number is settled by look only at similarity 0.85+ (a player in another shirt looks like neither wearer).
  - **Names given automatically:** golden **45.2%** blind, 53.1% after the shared-number bar (added after seeing golden's 3 wrong names; training matches unchanged); `2026-11-11` 50.7%; `2026-11-26` 78.5%. Names given right: golden 13/13 (4 offered as a choice), `2026-11-11` 15/16, `2026-11-26` 18/18.
  - **Open:** players the head wasn't taught (named only on golden) stay unnamed by look; the stage's grouping with the taught head (needs a way to keep saved labels valid when cuts change).
- **The number reader taught our shirts (2026-12-24;** docs/evaluation.md "The number reader taught our shirts"): `saha numbers train parseq-ours` → `models/parseq-ours/2026-12-25_v1/` (`model.tuned` in `numbers.yaml`; on a match it was taught on, the copy taught without it reads). About 17 min on the Mac for the whole run.
  - **Labels with no labelling:** a box of a player the captain named, whose roster number the zero-shot reader finds 0.6+ likely on a window (and no other number confidently), is labelled with it: 1,540 boxes on `2026-11-11`, 945 on `2026-11-26`. A decoy number would pass on 52 each. The zero-shot reader's confident reads of other text are a third of each batch. Torsos are cached per box (`identity/number_torsos.parquet`, about 1 min a match).
  - **Short:** 100 steps. 500 read our numbers everywhere. The bar moves to 0.95 for it (0.9 zero-shot).
  - **Left out in turn:** own number read on 1,034 → 2,099 boxes (`2026-11-11`) and 564 → 1,482 (`2026-11-26`); another number 347 → 423 and 264 → 322; groups numbered right 9 → 13 on both, wrong 3 → 3 and 1 → 2 (mostly the keeper's green shirt, which reads 7; the look overrides it).
  - **Names given automatically:** golden 53.1% → **56.1%** (blind to the reader); `2026-11-11` 50.7% → 60.1%; `2026-11-26` 78.5% → 79.3%. Names given right: golden 14/14 (4 offered as a choice), `2026-11-11` 18/19, `2026-11-26` 18/19; both misses are rows mixing two or three of our players, named after one of them.
  - **Open:** every new checked match adds labels (more numbers and players); a question for the captain: is there a 7 on the keeper's green shirt?
- **Per player (2026-12-25,** `saha identity players`; the report stays in `data/reports/identity/`, since it names players): over the three checked matches, each named from the other two, our players' screen time is named right 65%, offered as a choice 7%, named wrong 1%, blank 27%; a name given is right 97% of the time. The keeper, the distinctive shirts and well-read numbers are named 88–100%; the weak players (0–46%) are mostly left blank, not named wrong: those on only 1–2 checked matches, or whose number is rarely read. The least trusted name is right 75% of the time when given (a player whose rows absorb three teammates).
- **Teaching page (2026-12-25,** `saha review teach`, `saha_ml/identity/teach.py`): to add examples of weak players without full checks. 131 questions from `2026-12-02` and `2026-12-09`, skipping pieces whose row is already named that player. Yes answers become named pieces (head, gallery, number reader), No answers "not this player" pairs for the head. Unchecked matches are never scored.
- **Taught with the captain's answers (2026-12-25;** docs/evaluation.md "Teaching the models our players"): round 1, 131 answers (24 yes, 107 no).
  - **Golden leaked into round 1's questions** (the page's gallery held golden's names): 39 questions wouldn't have been picked without them (8 yes). They stay in `teach.json` under `picked_with_golden`, never taught. The 75.5% golden and 73% per-player figures first reported were inflated by them; with the clean answers golden stays at 56.1%. Golden is now kept out of the page entirely.
  - **After the fix, before round 2:** look head v2 (`head-names`): golden 56.1%; per player named right 64%, right when named 96%. Head v3 (`head-taught`) isn't used; reader v2 was a wash.
  - **Number 10** (captain, 2026-12-25: common on other teams' white shirts our players wear): `common_numbers` in `numbers.yaml`. A group's 10 vote counts only if its look is most like a 10 wearer; else the look alone names it. Ignoring 10 instead dropped the three matches 69.2% → 62.7% and one wearer 60% → 0%; this rule changed nothing on them.
  - **Round 2 (2026-12-25):** players under 70% named right (`teach.focus_below`), up to 20 questions each: 107 for 7 players (one is seen only on golden: no look to search with). Every crop shown; a crop showing someone else can be removed (`not_frames`): the head learns it as not that player, the gallery and the reader drop it. 135 answers (42 yes, 28 crops removed).
  - **Kept after round 2:** head v5 (`head-round2`, taught 45 yes and 153 no clean pieces and the removed crops) with `gallery.taught: false` (the yes pieces teach the head but aren't looks), chosen on the training matches (58.5% `2026-11-11`, 87.0% `2026-11-26`). Reader v3 was another wash; v1 stays. **Golden, scored once: 56.1% → 62.2%** named right. Per player: named right 64% → 69%, right when named 97%.
  - **Round 3 (2026-12-25):** the captain chose the players to teach (the four missed most, and the two sharing 10, "identify them by looks": people change shirts): 102 questions. Shared-number wearers get the pieces that look most like them first; a number read no longer picks a question where the piece clearly looks like someone else (the keeper's shirt reading 7). 103 answers (32 yes, 21 crops removed).
  - **Round 3 didn't help:** head v6 (`head-round3`) averaged 68.2% on the training matches over 3 seeds, against 71.3% for v5. **v5 stays**, and golden wasn't re-scored.
  - **Round 4 (2026-12-25):** three players with the fewest examples (captain's choice). Rows already named a chosen player are asked too (`teach.per_group_asked`). 46 answers (40 yes, checked by eye on crop sheets: right). One of the three is never read on either unchecked match: their data needs a new match.
  - **The strip can be fixed** (captain, 2026-12-25: other people showed in a player's top strip). A crop removed there, or its piece answered "no", is saved to that checked match's `labels/teach.json`, never to its `identities.json`. It is then left out of the look head (taught as not that player), the gallery and the number reader. Eval scores are unchanged.
  - **Round 5 (2026-12-25):** every player (`saha review teach --all`), plus the strips and the quick crops. The captain said "this should be enough data". Answers over rounds 1–5: 784 on the two unchecked matches (445 yes) and 446 quick-crop rows (402 yes); labels copied to the private Drive folder.
  - **Kept after round 5: head v7** (`head-round5`, rounds 1–5, strip fixes, quick crops) with `gallery.taught: true`. On the training matches, mean of 3 seeds, 78.0% (65.8% / 90.2%) against v5's 71.3%; every v7 seed beats every v5 seed. **Golden, scored once: 62.2% → 78.2%** named right. Per player: named right 69% → 78%, blank 24% → 19%, right when named 97%. One player fell from 89% to 66% (their rows on `2026-11-26` are named after a teammate). The shared-number lead is still to be measured (the training matches have two such rows). The number reader isn't retrained on these answers yet (v2 and v3 were washes).
  - **Round 6: the weakest player still playing** (captain, 2026-12-25; one player no longer plays, one came to 1–2 matches, so not needed). He wears a white shirt with an orange 3, and on 2026-12-09 and 2026-12-16 a national team's 10 that a teammate wears on three matches. 49 answers (32 yes) with quick crops of 2026-12-09 and 2026-12-16. Head v8 didn't beat v7 (74.8% against 78.0% over seeds, one borderline row), so **v7 stays**; `gallery.quick` (quick crops as looks) changed nothing, so it's off. The roster's `also` can list a second shirt's number; for him it cost 2 points on the training matches (a mixed row became a choice), so his entry doesn't use it.
  - **Grouped by the taught head (2026-12-25):** pieces are cut by `embedder` (v1, so saved labels stay valid: same pieces on all five matches) and grouped by `group_embedder: head-round5` (v7). Training matches: identity accuracy 43.9% → 63.0% and 62.0% → 64.9%, names given right 78.7% → 81.9% on average. **Golden, scored once: identity accuracy 48.6% → 60.2%, names given right 78.2% → 96.5%.** Per player: named right 87%, blank 10%, right when named 97%. That player went from 46% to 80%. The earlier outputs are kept in `data/matches/<id>/identity_grouped_by_head/`.
  - **More matches from the channel** (captain, 2026-12-25: "you can take any videos from here but do it organized"): `saha videos catalog` lists every video and its use in `data/videos/catalog.md` (never in git: titles name the team).
  - **Quick crops, not whole matches, for finding people** (captain, 2026-12-25: "there has to be a faster way"): `saha identity quick <match>` runs the detector on one frame a second, about 15 min a match instead of about 8 h. The teaching page shows each player rows of the crops that look most like them. Answers are per crop (`labels/quick.json`) and teach the look head (a yes row is one person at many moments). `2026-09-23` (a player missing from the unchecked matches plays) is the first. Looks from other matches (other clothes) can miss a player, so the page also builds rows from the crops kept as him on the same match, and shows "people in this match" (look groups) to pick him from. Rows are 15 s apart and never within 15 s of a crop already kept, and at most 5 follow-ups come after a yes, stopping at a no (captain: "it keeps going for forever and brings the same pictures"). `2026-12-16` and `2026-12-23` have quick crops too. Its whole-pipeline run was stopped after a minute; the saved minute is kept and resumable.
  - **Clips: other shirts, every angle (2026-12-26;** docs/evaluation.md "Clips of the matches not used yet"; captain: "include as many examples of people with different shirts and looks", "from the back as well"). `saha identity clips` downloads five 30 s clips of each of 10 channel matches not used yet and follows each person through a clip (a cautious linker that ends a track rather than guess). `saha review clips` groups the tracks by look and the captain named them (9 matches; `2026-08-26` never named). **The test match is `2026-10-28`** (captain's choice; `test_matches` in `golden.yaml`): never taught, kept out of the gallery and the quick answers, scored by `saha identity eval-clips`.
    - **Kept: head v9** (`head-clips`, `head.clip_tracks`: a track is one person, two tracks alive together are two) with the gallery's margin 0.15 → **0.05**, chosen on development data only (`2026-09-02`'s clips held back, 11-11 and 11-26, 3 seeds): mean named right 62.3% → 87.5%, mean wrong 1.6% → 2.8%. The margin was the blocker: v7 already ranked the right player first on every group there.
    - **Test match, scored once:** named right 71.2% → 78.7%, wrong 0.0% → 4.7% (one player's crops named after a teammate he's often mixed up with), blank 28.8% → 16.7%. **Golden, scored once:** 96.5% → 96.5% (all 22 groups already named, same names; its misses are two-people groups). Per player over the three checked matches: named right 87% → 91%, wrong 2% → 4%, blank 10% → 6%.
    - **Kept apart (2026-12-26;** docs/evaluation.md "Kept apart"; captain: "I don't think there is any benefit to keeping them in one group"): every miss on the test match was a row mixing two of our players. `group.apart`: two pieces or clip tracks that each clearly look like a different named player (0.90+, lead 0.05+, 6+ crops) are never one group, on full matches and clips. Chosen on development data only (3 seeds): mean named right 87.5% → 91.6%, wrong 2.8% → 1.5%. The identity stage re-run on all five (groups before in `identity_before_apart/`). **Test match, once:** 78.7% → **99.6%** named right, wrong 0.4%, blank 0%. **Golden, once:** 96.5% → 96.1% (a split-off row of one player left blank; no new wrong names). Per player: named right 93%, wrong 2%, blank 5%.
    - **Open:** grouping with v9 (the stage groups with v7); the strangers named on the clips (9.1% on `2026-09-02`'s).
  - Round 1 also found: on `2026-12-02` someone else wears one of our players' numbers; two players' numbers are never read on `2026-12-02` or `2026-12-09` (did they play?). The new match `2026-12-23` would add data (about 7 h on the Mac; captain: not now, 2026-12-25).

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
  - Five are ingested: `2026-12-02`, `2026-11-26`, `2026-11-11` and `2026-12-09` for training, and `2026-10-21`, the golden match (`ml/configs/golden.yaml`).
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
| `cd ml && uv run saha run-match <id> --stage detect --stage ball-model --stage track [--start S --duration D]` | Detects (saved per minute, resumable), runs the ball model in `track.yaml` (`ball_model.run`; also per minute) and tracks people (BoT-SORT, with the camera's movement measured once on the proxy) and the ball over a match or an excerpt; a full match's detection runs in Colab. `saha render tracks <id> [--start S --duration D]` draws the review video |
| `make sample-frames NAME=… COUNT=… HOLDOUT=…` | Picks varied frames to label into `data/datasets/`; `HOLDOUT` more go to `<name>-holdout`, labeled from scratch and never trained on. Golden labels: `saha sample-frames --name … --golden` (an even grid). `--pitch` makes frames for pitch keypoints, which `saha cvat push` sends to the pitch project |
| `cd ml && uv run saha ball sample-clips --name … --fast N --crowded N --open N --near N --foot N --holdout N [--match <id>]` | Picks 3-second clips from tracked matches for labeling the ball (one point per frame; from a test match, every clip goes to one held-out dataset; `foot` clips need `saha ball find-feet <run>` first, which runs a ball model over the training matches for moments where its dot is on a player's feet while the detector saw the ball elsewhere); `saha ball prefill <dataset> [--model <run>]` pre-fills them from the ball path (rebuilt with a ball model's dots, with `--model`) and the detector's confident sightings; `saha cvat push`/`pull` handle them (one CVAT job per clip) |
| `cd ml && uv run saha ball train <run> [--dataset …] [--resume <run>/<folder>]` / `saha ball eval [--model <run>] [--on validation]` | Trains the multi-frame ball model (WASB's network) on the labeled clips (`--dataset` picks other ones, e.g. to compare with less data; `--resume` continues a stopped run from its `last.pt`), in Colab with `notebooks/colab/train_ball.ipynb`; scores the ball path, the detector's ball and trained models on the held-out clips, plus the path rebuilt around each clip with and without the model's dots (report in `data/reports/ball/`); `--on validation` scores one model on its own validation clips instead, with its dots starting ball tracks and not, to choose the ball step's settings |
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
| `cd ml && uv run saha numbers train <run> [--match …]` | Training matches with the captain's names only, never golden: teaches the shirt-number reader our shirts (`tune` in `configs/numbers.yaml`). Labels come from the names and the roster where the zero-shot reader finds the number likely; torsos cached per box from the video (`identity/number_torsos.parquet`). Each match left out in turn and checked, then taught on all (`models/<run>/<date>_<tag>/`: `reader.pt`, `reader_without_<match>.pt`); into the accuracy history. `model.tuned` in `numbers.yaml` makes the numbers stage use it |
| `cd ml && uv run saha identity bakeoff [--only <embedder>]` / `check-grouping [--embedder …]` / `train-head <run>` | Training matches only: embedders on the free check (crops of one piece vs pieces seen together; report in `data/reports/identity/`); the free grouping check (split pieces rejoined, hidden pairs wrongly joined); the head on frozen features, trained leaving each match out, then on all (`models/<run>/<date>_<tag>/`). All go to the accuracy history |
| `cd ml && uv run saha identity quick <match> [--force]` | Finds our players fast, without the whole pipeline: the detector on one frame every `quick.every_s` seconds, each confident player or keeper cut out and embedded (`data/matches/<id>/quick/`; about 15 min a match). The teaching page (`saha review teach`) then shows each player rows of the crops that look most like them; answers go to `labels/quick.json` and teach the look head. Never golden |
| `cd ml && uv run saha identity clips <match>... [--download-only] [--force]` | More shirts, looks and angles from the channel's matches not used yet: a few 30 s clips of each (`clips` in `identity.yaml`) downloaded to `data/videos/<id>/clips/`, each person followed through a clip (the detector on every 3rd frame, a cautious linker), crops every 0.4 s stored as quick crops with their track (`data/matches/<id>/quick/`; about 10 min a match). Golden never; a test match (`test_matches` in `golden.yaml`) gets crops but never teaches |
| `cd ml && uv run saha review clips [--port 8767]` / `saha identity eval-clips <match>` | A local page naming the clips' people: per match, tracks grouped into people by look and pre-named where the gallery is sure; every change saved to `labels/clips.json`; a match marked done becomes quick answers that teach the look head and the gallery. `eval-clips`: a named clips match (the test match) named as a new match's would be, against the captain's names; report in `data/reports/identity/clips_eval_*`, into the accuracy history |
| `cd ml && uv run saha videos catalog [--channel URL]` | Every video on our channel and what it is used for (test, training checked, training unchecked, being processed, not used), derived from `golden.yaml` and the data: stages run, labels saved, the date played (from the title or description). Written to `data/videos/catalog.md` and `catalog.json` (never in git: titles name the team); the channel is remembered there, and notes typed in `catalog.json` are kept |
| `cd ml && uv run saha review identities <match> [--port 8765]` / `saha review teach` / `saha identity eval <match>` / `saha identity players [--match …]` | A local page to name and fix the identity stage's groups; Save writes `data/matches/<id>/labels/identities.json`. Then identity accuracy against those labels (purity, completeness, one-to-one), golden into the accuracy history. `teach [--player NAME ... | --all]` (port 8766): per player named right under `teach.focus_below` (the latest `players` report) or each `--player` (names on the command line, never in a config), yes/no questions about pieces of unchecked matches that may be them, by look or a read number (golden never picks, ranks or shows anything); every crop shown, and one showing someone else can be removed before a yes; each answer is saved at once to that match's `labels/teach.json`, and the look head, the gallery and the number reader learn from them (retrain to use). `players`: per player of our team on every match with saved identities, each named from the others only: named right, offered, named wrong, blank, right when named, rows, number reads, who they're mistaken for (`data/reports/identity/players_<time>/`, never in git: it names players) |
| `cd ml && uv run saha render identities <id> --start S [--duration 60]` | Review video of who is who as a new match gets it: each box named from the other matches only, before any fixing, coloured against the captain's saves (green right, yellow a choice including the right one, red wrong or one of ours put on the other team, grey no name, white unchecked), with the running tally on top. Written to `data/matches/<id>/review/identities_<start>s.mp4`, never in git (player names) |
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
