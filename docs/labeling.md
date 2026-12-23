# Labeling guide

How to label frames from our matches. Read it once before your first session, then keep it open. When a case isn't covered, label it the way that helps a model learn what's really on the pitch, and add the case here.

Frames come from `saha sample-frames` (see [Where the frames come from](#where-the-frames-come-from)). They show teammates and opponents, so **datasets stay on the Mac and in our private Drive folder.** Never upload them to a public service or share them outside the team.

## Starting CVAT

We label in CVAT on the Mac ([ADR 0005](adr/0005-annotation-tool.md)). Docker Desktop must be running.

```bash
make cvat-install   # once: downloads CVAT (pinned version) to ~/cvat
make cvat-up        # start it, then open http://localhost:8080
make cvat-admin     # once: creates the login and saves it in .env (CVAT_USER, CVAT_PASSWORD)
cd ml && uv run saha cvat push ../data/datasets/<dataset>   # a frame set becomes a task
make cvat-down      # stop when you're done; the labels are kept
```

In CVAT, open the task and then its job. **Your work is stored only when you save** (the Save button, or Ctrl+S); until then it lives in the browser tab. Draw a box, pick its label, and tick **Occluded** where these rules say so: hover over the box and press **Q**, and its outline turns dashed. Save often. Press F1 for the keyboard shortcuts.

CVAT only runs on this Mac (`127.0.0.1`), so nobody else on the network can open it.

## What our footage looks like

- One camera at the near-side boards, level with the halfway line. It turns left and right and zooms in and out by itself, following the ball. It's wide-angle and shows most of the pitch most of the time.
- **In the foreground:** the plexiglass boards and their posts, the "STAFF ONLY" gate, and substitutes or spectators leaning over the boards.
- **Overlays:** a wall clock (bottom left) and the camera logo (bottom right). Ignore both.
- **The ball is small:** about 12–14 px across at mid-pitch in a 1080p frame, less on the far side, and 40–80 px close to the camera. Zoom in to label it.
- Fast pans blur everything for a moment. Blurred frames are still labeled (see [Blur](#blur)).

## Round 1: boxes (Phase M2)

Four labels. Draw a box around each person or ball **inside the boards**.

| Label | Who | Notes |
|---|---|---|
| `player` | Anyone playing, either team | Includes a player taking a kick-in at the boards |
| `goalkeeper` | The designated keeper of either team | Usually a different shirt or gloves. Stays `goalkeeper` outside the box. If you can't tell, use `player` |
| `referee` | The match official | The kit changes from match to match: orange, purple (2026-10-21), yellow (2026-12-09), green or black. Never more than one per frame so far |
| `ball` | Every ball inside the boards | Set `in_play` (below) |

**Don't label:**
- people outside the boards (substitutes behind the glass, spectators, staff at the gate, anyone in the far-side seating);
- reflections in the plexiglass;
- people or balls on posters and banners;
- anything in the overlays.

The bench wears the same kit as the players, so the detector will still box some of them. That's expected: from M3, every detection is placed on the pitch map, and anyone standing outside the boards is dropped. A substitute who comes on is labeled from the moment they're inside the boards.

### People

- **Box the visible extent:** from the top of the head to the lowest visible foot, and from the outermost visible arm or leg on each side. Don't guess at hidden parts.
- **Partly hidden** (by another player, a post or the board): label anyone you can see at least about a quarter of, and tick CVAT's **Occluded** flag. A leg or a foot on its own is less than that: no box. A leg with the hip or some of the body is enough. If it's borderline, box it and tick Occluded.
- **Split by a post** into two visible pieces: draw **one** box covering both pieces, and tick **Occluded**.
- **Cut off by the frame edge:** label what's inside the frame if it's at least about a quarter of the person.
- **Crowded scenes:** one box per person, even when the boxes overlap. In a goalmouth scramble, zoom in and take your time. These frames are worth the most.

### Ball

- Label **every ball inside the boards**, including a spare ball lying by the boards during a stoppage. For each one, set the attribute **`in_play`**. It says *which ball* this is, not whether play is stopped:
  - **On** for the match ball, the one the game is played with. That includes stoppages: held for a kick-in, in the keeper's hands, waiting after a goal. It's on by default.
  - **Off** for any other ball: a spare lying by the boards, a warm-up ball, a second ball kicked onto the pitch.
  - When two balls are in view and you can't tell which is the match ball, watch the moment: the frame's `youtube` link in the dataset's `manifest.csv` opens the video there. Most frames have one ball, so there's nothing to decide.
  - Whether play is live or stopped is worked out later, from the video, by the event stage (M5).
- **Tight box** around the ball: zoom in until the ball fills a good part of the screen, and put the box's edges on the ball's edge. In the trial, half the ball boxes were far bigger than the ball, which teaches the model the wrong size. If the ball is blurred into a streak, box the whole streak.
- **Partly hidden** (behind a foot, in the keeper's hands): box the visible part and tick **Occluded**.
- **Not sure it's the ball** (a far-side white blob, a shoe, a line mark): don't label it. A wrong ball box teaches the model more harm than a missing one.
- Balls outside the boards (in staff hands at the gate, in the stands) are not labeled.

### Blur

Label what you can make out, with boxes around the blurred shape. If you truly can't tell people apart in a frame, set the frame tag **`unusable`** and move on. Don't half-label it.

## Later rounds

- **Shirt numbers (M4):** a quick pass over player crops: type the number if you can read it, or leave it empty. Numbers are never guessed from context.
- **Pitch keypoints (M3):** see [Pitch keypoints](#pitch-keypoints-m3).
- **Events (golden match, M5–M6):** see [docs/evaluation.md](evaluation.md).

## Pre-filled frames

To save drawing, a batch can come with boxes already drawn by a pretrained detector. In CVAT they show up as ordinary boxes; your job is to make each frame look as if you had labeled it yourself, by these same rules. Go through every box and then over the whole frame:

1. **Relabel.** Every person starts as `player`: change goalkeepers and the referee.
2. **Delete** boxes on anyone outside the boards (the bench, people leaning over the boards, spectators, staff), on reflections, and on balls outside the boards. The detector can't tell inside from outside. The clear cases (well away from the pitch, spare balls by the bench) are removed before you start (`saha detect drop-outside`). People leaning over the boards and anyone near the boards are left for you.
3. **Check every ball box is really the ball.** If you're not sure, delete it. The detector often takes a goalkeeper's gloves (yellow, at hand height) for a ball.
4. **Fix the box.** Tighten loose boxes (zoom in for the ball), and make a box cover the whole person.
5. **Set what the detector can't:** tick **Occluded** where these rules say so (pre-filled boxes are never marked occluded). Set `in_play` off for a spare ball (pre-filled balls start with it on).
6. **Add what it missed.** On round 1's test frames it missed about 1 person in 5 and about 1 ball in 3. Missed people are usually partly hidden or far away. Look for the ball near feet, in the air, and on the far side.

**Held-out frames are never pre-filled.** A `-holdout` task starts empty: label it from scratch, by the same rules. These frames test the trained models, and boxes from one detector would tilt the test towards it. Label the held-out task before the pre-filled one if you can, so the detector's boxes don't shape how you draw.

## Ball clips (M2)

For the multi-frame ball model ([ADR 0007](adr/0007-detector-choice.md)): short clips of consecutive frames (3 s, 90 frames), in the CVAT project **Ball clips (M2)**. Each clip is one job. There is one label, `ball`, a point.

**Put a point on the match ball in every frame where you can see it.**

- **Where:** the centre of the ball. Zoom in. If it's blurred into a streak, the centre of the streak.
- **Not visible** (behind a player, out of the picture, or you can't tell it from a shoe or a head): mark the ball **outside** from that frame (**O**); its point disappears until you place it again. Don't place a hidden ball, even when it's obvious where it is: the model learns from what's in the picture, and the ball path fills short gaps between sightings.
- **Partly hidden**, but you can see where it is: keep the point and tick **Occluded** (**Q**).
- **Only the match ball,** including in a keeper's hands or held for a kick-in. Not a spare ball by the boards, a warm-up ball, or any ball outside the boards.

**How the point moves.** The ball is a *track*: you place it on **keyframes**, and between two keyframes CVAT moves it in a straight line. So you don't click every frame. Step through with **F** (next) and **D** (previous); where the point is off the ball, drag it onto the ball, and that frame becomes a keyframe. A ball rolling or flying straight needs keyframes only where the straight run starts and ends. Where it changes direction (a kick, a touch, a bounce off the boards), put a keyframe on that frame. To start a ball from nothing, pick `ball`, choose **Track**, set the number of points to 1, and click the ball.

**Pre-filled clips.** The point starts where our ball path found the ball, or where the detector alone saw it clearly (`prefill_detector_score` in `configs/ball.yaml`), and the ball is outside where neither did. About 1 in 5 of the detector's own points was wrong on the trial clips, so look at those too. With `--model`, a trained ball model helps: the ball path is rebuilt around each clip with the model's dots, as `saha ball eval` scores "path + model", and where that path has no ball, the model's own dot is used if it has one. The `ball-fast` clips (2026-12-11, CVAT task 10) were pre-filled this way with wasb-1024. Step through every frame and make it right:

1. Point off the ball: drag it onto the ball.
2. Ball visible but no point: switch outside off (**O**) and drag the point onto the ball. If the clip has no ball track at all, start one as above.
3. Point where the ball isn't visible, or on the wrong thing (a shoe, a glove, a head): mark it outside. The ball path also sometimes takes a small yellow mark at the foot of the boards for the ball (seen in two matches).
4. Point on another ball (a second ball on the pitch): mark it outside, even when you place the match ball as a new point in that frame. A frame holds one ball, and training refuses a frame with two. In `ball-fast`, 5 frames had both; the pre-filled points on the other ball were hidden after the review (2026-12-11).

Clips of the kind `fast` (see `manifest.csv`) are where the path lost the ball in flight, so they need the most work. Points can also be placed by eye on zoomed crops before the review (`visual.json` in the dataset folder, merged by `saha ball prefill`); about 9 in 10 were right on the trial clips. **Held-out clips start empty:** label the ball from scratch. The exception is `ball-v1-holdout`, which the captain chose to review from a pre-fill (2026-12-08, `--allow-holdout`), frame by frame; `saha ball eval` says so in its report. Press F1 to check the shortcuts, and save often (Ctrl+S).

## Pitch keypoints (M3)

**What they're for.** Each keypoint is a fixed spot on the turf whose place on the pitch we know. If the pipeline can see a few of them in a frame, it can work out where the camera is pointing and how far it has zoomed. From that it can place every player on the pitch map in meters.

They're labeled in the CVAT project **Pitch keypoints (M3)**. There is one label per keypoint, a point, with the same names as in `ml/configs/pitch/home_arena.yaml`.

**Directions.**
- **Left and right** are as seen from the camera, which always sits at the near boards by the halfway line. `_l` points are in the half on the camera's left, and `_r` points in the half on its right.
- **Near** is the camera's side of the pitch, and **far** is the opposite boards.
- A point keeps its name however the camera turns. When the camera looks right, the left goal is out of the picture, but the right box is still `box_r_…`.

**Where each point goes.** Where two lines meet, put the point where their middles cross. Where a line meets the boards, put it where the middle of the line meets the bottom of the boards. A line painted alongside the boards doesn't change that: the point goes at the boards, not where the line crosses it.

The near boards are seen from behind, so their bottom is hidden. Where a full-width line runs into a red padded post on the near boards, `fwline_l_near` and `fwline_r_near` go on the middle of the line, at the post's edge on the turf side (as in the captain's trial labels, 2026-12-15). Mark them occluded only when someone covers that spot. That spot is the last point where the line shows, not the boards' outer face. It lies about 1.1 m in from the foot of the boards, because the boards hide the turf right behind them from the phone. The camera fit measures that distance for each mounting (docs/evaluation.md), so keep marking the last visible point.

| Label | The spot |
|---|---|
| `halfway_near` | The halfway line meets the near boards, just below the camera. It's rarely in the picture. |
| `halfway_far` | The halfway line meets the far boards. |
| `center_spot` | The centre spot, only if one is painted. |
| `circle_near` | The centre circle crosses the halfway line, on the near side. |
| `circle_far` | The centre circle crosses the halfway line, on the far side. |
| `fwline_l_near` | The line across the left half meets the near boards. |
| `fwline_l_far` | The line across the left half meets the far boards. |
| `fwline_r_near` | The line across the right half meets the near boards. |
| `fwline_r_far` | The line across the right half meets the far boards. |
| `box_l_goal_near` | The left box's near side meets the end boards. |
| `box_l_goal_far` | The left box's far side meets the end boards. |
| `box_l_front_near` | The left box's front corner, on the near side. |
| `box_l_front_far` | The left box's front corner, on the far side. |
| `box_r_goal_near` | The right box's near side meets the end boards. |
| `box_r_goal_far` | The right box's far side meets the end boards. |
| `box_r_front_near` | The right box's front corner, on the near side. |
| `box_r_front_far` | The right box's front corner, on the far side. |
| `post_l_near` | The bottom of the left goal's near post, where it meets the turf. |
| `post_l_far` | The bottom of the left goal's far post. |
| `post_r_near` | The bottom of the right goal's near post. |
| `post_r_far` | The bottom of the right goal's far post. |
| `yellow_halfway_near` | Where the yellow line along the near boards crosses the halfway line, if there is one. |
| `yellow_halfway_far` | The square at the far boards around the halfway line: where its long side crosses the halfway line. It's yellow on the pitch with the flags and white on the other pitch, and it's the same label on both. Between it and the boards there's a short white line: that one isn't a keypoint. |

The centre circle's left and right ends aren't keypoints. No line marks them, and in perspective the ends of the oval on screen aren't those points either.

**Which points to place.**
- **Visible:** place it where you see it, as exactly as you can. Seen through the plexiglass or a little blurred counts as visible.
- **Hidden by a player or a spectator:** place it where the lines around it say it must be, and mark it **occluded** (select the point and press Q, or tick "occluded" in its row on the right). Occluded is saved; the eye icon (hide) isn't. The model can learn from these points, and the accuracy score only uses visible ones (captain, 2026-12-15).
- **Out of the picture:** leave it out.
- **Can't tell where it is, even roughly** (for example a line that disappears behind a crowd with nothing to go by): leave it out.

**A frame that shows no pitch,** such as the ceiling, a remount at halftime, or a view blocked by someone at the boards: set the frame tag `unusable` and move on.

**How to click in CVAT.** Choose **Draw new points**, pick the label, set **Number of points** to 1, and click the spot. **N** repeats the last drawing with the same label, so for the next point change the label and press N. To move a point, drag it. To remove one, click it and press Delete. Don't hide it with the eye icon: that only hides it on your screen, and it stays in the labels. To rename one, change its label in the list of objects on the right. Save often (Ctrl+S).

**Marks not in the list.** Some marks aren't keypoints yet: the short white dashes by the near boards, and the other yellow marks on the pitch with the flags. If you know what they are, say so, and they can become keypoints.

The first round is a trial of about 20 frames from both pitches. Note roughly how long it takes, and anything in the list that doesn't match the turf.

## Where the frames come from

```bash
cd ml
uv run saha sample-frames --name detect-v1 --count 200 --holdout 40 --purpose "first detection batch"
uv run saha detect prefill ../data/datasets/<date>_detect-v1            # optional: pre-fill the boxes
uv run saha cvat push ../data/datasets/<date>_detect-v1-holdout          # empty task
uv run saha cvat push ../data/datasets/<date>_detect-v1 --prefill        # task with the boxes
uv run saha cvat pull ../data/datasets/<date>_detect-v1                  # when labeled: save the labels to labels/
```

Frames for pitch keypoints too, with `--pitch` (the task goes to the pitch project):

```bash
uv run saha sample-frames --name pitch-trial --count 20 --pitch --purpose "pitch keypoint trial"
uv run saha cvat push ../data/datasets/<date>_pitch-trial
```

Ball clips work the same way:

```bash
uv run saha ball sample-clips --name ball-trial --fast 2 --crowded 2 --open 2 --holdout 2
uv run saha ball prefill ../data/datasets/<date>_ball-trial                 # the ball path's points, and the detector's
uv run saha ball prefill ../data/datasets/<date>_ball-fast --model wasb-1024 # or: the path rebuilt with a ball model's dots
uv run saha cvat push ../data/datasets/<date>_ball-trial-holdout             # empty: from scratch
uv run saha cvat push ../data/datasets/<date>_ball-trial --prefill           # one job per clip
uv run saha cvat pull ../data/datasets/<date>_ball-trial                     # when labeled
```

`saha sample-frames` picks frames spread across matches, camera direction, lighting, blur and how crowded the view is. It never picks two frames within a few seconds of each other in the same match. It writes them to `data/datasets/<date>_<name>/`:

- `images/`: the frames themselves;
- `manifest.csv`: each frame's match, frame number and a YouTube link to that exact moment, so you can watch the play around it;
- `dataset.json`: the settings, plus the git commit that made the dataset.

With `--holdout 40`, 40 more frames are picked in the same run and set aside at random, a share from each match, in `<date>_<name>-holdout/`. A new batch never picks a frame within a few seconds of one already in a dataset, so nothing is labeled twice and a held-out frame has no near-copy among the training frames.

Golden-match frames are refused unless you ask for evaluation labels with `--golden`; they are never pre-filled. Datasets are never overwritten: a new batch gets a new name.
