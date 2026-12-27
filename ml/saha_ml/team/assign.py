"""Teams stage (`saha run-match <id> --stage teams`, configs/teams.yaml): which team each track
piece plays for, which pieces are goalkeepers, and which is the referee. Phase M4.

Our kits are loose: a team wears one colour, but not one shirt (stripes, a jacket, another
T-shirt of about the same colour), and lighting makes a white shirt grey in a shadow. So the
stage works on pieces (positions stage: a track cut where the tracker swapped two people), not
single boxes:

1. **Colours.** Every box kept on the turf, on every `every_n_frames`-th frame, gets its shirt
   and shorts pixels, turf masked (team/colours.py). The match gets a palette of
   `palette_colours` colours, and each box a histogram of its pixels over it; each piece the
   sum of its boxes' (one with fewer than `min_boxes` has no colour of its own).
2. **Kits.** Pieces are grouped by histogram (k-means, the shorts counting `shorts_weight`,
   weighted by boxes) into `kit_groups` kits: more than there are kits on the pitch, so a team's
   shirts in light and in shade, a striped shirt or a keeper's shirt each get one.
3. **Teams.** The biggest kit is team A's; team B's is the biggest kit with a shirt at least
   `team_min_delta_e` (CIE76) from it. Both are kits worn by several people at once.
   - A **referee** kit is worn by one person at a time (`referee_max_at_once` on average where
     it shows), mostly near the halfway line (`referee_max_from_halfway_m`: a keeper, also alone
     and slow, stays at a goal), by someone the detector mostly calls the referee
     (`referee_min_votes`), or by someone slow (`referee_max_speed_mps`) in a shirt far from
     both teams' (`referee_min_delta_e`): a referee in a colour the detector hasn't seen.
   - Every other kit goes to the team whose shirt colour is nearer.
4. **Halftime.** Each team plays nearer its own goal on average, so the difference between the
   two teams' mean x flips sign when they change ends: the stage finds that moment (in
   `halftime_search` of the match), from `side_window_s` windows.
5. **The referee** is also any piece the detector mostly calls the referee (`referee_min_votes`;
   its referee calls are rarely wrong): one in a keeper's colour shares the keeper's kit, and a
   close-up by the camera has no colour of its own.
6. **Goalkeepers.** A piece the detector mostly calls the goalkeeper (`gk_min_votes`) whose
   median spot is within `gk_max_from_goal_m` of a goal line. Keepers often wear neither team's
   colour, so a keeper plays for the team defending that goal in that half.
7. **Swaps.** The tracker sometimes swaps two players crossing side by side, under the jump the
   positions stage cuts at. A piece is cut where its boxes' team changes for good (each box
   votes for the team whose palette explains its pixels best, `cut_min_llr`; a running majority
   over `cut_window`, runs of `cut_min_samples`), kept where the two parts end up in different
   teams; and where the detector's call changes for good between player, goalkeeper and referee
   (`role_cut_window_s`, `role_cut_min_s`), kept where the two parts end up in different kits or
   one has no colour. Kits and teams are then found again over the cut pieces.

A piece's team comes with a margin, how much nearer its own shirt is to its team's kit than to
the other team's (0: halfway, 1: the kit itself). M4's re-identification groups the pieces into
players next; the review tool lets the captain fix a kit's team or say which team is ours.

data/matches/<match_id>/teams/
    pieces.parquet   one row per piece: track_id, piece, boxes (kept), sampled (boxes with a
                     colour), first_frame, last_frame, median spot (x_m), shirt and shorts
                     colour (CIELAB), kit, team (A, B, referee; null: no colour), role (player,
                     goalkeeper, referee), team_by (kit colour, side, referee kit, detector),
                     margin, the detector's goalkeeper and referee votes
    boxes.parquet    one row per row of the positions stage's people table: frame, track_id,
                     piece (cut at swaps; the unit M4 names), team, role (null for people not
                     kept on the turf)
    teams.json       the kits (colour, team, how many at once, votes, speed), halftime and
                     which goal each team defends, counts, the settings, the inputs, and the
                     check against the captain's labels where there are some (team/check.py)
data/matches/<match_id>/review/teams_kits.jpg   numbered crops of each kit and of the keepers,
                                                each tagged with its piece's team and role
data/matches/<match_id>/review/teams_kits.json  each crop number's track_id, piece, frame, team
                                                and role
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.team.config import TeamsConfig, load_teams_config

INFO = "teams.json"
PIECES = "pieces.parquet"
BOXES = "boxes.parquet"
SHEET = "teams_kits.jpg"
SHEET_INDEX = "teams_kits.json"
TEAMS = ("A", "B")
REFEREE = "referee"


def teams_dir(match_id: str) -> Path:
    return match_dir(match_id) / "teams"


def load_teams(match_id: str, rows: int | None = None) -> tuple[pa.Table, dict[str, Any]] | None:
    """The teams stage's per-box table and report, or None if it hasn't run, is older than the
    positions stage's output, or (with `rows`) doesn't match the people table's rows."""
    from saha_ml.pitch.positions import PEOPLE, positions_dir

    folder = teams_dir(match_id)
    boxes, people = folder / BOXES, positions_dir(match_id) / PEOPLE
    if not boxes.exists() or (people.exists() and boxes.stat().st_mtime < people.stat().st_mtime):
        return None
    table = pq.read_table(boxes)
    if rows is not None and table.num_rows != rows:
        return None
    return table, json.loads((folder / INFO).read_text(encoding="utf-8"))


def team_colours(
    info: dict[str, Any], min_delta_e: float = 45.0
) -> dict[str, tuple[int, int, int]]:
    """Each team's (and the referee's) colour for drawing, RGB: its biggest kit's shirt colour.
    Two teams' colours nearer than `min_delta_e` (black-and-gold stripes average to a grey-brown
    near a white shirt in shade) are pushed apart in lightness, the darker to L* 20 and the
    lighter to L* 88."""
    from saha_ml.team.colours import rgb

    lab: dict[str, np.ndarray] = {}
    for s in sorted(info["kits"], key=lambda s: -s["boxes"]):
        if s.get("team") and s["team"] not in lab and s.get("shirt"):
            lab[s["team"]] = np.asarray(s["shirt"], float).copy()
    if all(t in lab for t in TEAMS) and np.linalg.norm(lab["A"] - lab["B"]) < min_delta_e:
        dark, light = sorted(TEAMS, key=lambda t: lab[t][0])
        lab[dark][0] = min(lab[dark][0], 20.0)
        lab[light][0] = max(lab[light][0], 88.0)
    return {name: rgb(lab[name]) for name in (*TEAMS, REFEREE) if name in lab}


def piece_index(track: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct (track_id, piece) pairs, and each row's index into them."""
    pairs, inv = np.unique(np.column_stack([track, piece]), axis=0, return_inverse=True)
    return pairs, inv.ravel()


def piece_colours(
    inv: np.ndarray, shirt: np.ndarray, shorts: np.ndarray, n_pieces: int
) -> tuple[np.ndarray, np.ndarray]:
    """Median shirt and shorts colour per piece (n_pieces, 6; nan without boxes), and how many
    boxes each median is over."""
    out = np.full((n_pieces, 6), np.nan)
    count = np.bincount(inv, minlength=n_pieces)
    order = np.argsort(inv, kind="stable")
    both = np.column_stack([shirt, shorts])[order]
    starts = np.searchsorted(inv[order], np.arange(n_pieces))
    for p in np.flatnonzero(count):
        out[p] = np.median(both[starts[p] : starts[p] + count[p]], 0)
    return out, count


def weighted_kmeans(
    x: np.ndarray, w: np.ndarray, k: int, *, restarts: int = 8, iters: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """K-means with weights (k-means++ starts, fixed seeds): labels and centres."""
    k = min(k, len(x))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    p = w / w.sum()
    for r in range(restarts):
        rng = np.random.default_rng(r)
        centres = x[[rng.choice(len(x), p=p)]]
        while len(centres) < k:
            d2 = ((x[:, None] - centres[None]) ** 2).sum(-1).min(1)
            q = w * d2
            pick = rng.choice(len(x), p=q / q.sum()) if q.sum() > 0 else rng.choice(len(x))
            centres = np.vstack([centres, x[pick]])
        for _ in range(iters):
            labels = ((x[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            new = np.array(
                [
                    np.average(x[labels == c], 0, w[labels == c])
                    if (labels == c).any()
                    else centres[c]
                    for c in range(k)
                ]
            )
            if np.allclose(new, centres):
                break
            centres = new
        cost = float((w * ((x - centres[labels]) ** 2).sum(-1)).sum())
        if best is None or cost < best[0]:
            best = (cost, labels, centres)
    assert best is not None
    return best[1], best[2]


def kit_stats(
    kit_of_box: np.ndarray,
    frame: np.ndarray,
    inv: np.ndarray,
    role: np.ndarray,
    speed: np.ndarray,
    x: np.ndarray,
    colours: np.ndarray,
    sampled: np.ndarray,
    kit_of_piece: np.ndarray,
    k: int,
    halfway: float,
) -> list[dict[str, Any]]:
    """Per kit, over the kept boxes of its pieces: boxes, people at once (distinct pieces per
    frame, averaged over the frames it shows in), the detector's votes, median speed and
    distance from the halfway line; shirt and shorts colour (weighted by sampled boxes)."""
    stats = []
    for c in range(k):
        s = kit_of_box == c
        mine = (kit_of_piece == c) & (sampled > 0)
        if not s.any() or not mine.any():
            stats.append({"kit": c, "boxes": 0})
            continue
        frames_pieces = np.unique(np.column_stack([frame[s], inv[s]]), axis=0)
        _, per_frame = np.unique(frames_pieces[:, 0], return_counts=True)
        colour = np.average(colours[mine], 0, sampled[mine])
        stats.append(
            {
                "kit": c,
                "boxes": int(s.sum()),
                "pieces": int((kit_of_piece == c).sum()),
                "at_once": float(per_frame.mean()),
                "goalkeeper_votes": float((role[s] == "goalkeeper").mean()),
                "referee_votes": float((role[s] == REFEREE).mean()),
                "speed_mps": float(np.nanmedian(speed[s])) if np.isfinite(speed[s]).any() else None,
                "from_halfway_m": float(np.nanmedian(np.abs(x[s] - halfway)))
                if np.isfinite(x[s]).any()
                else None,
                "shirt": colour[:3].tolist(),
                "shorts": colour[3:].tolist(),
            }
        )
    return stats


def name_kits(stats: list[dict[str, Any]], cfg: TeamsConfig) -> tuple[list[str | None], str]:
    """Each kit's team (A, B or referee), and how the teams were found (for the report)."""
    names: list[str | None] = [None] * len(stats)
    used = [s for s in stats if s["boxes"]]
    crowd = sorted(
        (s for s in used if s["at_once"] > cfg.referee_max_at_once), key=lambda s: -s["boxes"]
    )
    if not crowd:
        return names, "no kit is worn by several people at once"
    a = crowd[0]
    shirt = {s["kit"]: np.asarray(s["shirt"]) for s in used}
    b = next(
        (
            s
            for s in crowd[1:]
            if np.linalg.norm(shirt[s["kit"]] - shirt[a["kit"]]) >= cfg.team_min_delta_e
        ),
        None,
    )
    names[a["kit"]] = TEAMS[0]
    if b is None:
        for s in used:
            names[s["kit"]] = TEAMS[0]
        return names, f"one team colour only: no other crowded kit {cfg.team_min_delta_e:g}+ away"
    names[b["kit"]] = TEAMS[1]
    seeds = (shirt[a["kit"]], shirt[b["kit"]])
    for s in used:
        if names[s["kit"]] is not None:
            continue
        d = [float(np.linalg.norm(shirt[s["kit"]] - seed)) for seed in seeds]
        alone = s["at_once"] <= cfg.referee_max_at_once
        slow = s["speed_mps"] is not None and s["speed_mps"] <= cfg.referee_max_speed_mps
        middle = (
            s["from_halfway_m"] is not None
            and s["from_halfway_m"] <= cfg.referee_max_from_halfway_m
        )
        if (
            alone
            and middle
            and (
                s["referee_votes"] >= cfg.referee_min_votes
                or (slow and min(d) >= cfg.referee_min_delta_e)
            )
        ):
            names[s["kit"]] = REFEREE
        else:
            names[s["kit"]] = TEAMS[int(d[1] < d[0])]
    return names, "ok"


def find_halftime(
    frame: np.ndarray, x: np.ndarray, team: np.ndarray, fps: float, cfg: TeamsConfig
) -> dict[str, Any]:
    """When the teams change ends: team A's mean x minus team B's per window flips sign. Boxes of
    outfield players only (`team` 0 or 1, -1 for others). Returns the halftime frame (None if
    no flip shows) and whether team A defends the goal at x = 0 before and after it."""
    window = max(1, round(cfg.side_window_s * fps))
    w = frame // window
    diffs, at = [], []
    for i in np.unique(w):
        s = (w == i) & np.isfinite(x)
        a, b = x[s & (team == 0)], x[s & (team == 1)]
        if len(a) >= cfg.side_min_boxes and len(b) >= cfg.side_min_boxes:
            diffs.append(float(a.mean() - b.mean()))
            at.append(int(i))
    d, at_w = np.asarray(diffs), np.asarray(at)
    if len(d) == 0:
        return {"halftime_frame": None, "a_defends_low": [None, None], "window_diffs_m": []}
    last = int(frame.max())
    lo, hi = (round(v * last / window) for v in cfg.halftime_search)
    best, split = 0.0, None
    for t in range(lo, hi + 1):
        before, after = d[at_w < t], d[at_w >= t]
        if len(before) == 0 or len(after) == 0:
            continue
        score = abs(before.mean() - after.mean())
        if score > best:
            best, split = score, t
    out: dict[str, Any] = {
        "window_s": cfg.side_window_s,
        "window_diffs_m": [round(v, 2) for v in d],
    }
    if split is not None:
        before, after = d[at_w < split].mean(), d[at_w >= split].mean()
        if np.sign(before) != np.sign(after):
            out.update(
                halftime_frame=int(split * window),
                a_defends_low=[bool(before < 0), bool(after < 0)],
                mean_diff_m=[round(float(before), 2), round(float(after), 2)],
            )
            return out
    out.update(halftime_frame=None, a_defends_low=[bool(d.mean() < 0)] * 2)
    out["mean_diff_m"] = [round(float(d.mean()), 2)] * 2
    return out


def palette(pixels: np.ndarray, k: int, limit: int = 200_000) -> np.ndarray:
    """A match's palette: k colours (CIELAB) by k-means over up to `limit` of the sampled
    pixels (a fixed seed)."""
    import cv2

    flat = pixels.reshape(-1, 3)
    pick = np.random.default_rng(0).choice(len(flat), min(limit, len(flat)), replace=False)
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, _, centres = cv2.kmeans(
        np.ascontiguousarray(flat[pick], np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    return centres.astype(np.float32)


def histograms(pixels: np.ndarray, centres: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """Each box's share of pixels per palette colour, for the shirt and the shorts (n, 2, k)."""
    n, regions, per, _ = pixels.shape
    out = np.zeros((n, regions, len(centres)), np.float32)
    for a in range(0, n, chunk):
        px = pixels[a : a + chunk].reshape(-1, 3)
        nearest = ((px[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        one = np.zeros((len(px), len(centres)), np.float32)
        one[np.arange(len(px)), nearest] = 1
        out[a : a + chunk] = one.reshape(-1, regions, per, len(centres)).mean(2)
    return out


def find_kits(
    inv: np.ndarray,
    n: int,
    frame: np.ndarray,
    role: np.ndarray,
    speed: np.ndarray,
    x: np.ndarray,
    colour_inv: np.ndarray,
    shirt: np.ndarray,
    shorts: np.ndarray,
    hists: np.ndarray,
    halfway: float,
    cfg: TeamsConfig,
) -> dict[str, Any]:
    """Kits over `n` pieces: each piece's colour, its kit, the kits' statistics and teams.
    `inv` maps the kept boxes (`frame`, `role`, ...) to pieces, `colour_inv` the boxes with a
    colour. Pieces are grouped by their palette histograms (Hellinger distance, the shorts
    counting `shorts_weight`), so that a background showing through a region weighs little."""
    colours, sampled = piece_colours(colour_inv, shirt, shorts, n)
    has = sampled >= cfg.min_boxes
    piece_hist = np.zeros((n, *hists.shape[1:]))
    np.add.at(piece_hist, colour_inv, hists)
    piece_hist /= np.maximum(piece_hist.sum(-1, keepdims=True), 1e-9)
    feats = np.concatenate(
        [np.sqrt(piece_hist[:, 0]), np.sqrt(cfg.shorts_weight * piece_hist[:, 1])], 1
    )
    kit = np.full(n, -1)
    labels, centres = weighted_kmeans(feats[has], sampled[has].astype(float), cfg.kit_groups)
    kit[has] = labels
    k = len(centres)
    stats = kit_stats(kit[inv], frame, inv, role, speed, x, colours, sampled, kit, k, halfway)
    names, how = name_kits(stats, cfg)
    for s, name in zip(stats, names, strict=True):
        s["team"] = name
    return {
        "colours": colours, "sampled": sampled, "has": has, "kit": kit, "stats": stats,
        "names": names, "how": how, "piece_hist": piece_hist,
    }  # fmt: skip


def box_labels(
    hists: np.ndarray, colour_inv: np.ndarray, kits: dict[str, Any], cfg: TeamsConfig
) -> np.ndarray:
    """Each box's own team by colour (A 0, B 1, referee 2): each team's palette from its
    pieces, and the box's pixels' mean log-likelihood under each (the shorts counting
    `shorts_weight`). -1 where the best team leads the next by less than `cut_min_llr`."""
    if not len(hists):
        return np.zeros(0, int)
    team_of_piece = np.array([kits["names"][c] if c >= 0 else None for c in kits["kit"]], object)
    ll = np.full((len(hists), 3), -np.inf)
    for c, name in enumerate((*TEAMS, REFEREE)):
        mine = (team_of_piece == name)[colour_inv]
        if not mine.any():
            continue
        model = hists[mine].sum(0) + 1.0  # Laplace
        model /= model.sum(-1, keepdims=True)
        ll[:, c] = (hists * np.log(model)[None]).sum(-1) @ np.array([1.0, cfg.shorts_weight])
    order = np.sort(ll, 1)
    label = ll.argmax(1)
    label[~(order[:, -1] - order[:, -2] >= cfg.cut_min_llr)] = -1
    return label


def label_cuts(
    inv: np.ndarray, frame: np.ndarray, label: np.ndarray, window: int, min_run: int
) -> list[tuple[int, int]]:
    """Where a piece's label changes for good: (piece, first frame of the new part). Per piece,
    the boxes' labels (0-2; -1 abstains) in time order, a running majority over `window` of
    them; runs shorter than `min_run` join the run before (the first, the one after); a cut
    goes between two runs that differ."""
    cuts: list[tuple[int, int]] = []
    order = np.lexsort((frame, inv))
    inv_s, frame_s, label_s = inv[order], frame[order], label[order]
    bounds = np.flatnonzero(np.diff(inv_s)) + 1
    kernel = np.ones(window)
    for seg in np.split(np.arange(len(inv_s)), bounds):
        if len(seg) < 2 * min_run:
            continue
        lab = label_s[seg]
        votes = np.stack([np.convolve(lab == c, kernel, mode="same") for c in range(3)])
        smooth = votes.argmax(0)
        smooth[votes.max(0) == 0] = -1
        while True:
            edges = np.r_[0, np.flatnonzero(np.diff(smooth)) + 1, len(smooth)]
            runs = list(pairwise(edges))
            short = [i for i, (a, b) in enumerate(runs) if b - a < min_run]
            if not short or len(runs) == 1:
                break
            i = min(short, key=lambda i: runs[i][1] - runs[i][0])
            a, b = runs[i]
            smooth[a:b] = smooth[runs[i - 1][0]] if i > 0 else smooth[runs[i + 1][0]]
        f = frame_s[seg]
        for a, _ in runs[1:]:
            cuts.append((int(inv_s[seg[0]]), int((f[a - 1] + f[a]) // 2 + 1)))
    return cuts


def kit_cuts(
    colour_inv: np.ndarray, frame: np.ndarray, label: np.ndarray, cfg: TeamsConfig
) -> list[tuple[int, int]]:
    """Where a piece changes kit (its coloured boxes' teams, `cut_window` and
    `cut_min_samples`): a team change the tracker missed, two players crossing side by side."""
    return label_cuts(colour_inv, frame, label, cfg.cut_window, cfg.cut_min_samples)


def role_cuts(
    inv: np.ndarray, frame: np.ndarray, role: np.ndarray, fps: float, cfg: TeamsConfig
) -> list[tuple[int, int]]:
    """Where the detector's call on a piece changes for good between player, goalkeeper and
    referee (a running majority over `role_cut_window_s`, runs of `role_cut_min_s` or more): the
    tracker swapped a keeper or the referee with someone else, often of the same team (a keeper
    and a teammate near the goal), which the kit cut can't see."""
    code = np.select([role == "player", role == "goalkeeper", role == REFEREE], [0, 1, 2], -1)
    window = max(1, round(cfg.role_cut_window_s * fps))
    return label_cuts(inv, frame, code, window, max(1, round(cfg.role_cut_min_s * fps)))


def refine_pieces(
    track: np.ndarray,
    piece: np.ndarray,
    frame: np.ndarray,
    cuts: Mapping[tuple[int, int], Iterable[int]],
) -> np.ndarray:
    """Pieces cut further at `cuts` ((track_id, piece) -> first frames of the new parts),
    numbered again 0, 1, ... within each track in time order."""
    part = np.zeros(len(frame), np.int64)
    for (t, p), starts in cuts.items():
        rows = np.flatnonzero((track == t) & (piece == p))
        part[rows] = np.searchsorted(np.sort(list(starts)), frame[rows], side="right")
    keys = np.column_stack([track, piece, part])
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    first_of_track = np.r_[0, np.flatnonzero(np.diff(uniq[:, 0])) + 1]
    number = np.arange(len(uniq)) - np.repeat(
        first_of_track, np.diff(np.r_[first_of_track, len(uniq)])
    )
    return number[inv.ravel()]


def assign(
    frame: np.ndarray,
    track: np.ndarray,
    piece: np.ndarray,
    role: np.ndarray,
    x: np.ndarray,
    speed: np.ndarray,
    kept: np.ndarray,
    colour_rows: np.ndarray,
    shirt: np.ndarray,
    shorts: np.ndarray,
    pixels: np.ndarray,
    length_m: float,
    fps: float,
    cfg: TeamsConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Each box's piece, cut further where its kit changes; then per piece its team, role and
    kit (a dict of columns); and the report. Box arrays are the positions stage's people table;
    `colour_rows` index it, with their shirt and shorts colours."""
    halfway = length_m / 2
    r = np.flatnonzero(kept)

    # pass 1: kits over the positions stage's pieces, and where a piece changes kit
    pairs, inv = piece_index(track[r], piece[r])
    to_kept = np.full(len(frame), -1)
    to_kept[r] = np.arange(len(r))
    colour_inv = inv[to_kept[colour_rows]]
    hists = histograms(pixels, palette(pixels, cfg.palette_colours))
    kits = find_kits(
        inv, len(pairs), frame[r], role[r], speed[r], x[r], colour_inv, shirt, shorts, hists,
        halfway, cfg,
    )  # fmt: skip
    label = box_labels(hists, colour_inv, kits, cfg)
    # a keeper's shirt is often neither team's colour and wavers between kits: keepers' boxes
    # don't vote (a keeper's team comes from the goal they defend)
    label[role[colour_rows] == "goalkeeper"] = -1
    found = kit_cuts(colour_inv, frame[colour_rows], label, cfg)
    by_role = role_cuts(inv, frame[r], role[r], fps, cfg)
    cuts: dict[tuple[int, int], dict[int, str]] = {}
    for kind, found_cuts in (("role", by_role), ("kit", found)):
        for p, start in found_cuts:
            mine = cuts.setdefault((int(pairs[p, 0]), int(pairs[p, 1])), {})
            # a kit cut within a second of a role cut is the same swap
            if all(abs(start - other) > fps for other in mine):
                mine[start] = kind
    new_piece = refine_pieces(track, piece, frame, cuts)

    # pass 2: kits over the cut pieces; a kit cut stays only where the parts on its two sides
    # end up in different teams (a white shirt's big orange number, seen from behind, isn't a
    # swap); a role cut only where they end up in different kits, or one has no colour (the
    # detector calling a keeper a player for a few seconds isn't a swap: the shirt stays)
    pairs, inv = piece_index(track[r], new_piece[r])
    colour_inv = inv[to_kept[colour_rows]]
    kits = find_kits(
        inv, len(pairs), frame[r], role[r], speed[r], x[r], colour_inv, shirt, shorts, hists,
        halfway, cfg,
    )  # fmt: skip
    part_kit = {(int(t), int(q)): int(c) for (t, q), c in zip(pairs, kits["kit"], strict=True)}
    part_team = {tq: kits["names"][c] if c >= 0 else None for tq, c in part_kit.items()}
    kept_cuts: dict[tuple[int, int], dict[int, str]] = {}
    for (t, p), starts in cuts.items():
        rows_tp = np.flatnonzero((track == t) & (piece == p))
        rows_tp = rows_tp[np.argsort(frame[rows_tp], kind="stable")]
        stay = {}
        for start, kind in starts.items():
            before = rows_tp[frame[rows_tp] < start]
            after = rows_tp[frame[rows_tp] >= start]
            if not len(before) or not len(after):
                continue
            parts = [(t, int(new_piece[q])) for q in (before[-1], after[0])]
            if kind == "role":
                kit_sides = [part_kit.get(tq, -1) for tq in parts]
                keep = kit_sides[0] != kit_sides[1] or min(kit_sides) < 0
            else:
                keep = part_team.get(parts[0]) != part_team.get(parts[1])
            if keep:
                stay[start] = kind
        if stay:
            kept_cuts[(t, p)] = stay
    cuts = kept_cuts
    new_piece = refine_pieces(track, piece, frame, cuts)

    # pass 3: kits over the final pieces
    pairs, inv = piece_index(track[r], new_piece[r])
    n = len(pairs)
    colour_inv = inv[to_kept[colour_rows]]
    kits = find_kits(
        inv, n, frame[r], role[r], speed[r], x[r], colour_inv, shirt, shorts, hists, halfway, cfg
    )
    colours, sampled, has, kit = kits["colours"], kits["sampled"], kits["has"], kits["kit"]
    stats, names = kits["stats"], kits["names"]

    # each piece: its kit's team, and its own colour's margin between the two teams' kits
    seeds = {
        name: np.asarray(next(s["shirt"] for s, nm in zip(stats, names, strict=True) if nm == name))
        for name in TEAMS
        if name in names
    }
    team = np.array([names[c] if c >= 0 else None for c in kit], object)
    team_by = np.array(["kit colour" if c >= 0 else None for c in kit], object)
    team_by[team == REFEREE] = "referee kit"
    margin = np.full(n, np.nan)
    if len(seeds) == 2:
        da = np.linalg.norm(colours[:, :3] - seeds["A"], axis=1)
        db = np.linalg.norm(colours[:, :3] - seeds["B"], axis=1)
        own = np.where(team == "A", da, db)
        other = np.where(team == "A", db, da)
        ok = np.isin(team, TEAMS) & has
        margin[ok] = ((other - own) / np.maximum(other + own, 1e-9))[ok]

    # the detector's votes per piece, the median spot and time
    boxes = np.bincount(inv, minlength=n)
    votes = {
        v: np.bincount(inv, weights=(role[r] == v), minlength=n) / np.maximum(boxes, 1)
        for v in ("goalkeeper", REFEREE)
    }
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(n))
    mid_x = np.full(n, np.nan)
    mid_f = np.zeros(n, np.int64)
    first = np.zeros(n, np.int64)
    last = np.zeros(n, np.int64)
    for p in range(n):
        idx = r[order[starts[p] : starts[p] + boxes[p]]]
        fx = x[idx][np.isfinite(x[idx])]
        mid_x[p] = np.median(fx) if len(fx) else np.nan
        mid_f[p] = int(np.median(frame[idx]))
        first[p], last[p] = int(frame[idx].min()), int(frame[idx].max())

    # halftime, from the outfield players of the two teams
    outfield = np.where(team == "A", 0, np.where(team == "B", 1, -1))[inv]
    outfield[role[r] != "player"] = -1
    sides = find_halftime(frame[r], x[r], outfield, fps, cfg)

    # the referee: a referee kit's pieces, and any piece the detector mostly calls the referee
    # (one in a keeper's colour shares the keeper's kit; a close-up by the camera has no colour)
    near_goal = np.minimum(mid_x, length_m - mid_x) <= cfg.gk_max_from_goal_m
    voted_keeper = (votes["goalkeeper"] >= cfg.gk_min_votes) & near_goal
    voted_referee = (votes[REFEREE] >= cfg.referee_min_votes) & ~voted_keeper & (team != REFEREE)
    team[voted_referee] = REFEREE
    team_by[voted_referee] = "detector"
    role_out = np.where(team == REFEREE, REFEREE, "player").astype(object)
    # goalkeepers: the team defending that goal in that half
    keeper = voted_keeper & (team != REFEREE)
    ht = sides["halftime_frame"]
    if sides["a_defends_low"][0] is not None:
        half = (mid_f >= ht).astype(int) if ht is not None else np.zeros(n, int)
        a_low = np.asarray(sides["a_defends_low"], bool)[half]
        low_end = mid_x < halfway
        team[keeper] = np.where(a_low == low_end, "A", "B")[keeper]
        team_by[keeper] = "side"
    role_out[keeper] = "goalkeeper"

    columns = {
        "track_id": pairs[:, 0].astype(np.int32),
        "piece": pairs[:, 1].astype(np.int16),
        "boxes": boxes.astype(np.int32),
        "sampled": sampled.astype(np.int32),
        "first_frame": first.astype(np.int32),
        "last_frame": last.astype(np.int32),
        "x_m": mid_x.astype(np.float32),
        **{
            f"{part}_{c}": colours[:, 3 * i + j].astype(np.float32)
            for i, part in enumerate(("shirt", "shorts"))
            for j, c in enumerate("lab")
        },
        "kit": kit.astype(np.int16),
        "team": team,
        "role": role_out,
        "team_by": team_by,
        "margin": margin.astype(np.float32),
        "goalkeeper_votes": votes["goalkeeper"].astype(np.float32),
        "referee_votes": votes[REFEREE].astype(np.float32),
    }
    per_box_team = team[inv]
    report = {
        "kits_found": kits["how"],
        "kits": stats,
        "kit_cuts_found": len(found),
        "kit_cuts": sum(k == "kit" for v in cuts.values() for k in v.values()),
        "role_cuts_found": len(by_role),
        "role_cuts": sum(k == "role" for v in cuts.values() for k in v.values()),
        "pieces_cut": len(cuts),
        "sides": sides,
        "halftime_s": None if ht is None else round(ht / fps, 1),
        "pieces": n,
        "pieces_with_colour": int(has.sum()),
        "kept_boxes": len(r),
        "boxes_with_team": int(np.isin(per_box_team, (*TEAMS, REFEREE)).sum()),
        "boxes_per_team": {t: int((per_box_team == t).sum()) for t in (*TEAMS, REFEREE)},
        "referee_pieces_by_detector": int(voted_referee.sum()),
        "goalkeeper_pieces": int(keeper.sum()),
        "goalkeeper_boxes": int(boxes[keeper].sum()),
    }
    return new_piece, columns, report


def kit_sheet(
    video: Path,
    boxes_xyxy: np.ndarray,
    colour_rows: np.ndarray,
    colour_inv: np.ndarray,
    columns: dict[str, np.ndarray],
    stats: list[dict[str, Any]],
    frame: np.ndarray,
    per_row: int = 12,
) -> tuple[np.ndarray, list[tuple[int, int, int, str | None, str]]]:
    """Crops of each kit's pieces (picked by size, one of their bigger boxes each), a row per
    kit, then a row of goalkeepers: for the captain to check the kits' teams at a glance. Each
    crop is numbered and tagged with its own piece's team and role (a keeper or the referee can
    sit in a team's kit row: the kit is the shirt, the team and role are the piece's); also
    returns each number's (track_id, piece, frame shown, team, role), in order."""
    import cv2

    from saha_ml.team.colours import rgb

    capture = cv2.VideoCapture(str(video))
    numbered: list[tuple[int, int, int, str | None, str]] = []  # crop number - 1 -> its piece
    shown: list[int] = []
    tile_h, tile_w, label_w = 130, 66, 190
    rng = np.random.default_rng(0)
    sampled = columns["sampled"].astype(float)
    rows_out = []

    def crop(p: int) -> np.ndarray:
        mine = colour_rows[colour_inv == p]
        heights = boxes_xyxy[mine, 3] - boxes_xyxy[mine, 1]
        r = mine[np.argsort(heights)[-max(1, len(mine) // 4)]]
        shown.append(int(frame[r]))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame[r]))
        ok, img = capture.read()
        tile = np.full((tile_h, tile_w, 3), 255, np.uint8)
        if not ok:
            return tile
        x1, y1, x2, y2 = boxes_xyxy[r].astype(int)
        cut = img[max(y1, 0) : y2, max(x1, 0) : x2]
        if cut.size == 0:
            return tile
        cut = cv2.resize(cut, (max(1, round(cut.shape[1] * tile_h / cut.shape[0])), tile_h))
        w = min(tile_w, cut.shape[1])
        tile[:, :w] = cut[:, :w]
        return tile

    def strip(
        lines: list[str], swatch: tuple[int, int, int] | None, picks: np.ndarray
    ) -> np.ndarray:
        label = np.full((tile_h, label_w, 3), 255, np.uint8)
        if swatch is not None:
            cv2.rectangle(label, (6, 8), (30, 32), swatch[::-1], -1)
            cv2.rectangle(label, (6, 8), (30, 32), (120, 120, 120), 1)
        for i, text in enumerate(lines):
            cv2.putText(label, text, (6 if i else 38, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)  # fmt: skip
        tiles = []
        for p in picks:
            tile = crop(int(p))
            team, role = columns["team"][p], str(columns["role"][p])
            numbered.append(
                (int(columns["track_id"][p]), int(columns["piece"][p]), shown[-1], team, role)
            )
            text = str(len(numbered))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(tile, (0, 0), (tw + 5, th + 6), (255, 255, 255), -1)
            cv2.putText(tile, text, (2, th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                        cv2.LINE_AA)  # fmt: skip
            tag = (
                "ref"
                if team == REFEREE
                else f"{team or '-'}{' keeper' if role == 'goalkeeper' else ''}"
            )
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(tile, (0, tile_h - th - 6), (tw + 5, tile_h), (255, 255, 255), -1)
            cv2.putText(tile, tag, (2, tile_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1,
                        cv2.LINE_AA)  # fmt: skip
            tiles.append(tile)
        tiles += [np.full((tile_h, tile_w, 3), 255, np.uint8)] * (per_row - len(tiles))
        return np.hstack([label, *tiles])

    try:
        total = sum(s["boxes"] for s in stats) or 1
        for s in sorted(stats, key=lambda s: -s["boxes"]):
            if not s["boxes"]:
                continue
            mine = np.flatnonzero((columns["kit"] == s["kit"]) & (sampled > 0))
            picks = rng.choice(
                mine, min(per_row, len(mine)), replace=False, p=sampled[mine] / sampled[mine].sum()
            )
            lines = [
                f"kit {s['kit']}: {s['team']}",
                f"{100 * s['boxes'] / total:.0f}% of boxes",
                f"{s['at_once']:.2f} at once",
                f"votes gk {100 * s['goalkeeper_votes']:.0f}% ref {100 * s['referee_votes']:.0f}%",
            ]
            rows_out.append(strip(lines, rgb(np.asarray(s["shirt"])), np.sort(picks)))
        keepers = np.flatnonzero((columns["role"] == "goalkeeper") & (sampled > 0))
        for team in TEAMS:
            mine = keepers[columns["team"][keepers] == team]
            if len(mine):
                picks = mine[np.argsort(-columns["boxes"][mine])[:per_row]]
                rows_out.append(
                    strip([f"keepers: {team}", f"{len(mine)} pieces"], None, np.sort(picks))
                )
    finally:
        capture.release()
    return np.vstack(rows_out), numbered


def run_teams(
    match_id: str, *, config: TeamsConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    import cv2

    from saha_ml.ingest.pipeline import load_ingested, video_dir
    from saha_ml.pitch.geometry import load_pitch_geometry
    from saha_ml.pitch.positions import INFO as POSITIONS_INFO
    from saha_ml.pitch.positions import load_people, positions_dir
    from saha_ml.team.check import check_labels, load_labels
    from saha_ml.team.colours import box_colours
    from saha_ml.track.tracking import track_dir

    started = time.monotonic()
    cfg = config or load_teams_config()
    meta = load_ingested(match_id)
    people = load_people(match_id)
    tracks = pq.read_table(track_dir(match_id) / "tracks.parquet", columns=["x1", "y1", "x2", "y2"])
    if tracks.num_rows != people.num_rows:
        raise RuntimeError(f"{match_id}: tracks and positions differ; rerun the positions stage")
    frame = people["frame"].to_numpy().astype(np.int64)
    track = people["track_id"].to_numpy()
    piece = people["piece"].to_numpy()
    role = np.asarray(people["role"].to_pylist(), object)
    x = people["x_m"].to_numpy().astype(float)
    speed = people["speed_mps"].to_numpy().astype(float)
    kept = people["kept"].to_numpy()
    boxes = np.column_stack([tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]).astype(float)
    proxy = video_dir(match_id) / meta.proxy.path
    scale = meta.proxy.width / meta.video.width
    status = np.asarray(people["status"].to_pylist(), object)
    tall = boxes[:, 3] - boxes[:, 1] >= cfg.min_height_to_width * (boxes[:, 2] - boxes[:, 0])
    log(f"{match_id}: reading shirt colours on the proxy, every {cfg.every_n_frames} frames")
    colour_rows, shirt, shorts, pixels = box_colours(
        proxy, frame, boxes, kept & (status == "on_turf") & tall, scale, cfg
    )
    pitch = load_pitch_geometry()
    new_piece, columns, report = assign(
        frame, track, piece, role, x, speed, kept, colour_rows, shirt, shorts, pixels,
        pitch.length, meta.video.fps_value, cfg,
    )  # fmt: skip

    # per box (the people table's rows): its piece, cut where the kit changes; team and role
    pairs = np.column_stack([columns["track_id"], columns["piece"]]).astype(np.int64)
    key = pairs[:, 0] * 100_000 + pairs[:, 1]
    row_key = track.astype(np.int64) * 100_000 + new_piece
    at = np.clip(np.searchsorted(key, row_key), 0, len(key) - 1)
    mine = kept & (key[at] == row_key)
    box_team = np.where(mine, columns["team"][at], None)
    box_role = np.where(mine, columns["role"][at], None)
    tables = {
        PIECES: pa.table(
            {
                name: pa.array(col.tolist(), pa.string()) if col.dtype == object else pa.array(col)
                for name, col in columns.items()
            }
        ),
        BOXES: pa.table(
            {
                "frame": people["frame"],
                "track_id": people["track_id"],
                "piece": pa.array(new_piece.astype(np.int16)),
                "team": pa.array(box_team.tolist(), pa.string()),
                "role": pa.array(box_role.tolist(), pa.string()),
            }
        ),
    }
    folder = teams_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        tmp = folder / f"{name}.tmp"
        pq.write_table(table, tmp)
        tmp.replace(folder / name)

    # the crop sheet, from the full video
    colour_inv = at[colour_rows]
    review = match_dir(match_id) / "review"
    review.mkdir(parents=True, exist_ok=True)
    sheet, numbered = kit_sheet(
        video_dir(match_id) / meta.video.path, boxes, colour_rows, colour_inv, columns,
        report["kits"], frame,
    )  # fmt: skip
    cv2.imwrite(str(review / SHEET), sheet)
    (review / SHEET_INDEX).write_text(
        json.dumps(
            {
                str(i + 1): {"track_id": t, "piece": q, "frame": f, "team": team, "role": role}
                for i, (t, q, f, team, role) in enumerate(numbered)
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # the captain's answers on earlier crop sheets, if any (training matches)
    labels = load_labels(match_id)
    check = (
        check_labels(labels, frame, track, box_team.tolist(), box_role.tolist()) if labels else None
    )

    positions_info = json.loads((positions_dir(match_id) / POSITIONS_INFO).read_text())
    info = {
        "match_id": match_id,
        **report,
        "labels_check": check,
        "colour_boxes": len(colour_rows),
        "settings": cfg.model_dump(),
        "positions": {
            "created_at": positions_info.get("created_at"),
            "git_commit": positions_info.get("git_commit"),
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    kits = ", ".join(
        f"kit {s['kit']} {s['team']} ({100 * s['boxes'] / max(report['kept_boxes'], 1):.0f}%)"
        for s in sorted(report["kits"], key=lambda s: -s["boxes"])
        if s["boxes"]
    )
    ht = report["halftime_s"]
    log(
        f"{match_id}: {report['kit_cuts']} cuts where a piece changes kit, "
        f"{report['role_cuts']} where the detector's role changes; "
        f"{report['pieces']} pieces, {report['pieces_with_colour']} with a colour; "
        f"{kits}; halftime {'not found' if ht is None else f'at {ht / 60:.1f} min'}; "
        f"{report['goalkeeper_pieces']} keeper pieces; boxes with a team "
        f"{100 * report['boxes_with_team'] / max(report['kept_boxes'], 1):.1f}%; "
        f"{time.monotonic() - started:.0f} s"
    )
    if check:
        m = check["measures"]
        said = ", ".join(f"{k} {v['right']}/{v['total']}" for k, v in m.items())
        log(f"{match_id}: on the captain's labels ({check['said_on']}): {said}")
    return folder
