"""Swaps inside a piece, found by look (Phase M4).

The positions stage cuts a track where it jumps, and the teams stage where its kit or the
detector's role changes for about 2 s. A swap between two players side by side in one kit, or a
short one across kits, gets through both, and would give one name to two people.

Along a piece, its crops (in time order) are split where their looks differ most: the split into
a first and a last run that maximises the lower of the two runs' mean similarity within, minus
the mean similarity between them. It is cut there if that change is at least `min_change`, with
at least `min_side` crops a side, then each run is looked at again, up to `max_cuts` cuts a
piece. The cut goes at the frame between the two runs' crops where the piece's box overlaps
another person's box most (swaps happen as players cross), or halfway if it never does. A later
part becomes piece + PART × its part number (1, 2, ...). A part whose crops look more like the
other team than its own, by `team_margin` against each team's mean look, moves to that team.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from saha_ml.identity.config import Cut

PART = 100  # a cut piece's later parts: piece + PART * part; teams-stage pieces stay below it


def best_split(emb: np.ndarray, min_side: int) -> tuple[float, int]:
    """The split of crops in time order (L2-normalised rows) into a first and a last run whose
    looks differ most: (change, number of crops in the first run). (-inf, 0) if too few."""
    n = len(emb)
    best = (-np.inf, 0)
    if n < 2 * min_side:
        return best
    sim = emb @ emb.T
    for c in range(min_side, n - min_side + 1):
        a, b = sim[:c, :c], sim[c:, c:]
        within_a = (a.sum() - np.trace(a)) / (c * (c - 1)) if c > 1 else 1.0
        within_b = (b.sum() - np.trace(b)) / ((n - c) * (n - c - 1)) if n - c > 1 else 1.0
        change = min(within_a, within_b) - float(sim[:c, c:].mean())
        if change > best[0]:
            best = (float(change), c)
    return best


def find_cuts(emb: np.ndarray, cfg: Cut) -> list[int]:
    """Where a piece's crops (time order) change person: indices of the first crop of each later
    part, sorted."""
    cuts: list[int] = []
    todo = [(0, len(emb))]
    while todo and len(cuts) < cfg.max_cuts:
        # the biggest change among the runs still to look at goes first
        found = [(best_split(emb[a:b], cfg.min_side), a, b) for a, b in todo]
        (change, c), a, b = max(found, key=lambda x: x[0][0])
        if change < cfg.min_change:
            break
        todo.remove((a, b))
        cuts.append(a + c)
        todo += [(a, a + c), (a + c, b)]
    return sorted(cuts)


def overlap(box: np.ndarray, others: np.ndarray) -> float:
    """The largest share of `box` (x1, y1, x2, y2) covered by one of `others`."""
    if not len(others):
        return 0.0
    w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    area = max(float((box[2] - box[0]) * (box[3] - box[1])), 1e-9)
    return float((w * h).max() / area)


def cut_frame(
    rows: np.ndarray, frame: np.ndarray, boxes: np.ndarray, by_frame: Any, after: int, upto: int
) -> int:
    """The first frame of the later part: among the piece's `rows` with a frame in
    (after, upto], the one where its box is most covered by another person's; halfway if none."""
    mine = rows[(frame[rows] > after) & (frame[rows] <= upto)]
    best, at = 0.0, None
    for r in mine:
        others = [o for o in by_frame(int(frame[r])) if o != r]
        cover = overlap(boxes[r], boxes[others]) if others else 0.0
        if cover > best:
            best, at = cover, int(frame[r])
    return at if at is not None else (after + upto) // 2 + 1


def cut_pieces(
    box: dict[str, np.ndarray],
    pieces: dict[str, np.ndarray],
    crop_key: np.ndarray,
    crop_frame: np.ndarray,
    emb: np.ndarray,
    cfg: Cut,
    teams: Sequence[str] = ("A", "B"),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Copies of the per-box arrays, the pieces and the crop keys with pieces cut where their
    looks change; and a report (cuts, parts moved to the other team, each cut's details)."""
    box = {k: v.copy() for k, v in box.items()}
    pieces = {k: v.copy() for k, v in pieces.items()}
    crop_key = crop_key.copy()
    if (pieces["piece"] >= PART).any():
        raise ValueError(f"teams-stage pieces must stay below {PART}")
    norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    index = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(zip(pieces["track_id"], pieces["piece"], strict=True))
    }
    crop_team = np.array(
        [pieces["team"][index[(int(t), int(p))]] if (int(t), int(p)) in index else None
         for t, p in crop_key],
        object,
    )  # fmt: skip
    centre = {}
    for t in teams:
        m = norm[crop_team == t].mean(0) if (crop_team == t).any() else np.zeros(emb.shape[1])
        centre[t] = m / max(float(np.linalg.norm(m)), 1e-9)

    order = np.lexsort((crop_frame, crop_key[:, 1], crop_key[:, 0]))
    keys = crop_key[order]
    bounds = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1, len(order)]
    frame_order = np.argsort(box["frame"], kind="stable")
    sorted_frames = box["frame"][frame_order]

    def by_frame(f: int) -> np.ndarray:
        a, b = np.searchsorted(sorted_frames, [f, f + 1])
        return frame_order[a:b]

    row_of = box["track"] * PART * 10 + box["piece"]
    extra: dict[str, list[Any]] = {k: [] for k in pieces}
    details: list[dict[str, Any]] = []
    moved = 0
    for a, b in pairwise(bounds):
        rows = order[a:b]
        t, p = int(keys[a, 0]), int(keys[a, 1])
        i = index.get((t, p))
        if i is None:
            continue
        cuts = find_cuts(norm[rows], cfg)
        if not cuts:
            continue
        mine = np.flatnonzero(row_of == t * PART * 10 + p)
        starts = [
            cut_frame(mine, box["frame"], box["boxes"], by_frame,
                      int(crop_frame[rows[c - 1]]), int(crop_frame[rows[c]]))
            for c in cuts
        ]  # fmt: skip
        edges = [np.iinfo(np.int64).min, *starts, np.iinfo(np.int64).max]
        team = pieces["team"][i]
        for k, (lo, hi) in enumerate(pairwise(edges)):
            new = p + PART * k
            part_rows = mine[(box["frame"][mine] >= lo) & (box["frame"][mine] < hi)]
            in_part = rows[(crop_frame[rows] >= lo) & (crop_frame[rows] < hi)]
            kept = part_rows[box["kept"][part_rows]]
            part_team = team
            if team in teams and len(in_part):
                look = norm[in_part].mean(0)
                look /= max(float(np.linalg.norm(look)), 1e-9)
                other = max((o for o in teams if o != team), key=lambda o: look @ centre[o])
                if look @ centre[other] - look @ centre[team] >= cfg.team_margin:
                    part_team = other
                    moved += 1
                    box["team"][part_rows] = other
            if k == 0:  # the first part keeps the piece's number and row
                pieces["boxes"][i] = len(kept)
                if len(kept):
                    pieces["last_frame"][i] = int(box["frame"][kept].max())
                pieces["team"][i] = part_team
            else:
                box["piece"][part_rows] = new
                crop_key[in_part, 1] = new
                for col in pieces:
                    extra[col].append(pieces[col][i])
                extra["piece"][-1] = new
                extra["boxes"][-1] = len(kept)
                extra["first_frame"][-1] = int(box["frame"][kept].min()) if len(kept) else lo
                extra["last_frame"][-1] = int(box["frame"][kept].max()) if len(kept) else lo
                extra["team"][-1] = part_team
            details.append(
                {"track_id": t, "piece": p, "part": new, "from_frame": int(max(lo, 0)),
                 "crops": len(in_part), "team": team, "part_team": part_team}
            )  # fmt: skip
    for col in pieces:
        pieces[col] = np.concatenate([pieces[col], np.asarray(extra[col], dtype=pieces[col].dtype)])
    report = {
        "pieces_cut": len({(d["track_id"], d["piece"]) for d in details}),
        "parts": len(details),  # the first parts included
        "parts_moved_team": moved,
        "cuts": details,
    }
    return box, pieces, crop_key, report


def crop_pieces(match_id: str, crops: Any) -> np.ndarray:
    """Each crop's piece as the identity stage cut it (its boxes.parquet, row-aligned with the
    people table); the teams-stage piece where the identity stage hasn't run since the crops."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import CROPS, identity_dir
    from saha_ml.identity.group import BOXES

    folder = identity_dir(match_id)
    path = folder / BOXES
    if not path.exists() or path.stat().st_mtime < (folder / CROPS).stat().st_mtime:
        return crops["piece"].to_numpy().astype(np.int64)
    piece = pq.read_table(path, columns=["piece"])["piece"].to_numpy().astype(np.int64)
    return piece[crops["row"].to_numpy()]
