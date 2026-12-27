"""Pieces grouped into players, per match (`--stage identity`, Phase M4).

First, pieces are cut where their crops' looks change (a swap the earlier cuts missed:
saha_ml/identity/split.py); a later part is numbered piece + 100 × its part. Then per team (A, B
and the referee apart; keepers count in their team), each piece with crops is
described by the mean of its crops' embeddings (embedder: configs/identity.yaml). Two pieces can
never be one person when:
- they were seen together (`min_common_frames`, boxes apart: `max_common_iou`);
- one ends too far from where the other starts to get there in the time between them
  (`max_speed_mps`, `position_slack_m`).

Pieces are merged most similar first: average linkage, each piece weighted by its crops. Never
across a constraint, and only while the similarity is at least the `link_quantile` of the
team's pieces seen together (certainly two people): each match sets its own bar, in its own
light. Groups are numbered per team by screen time (A1 has the most boxes).

data/matches/<match_id>/identity/
    pieces.parquet  one row per piece (teams-stage pieces, cut): track_id, piece, team, role, group (null:
                    no crops, or no team), crops, boxes, first/last frame, fit (its mean
                    similarity to the rest of its group; null when alone)
    boxes.parquet   one row per row of the positions stage's people table: frame, track_id,
                    piece, group
    groups.json     each group's team, pieces, boxes, seconds, first and last second; the bars
                    used; each group's 3 most alike groups it could still join (`nearest`,
                    hints on the review page); the cuts inside pieces; counts; settings, inputs
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.identity.config import Group, IdentityConfig, load_identity_config
from saha_ml.identity.crops import identity_dir
from saha_ml.identity.gallery import apart_pairs
from saha_ml.paths import git_commit

PIECES = "pieces.parquet"
BOXES = "boxes.parquet"
GROUPS = "groups.json"
TEAMS = ("A", "B", "referee")


def constrained_linkage(
    sim: np.ndarray, size: np.ndarray, cannot: np.ndarray, threshold: float
) -> np.ndarray:
    """Average-linkage clustering of n items (`sim`: their similarities; `size`: weights) that
    never puts two items with `cannot` in one cluster, stopping when the best allowed merge is
    below `threshold`. Returns a cluster index per item (the index of one of its members)."""
    n = len(sim)
    link = sim.astype(float).copy()
    blocked = cannot.copy() | np.eye(n, dtype=bool)
    size = size.astype(float).copy()
    label = np.arange(n)
    active = np.ones(n, bool)
    while True:
        masked = np.where(blocked, -np.inf, link)
        masked[~active] = -np.inf
        masked[:, ~active] = -np.inf
        flat = int(np.argmax(masked))
        i, j = divmod(flat, n)
        if not np.isfinite(masked[i, j]) or masked[i, j] < threshold:
            break
        wi, wj = size[i], size[j]
        row = (wi * link[i] + wj * link[j]) / (wi + wj)
        link[i], link[:, i] = row, row
        blocked[i] |= blocked[j]
        blocked[:, i] = blocked[i]
        blocked[i, i] = True
        size[i] += wj
        active[j] = False
        label[label == j] = i
    return label


def nearest_groups(
    sim: np.ndarray, size: np.ndarray, cannot: np.ndarray, label: np.ndarray, top: int = 3
) -> dict[int, list[tuple[int, float]]]:
    """For each cluster, the `top` most alike other clusters it could still join (no `cannot`
    between their members), most alike first: {cluster: [(other, average similarity), ...]}."""
    ids, inv = np.unique(label, return_inverse=True)
    onehot = np.zeros((len(label), len(ids)))
    onehot[np.arange(len(label)), inv] = 1
    weight = size.astype(float) @ onehot
    pair = onehot.T @ (sim * np.outer(size, size)) @ onehot
    between = pair / np.maximum(np.outer(weight, weight), 1e-9)
    blocked = (onehot.T @ cannot.astype(float) @ onehot) > 0
    np.fill_diagonal(blocked, True)
    between[blocked] = -np.inf
    out = {}
    for a in range(len(ids)):
        best = np.argsort(-between[a])[:top]
        best = best[np.isfinite(between[a, best])]
        if len(best):
            out[int(ids[a])] = [(int(ids[b]), float(between[a, b])) for b in best]
    return out


def unreachable(
    first: np.ndarray,
    last: np.ndarray,
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    fps: float,
    cfg: Group,
) -> np.ndarray:
    """(n, n): pieces that can't be one person because one ends too far from where the other
    starts. Positions unknown (NaN): no constraint."""
    gap = (first[None, :] - last[:, None]) / fps  # i ends, then j starts
    dist = np.linalg.norm(start_xy[None, :, :] - end_xy[:, None, :], axis=-1)
    far = (gap > 0) & (dist > cfg.max_speed_mps * gap + cfg.position_slack_m)
    far &= np.isfinite(dist)
    return far | far.T


def group_team(
    emb: np.ndarray,
    size: np.ndarray,
    cannot: np.ndarray,
    negatives: np.ndarray,
    cfg: Group,
) -> tuple[np.ndarray, float | None]:
    """One team's pieces (L2-normalised mean embeddings, crop counts, constraints) into
    groups, with the bar from `negatives` (index pairs of pieces seen together)."""
    if len(emb) == 0:
        return np.zeros(0, int), None
    sim = emb @ emb.T
    if len(negatives):
        bar = float(np.quantile(sim[negatives[:, 0], negatives[:, 1]], cfg.link_quantile))
    else:
        bar = 1.0  # nothing tells two people apart: merge nothing
    return constrained_linkage(sim, size, cannot, bar), bar


def piece_table(
    match_id: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, int]:
    """Per-box arrays (kept rows: frame, track, piece, team, boxes, xy) and the teams stage's
    pieces, the fps and the number of people rows."""
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.pitch.positions import load_people
    from saha_ml.team.assign import BOXES as TEAM_BOXES
    from saha_ml.team.assign import PIECES as TEAM_PIECES
    from saha_ml.team.assign import teams_dir
    from saha_ml.track.tracking import track_dir

    meta = load_ingested(match_id)
    people = load_people(match_id)
    teams = pq.read_table(teams_dir(match_id) / TEAM_BOXES)
    tracks = pq.read_table(track_dir(match_id) / "tracks.parquet", columns=["x1", "y1", "x2", "y2"])
    box = {
        "frame": people["frame"].to_numpy().astype(np.int64),
        "track": people["track_id"].to_numpy().astype(np.int64),
        "piece": teams["piece"].to_numpy().astype(np.int64),
        "team": np.asarray(teams["team"].to_pylist(), object),
        "kept": people["kept"].to_numpy(),
        "xy": np.column_stack([people["x_m"].to_numpy(), people["y_m"].to_numpy()]).astype(float),
        "boxes": np.column_stack([tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]),
    }
    pieces = pq.read_table(teams_dir(match_id) / TEAM_PIECES).to_pydict()
    return (
        box,
        {k: np.asarray(v, object if k in ("team", "role", "team_by") else None) for k, v in pieces.items()},
        meta.video.fps_value,
        people.num_rows,
    )  # fmt: skip


def seen_together(
    box: dict[str, np.ndarray], cfg: Group
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """Pairs of pieces of one team (or two referees) seen together: two people."""
    from saha_ml.identity.freecheck import together

    k = box["kept"]
    return together(
        box["frame"][k], box["track"][k], box["piece"][k], box["team"][k], box["boxes"][k],
        cfg.min_common_frames, cfg.max_common_iou, teams=TEAMS,
    )  # fmt: skip


def assign_groups(
    box: dict[str, np.ndarray],
    pieces: dict[str, np.ndarray],
    crop_key: np.ndarray,
    crop_emb: np.ndarray,
    fps: float,
    cfg: Group,
    seen: set[tuple[tuple[int, int], tuple[int, int]]] | None = None,
    clear: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """A group name per teams-stage piece (None: left out), each piece's fit, and a report.
    `seen`: the pairs of pieces seen together, if already known (the free grouping check hides
    some of them). `clear`: per piece, the named player of ours it clearly looks like (None:
    unclear); two pieces clearly two different players are never one group."""
    n = len(pieces["track_id"])
    index = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(zip(pieces["track_id"], pieces["piece"], strict=True))
    }
    crops = np.zeros(n, np.int64)
    mean = np.zeros((n, crop_emb.shape[1]))
    for (t, p), e in zip(map(tuple, crop_key), crop_emb, strict=True):
        i = index.get((int(t), int(p)))
        if i is not None:
            crops[i] += 1
            mean[i] += e
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)

    # where each piece starts and ends (its first and last placed box)
    k = box["kept"]
    rows = np.flatnonzero(k)
    rows = rows[np.lexsort((box["frame"][rows], box["piece"][rows], box["track"][rows]))]
    start_xy = np.full((n, 2), np.nan)
    end_xy = np.full((n, 2), np.nan)
    pair = np.column_stack([box["track"][rows], box["piece"][rows]])
    bounds = np.r_[0, np.flatnonzero(np.any(np.diff(pair, axis=0) != 0, axis=1)) + 1, len(rows)]
    for a, b in pairwise(bounds):
        i = index.get((int(pair[a, 0]), int(pair[a, 1])))
        if i is None:
            continue
        seg = rows[a:b]
        placed = seg[np.all(np.isfinite(box["xy"][seg]), axis=1)]
        if len(placed):
            start_xy[i], end_xy[i] = box["xy"][placed[0]], box["xy"][placed[-1]]

    if seen is None:
        seen = seen_together(box, cfg)
    group = np.full(n, None, object)
    fit = np.full(n, np.nan)
    report: dict[str, Any] = {
        "bars": {},
        "groups_per_team": {},
        "pieces_grouped": {},
        "nearest": {},  # each group's 3 most alike groups it could still join (review hints)
        "apart_pairs": {},  # pairs kept apart only because they clearly look like two players
    }
    first = pieces["first_frame"].astype(np.int64)
    last = pieces["last_frame"].astype(np.int64)
    for team in TEAMS:
        mine = np.flatnonzero((pieces["team"] == team) & (crops > 0))
        if not len(mine):
            continue
        local = {int(i): j for j, i in enumerate(mine)}
        cannot = unreachable(first[mine], last[mine], start_xy[mine], end_xy[mine], fps, cfg)
        neg = []
        for k1, k2 in seen:
            a, b = index.get(k1), index.get(k2)
            if a in local and b in local:
                cannot[local[a], local[b]] = cannot[local[b], local[a]] = True
                neg.append((local[a], local[b]))
        if clear is not None:
            apart = apart_pairs(clear[mine].tolist())
            report["apart_pairs"][team] = int(np.triu(apart & ~cannot, 1).sum())
            cannot |= apart  # the bar still comes from the pieces seen together only
        label, bar = group_team(
            mean[mine], crops[mine], cannot, np.asarray(neg).reshape(-1, 2), cfg
        )
        # number groups by screen time
        boxes_of = {c: int(pieces["boxes"][mine[label == c]].sum()) for c in np.unique(label)}
        order = sorted(boxes_of, key=lambda c: -boxes_of[c])
        prefix = "R" if team == "referee" else team
        names = {c: f"{prefix}{r + 1}" for r, c in enumerate(order)}
        sim = mean[mine] @ mean[mine].T
        for c, near in nearest_groups(sim, crops[mine], cannot, label).items():
            report["nearest"][names[c]] = [
                {"group": names[o], "similarity": round(v, 3)} for o, v in near
            ]
        for j, i in enumerate(mine):
            group[i] = names[label[j]]
            others = np.flatnonzero((label == label[j]) & (np.arange(len(mine)) != j))
            if len(others):
                fit[i] = float(sim[j, others].mean())
        report["bars"][team] = bar
        report["groups_per_team"][team] = len(order)
        report["pieces_grouped"][team] = len(mine)
    report["pieces"] = n
    report["pieces_with_crops"] = int((crops > 0).sum())
    report["pieces_seen_together"] = len(seen)
    report["crops"] = crops
    return group, fit, report


def run_identity(
    match_id: str, *, config: IdentityConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    from saha_ml.identity.crops import CROPS_INFO, load_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.gallery import piece_players
    from saha_ml.identity.split import cut_pieces

    started = time.monotonic()
    cfg = config or load_identity_config()
    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops, or older than the teams stage; run appearance")
    emb = embed_match(match_id, cfg.embedder, cfg, log=log)
    box, pieces, fps, n_rows = piece_table(match_id)
    key = np.column_stack([crops["track_id"].to_numpy(), crops["piece"].to_numpy()])
    box, pieces, key, cuts = cut_pieces(
        box, pieces, key.astype(np.int64), crops["frame"].to_numpy(), emb, cfg.cut
    )
    if cfg.group_embedder and cfg.group_embedder != cfg.embedder:
        # pieces are cut by `embedder` (so saved labels, kept per piece, stay valid) and grouped
        # by `group_embedder`'s looks (a head taught with the captain's names)
        emb = embed_match(match_id, cfg.group_embedder, cfg, log=log)
    # pieces that clearly look like two different named players of ours are kept apart
    clear = piece_players(match_id, pieces, key, cfg) if cfg.group.apart else None
    group, fit, report = assign_groups(box, pieces, key, emb, fps, cfg.group, clear=clear)
    if clear is not None:
        report["pieces_clear"] = int(sum(1 for w in clear if w))
    crops_per_piece = report.pop("crops")

    folder = identity_dir(match_id)
    index = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(zip(pieces["track_id"], pieces["piece"], strict=True))
    }
    row_piece = np.array(
        [index.get((int(t), int(p)), -1) for t, p in zip(box["track"], box["piece"], strict=True)]
    )
    row_group = np.where((row_piece >= 0) & box["kept"], group[np.maximum(row_piece, 0)], None)
    tables = {
        PIECES: pa.table(
            {
                "track_id": pa.array(pieces["track_id"]),
                "piece": pa.array(pieces["piece"].astype(np.int16)),
                "team": pa.array(pieces["team"].tolist(), pa.string()),
                "role": pa.array(pieces["role"].tolist(), pa.string()),
                "group": pa.array(group.tolist(), pa.string()),
                "crops": pa.array(crops_per_piece),
                "boxes": pa.array(pieces["boxes"]),
                "first_frame": pa.array(pieces["first_frame"]),
                "last_frame": pa.array(pieces["last_frame"]),
                "fit": pa.array(fit.astype(np.float32)),
            }
        ),
        BOXES: pa.table(
            {
                "frame": pa.array(box["frame"]),
                "track_id": pa.array(box["track"]),
                "piece": pa.array(box["piece"].astype(np.int16)),
                "group": pa.array(row_group.tolist(), pa.string()),
            }
        ),
    }
    for name, table in tables.items():
        tmp = folder / f"{name}.tmp"
        pq.write_table(table, tmp)
        tmp.replace(folder / name)
    assert tables[BOXES].num_rows == n_rows

    groups = []
    for g in sorted({x for x in group if x}, key=lambda g: (g[0], int(g[1:]))):
        sel = group == g
        groups.append(
            {
                "group": g,
                "team": pieces["team"][sel][0],
                "pieces": int(sel.sum()),
                "boxes": int(pieces["boxes"][sel].sum()),
                "seconds": round(float(pieces["boxes"][sel].sum()) / fps, 1),
                "first_s": round(float(pieces["first_frame"][sel].min()) / fps, 1),
                "last_s": round(float(pieces["last_frame"][sel].max()) / fps, 1),
            }
        )
    kept_boxes = int(box["kept"].sum())
    grouped_boxes = int(sum(1 for g in row_group if g))
    info = {
        "match_id": match_id,
        "embedder": cfg.embedder,
        "group_embedder": cfg.group_embedder or cfg.embedder,
        **report,
        "inner_cuts": cuts,
        "kept_boxes": kept_boxes,
        "grouped_boxes": grouped_boxes,
        "groups": groups,
        "settings": {"group": cfg.group.model_dump(), "cut": cfg.cut.model_dump()},
        "crops": json.loads((folder / CROPS_INFO).read_text()).get("created_at"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / GROUPS).write_text(json.dumps(info, indent=1, default=float) + "\n", encoding="utf-8")
    per_team = ", ".join(f"{t} {n}" for t, n in report["groups_per_team"].items())
    log(
        f"{match_id}: {cuts['pieces_cut']} pieces cut where their looks change "
        f"({cuts['parts_moved_team']} parts moved team); "
        f"{report['pieces_with_crops']} of {report['pieces']} pieces grouped into "
        f"groups ({per_team}); boxes with a group {100 * grouped_boxes / max(kept_boxes, 1):.1f}%; "
        f"{time.monotonic() - started:.0f} s"
    )
    return folder
