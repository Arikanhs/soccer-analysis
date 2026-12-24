"""The free check of appearance embeddings: no labels, only what must be true (Phase M4).

- **Same person:** two crops of one piece at least `min_gap_s` apart (a piece is one person,
  bar a swap the cuts missed).
- **Two people:** crops of two pieces of the same team seen together for `min_together_s` or
  more, their boxes overlapping by less than `max_together_iou` (not two tracks on one
  person). Same team, so the shirt doesn't tell them apart: the hard case.

Scores:
- `auc`: the chance that a same-person pair is more similar than a two-people pair;
  `tpr_at_fpr_1` / `_5`: the share of same-person pairs above the similarity that only 1% / 5%
  of two-people pairs reach;
- `rank1`: per piece with `min_piece_crops` crops or more, its first third (mean embedding)
  against its last third and the pieces of its team seen together with it: the share where its
  own last third is the most similar. Closer to the use (pieces matched to pieces), but its
  thirds are seconds apart, while pieces of one player can be minutes apart in other light.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

import numpy as np

from saha_ml.identity.config import Bakeoff

Key = tuple[int, int]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def together(
    frame: np.ndarray,
    track: np.ndarray,
    piece: np.ndarray,
    team: np.ndarray,
    boxes: np.ndarray,
    min_frames: float,
    max_iou: float,
    teams: tuple[str, ...] = ("A", "B"),
) -> set[tuple[Key, Key]]:
    """Pairs of pieces (track_id, piece) of the same team seen together in `min_frames` frames
    or more, their boxes overlapping by less than `max_iou` there (median): two people, not
    two tracks on one. The arrays are the kept boxes; a piece's team is its boxes' majority."""
    order = np.lexsort((frame, piece, track))
    frame, track, piece, team, boxes = (a[order] for a in (frame, track, piece, team, boxes))
    pair = np.column_stack([track, piece])
    bounds = np.r_[0, np.flatnonzero(np.any(np.diff(pair, axis=0) != 0, axis=1)) + 1, len(frame)]
    segs = []
    for a, b in pairwise(bounds):
        t = team[a:b]
        named = t[np.isin(t, teams)]
        if len(named) == 0:
            continue
        values, counts = np.unique(named, return_counts=True)
        segs.append((int(track[a]), int(piece[a]), values[counts.argmax()], a, b))
    segs.sort(key=lambda s: frame[s[3]])
    out: set[tuple[Key, Key]] = set()
    for i, (t1, p1, team1, a1, b1) in enumerate(segs):
        end1 = frame[b1 - 1]
        for t2, p2, team2, a2, b2 in segs[i + 1 :]:
            if frame[a2] > end1:
                break
            if team1 != team2 or t1 == t2:
                continue
            common, i1, i2 = np.intersect1d(frame[a1:b1], frame[a2:b2], return_indices=True)
            if len(common) < max(min_frames, 1):
                continue
            if np.median(_iou(boxes[a1:b1][i1], boxes[a2:b2][i2])) < max_iou:
                k1, k2 = (t1, p1), (t2, p2)
                out.add((min(k1, k2), max(k1, k2)))
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if not len(pos) or not len(neg):
        return None
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pair_scores(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {
        "positive_pairs": len(pos),
        "negative_pairs": len(neg),
        "auc": _auc(pos, neg),
    }
    for fpr in (1, 5):
        if len(neg) and len(pos):
            threshold = float(np.quantile(neg, 1 - fpr / 100))
            out[f"tpr_at_fpr_{fpr}"] = float((pos > threshold).mean())
            out[f"threshold_at_fpr_{fpr}"] = threshold
        else:
            out[f"tpr_at_fpr_{fpr}"] = out[f"threshold_at_fpr_{fpr}"] = None
    return out


def free_check(
    crop_key: np.ndarray,
    crop_frame: np.ndarray,
    emb: np.ndarray,
    pairs: set[tuple[Key, Key]],
    fps: float,
    cfg: Bakeoff,
    seed: int = 0,
) -> dict[str, Any]:
    """Scores of one embedder on one match. `crop_key`: (n, 2) track_id and piece per crop."""
    rng = np.random.default_rng(seed)
    by_piece: dict[Key, np.ndarray] = {}
    order = np.lexsort((crop_frame, crop_key[:, 1], crop_key[:, 0]))
    keys = crop_key[order]
    bounds = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1, len(order)]
    for a, b in pairwise(bounds):
        by_piece[(int(keys[a, 0]), int(keys[a, 1]))] = order[a:b]

    pos_a, pos_b = [], []
    gap = cfg.min_gap_s * fps
    for rows in by_piece.values():
        if len(rows) < 2:
            continue
        i, j = np.triu_indices(len(rows), 1)
        far = np.abs(crop_frame[rows[i]] - crop_frame[rows[j]]) >= gap
        pos_a.append(rows[i[far]])
        pos_b.append(rows[j[far]])
    neg_a, neg_b = [], []
    for k1, k2 in pairs:
        r1, r2 = by_piece.get(k1), by_piece.get(k2)
        if r1 is None or r2 is None:
            continue
        neg_a.append(np.repeat(r1, len(r2)))
        neg_b.append(np.tile(r2, len(r1)))

    def sims(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
        if not a:
            return np.zeros(0)
        aa, bb = np.concatenate(a), np.concatenate(b)
        if len(aa) > cfg.max_pairs:
            keep = rng.choice(len(aa), cfg.max_pairs, replace=False)
            aa, bb = aa[keep], bb[keep]
        return np.einsum("ij,ij->i", emb[aa], emb[bb])

    pos, neg = sims(pos_a, pos_b), sims(neg_a, neg_b)
    out = pair_scores(pos, neg)

    # piece retrieval: first third against last third and the pieces seen together with it
    partners: dict[Key, list[Key]] = {}
    for k1, k2 in pairs:
        partners.setdefault(k1, []).append(k2)
        partners.setdefault(k2, []).append(k1)

    def mean(rows: np.ndarray) -> np.ndarray:
        m = emb[rows].mean(0)
        return m / max(float(np.linalg.norm(m)), 1e-9)

    hits, tried, distractors = 0, 0, []
    for key, rows in by_piece.items():
        if len(rows) < cfg.min_piece_crops or key not in partners:
            continue
        others = [by_piece[k] for k in partners[key] if k in by_piece and len(by_piece[k]) >= 3]
        if not others:
            continue
        third = len(rows) // 3
        q, p = mean(rows[:third]), mean(rows[-third:])
        best_other = max(float(q @ mean(o)) for o in others)
        hits += float(q @ p) > best_other
        tried += 1
        distractors.append(len(others))
    out["rank1"] = hits / tried if tried else None
    out["rank1_pieces"] = tried
    out["rank1_distractors_mean"] = float(np.mean(distractors)) if distractors else None
    out["_pos"], out["_neg"] = pos, neg  # for pooling over matches; dropped from reports
    out["_hits"], out["_tried"] = hits, tried
    return out


def pool(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """One embedder's scores over several matches: pairs pooled, retrieval summed."""
    pos = np.concatenate([r["_pos"] for r in results.values()])
    neg = np.concatenate([r["_neg"] for r in results.values()])
    out = pair_scores(pos, neg)
    hits = sum(r["_hits"] for r in results.values())
    tried = sum(r["_tried"] for r in results.values())
    out["rank1"] = hits / tried if tried else None
    out["rank1_pieces"] = tried
    return out
