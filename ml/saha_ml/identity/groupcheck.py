"""The free grouping check (`saha identity check-grouping`): how well pieces are grouped into
players, without labels (Phase M4). Training matches only.

- **Rejoined** (like recall): every piece of a team with `split_min_crops` crops or more loses
  its middle third (crops and boxes) and becomes two pieces, minutes or seconds apart. The share
  whose two parts end up in one group again.
- **Wrongly joined** (like a false-merge rate): `hidden_share` of the pairs of pieces seen
  together (certainly two people) are hidden from the grouping, as constraints and for the bar.
  The share of hidden pairs that end up in one group: two people taken for one. Pieces seen
  together are always kept apart in real use; the hidden ones stand in for pieces of two
  people at different times, which nothing keeps apart but their looks.

Both come from one run with the identity stage's settings, after its cuts inside pieces; groups
per team are counted too.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.identity.config import IdentityConfig, load_identity_config
from saha_ml.paths import data_dir, git_commit

SPLIT = 10_000  # the second part of a split piece: piece + SPLIT


def split_pieces(
    box: dict[str, np.ndarray],
    pieces: dict[str, np.ndarray],
    crop_key: np.ndarray,
    crop_frame: np.ndarray,
    min_crops: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray, list[tuple]]:
    """Copies of the inputs with each long piece of team A or B cut in two: its first third
    stays, its last third becomes piece + SPLIT, its middle third is dropped. Returns the new
    box arrays, pieces, crop keys, the crops kept (mask) and the split (track, piece) list."""
    box = {k: v.copy() for k, v in box.items()}
    pieces = {k: v.copy() for k, v in pieces.items()}
    crop_key = crop_key.copy()
    keep = np.ones(len(crop_key), bool)
    order = np.lexsort((crop_frame, crop_key[:, 1], crop_key[:, 0]))
    keys = crop_key[order]
    bounds = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1, len(order)]
    team_of = {
        (int(t), int(p)): team
        for t, p, team in zip(pieces["track_id"], pieces["piece"], pieces["team"], strict=True)
    }
    split: list[tuple[int, int]] = []
    extra: dict[str, list[Any]] = {k: [] for k in pieces}
    row_key = box["track"] * 100_000 + box["piece"]
    for a, b in pairwise(bounds):
        rows = order[a:b]
        t, p = int(keys[a, 0]), int(keys[a, 1])
        if len(rows) < min_crops or team_of.get((t, p)) not in ("A", "B"):
            continue
        third = len(rows) // 3
        end_first, start_last = crop_frame[rows[third - 1]], crop_frame[rows[-third]]
        keep[rows[third:-third]] = False
        crop_key[rows[-third:], 1] = p + SPLIT
        mine = row_key == t * 100_000 + p
        later = mine & (box["frame"] >= start_last)
        box["kept"][mine & (box["frame"] > end_first) & (box["frame"] < start_last)] = False
        box["piece"][later] = p + SPLIT
        i = int(np.flatnonzero((pieces["track_id"] == t) & (pieces["piece"] == p))[0])
        for k in pieces:
            extra[k].append(pieces[k][i])
        extra["piece"][-1] = p + SPLIT
        extra["first_frame"][-1] = start_last
        extra["boxes"][-1] = int((later & box["kept"]).sum())
        pieces["last_frame"][i] = end_first
        pieces["boxes"][i] = int((mine & ~later & box["kept"]).sum())
        split.append((t, p))
    for k in pieces:
        pieces[k] = np.concatenate([pieces[k], np.asarray(extra[k], dtype=pieces[k].dtype)])
    return box, pieces, crop_key, keep, split


def check_match(match_id: str, cfg: IdentityConfig, embedder: str, seed: int = 0) -> dict[str, Any]:
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.group import assign_groups, piece_table, seen_together
    from saha_ml.identity.split import cut_pieces

    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops, or older than the teams stage; run appearance")
    emb = embed_match(match_id, embedder, cfg, log=lambda _: None)
    box, pieces, fps, _ = piece_table(match_id)
    key = np.column_stack([crops["track_id"].to_numpy(), crops["piece"].to_numpy()]).astype(
        np.int64
    )
    frame = crops["frame"].to_numpy()
    box, pieces, key, _ = cut_pieces(box, pieces, key, frame, emb, cfg.cut)
    box, pieces, key, keep, split = split_pieces(
        box, pieces, key, frame, cfg.group_check.split_min_crops
    )
    seen = sorted(seen_together(box, cfg.group))
    rng = np.random.default_rng(seed)
    hide = rng.random(len(seen)) < cfg.group_check.hidden_share
    used = {s for s, h in zip(seen, hide, strict=True) if not h}
    hidden = [s for s, h in zip(seen, hide, strict=True) if h]
    group, _, report = assign_groups(box, pieces, key[keep], emb[keep], fps, cfg.group, seen=used)
    at = {
        (int(t), int(p)): g
        for t, p, g in zip(pieces["track_id"], pieces["piece"], group, strict=True)
    }
    rejoined = [
        at.get((t, p)) is not None and at.get((t, p)) == at.get((t, p + SPLIT)) for t, p in split
    ]
    pairs = [(at.get(a), at.get(b)) for a, b in hidden if at.get(a) and at.get(b)]
    wrong = [ga == gb for ga, gb in pairs]
    return {
        "rejoined": float(np.mean(rejoined)) if rejoined else None,
        "split_pieces": len(split),
        "wrongly_joined": float(np.mean(wrong)) if wrong else None,
        "hidden_pairs": len(pairs),
        "groups_per_team": report["groups_per_team"],
        "bars": report["bars"],
        "_rejoined": int(sum(rejoined)),
        "_wrong": int(sum(wrong)),
    }


def run_group_check(
    *,
    matches: Sequence[str] | None = None,
    embedders: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_identity_config()
    matches = list(matches or cfg.bakeoff.matches)
    if set(matches) & set(golden_matches()):
        raise RuntimeError("the grouping check chooses settings: never on a golden match")
    names = list(embedders or [cfg.embedder])
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        per = {m: check_match(m, cfg, name) for m in matches}
        for m, r in per.items():
            log(
                f"{m} {name}: rejoined {100 * (r['rejoined'] or 0):.1f}% of {r['split_pieces']}, "
                f"wrongly joined {100 * (r['wrongly_joined'] or 0):.1f}% of {r['hidden_pairs']}; "
                f"groups {r['groups_per_team']}"
            )
        split = sum(r["split_pieces"] for r in per.values())
        hidden = sum(r["hidden_pairs"] for r in per.values())
        results[name] = {
            "all": {
                "rejoined": sum(r["_rejoined"] for r in per.values()) / split if split else None,
                "split_pieces": split,
                "wrongly_joined": sum(r["_wrong"] for r in per.values()) / hidden
                if hidden
                else None,
                "hidden_pairs": hidden,
            },
            "per_match": {
                m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in per.items()
            },
        }
        a = results[name]["all"]
        log(
            f"all {name}: rejoined {100 * (a['rejoined'] or 0):.1f}%, wrongly joined "
            f"{100 * (a['wrongly_joined'] or 0):.1f}%"
        )
    stamp = datetime.now(UTC)
    folder = data_dir() / "reports" / "identity" / f"grouping_{stamp:%Y%m%dT%H%M%SZ}"
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "matches": matches,
        "settings": {
            "group": cfg.group.model_dump(),
            "cut": cfg.cut.model_dump(),
            "group_check": cfg.group_check.model_dump(),
        },
        "results": results,
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    log(f"report: {folder / 'results.json'}")
    from saha_ml.progress import sync

    sync(log)
    return folder
