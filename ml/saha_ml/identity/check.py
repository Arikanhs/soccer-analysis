"""`saha review check`: the captain's saved names that are likely wrong, to fix (Phase M4).

On each checked match (labels/identities.json), two kinds of saved names are likely wrong:

- **Same name, same moment:** two pieces of our team given the same name that are on screen at the
  same time with their boxes apart (`group.max_common_iou`), for `check.min_together_s` seconds or
  more and `check.min_together_share` or more of the shorter one's frames. One person can't be in
  two places: at least one of the two names is wrong (or the tracker followed one person twice).
  This needs no model.
- **Looks like someone else:** a piece named one player whose crops clearly look like another
  (`group.apart`'s bars; the gallery from the other matches, in the space held out for the match).

Golden is checked too: its labels are what identity accuracy is scored against, and a wrong name
there is a label to fix (the captain decides each), not a setting to tune.

The captain's answers are kept per match in labels/check.json, and each fix moves the piece in
labels/identities.json: to a row of ours with the new name (a new row if there is none), to the
opponents, or under "mixed" (two or more people); choosing the name it had moves it back to its
row. Never written while `saha review identities` runs on the same match.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.quality.run import match_dir

CHECK = Path("labels") / "check.json"
NOT_OURS = "not ours"
TWO = "two people"
MIXED = "mixed"


def check_path(match_id: str) -> Path:
    return match_dir(match_id) / CHECK


def load_check(match_id: str) -> dict[str, Any]:
    path = check_path(match_id)
    if path.exists():
        return dict(json.loads(path.read_text()))
    return {"match_id": match_id, "moved": {}, "answers": {}}


def together_frames(
    rows: Iterable[tuple[int, str, tuple[float, float, float, float]]],
    name: dict[str, str],
    max_iou: float,
) -> tuple[dict[tuple[str, str], list[int]], dict[str, int]]:
    """Per pair of pieces with the same name, the frames both are on screen with their boxes
    apart (IoU under `max_iou`); and each named piece's frames. `rows`: (frame, piece, box)."""
    at: dict[int, dict[str, list[tuple[str, tuple[float, float, float, float]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    frames_of: dict[str, int] = defaultdict(int)
    for f, k, b in rows:
        n = name.get(k)
        if n:
            at[f][n].append((k, b))
            frames_of[k] += 1
    common: dict[tuple[str, str], list[int]] = defaultdict(list)
    for f, by_name in at.items():
        for ks in by_name.values():
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    (a, ba), (c, bc) = sorted((ks[i], ks[j]))
                    if a != c and _iou(ba, bc) < max_iou:
                        common[(a, c)].append(f)
    return dict(common), dict(frames_of)


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def _our_names(labels: dict[str, Any]) -> dict[str, str]:
    from saha_ml.identity.roster import canonical, load_roster

    roster = load_roster()
    return {
        f"{int(t)}:{int(p)}": canonical(g["name"], roster)
        for g in labels["groups"]
        if g.get("team") == labels.get("ours") and g.get("name")
        for t, p in g["pieces"]
    }


def find_suspects(match_id: str) -> dict[str, Any]:
    """The match's likely wrong names: {"items": [...], "fps", "rows": crops per piece}."""
    import pyarrow.parquet as pq

    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.gallery import _centroid, _crop_index, clear_players, load_gallery
    from saha_ml.identity.group import BOXES
    from saha_ml.identity.quick import quick_fps
    from saha_ml.review.identities import labels_path

    cfg = load_identity_config()
    labels = json.loads(labels_path(match_id).read_text())
    name = _our_names(labels)
    fps = quick_fps(match_id)
    answers = load_check(match_id).get("answers", {})

    b = pq.read_table(identity_dir(match_id) / BOXES, columns=["frame", "track_id", "piece"])
    frame = b["frame"].to_numpy()
    track = b["track_id"].to_numpy()
    piece = b["piece"].to_numpy()
    keys = [f"{int(t)}:{int(p)}" for t, p in zip(track, piece, strict=True)]
    named = np.array([k in name for k in keys])
    tr = pq.read_table(
        match_dir(match_id) / "track" / "tracks.parquet",
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    ).to_pydict()
    box = {
        (f, t): (x1, y1, x2, y2)
        for f, t, x1, y1, x2, y2 in zip(
            tr["frame"], tr["track_id"], tr["x1"], tr["y1"], tr["x2"], tr["y2"], strict=True
        )
    }
    rows = (
        (int(frame[i]), keys[i], box[(int(frame[i]), int(track[i]))])
        for i in np.flatnonzero(named)
        if (int(frame[i]), int(track[i])) in box
    )
    common, frames_of = together_frames(rows, name, cfg.group.max_common_iou)
    items: list[dict[str, Any]] = []
    for (a, c), fs in common.items():
        share = len(fs) / min(frames_of[a], frames_of[c])
        if len(fs) / fps < cfg.check.min_together_s or share < cfg.check.min_together_share:
            continue
        item_id = f"T-{a}-{c}"
        if answers.get(item_id, {}).get("same_person"):
            continue
        fs = sorted(fs)
        items.append(
            {
                "id": item_id,
                "kind": "together",
                "name": name[a],
                "pieces": [a, c],
                "together_s": round(len(fs) / fps, 1),
                "share": round(share, 2),
                "frame": fs[len(fs) // 2],
                "tracks": [int(a.split(":")[0]), int(c.split(":")[0])],
            }
        )

    crop_rows: dict[str, list[int]] = {}
    index = _crop_index(match_id, space=match_id)
    if index is not None:
        crop_rows, emb = index
        ap = cfg.group.apart
        gallery = load_gallery(exclude=match_id)
        if ap is not None and gallery["players"]:
            ids = [k for k in name if len(crop_rows.get(k, [])) >= ap.min_crops]
            looks = np.stack([_centroid(emb, crop_rows[k]) for k in ids]) if ids else None
            who = (
                clear_players(looks, gallery, ap.min_similarity, ap.min_margin)
                if looks is not None
                else []
            )
            owners = np.asarray(gallery["owners"])
            for j, (k, w) in enumerate(zip(ids, who, strict=True)):
                item_id = f"L-{k}"
                if not w or w == name[k] or answers.get(item_id, {}).get("same_person"):
                    continue
                assert looks is not None
                sim = {
                    p: round(float((gallery["centroids"][owners == p] @ looks[j]).max()), 3)
                    for p in (w, name[k])
                    if p in gallery["players"]
                }
                items.append(
                    {
                        "id": item_id,
                        "kind": "looks",
                        "name": name[k],
                        "looks_like": w,
                        "pieces": [k],
                        "similarity": sim,
                    }
                )
    seconds = {k: round(n / fps, 1) for k, n in frames_of.items()}
    items.sort(key=lambda it: (it["kind"] != "together", -it.get("together_s", 0)))
    return {"items": items, "fps": fps, "rows": crop_rows, "seconds": seconds, "names": name}


def apply_fix(match_id: str, piece: str, choice: str) -> dict[str, Any]:
    """Moves a piece in the captain's saved identities: to a row of ours named `choice` (its own
    row if that's the name it had), to the opponents (NOT_OURS) or under "mixed" (TWO). Records
    the move in labels/check.json. Returns the piece's name now (None: not one of ours)."""
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.review.identities import labels_path

    path = labels_path(match_id)
    labels = json.loads(path.read_text())
    check = load_check(match_id)
    moved: dict[str, str] = check.setdefault("moved", {})
    roster = load_roster()
    ours = labels.get("ours")
    theirs = {"A": "B", "B": "A"}.get(str(ours))
    t, p = (int(x) for x in piece.split(":"))
    groups = labels["groups"]
    current = next((g for g in groups if [t, p] in [list(x) for x in g["pieces"]]), None)
    if current is None:
        raise ValueError(f"{match_id}: piece {piece} isn't in the saved identities")
    original_id = moved.get(piece, current["id"])
    original = next((g for g in groups if g["id"] == original_id), None)
    for g in groups:
        g["pieces"] = [x for x in g["pieces"] if list(x) != [t, p]]

    def row(gid: str, team: str | None, name: str | None) -> dict[str, Any]:
        g = next((g for g in groups if g["id"] == gid), None)
        if g is None:
            g = {"id": gid, "team": team, "name": name, "pieces": []}
            groups.append(g)
        return g

    if choice == TWO:
        target = row(MIXED, MIXED, None)
    elif choice == NOT_OURS:
        if theirs is None:
            raise ValueError(f"{match_id}: no team saved as ours")
        target = row("check-not-ours", theirs, None)
    else:
        spelled = canonical(choice, roster)
        if (
            original is not None
            and original.get("team") == ours
            and original.get("name")
            and canonical(original["name"], roster) == spelled
        ):
            target = original  # the name it had: back to its own row
        else:
            mine = [
                g
                for g in groups
                if g.get("team") == ours
                and g.get("name")
                and canonical(g["name"], roster) == spelled
            ]
            if mine:
                target = max(mine, key=lambda g: len(g["pieces"]))
            else:
                n = 1 + sum(1 for g in groups if str(g["id"]).startswith("check-row-"))
                target = row(f"check-row-{n}", ours, spelled)
    target["pieces"].append([t, p])
    if target is original:
        moved.pop(piece, None)
    else:
        moved.setdefault(piece, original_id)
    keep = set(moved.values())
    labels["groups"] = [
        g for g in groups if g["pieces"] or not str(g["id"]).startswith("check-") or g["id"] in keep
    ]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    labels["saved_at"] = now
    labels.setdefault("actions", {})["check_moved"] = len(moved)
    check["saved_at"] = now
    _write(path, labels)
    _write(check_path(match_id), check)
    name = target.get("name") if target.get("team") == ours else None
    return {"piece": piece, "name": canonical(name, roster) if name else None, "saved_at": now}


def mark_same_person(match_id: str, item_id: str, same: bool) -> str:
    """The captain says an item's two pieces are one person followed twice (nothing to fix)."""
    check = load_check(match_id)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    check.setdefault("answers", {})[item_id] = {"same_person": same, "at": now}
    check["saved_at"] = now
    _write(check_path(match_id), check)
    return now


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
