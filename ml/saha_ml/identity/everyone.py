"""Every photo of each of our players, on every match (`saha review players`, Phase M4).

Per player, the photos the models are taught as them, whatever the date, and the photos they are
scored against:

- **training:** a checked match's saved names (each named row's pieces, without the crops removed
  or moved away in the strip or the check page, and pieces answered "no"); the teaching answers
  (pieces answered "yes" for one player only, without removed crops); the quick answers (crops
  kept as one player only), clips' names included once a clips match is done; and photos moved to
  a player on the check page.
- **golden:** the golden match's saved names, the same way: the answer key, never taught.
- **test:** a test match's clips as the captain named them, single photos named otherwise
  included: the answer key, never taught.

Each photo also gets how much it looks like the player: its look (the gallery's space, its head
trained on all matches) against the mean look of the player's training photos (all of them where
they have none), and the player whose mean look is nearest.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TRAINING, GOLDEN, TEST = "training", "golden", "test"
NAMES, TEACH, QUICK, CLIPS, TEST_CLIPS = "names", "teaching", "quick", "clips", "test clips"


@dataclass
class Photo:
    match: str
    kind: str  # TRAINING, GOLDEN or TEST
    source: str  # NAMES, TEACH, QUICK, CLIPS or TEST_CLIPS
    table: str  # "crops" (the identity stage's) or "quick" (quick crops and clips)
    row: int  # its row in that table
    unit: str  # its piece ("track_id:piece"), quick crop ("q<row>") or clip track ("c<track>")
    owner: str | None  # the piece's or track's own name (None: a piece holding two people)
    player: str  # who it is now
    frame: int
    seconds: float
    clip: int | None = None

    @property
    def key(self) -> str:
        return f"{self.match}/{self.table}/{self.row}"


@dataclass
class Everyone:
    photos: dict[str, Photo] = field(default_factory=dict)
    looks: dict[str, np.ndarray] = field(default_factory=dict)  # photo key -> look (unit length)
    centroids: dict[str, np.ndarray] = field(default_factory=dict)  # player -> mean look


def _names_photos(match_id: str, kind: str, fps: float) -> list[Photo]:
    """A checked match's named photos (golden's too): rows of our team, minus removals."""
    from saha_ml.identity.check import MIXED, photo_moves, piece_crops
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.identity.teach import answered, removed_frames
    from saha_ml.review.identities import labels_path

    roster = load_roster()
    players = {p["name"] for p in roster}
    labels = json.loads(labels_path(match_id).read_text())
    rows, frames = piece_crops(match_id)
    removed = removed_frames(match_id)
    no = {(t, p, n) for n, ps in answered(match_id, "no").items() for t, p in ps}
    owners: dict[str, str | None] = {}
    for g in labels["groups"]:
        if g.get("team") == MIXED:
            owner = None
        elif g.get("team") == labels.get("ours") and g.get("name"):
            owner = canonical(g["name"], roster)
        else:
            continue
        for t, p in g["pieces"]:
            owners[f"{int(t)}:{int(p)}"] = owner
    return _piece_photos(match_id, kind, NAMES, owners, rows, frames, removed, no, players, fps,
                         photo_moves(match_id))  # fmt: skip


def _teach_photos(match_id: str, fps: float) -> list[Photo]:
    from saha_ml.identity.check import photo_moves, piece_crops
    from saha_ml.identity.roster import load_roster
    from saha_ml.identity.teach import answered, removed_frames

    players = {p["name"] for p in load_roster()}
    owners: dict[str, str | None] = {
        f"{t}:{p}": n for n, ps in answered(match_id, "yes").items() for t, p in ps
    }
    moves = photo_moves(match_id)
    if not owners and not moves:
        return []
    rows, frames = piece_crops(match_id)
    return _piece_photos(match_id, TRAINING, TEACH, owners, rows, frames,
                         removed_frames(match_id), set(), players, fps, moves)  # fmt: skip


def _piece_photos(
    match_id: str,
    kind: str,
    source: str,
    owners: dict[str, str | None],
    rows: dict[str, list[int]],
    frames: np.ndarray,
    removed: dict[tuple[int, int, str], set[int]],
    no: set[tuple[int, int, str]],
    players: set[str],
    fps: float,
    moves: dict[str, dict[int, tuple[str, str]]],
) -> list[Photo]:
    out: list[Photo] = []
    for k in sorted(set(owners) | set(moves)):
        t, p = (int(x) for x in k.split(":"))
        owner = owners.get(k) if k in owners else None
        moved = moves.get(k, {})
        for r in rows.get(k, []):
            f = int(frames[r])
            to, was = moved.get(f, (None, None))
            if to is not None and to != (owner if k in owners else was):
                if to not in players:
                    continue  # moved to the opponents or "not sure"
                who, own = to, (owner if k in owners else was)
            elif k not in owners or owner is None:
                continue  # a piece holding two people, or not named: only moved photos count
            elif (t, p, owner) in no or f in removed.get((t, p, owner), set()):
                continue
            else:
                who, own = owner, owner
            out.append(Photo(match_id, kind, source, "crops", int(r), k, own, who, f, f / fps))
    return out


def _quick_photos(match_id: str, fps: float) -> list[Photo]:
    from saha_ml.identity.quick import crop_answers, load_quick

    table = load_quick(match_id)
    if table is None:
        return []
    clips = "track" in table.column_names
    frame = table["frame"].to_numpy()
    clip = table["clip"].to_numpy() if clips else None
    yes: dict[int, set[str]] = {}
    for (c, n), a in crop_answers(match_id).items():
        if a == "yes":
            yes.setdefault(c, set()).add(n)
    return [
        Photo(match_id, TRAINING, CLIPS if clips else QUICK, "quick", c, f"q{c}", None,
              next(iter(ns)), int(frame[c]), float(frame[c]) / fps,
              int(clip[c]) if clip is not None else None)
        for c, ns in sorted(yes.items()) if len(ns) == 1
    ]  # fmt: skip


def _test_photos(match_id: str, fps: float) -> list[Photo]:
    from saha_ml.identity.clips import clip_labels, track_table
    from saha_ml.identity.quick import load_quick
    from saha_ml.identity.roster import load_roster

    labels, t = clip_labels(match_id), track_table(match_id)
    if not labels or t is None:
        return []
    players = {p["name"] for p in load_roster()}
    table = load_quick(match_id)
    assert table is not None
    frame, clip = table["frame"].to_numpy(), table["clip"].to_numpy()
    photo = labels.get("crops", {})
    out = []
    for tid, rs in zip(t["ids"], t["rows"], strict=True):
        own = labels["tracks"].get(str(tid))
        for r in rs:
            who = photo.get(str(int(r)), own)
            if who in players:
                out.append(Photo(match_id, TEST, TEST_CLIPS, "quick", int(r), f"c{tid}",
                                 own if own in players else None, who, int(frame[r]),
                                 float(frame[r]) / fps, int(clip[r])))  # fmt: skip
    return out


def match_photos(match_id: str) -> list[Photo]:
    """Every labelled photo of our players on one match, from whichever labels it has."""
    from saha_ml.identity.gallery import labelled_matches
    from saha_ml.identity.quick import quick_fps, quick_matches
    from saha_ml.identity.teach import taught_matches
    from saha_ml.ingest.sampler import golden_matches, test_matches

    fps = quick_fps(match_id)
    out: list[Photo] = []
    if match_id in labelled_matches():
        kind = GOLDEN if match_id in golden_matches() else TRAINING
        out += _names_photos(match_id, kind, fps)
    if match_id in taught_matches():
        out += _teach_photos(match_id, fps)
    if match_id in quick_matches():
        out += _quick_photos(match_id, fps)
    if match_id in test_matches():
        out += _test_photos(match_id, fps)
    return out


def all_matches() -> list[str]:
    from saha_ml.identity.gallery import labelled_matches
    from saha_ml.identity.quick import quick_matches
    from saha_ml.identity.teach import taught_matches
    from saha_ml.ingest.sampler import test_matches

    return sorted(set(labelled_matches()) | set(taught_matches()) | set(quick_matches())
                  | set(test_matches()))  # fmt: skip


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def match_looks(match_id: str, photos: list[Photo]) -> dict[str, np.ndarray]:
    """Each photo's look in the gallery's space (its head trained on all matches)."""
    from saha_ml.identity.gallery import _crop_index
    from saha_ml.identity.quick import gallery_space

    out: dict[str, np.ndarray] = {}
    if any(p.table == "crops" for p in photos):
        index = _crop_index(match_id, space=None)
        assert index is not None
        emb = _unit(np.asarray(index[1], np.float32))
        out |= {p.key: emb[p.row] for p in photos if p.table == "crops"}
    if any(p.table == "quick" for p in photos):
        emb = _unit(np.asarray(gallery_space(match_id, None), np.float32))
        out |= {p.key: emb[p.row] for p in photos if p.table == "quick"}
    return out


def centroids(everyone: Everyone) -> dict[str, np.ndarray]:
    """Each player's mean look over their training photos (over all of them without any)."""
    by: dict[str, list[str]] = {}
    for k, p in everyone.photos.items():
        by.setdefault(p.player, []).append(k)
    out = {}
    for player, keys in by.items():
        train = [k for k in keys if everyone.photos[k].kind == TRAINING] or keys
        out[player] = _unit(np.mean([everyone.looks[k] for k in train], 0))
    return out


def collect(log: Callable[[str], None] = print) -> Everyone:
    everyone = Everyone()
    for m in all_matches():
        photos = match_photos(m)
        if not photos:
            continue
        everyone.photos |= {p.key: p for p in photos}
        everyone.looks |= match_looks(m, photos)
        log(f"{m}: {len(photos)} photos of {len({p.player for p in photos})} players")
    everyone.centroids = centroids(everyone)
    return everyone


def likeness(everyone: Everyone, key: str) -> tuple[float, str, float]:
    """A photo's similarity to its player's mean look, the player it looks most like and that
    similarity."""
    look, p = everyone.looks[key], everyone.photos[key]
    names = list(everyone.centroids)
    sims = np.array([float(everyone.centroids[n] @ look) for n in names])
    own = float(everyone.centroids[p.player] @ look) if p.player in everyone.centroids else 0.0
    best = int(sims.argmax())
    return own, names[best], float(sims[best])


def unlike(everyone: Everyone, key: str, margin: float) -> bool:
    """Whether a photo looks more like another player than its own, by `margin` or more."""
    own, near, near_sim = likeness(everyone, key)
    return near != everyone.photos[key].player and near_sim - own >= margin


def summary(everyone: Everyone, margin: float) -> dict[str, Any]:
    """Per player: photos per kind, and how many look more like someone else."""
    out: dict[str, Any] = {}
    for k, p in everyone.photos.items():
        s = out.setdefault(
            p.player, {TRAINING: 0, GOLDEN: 0, TEST: 0, "unlike": 0, "matches": set()}
        )
        s[p.kind] += 1
        s["matches"].add(p.match)
        if unlike(everyone, k, margin):
            s["unlike"] += 1
    for s in out.values():
        s["matches"] = len(s["matches"])
    return out
