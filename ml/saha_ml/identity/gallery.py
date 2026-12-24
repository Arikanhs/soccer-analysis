"""The gallery: our named players' looks, carried from match to match (Phase M4).

Built from the captain's saved identities (data/matches/<id>/labels/identities.json): every
named group of our team in a match gives one centroid, the mean embedding of its pieces' crops
(the identity stage's embedder; a head trained on several matches is the one trained on all, so
looks compare across matches). Nothing is stored apart: the gallery is rebuilt from the labels
whenever it's needed, so it always follows the labels and the embedder in use.

A match's groups of our team get suggested names (`gallery` in configs/identity.yaml): each
group's similarity to each player is the best over that player's centroids. Most similar first,
a group is offered its most alike player if the similarity is high enough and beats every other
player's by a margin; a name can go to several groups (one player split by the grouping), never
to two seen together. The review page shows the suggestions; the captain accepts or changes them.

Golden's names seed the other matches' suggestions (captain, 2026-12-24: "let's find people from
the rest of the games"). A match's own labels never suggest its names, so golden's suggestions
come only from the other matches, and nothing trains or tunes on golden's names.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from saha_ml.paths import data_dir


def labelled_matches() -> list[str]:
    """Matches with saved identities."""
    return sorted(
        p.parents[1].name for p in (data_dir() / "matches").glob("*/labels/identities.json")
    )


def _crop_index(match_id: str) -> tuple[dict[str, list[int]], np.ndarray] | None:
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.split import crop_pieces

    crops = load_crops(match_id)
    if crops is None:
        return None
    cfg = load_identity_config()
    emb = embed_match(match_id, cfg.embedder, cfg, log=lambda _: None, held_out=False)
    rows: dict[str, list[int]] = {}
    for i, (t, p) in enumerate(
        zip(crops["track_id"].to_numpy(), crop_pieces(match_id, crops), strict=True)
    ):
        rows.setdefault(f"{int(t)}:{int(p)}", []).append(i)
    return rows, emb


def _centroid(emb: np.ndarray, rows: list[int]) -> np.ndarray:
    m = emb[rows].mean(0)
    return m / max(float(np.linalg.norm(m)), 1e-9)


def load_gallery(exclude: str | None = None) -> dict[str, Any]:
    """Our named players: names, and one centroid per (player, match)."""
    names: list[str] = []
    owners: list[str] = []
    sources: list[str] = []
    centroids: list[np.ndarray] = []
    for m in labelled_matches():
        if m == exclude:
            continue
        labels = json.loads((data_dir() / "matches" / m / "labels" / "identities.json").read_text())
        ours = labels.get("ours")
        named = [g for g in labels["groups"] if g.get("name") and g.get("team") == ours]
        if not named:
            continue
        index = _crop_index(m)
        if index is None:
            continue
        rows, emb = index
        for g in named:
            mine = [r for t, p in g["pieces"] for r in rows.get(f"{t}:{p}", [])]
            if not mine:
                continue
            centroids.append(_centroid(emb, mine))
            owners.append(g["name"])
            sources.append(m)
            if g["name"] not in names:
                names.append(g["name"])
    return {
        "players": names,
        "owners": owners,
        "matches": sources,
        "centroids": np.stack(centroids) if centroids else np.zeros((0, 0)),
    }


def suggest(
    group_centroids: dict[str, np.ndarray],
    gallery: dict[str, Any],
    *,
    min_similarity: float = -1.0,
    min_margin: float = 0.0,
    conflicts: set[frozenset[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Suggested names for groups: {group: {"name", "similarity", "margin"}}. Most similar first,
    a group gets its most alike player if the similarity is at least `min_similarity` and beats
    the next player's by `min_margin`, unless a group in `conflicts` with it (seen together) has
    that name already."""
    players = gallery["players"]
    if not players or not group_centroids:
        return {}
    groups = list(group_centroids)
    g = np.stack([group_centroids[k] for k in groups])
    c = gallery["centroids"]
    if c.shape[1] != g.shape[1]:
        return {}
    sim_c = g @ c.T
    owners = np.asarray(gallery["owners"])
    sim = np.stack([sim_c[:, owners == p].max(1) for p in players], 1)
    top = sim.argmax(1)
    ranked = np.sort(sim, 1)
    margin = ranked[:, -1] - (ranked[:, -2] if len(players) > 1 else -1.0)
    conflicts = conflicts or set()
    taken: dict[int, list[str]] = {}
    out: dict[str, dict[str, Any]] = {}
    for r in np.argsort(-sim[np.arange(len(groups)), top], kind="stable"):
        j, s = int(top[r]), float(sim[r, top[r]])
        if s < min_similarity or margin[r] < min_margin:
            continue
        if any(frozenset((groups[r], o)) in conflicts for o in taken.get(j, [])):
            continue
        taken.setdefault(j, []).append(groups[r])
        out[groups[r]] = {
            "name": players[j],
            "similarity": round(s, 3),
            "margin": round(float(margin[r]), 3),
        }
    return out


def seen_together(
    match_id: str, groups: list[str], min_common_frames: int, min_share: float
) -> set[frozenset[str]]:
    """Pairs of the match's groups seen together (two people), from the identity stage's boxes:
    in `min_common_frames` frames or more, and in `min_share` or more of the shorter one's."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import BOXES

    t = pq.read_table(identity_dir(match_id) / BOXES, columns=["frame", "group"]).to_pydict()
    frames: dict[str, list[int]] = {}
    wanted = set(groups)
    for f, g in zip(t["frame"], t["group"], strict=True):
        if g in wanted:
            frames.setdefault(g, []).append(f)
    seen = {g: np.unique(v) for g, v in frames.items()}
    keys = sorted(seen)
    out = set()
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            common = len(np.intersect1d(seen[a], seen[b], assume_unique=True))
            if common >= max(min_common_frames, min_share * min(len(seen[a]), len(seen[b]))):
                out.add(frozenset((a, b)))
    return out


def suggest_names(match_id: str) -> dict[str, dict[str, Any]]:
    """Suggested names for the match's groups of our team, from the other matches' labels."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import PIECES
    from saha_ml.team.check import our_letter

    cfg = load_identity_config()
    gallery = load_gallery(exclude=match_id)
    ours = our_letter(match_id)
    path = identity_dir(match_id) / PIECES
    if not gallery["players"] or ours is None or not path.exists():
        return {}
    index = _crop_index(match_id)
    if index is None:
        return {}
    rows, emb = index
    import pyarrow.parquet as pq

    pieces = pq.read_table(path).to_pydict()
    members: dict[str, list[int]] = {}
    for t, p, team, group in zip(
        pieces["track_id"], pieces["piece"], pieces["team"], pieces["group"], strict=True
    ):
        if group and team == ours:
            members.setdefault(group, []).extend(rows.get(f"{t}:{p}", []))
    centroids = {
        g: _centroid(emb, r) for g, r in members.items() if len(r) >= cfg.gallery.min_crops
    }
    return suggest(
        centroids,
        gallery,
        min_similarity=cfg.gallery.min_similarity,
        min_margin=cfg.gallery.min_margin,
        conflicts=seen_together(
            match_id, list(centroids), cfg.group.min_common_frames, cfg.gallery.max_together_share
        ),
    )
