"""The gallery: our named players' looks, carried from match to match (Phase M4).

Built from the captain's saved identities (data/matches/<id>/labels/identities.json): every
named group of our team in a match gives one centroid, the mean embedding of its pieces' crops
(the identity stage's embedder). Nothing is stored apart: the gallery is rebuilt from the labels
whenever it's needed, so it always follows the labels and the embedder in use.

A new match's groups of our team get suggested names: each group's similarity to each player is
the best over that player's centroids, and names are assigned one per group, most similar first
overall (the Hungarian method), each name at most once. The review page shows the suggestion and
its similarity; the captain confirms or changes it. Golden's labels never enter the gallery.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from saha_ml.paths import data_dir


def labelled_matches() -> list[str]:
    """Matches with saved identities, golden ones left out."""
    from saha_ml.ingest.sampler import golden_matches

    golden = set(golden_matches())
    return sorted(
        p.parents[1].name
        for p in (data_dir() / "matches").glob("*/labels/identities.json")
        if p.parents[1].name not in golden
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
    emb = embed_match(match_id, cfg.embedder, cfg, log=lambda _: None)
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
    group_centroids: dict[str, np.ndarray], gallery: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Suggested names for groups: {group: {"name", "similarity"}}, one group per name."""
    from scipy.optimize import linear_sum_assignment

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
    rows, cols = linear_sum_assignment(-sim)
    return {
        groups[r]: {"name": players[c_], "similarity": round(float(sim[r, c_]), 3)}
        for r, c_ in zip(rows, cols, strict=True)
    }


def suggest_names(match_id: str) -> dict[str, dict[str, Any]]:
    """Suggested names for the match's groups of our team, from the other matches' labels."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import PIECES
    from saha_ml.team.check import our_letter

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
    centroids = {g: _centroid(emb, r) for g, r in members.items() if r}
    return suggest(centroids, gallery)
