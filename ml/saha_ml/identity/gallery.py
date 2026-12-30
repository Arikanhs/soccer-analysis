"""The gallery: our named players' looks, carried from match to match (Phase M4).

Built from the captain's saved identities (data/matches/<id>/labels/identities.json): every
named group of our team in a match gives one centroid, the mean embedding of its pieces' crops
(`gallery.embedder`, else the identity stage's). Looks compare across matches in one space: a
head trained on several matches is the one trained on all, except when naming a match it was
trained on: then every match is embedded by its copy trained without that match, so a training
match is named by a head that never saw it or its names. Names are spelled as in the roster.
Nothing is stored apart: the gallery is rebuilt from the labels whenever it's needed, so it
always follows the labels and the embedder in use.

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
from collections import Counter
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

from saha_ml.paths import data_dir


def labelled_matches() -> list[str]:
    """Matches with saved identities."""
    return sorted(
        p.parents[1].name for p in (data_dir() / "matches").glob("*/labels/identities.json")
    )


def _crop_index(
    match_id: str, space: str | None = None
) -> tuple[dict[str, list[int]], np.ndarray] | None:
    """The match's crops per piece, and their embeddings in the space of the match being named
    (`space`: the head held out for it; None: the head trained on all)."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.split import crop_pieces

    crops = load_crops(match_id)
    if crops is None:
        return None
    cfg = load_identity_config()
    name = cfg.gallery.embedder or cfg.embedder
    emb = embed_match(match_id, name, cfg, log=lambda _: None, held_out=space or False)
    rows: dict[str, list[int]] = {}
    for i, (t, p) in enumerate(
        zip(crops["track_id"].to_numpy(), crop_pieces(match_id, crops), strict=True)
    ):
        rows.setdefault(f"{int(t)}:{int(p)}", []).append(i)
    return rows, emb


def _centroid(emb: np.ndarray, rows: list[int]) -> np.ndarray:
    m = emb[rows].mean(0)
    return m / max(float(np.linalg.norm(m)), 1e-9)


def _add_photos(
    m: str,
    rows: dict[str, list[int]],
    emb: np.ndarray,
    names: list[str],
    owners: list[str],
    sources: list[str],
    centroids: list[np.ndarray],
) -> None:
    """Adds the single photos the captain moved to a player (`saha review check`): one look per
    piece and player, from 2 or more crops."""
    from saha_ml.identity.check import photo_adds, photo_moves
    from saha_ml.identity.teach import crop_frames

    if not photo_moves(m):
        return
    adds = photo_adds(m, rows, crop_frames(m))
    for name, parts in adds.items():
        for r in parts:
            if len(r) < 2:
                continue
            centroids.append(_centroid(emb, r))
            owners.append(name)
            sources.append(m)
            if name not in names:
                names.append(name)


def load_gallery(exclude: str | None = None, skip: Collection[str] = ()) -> dict[str, Any]:
    """Our named players: names, and one centroid per named group of a checked match (without
    the crops and pieces taken out in the teaching page's strip) and, with `gallery.taught`, per
    (player, match) of the pieces answered yes on the teaching page (without the crops the
    captain removed); with `gallery.quick`, per (player, quick match) of the quick crops kept as
    them; `exclude`, the match being named, is left out and sets the space looks are
    compared in; `skip`, matches also left out (the teaching page leaves out golden)."""
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.identity.teach import checked_fixes, crop_frames

    roster = load_roster()
    names: list[str] = []
    owners: list[str] = []
    sources: list[str] = []
    centroids: list[np.ndarray] = []
    for m in labelled_matches():
        if m == exclude or m in skip:
            continue
        labels = json.loads((data_dir() / "matches" / m / "labels" / "identities.json").read_text())
        ours = labels.get("ours")
        named = [g for g in labels["groups"] if g.get("name") and g.get("team") == ours]
        if not named:
            continue
        index = _crop_index(m, space=exclude)
        if index is None:
            continue
        rows, emb = index
        removed, wrong = checked_fixes(m)  # made in the teaching page's strip
        frames = crop_frames(m) if removed else None
        for g in named:
            name = canonical(g["name"], roster)
            mine = []
            for t, p in ((int(a), int(b)) for a, b in g["pieces"]):
                if (t, p, name) in wrong:
                    continue
                gone = removed.get((t, p, name), set())
                mine += [
                    r for r in rows.get(f"{t}:{p}", [])
                    if not gone or int(frames[r]) not in gone  # type: ignore[index]
                ]  # fmt: skip
            if not mine:
                continue
            centroids.append(_centroid(emb, mine))
            owners.append(name)
            sources.append(m)
            if name not in names:
                names.append(name)
        _add_photos(m, rows, emb, names, owners, sources, centroids)
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.quick import crop_answers
    from saha_ml.identity.teach import answered, taught_matches, yes_crops

    taught = taught_matches() if load_identity_config().gallery.taught else []
    for m in taught:  # pieces the captain said are a player (`saha review teach`)
        if m == exclude or m in skip:
            continue
        index = _crop_index(m, space=exclude) if answered(m, "yes") else None
        if index is None:
            continue
        rows, emb = index
        for name, parts in yes_crops(m, rows, crop_frames(m)).items():
            mine = [r for kept, _ in parts for r in kept]
            if not mine:
                continue
            centroids.append(_centroid(emb, mine))
            owners.append(name)
            sources.append(m)
            if name not in names:
                names.append(name)
        _add_photos(m, rows, emb, names, owners, sources, centroids)
    if load_identity_config().gallery.quick:
        from saha_ml.identity.quick import gallery_space, kept_as, quick_matches

        for m in quick_matches():  # quick crops kept as a player (`saha identity quick`)
            if m == exclude or m in skip:
                continue
            kept = {n: kept_as(m, n) for n in {n for (_, n), a in crop_answers(m).items()
                                               if a == "yes"}}  # fmt: skip
            if not any(kept.values()):
                continue
            emb = gallery_space(m, space=exclude)
            for name, crops in sorted(kept.items()):
                if not crops:
                    continue
                centroids.append(_centroid(emb, crops))
                owners.append(canonical(name, roster))
                sources.append(f"{m}~quick")
                if owners[-1] not in names:
                    names.append(owners[-1])
    return {
        "players": names,
        "owners": owners,
        "matches": sources,
        "centroids": np.stack(centroids) if centroids else np.zeros((0, 0)),
    }


def clear_players(
    looks: np.ndarray, gallery: dict[str, Any], min_similarity: float, min_margin: float
) -> list[str | None]:
    """Per look (rows of `looks`, L2-normalised, in the gallery's space), the gallery player it
    clearly looks like: its most alike at `min_similarity` or more, beating the next player by
    `min_margin`; else None."""
    players = list(gallery["players"])
    if not players or not len(looks) or gallery["centroids"].shape[1] != looks.shape[1]:
        return [None] * len(looks)
    owners = np.asarray(gallery["owners"])
    sim_c = looks @ gallery["centroids"].T
    sim = np.stack([sim_c[:, owners == p].max(1) for p in players], 1)
    out: list[str | None] = []
    for row in sim:
        order = np.argsort(-row)
        best = float(row[order[0]])
        second = float(row[order[1]]) if len(order) > 1 else -1.0
        ok = best >= min_similarity and best - second >= min_margin
        out.append(players[int(order[0])] if ok else None)
    return out


def apart_pairs(who: Sequence[str | None]) -> np.ndarray:
    """(n, n): items that clearly look like two different players (`who`: clear_players')."""
    a = np.array([w or "" for w in who], object)
    known = a != ""
    return known[:, None] & known[None, :] & (a[:, None] != a[None, :])


def piece_players(
    match_id: str, pieces: dict[str, np.ndarray], key: np.ndarray, cfg: Any
) -> np.ndarray | None:
    """Per piece (the identity stage's, after its cuts; `key`: each crop's track and piece), the
    named player of ours it clearly looks like (`group.apart`), in the gallery's space held out
    for the match, from the other matches' names; None where unclear. None without a gallery."""
    from saha_ml.identity.embed import embed_match

    apart = cfg.group.apart
    gallery = load_gallery(exclude=match_id)
    if apart is None or not gallery["players"]:
        return None
    emb = embed_match(
        match_id, cfg.gallery.embedder or cfg.embedder, cfg, log=lambda _: None,
        held_out=match_id,
    )  # fmt: skip
    index = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(zip(pieces["track_id"], pieces["piece"], strict=True))
    }
    rows: dict[int, list[int]] = {}
    for r, (t, p) in enumerate(key):
        i = index.get((int(t), int(p)))
        if i is not None:
            rows.setdefault(i, []).append(r)
    ids = [i for i, rs in rows.items() if len(rs) >= apart.min_crops]
    out = np.full(len(pieces["track_id"]), None, object)
    if ids:
        looks = np.stack([_centroid(emb, rows[i]) for i in ids])
        for i, w in zip(
            ids, clear_players(looks, gallery, apart.min_similarity, apart.min_margin), strict=True
        ):
            out[i] = w
    return out


def suggest(
    group_centroids: dict[str, np.ndarray],
    gallery: dict[str, Any],
    *,
    min_similarity: float = -1.0,
    min_margin: float = 0.0,
    conflicts: set[frozenset[str]] | None = None,
    numbers: dict[str, tuple[str, int, list[str]]] | None = None,
    common: Collection[str] = (),
    eliminate: bool = False,
    sizes: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Suggested names for groups: {group: {"name", "source", "similarity", "margin", ...}}.

    Groups with a shirt number (`numbers`: {group: (number, votes, the roster's players who wear
    it)}) go first, most votes first: the one player who wears it, or among several the one the
    group looks most like if all of them are in the gallery, it looks like them at
    `min_similarity` or more and beats the next by `min_margin` (else no name, and the wearers as
    `options` for the captain: a player in another shirt than in the gallery looks like neither). A number is a vote, not an
    answer: if every wearer is in the gallery and the group clearly looks like someone else (by
    `min_margin`, at `min_similarity` or more; a keeper's shirt read as an outfield number), the
    look names it instead. Then by look, most similar first: a group gets its most alike player
    if the similarity is at least `min_similarity` and beats the next player's by `min_margin`.
    Never a name to a group in `conflicts` (seen together) with a group that has it already.
    With `sizes` (group -> crops), the look pass goes biggest group first instead, so where two
    groups seen together look like one player the bigger one gets the name.
    With `eliminate`, a group still without a name is then compared only with the players not
    already named on a group seen together with it (one person can't be in two places), with
    the same bars; one group at a time, most similar first, as each name rules out more.
    A `common` number (worn on many teams' shirts, so others of ours wear it too) counts only if
    the group looks most like one of its wearers; otherwise the look alone decides."""
    players = gallery["players"]
    groups = list(group_centroids)
    sim = None
    if players and groups and gallery["centroids"].shape[1] == len(group_centroids[groups[0]]):
        g = np.stack([group_centroids[k] for k in groups])
        sim_c = g @ gallery["centroids"].T
        owners = np.asarray(gallery["owners"])
        sim = np.stack([sim_c[:, owners == p].max(1) for p in players], 1)
    row = {k: i for i, k in enumerate(groups)}
    col = {p: j for j, p in enumerate(players)}
    conflicts = conflicts or set()
    taken: dict[str, list[str]] = {}
    out: dict[str, dict[str, Any]] = {}

    def give(group: str, name: str, **info: Any) -> None:
        if any(frozenset((group, o)) in conflicts for o in taken.get(name, [])):
            return
        taken.setdefault(name, []).append(group)
        out[group] = {"name": name, **info}

    for group, (number, n, names) in sorted((numbers or {}).items(), key=lambda kv: -kv[1][1]):
        if number in common and (
            sim is None or group not in row or players[int(sim[row[group]].argmax())] not in names
        ):
            continue  # a common number the look doesn't back: the look pass decides
        look = {
            c: float(sim[row[group], col[c]])
            for c in names
            if sim is not None and group in row and c in col
        }
        if sim is not None and group in row and len(look) == len(names):
            best = int(sim[row[group]].argmax())
            other = float(sim[row[group], best])
            if (
                players[best] not in names
                and other >= min_similarity
                and other - max(look.values()) >= min_margin
            ):
                continue  # clearly someone else by look: the look pass names it
        if len(names) > 1:
            # a shared number: the look chooses only if every wearer's look is known and one
            # stands out; players change shirts between matches, so otherwise the captain does
            ranked_names = sorted(look, key=lambda c: -look[c])
            if (
                len(look) < len(names)
                or look[ranked_names[0]] < min_similarity
                or look[ranked_names[0]] - look[ranked_names[1]] < min_margin
            ):
                out[group] = {"name": None, "options": sorted(names), "source": "number",
                              "number": number, "votes": n}  # fmt: skip
                continue
        name = names[0] if len(names) == 1 else max(look, key=lambda c: look[c])
        similarity = round(look[name], 3) if name in look else None
        give(group, name, source="number", number=number, votes=n, similarity=similarity)
    if sim is None:
        return out
    top = sim.argmax(1)
    ranked = np.sort(sim, 1)
    margin = ranked[:, -1] - (ranked[:, -2] if len(players) > 1 else -1.0)
    key = (
        np.array([-sizes.get(g, 0) for g in groups], float)
        if sizes
        else -sim[np.arange(len(groups)), top]
    )
    for r in np.argsort(key, kind="stable"):
        j, v = int(top[r]), float(sim[r, top[r]])
        if groups[r] in out or v < min_similarity or margin[r] < min_margin:
            continue
        give(
            groups[r],
            players[j],
            source="look",
            similarity=round(v, 3),
            margin=round(float(margin[r]), 3),
        )
    while eliminate:
        found = None
        for r, group in enumerate(groups):
            if out.get(group, {}).get("name"):
                continue
            gone = {
                p for p, gs in taken.items() if any(frozenset((group, o)) in conflicts for o in gs)
            }
            left = [j for j, p in enumerate(players) if p not in gone]
            if not gone or not left:
                continue
            ranked_left = sorted(left, key=lambda j: -sim[r, j])
            v = float(sim[r, ranked_left[0]])
            m = v - (float(sim[r, ranked_left[1]]) if len(left) > 1 else -1.0)
            if v >= min_similarity and m >= min_margin and (found is None or v > found[0]):
                found = (v, group, players[ranked_left[0]], m, sorted(gone))
        if found is None:
            break
        v, group, name, m, gone_names = found
        out.pop(group, None)  # a shared number's choice, settled now
        give(
            group,
            name,
            source="look, others ruled out",
            similarity=round(v, 3),
            margin=round(m, 3),
            ruled_out=gone_names,
        )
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


def only_players(gallery: dict[str, Any], keep: Collection[str]) -> dict[str, Any]:
    """The gallery without the players not in `keep`."""
    mask = np.array([o in keep for o in gallery["owners"]], bool)
    return {
        "players": [p for p in gallery["players"] if p in keep],
        "owners": [o for o, k in zip(gallery["owners"], mask, strict=True) if k],
        "matches": [m for m, k in zip(gallery["matches"], mask, strict=True) if k],
        "centroids": gallery["centroids"][mask] if len(mask) else gallery["centroids"],
    }


def suggest_names(match_id: str, skip: Collection[str] = ()) -> dict[str, dict[str, Any]]:
    """Suggested names for the match's groups of our team: by shirt number (the numbers stage
    and the roster), and by look from the other matches' labels (`skip`: matches whose labels
    are left out)."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import PIECES
    from saha_ml.numbers.config import load_numbers_config
    from saha_ml.numbers.vote import roster_numbers
    from saha_ml.review.names import played_players
    from saha_ml.team.check import our_letter

    cfg = load_identity_config()
    gallery = load_gallery(exclude=match_id, skip=skip)
    played = played_players(match_id)
    if played is not None:  # the captain said who played: nobody else is suggested
        gallery = only_players(gallery, played)
    ours = our_letter(match_id)
    path = identity_dir(match_id) / PIECES
    if not (gallery["players"] or roster_numbers(match_id)) or ours is None or not path.exists():
        return {}
    index = _crop_index(match_id, space=match_id)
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
    numbers = group_numbers(match_id, members)
    if played is not None:
        numbers = {
            g: (n, v, [p for p in who if p in played])
            for g, (n, v, who) in numbers.items()
            if any(p in played for p in who)
        }
    return suggest(
        centroids,
        gallery,
        min_similarity=cfg.gallery.min_similarity,
        min_margin=cfg.gallery.min_margin,
        conflicts=seen_together(
            match_id,
            sorted(set(centroids) | set(numbers)),
            cfg.group.min_common_frames,
            cfg.gallery.max_together_share,
        ),
        numbers=numbers,
        common=load_numbers_config().common_numbers,
        eliminate=cfg.gallery.eliminate,
        sizes={g: len(r) for g, r in members.items()} if cfg.gallery.biggest_first else None,
    )


def group_votes(
    match_id: str, members: dict[str, list[int]], min_confidence: float
) -> dict[str, Counter[str]] | None:
    """Each group's confident number reads: of every box the numbers stage read in the group
    (the identity stage's groups) if it read boxes, else of the group's crops (`members`: their
    rows); None without the numbers stage."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import BOXES
    from saha_ml.numbers.read import load_box_numbers, load_numbers
    from saha_ml.numbers.vote import votes

    box = load_box_numbers(match_id)
    if box is not None and (identity_dir(match_id) / BOXES).exists():
        group = pq.read_table(identity_dir(match_id) / BOXES, columns=["group"])["group"]
        of_row = group.to_pylist()
        num = box["number"].to_pylist()
        conf = box["confidence"].to_numpy()
        reads: dict[str, list[tuple[str, float]]] = {g: [] for g in members}
        for r, n, c in zip(box["row"].to_numpy(), num, conf, strict=True):
            g = of_row[int(r)]
            if g in reads:
                reads[g].append((n, float(c)))
        return {g: votes(rs, min_confidence) for g, rs in reads.items()}
    crops = load_numbers(match_id)
    if crops is None:
        return None
    num = crops["number"].to_pylist()
    conf = crops["confidence"].to_numpy()
    return {
        g: votes(((num[i], conf[i]) for i in rows), min_confidence) for g, rows in members.items()
    }


def group_numbers(
    match_id: str, members: dict[str, list[int]]
) -> dict[str, tuple[str, int, list[str]]]:
    """Groups (their crops' rows) with a shirt number by vote that the roster knows: {group:
    (number, votes, the players who wear it)}; empty without the numbers stage or a roster."""
    from saha_ml.numbers.config import load_numbers_config
    from saha_ml.numbers.vote import group_number, roster_numbers

    wearers = roster_numbers(match_id)
    if not wearers:
        return {}
    cfg = load_numbers_config()
    counts = group_votes(match_id, members, cfg.min_confidence)
    out = {}
    for g, c in (counts or {}).items():
        res = group_number(c, cfg.vote)
        if res and res[0] in wearers:
            out[g] = (res[0], res[1], wearers[res[0]])
    return out
