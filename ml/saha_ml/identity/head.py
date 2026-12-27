"""A head on frozen appearance embeddings, trained on the free labels (Phase M4).

`saha identity train-head <run>` (configs/identity.yaml, `head`): the embeddings of `head.of`
(cached per match, joined) go through a small network (`hidden`, then `dim`, L2-normalised).
Each batch holds `pieces_per_batch` pieces of one training match, mostly a piece and the pieces
of its team seen together with it, `crops_per_piece` crops each. The loss pulls crops of one
piece together and pushes apart only pairs known to be two people (pieces of one team seen
together, or of two teams): pieces never seen together may be one player, so they're left out
of the loss (a masked supervised contrastive loss, `temperature`).

With `names` set, the captain's names on the training matches train it too (labels/identities.json,
our team; never golden): a `share` of the batches hold `names_per_batch` of our named players,
`pieces_per_name` pieces each, from any of those matches, and two crops are the same person if
they carry the same name and two people if not. That teaches the head what tells our players
apart in one kit, and across matches, which the free labels can't: they never say that two
pieces are one person.

First, one head per bakeoff match left out (its free labels and its names), scored with the free
check on that match: the honest numbers, kept in train.json and the accuracy history. Then the head used from then on,
trained on all of them, in models/<run>/<date>_<tag>/ (head.pt, train.json), with the heads left
out (head_without_<match>.pt). An embedder of kind `head` names that folder; on a match the head
was trained on, it uses the head trained without that match, so the grouping check and the
review pre-fill on training matches stay honest. Golden is never trained on.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.identity.config import Head, IdentityConfig, load_identity_config
from saha_ml.paths import git_commit, models_dir


def network(d_in: int, cfg: Head) -> Any:
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(d_in, cfg.hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(cfg.hidden, cfg.dim),
    )


def base_features(match_id: str, cfg: IdentityConfig, names: Sequence[str]) -> np.ndarray:
    from saha_ml.identity.embed import embed_match

    return np.concatenate([embed_match(match_id, n, cfg, log=lambda _: None) for n in names], 1)


def match_data(match_id: str, cfg: IdentityConfig, names: Sequence[str]) -> dict[str, Any]:
    """A training match's features, crops per piece, and the pieces known to differ."""
    from saha_ml.identity.bakeoff import match_pairs
    from saha_ml.identity.crops import load_crops

    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops; run the appearance stage")
    key = np.column_stack([crops["track_id"].to_numpy(), crops["piece"].to_numpy()])
    team = np.asarray(crops["team"].to_pylist(), object)
    ids = {k: i for i, k in enumerate(sorted({(int(a), int(b)) for a, b in key}))}
    piece = np.array([ids[(int(a), int(b))] for a, b in key])
    piece_team = {int(p): t for p, t in zip(piece, team, strict=True)}
    pairs, fps = match_pairs(match_id, cfg)
    known: dict[int, set[int]] = {}
    for k1, k2 in pairs:
        if k1 in ids and k2 in ids:
            known.setdefault(ids[k1], set()).add(ids[k2])
            known.setdefault(ids[k2], set()).add(ids[k1])
    return {
        "feats": base_features(match_id, cfg, names),
        "key": key,
        "frame": crops["frame"].to_numpy(),
        "piece": piece,
        "piece_team": piece_team,
        "rows": {p: np.flatnonzero(piece == p) for p in range(len(ids))},
        "known": known,
        "pairs": pairs,
        "fps": fps,
    }


NOT = "not:"  # a piece the captain said isn't this player (the teaching page)


def named_pieces(match_id: str) -> list[tuple[str, np.ndarray]]:
    """The captain's named pieces of our team on a match: (name in the roster's spelling, its
    crops' rows) per piece with two crops or more. On a checked match, its saved identities
    with the fixes made in the teaching page's strip (crops removed and pieces answered "no" go
    under NOT + the name, as below); on
    an unchecked one, the teaching page's answers: "yes" pieces under the player's name (without
    the crops the captain removed), each removed crop alone under NOT + the name, and "no"
    pieces under NOT + the name."""
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.identity.split import crop_pieces
    from saha_ml.identity.teach import answered, checked_fixes, yes_crops
    from saha_ml.review.identities import labels_path

    path = labels_path(match_id)
    crops = load_crops(match_id)
    if crops is None:
        return []
    rows: dict[tuple[int, int], list[int]] = {}
    keys = zip(crops["track_id"].to_numpy(), crop_pieces(match_id, crops), strict=True)
    for i, (t, p) in enumerate(keys):
        rows.setdefault((int(t), int(p)), []).append(i)
    roster = load_roster()
    named: list[tuple[str, list[tuple[int, int]]]] = []
    out = []
    if path.exists():
        labels = json.loads(path.read_text())
        removed, wrong = checked_fixes(match_id)  # made in the teaching page's strip
        frames = crops["frame"].to_numpy()
        for g in labels["groups"]:
            if g.get("name") and g.get("team") == labels.get("ours"):
                name = canonical(g["name"], roster)
                keep = []
                for t, p in ((int(a), int(b)) for a, b in g["pieces"]):
                    gone = removed.get((t, p, name), set())
                    if (t, p, name) in wrong:
                        named.append((NOT + name, [(t, p)]))
                    elif gone:
                        r = rows.get((t, p), [])
                        kept = [i for i in r if int(frames[i]) not in gone]
                        if len(kept) >= 2:
                            out.append((name, np.asarray(kept)))
                        out += [(NOT + name, np.asarray([i])) for i in r if int(frames[i]) in gone]
                    else:
                        keep.append((t, p))
                named.append((name, keep))
    else:  # an unchecked match: the pieces answered on the teaching page
        keyed = {f"{t}:{p}": r for (t, p), r in rows.items()}
        frames = crops["frame"].to_numpy()
        for n, parts in yes_crops(match_id, keyed, frames).items():
            for kept, gone in parts:
                if len(kept) >= 2:
                    out.append((n, np.asarray(kept)))
                out += [(NOT + n, np.asarray([g])) for g in gone]  # each may be someone else
        named += [(NOT + n, ps) for n, ps in answered(match_id, "no").items()]
    for name, pieces in named:
        for t, p in pieces:
            r = rows.get((t, p), [])
            if len(r) >= 2:
                out.append((name, np.asarray(r)))
    from saha_ml.identity.check import photo_adds  # single photos moved in `saha review check`

    keyed_rows = {f"{t}:{p}": r for (t, p), r in rows.items()}
    for name, parts in photo_adds(match_id, keyed_rows, crops["frame"].to_numpy()).items():
        out += [(name, np.asarray(r)) for r in parts if len(r) >= 2]
    return out


def _free_batch(
    d: dict[str, Any], cfg: Head, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A batch of one match's free labels: crop rows, same person, known two people."""
    anchors = list(d["known"])
    first = anchors[int(rng.integers(len(anchors)))]
    chosen = [first, *rng.permutation(list(d["known"][first]))[: cfg.pieces_per_batch // 2]]
    while len(chosen) < cfg.pieces_per_batch:
        q = anchors[int(rng.integers(len(anchors)))]
        if q not in chosen:
            chosen.append(q)
    idx, lab = [], []
    for p in chosen:
        rows = d["rows"][int(p)]
        if len(rows) < 2:
            continue
        pick = rng.choice(rows, min(cfg.crops_per_piece, len(rows)), replace=False)
        idx += list(pick)
        lab += [int(p)] * len(pick)
    lab_a = np.asarray(lab)
    teams = np.array([d["piece_team"].get(p) for p in lab_a], object)
    differ = np.array([[b in d["known"].get(a, ()) for b in lab_a] for a in lab_a])
    differ |= (
        (teams[:, None] != teams[None, :])
        & np.isin(teams, ("A", "B"))[:, None]
        & np.isin(teams, ("A", "B"))[None, :]
    )
    return np.asarray(idx), lab_a[:, None] == lab_a[None, :], differ


def _pick_pieces(
    pieces: list[tuple[int, np.ndarray]],
    k: int,
    rng: np.random.Generator,
    days: Sequence[str] | None,
) -> list[int]:
    """Up to `k` of a player's pieces: at random, or (with `days`: the day of each data index)
    each from a different day first, then from any."""
    if days is None:
        return [int(j) for j in rng.permutation(len(pieces))[:k]]
    by_day: dict[str, list[int]] = {}
    for j, (m, _) in enumerate(pieces):
        by_day.setdefault(days[m], []).append(j)
    order = list(by_day)
    out = [by_day[order[int(d)]][int(rng.integers(len(by_day[order[int(d)]])))]
           for d in rng.permutation(len(order))[:k]]  # fmt: skip
    if len(out) < k:
        rest = [j for j in rng.permutation(len(pieces)) if int(j) not in out]
        out += [int(j) for j in rest[: k - len(out)]]
    return out


def _named_batch(
    by_name: dict[str, list[tuple[int, np.ndarray]]],
    cfg: Head,
    rng: np.random.Generator,
    days: Sequence[str] | None = None,
) -> tuple[list[tuple[int, np.ndarray]], np.ndarray, np.ndarray]:
    """A batch of named players' pieces from any training match: (match, crop rows) parts,
    same person (same name), two people (different names, or a piece said not to be that
    player against the player's pieces)."""
    assert cfg.names is not None
    names = sorted(n for n in by_name if not n.startswith(NOT))
    parts, lab, not_of = [], [], []
    for n in rng.permutation(len(names))[: cfg.names.names_per_batch]:
        name = names[int(n)]
        for neg, pieces in ((False, by_name[name]), (True, by_name.get(NOT + name, []))):
            by_day = days if cfg.names.balance == "day" and not neg else None
            for j in _pick_pieces(pieces, cfg.names.pieces_per_name, rng, by_day):
                m, rows = pieces[j]
                pick = rng.choice(rows, min(cfg.crops_per_piece, len(rows)), replace=False)
                parts.append((m, pick))
                # a piece that isn't `name` is only itself: two people with `name`, no one else
                lab += [f"{NOT}{name}:{len(parts)}" if neg else name] * len(pick)
                not_of += [name if neg else None] * len(pick)
    lab_a, not_a = np.asarray(lab, object), np.asarray(not_of, object)
    real = np.array([v is None for v in not_of])
    same = lab_a[:, None] == lab_a[None, :]
    differ = real[:, None] & real[None, :] & ~same
    against = (not_a[:, None] == lab_a[None, :]) & real[None, :]
    return parts, same, differ | against | against.T


def train(
    data: Sequence[dict[str, Any]],
    cfg: Head,
    device: str,
    log: Callable[[str], None] = print,
    named: Sequence[list[tuple[str, np.ndarray]]] | None = None,
    days: Sequence[str] | None = None,
) -> Any:
    """A head trained on the matches' free labels, and on the captain's names (`named`, one
    list per match of `data`) if `cfg.names` is set; `days`: each entry's day (match id), for
    `names.balance: day`."""
    import torch

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    head = network(data[0]["feats"].shape[1], cfg).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    feats = [torch.from_numpy(d["feats"]).float().to(device) for d in data]
    by_name: dict[str, list[tuple[int, np.ndarray]]] = {}
    for m, pieces in enumerate(named if named and cfg.names else []):
        for name, rows in pieces:
            by_name.setdefault(name, []).append((m, rows))
    if sum(not n.startswith(NOT) for n in by_name) < 2:
        by_name = {}  # names need two players or more to tell apart
    free = [i for i, d in enumerate(data) if "rows" in d]  # quick crops have names only
    head.train()
    for step in range(cfg.steps):
        if by_name and cfg.names and rng.random() < cfg.names.share:
            parts, same_a, differ = _named_batch(by_name, cfg, rng, days)
            x = torch.cat([feats[m][rows] for m, rows in parts])
        else:
            m = free[int(rng.integers(len(free)))]
            idx, same_a, differ = _free_batch(data[m], cfg, rng)
            x = feats[m][idx]
        z = torch.nn.functional.normalize(head(x), dim=-1)
        sim = z @ z.T / cfg.temperature
        same = torch.from_numpy(same_a).to(device)
        eye = torch.eye(len(same_a), dtype=torch.bool, device=device)
        pos = same & ~eye
        neg = torch.from_numpy(differ).to(device)
        logits = sim.masked_fill(~(pos | neg), -1e9)
        logprob = logits - torch.logsumexp(logits, 1, keepdim=True)
        has = pos.any(1) & neg.any(1)
        if not bool(has.any()):
            continue
        loss = (-(logprob * pos).sum(1)[has] / pos.sum(1)[has]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            log(f"  step {step}: loss {loss.item():.3f}")
    return head.eval()


def apply(head: Any, feats: np.ndarray, device: str) -> np.ndarray:
    import torch

    with torch.no_grad():
        z = head(torch.from_numpy(feats).float().to(device))
        return torch.nn.functional.normalize(z, dim=-1).cpu().numpy().astype(np.float32)


def held_out_name(match_id: str) -> str:
    return f"head_without_{match_id}.pt"


def load_head(run: str, device: str, without: str | None = None) -> tuple[Any, dict[str, Any]]:
    """The head in models/<run>; for a match it was trained on (`without`), the head trained
    without that match instead, so checks on training matches stay honest."""
    import torch

    folder = models_dir() / run
    meta = json.loads((folder / "train.json").read_text())
    cfg = Head.model_validate(meta["settings"])
    head = network(meta["input_dim"], cfg)
    weights = folder / "head.pt"
    if without in meta["matches"]:
        weights = folder / held_out_name(without)
        if not weights.exists():
            raise RuntimeError(f"{run} was trained on {without} and has no head without it")
    head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return head.to(device).eval(), meta


def run_train_head(
    run: str,
    *,
    tag: str = "v1",
    matches: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    import torch

    from saha_ml.detect.backends import pick_device
    from saha_ml.identity.freecheck import free_check, pool
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_identity_config()
    matches = list(matches or cfg.bakeoff.matches)
    if set(matches) & set(golden_matches()):
        raise RuntimeError("a head is trained on training matches only, never golden")
    device = pick_device(cfg.device)
    data = {m: match_data(m, cfg, cfg.head.of) for m in matches}
    named = {m: named_pieces(m) for m in matches} if cfg.head.names else {}
    quick: list[str] = []  # the captain's answers on quick crops (`saha identity quick`)
    if cfg.head.names:
        from saha_ml.identity.quick import quick_features, quick_matches, quick_named

        for q in quick_matches():
            if q_named := quick_named(q, split_tracks=cfg.head.names.split_clip_tracks):
                key = f"{q}~quick"
                data[key] = {"feats": quick_features(q, cfg.head.of, cfg, log)}
                named[key] = q_named
                quick.append(key)
    clips: list[str] = []  # `saha identity clips` tracks: free labels, every angle of a person
    if cfg.head.clip_tracks:
        from saha_ml.identity.clips import clip_free_data
        from saha_ml.identity.quick import quick_features, quick_matches

        for q in quick_matches():
            key = f"{q}~quick"
            feats = data[key]["feats"] if key in data else quick_features(q, cfg.head.of, cfg, log)
            if (free := clip_free_data(q, feats)) is None:
                continue
            data[key] = free
            if key not in quick:
                quick.append(key)
            clips.append(q)
        log(f"clip tracks as free labels: {len(clips)} matches")
    names = {
        m: {
            "players": len({n for n, _ in v if not n.startswith(NOT)}),
            "pieces": sum(not n.startswith(NOT) for n, _ in v),
            "not_pieces": sum(n.startswith(NOT) for n, _ in v),
        }
        for m, v in named.items()
        if v
    }
    for m, c in names.items():
        log(f"the captain's names on {m}: {c['players']} players, {c['pieces']} pieces")
    held_out: dict[str, dict[str, Any]] = {}
    base: dict[str, dict[str, Any]] = {}
    without: dict[str, dict[str, Any]] = {}
    for test in matches:
        log(f"head without {test}:")
        rest = [m for m in matches if m != test] + quick
        head = train(
            [data[m] for m in rest], cfg.head, device, log, [named.get(m, []) for m in rest],
            [m.split("~")[0] for m in rest],
        )  # fmt: skip
        without[test] = {k: v.cpu() for k, v in head.state_dict().items()}
        d = data[test]
        z = apply(head, d["feats"], device)
        joined = d["feats"] / np.linalg.norm(d["feats"], axis=1, keepdims=True)
        base[test] = free_check(d["key"], d["frame"], joined, d["pairs"], d["fps"], cfg.bakeoff)
        held_out[test] = free_check(d["key"], d["frame"], z, d["pairs"], d["fps"], cfg.bakeoff)
        b, h = base[test], held_out[test]
        log(
            f"{test}: joined input AUC {b['auc']:.3f}, rank-1 {b['rank1']:.3f} -> head AUC "
            f"{h['auc']:.3f}, rank-1 {h['rank1']:.3f}"
        )
    log("head on all of them:")
    head = train(list(data.values()), cfg.head, device, log, [named.get(m, []) for m in data],
                 [m.split("~")[0] for m in data])  # fmt: skip
    stamp = datetime.now(UTC)
    folder = models_dir() / run / f"{stamp:%Y-%m-%d}_{tag}"
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(head.cpu().state_dict(), folder / "head.pt")
    for m, state in without.items():
        torch.save(state, folder / held_out_name(m))
    clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    meta = {
        "task": "identity-head",
        "run": run,
        "of": cfg.head.of,
        "input_dim": int(next(iter(data.values()))["feats"].shape[1]),
        "settings": cfg.head.model_dump(),
        "matches": matches,
        "quick": quick or None,
        "clip_tracks": clips or None,
        "names": names or None,
        "held_out": {
            "all": pool(held_out),
            "per_match": {m: clean(r) for m, r in held_out.items()},
        },
        "joined_input": {"all": pool(base), "per_match": {m: clean(r) for m, r in base.items()}},
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / "train.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    a, b = meta["held_out"]["all"], meta["joined_input"]["all"]
    log(
        f"left out in turn, all together: joined input AUC {b['auc']:.3f}, rank-1 {b['rank1']:.3f}"
        f" -> head AUC {a['auc']:.3f}, rank-1 {a['rank1']:.3f}; saved {folder}"
    )
    from saha_ml.progress import sync

    sync(log)
    return folder
