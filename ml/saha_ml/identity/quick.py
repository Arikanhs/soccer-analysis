"""`saha identity quick <match>`: finding our players fast, without the whole pipeline (M4).

The full pipeline tracks every person in every frame (about 8 h a match on the Mac) before the
teaching page can ask about them. To find examples of our players quickly (captain, 2026-12-25:
"there has to be a faster way for finding people"), the detector runs on one frame every
`quick.every_s` seconds (about 15 min a match), each person it is sure of (`quick.min_score`, one
of `quick.kinds`, tall enough, inside the picture and not overlapping another person's box much,
as the appearance stage's crops) is cut out, and the crops are embedded as the gallery does. There
is no on-turf filter (it needs the camera fit): people at the boards and on the bench are shown
too, and our substitutes are our players.

The teaching page then shows each player rows of the crops that look most like them, from many
moments of the match; the captain removes the crops of someone else and answers for the rest.
Answers are saved per crop, so they stay valid when the full pipeline later processes the match:

    data/matches/<id>/labels/quick.json
    {"match_id", "by", "crops_created_at",
     "answers": [{"player", "crops": [id, ...], "answer": "yes" | "no" | "unsure",
                  "not_crops": [id, ...], "at"}]}

A crop answered more than once keeps its last answer. A yes row's kept crops teach the look head as
one person, the player; each removed crop and each crop of a "no" row teaches that it isn't that
player (saha_ml/identity/head.py). Golden is never processed here.

data/matches/<id>/quick/
    crops.parquet     one row per crop (its id): frame, the box (video pixels), score, kind, jpeg
    crops.json        counts, the settings, when made
    embeddings/       the embedders' features of the crops (cached)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.identity.config import IdentityConfig, load_identity_config
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir

CROPS, INFO = "crops.parquet", "crops.json"
QUICK = Path("labels") / "quick.json"
ANSWERS = ("yes", "no", "unsure")


def quick_dir(match_id: str) -> Path:
    return match_dir(match_id) / "quick"


def answers_path(match_id: str) -> Path:
    return match_dir(match_id) / QUICK


def keep_boxes(
    boxes: np.ndarray, kinds: np.ndarray, scores: np.ndarray, width: int, height: int,
    cfg: IdentityConfig,
) -> np.ndarray:  # fmt: skip
    """Indices of one frame's detections that make good crops: a wanted kind, confident, tall
    enough, inside the picture, not overlapping another person's box (any kind but the ball) by
    more than `max_overlap` of its area."""
    from saha_ml.team.colours import overlap_shares

    people = kinds != "ball"
    shares = np.zeros(len(boxes))
    if people.any():
        shares[people] = overlap_shares(boxes[people])
    h = boxes[:, 3] - boxes[:, 1]
    ok = (
        np.isin(kinds, cfg.quick.kinds)
        & (scores >= cfg.quick.min_score)
        & (h >= cfg.min_height_px)
        & (boxes[:, 0] >= cfg.edge_px)
        & (boxes[:, 1] >= cfg.edge_px)
        & (boxes[:, 2] <= width - cfg.edge_px)
        & (boxes[:, 3] <= height - cfg.edge_px)
        & (shares <= cfg.max_overlap)
    )
    return np.flatnonzero(ok)


def run_quick(match_id: str, *, force: bool = False, log: Callable[[str], None] = print) -> Path:
    """Detect on sampled frames, cut out the crops, and embed them (`quick.every_s`)."""
    import cv2

    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.config import load_detect_config
    from saha_ml.ingest.pipeline import load_ingested, video_dir
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.track.config import load_track_config
    from saha_ml.track.detections import _model_info, _predict

    if match_id in golden_matches():
        raise RuntimeError(f"{match_id} is golden: it is never used to find examples")
    folder = quick_dir(match_id)
    if (folder / CROPS).exists() and not force:
        log(f"{match_id}: quick crops already made")
        return embed_quick(match_id, log=log)
    if answers_path(match_id).exists():
        raise RuntimeError(f"{answers_path(match_id)} holds answers about these crops: keep them")
    cfg = load_identity_config()
    stage = load_track_config().detect
    meta = load_ingested(match_id)
    fps, n = meta.video.fps_value, meta.video.n_frames
    step = max(1, round(cfg.quick.every_s * fps))
    wanted = list(range(0, n, step))
    model, build = _model_info(stage)
    det = build(pick_device(load_detect_config().bakeoff.device))
    video = video_dir(match_id) / meta.video.path
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"can't open {video}")
    started = time.monotonic()
    ch, cw = cfg.crop_size
    cols: dict[str, list[Any]] = {k: [] for k in ("frame", "x1", "y1", "x2", "y2", "score", "kind")}
    jpegs: list[bytes] = []

    def take(images: list[np.ndarray], frames: list[int]) -> None:
        for img, f, found in zip(images, frames, _predict(det, images), strict=True):
            if not found:
                continue
            boxes = np.array([[d.box.x1, d.box.y1, d.box.x2, d.box.y2] for d in found], float)
            kinds = np.array([d.kind for d in found], object)
            scores = np.array([d.score for d in found], float)
            for i in keep_boxes(boxes, kinds, scores, img.shape[1], img.shape[0], cfg):
                x1, y1, x2, y2 = np.round(boxes[i]).astype(int)
                tile = cv2.resize(img[max(y1, 0) : y2, max(x1, 0) : x2], (cw, ch),
                                  interpolation=cv2.INTER_AREA)  # fmt: skip
                ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                if not ok:
                    continue
                jpegs.append(buf.tobytes())
                for k, v in zip(cols, (f, *boxes[i], scores[i], kinds[i]), strict=True):
                    cols[k].append(v)

    batch: list[np.ndarray] = []
    batch_frames: list[int] = []
    at, j = 0, 0
    try:
        while j < len(wanted):
            if not capture.grab():
                break
            if at == wanted[j]:
                _, img = capture.retrieve()
                batch.append(img)
                batch_frames.append(at)
                j += 1
                if len(batch) == stage.batch:
                    take(batch, batch_frames)
                    batch, batch_frames = [], []
                if j % 300 == 0:
                    log(f"  {j} of {len(wanted)} frames, {len(jpegs)} crops")
            at += 1
        if batch:
            take(batch, batch_frames)
    finally:
        capture.release()
    table = pa.table({
        "frame": pa.array(cols["frame"], pa.int32()),
        **{c: pa.array(cols[c], pa.float32()) for c in ("x1", "y1", "x2", "y2", "score")},
        "kind": pa.array(cols["kind"], pa.string()),
        "jpeg": pa.array(jpegs, pa.binary()),
    })  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{CROPS}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(folder / CROPS)
    info = {
        "match_id": match_id,
        "frames": j,
        "every_s": cfg.quick.every_s,
        "crops": len(jpegs),
        "settings": cfg.quick.model_dump(),
        "model": model,
        "seconds": round(time.monotonic() - started, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(f"{match_id}: {len(jpegs)} crops from {j} frames in {info['seconds']:.0f} s")
    return embed_quick(match_id, log=log)


def load_quick(match_id: str) -> pa.Table | None:
    path = quick_dir(match_id) / CROPS
    return pq.read_table(path) if path.exists() else None


def created_at(match_id: str) -> str | None:
    path = quick_dir(match_id) / INFO
    return json.loads(path.read_text())["created_at"] if path.exists() else None


def quick_fps(match_id: str) -> float:
    """The frame rate of the match's quick crops' frame numbers: crops.json's (clips), else the
    ingested video's."""
    info = quick_dir(match_id) / INFO
    if info.exists() and (fps := json.loads(info.read_text()).get("fps")):
        return float(fps)
    from saha_ml.ingest.pipeline import load_ingested

    return load_ingested(match_id).video.fps_value


def quick_matches() -> list[str]:
    """Matches with quick crops that may teach: never golden or a test match."""
    from saha_ml.ingest.sampler import golden_matches, test_matches
    from saha_ml.paths import data_dir

    golden = set(golden_matches()) | set(test_matches())
    root = data_dir() / "matches"
    if not root.exists():
        return []
    return sorted(
        p.name for p in root.iterdir() if (p / "quick" / CROPS).exists() and p.name not in golden
    )


def base_embedding(match_id: str, name: str, cfg: IdentityConfig, log: Callable[[str], None]
                   ) -> np.ndarray:  # fmt: skip
    """The quick crops' embeddings by a base embedder (colour, an hf model), cached."""
    from saha_ml.identity.embed import embed_jpegs

    path = quick_dir(match_id) / "embeddings" / f"{name}.npy"
    meta = path.with_suffix(".json")
    made = created_at(match_id)
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("crops") == made:
        return np.load(path).astype(np.float32)
    crops = load_quick(match_id)
    assert crops is not None
    started = time.monotonic()
    emb = embed_jpegs(crops["jpeg"].to_pylist(), cfg.embedders[name], cfg, log)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb.astype(np.float16))
    seconds = round(time.monotonic() - started, 1)
    meta.write_text(json.dumps({"embedder": name, "crops": made, "seconds": seconds}) + "\n")
    log(f"{match_id}: {name} embeddings of {len(emb)} quick crops, {seconds} s")
    return emb


def quick_features(match_id: str, names: Sequence[str], cfg: IdentityConfig | None = None,
                   log: Callable[[str], None] = print) -> np.ndarray:  # fmt: skip
    """The base features a head takes (`names` joined), as head.base_features for crops."""
    cfg = cfg or load_identity_config()
    return np.concatenate([base_embedding(match_id, n, cfg, log) for n in names], 1)


def embed_quick(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    """Caches the base features the gallery's embedder (a head) needs."""
    from saha_ml.paths import models_dir

    cfg = load_identity_config()
    spec = cfg.embedders[cfg.gallery.embedder or cfg.embedder]
    if spec.kind != "head" or not spec.run:
        raise RuntimeError("quick crops are compared by a head embedder (gallery.embedder)")
    of = json.loads((models_dir() / spec.run / "train.json").read_text())["of"]
    quick_features(match_id, of, cfg, log)
    return quick_dir(match_id)


def gallery_space(match_id: str, space: str | None = None) -> np.ndarray:
    """The quick crops' looks in the gallery's space: its head trained on all matches, or, for
    naming a match it was trained on (`space`), its copy trained without that match."""
    from saha_ml.detect.backends import pick_device
    from saha_ml.identity.head import apply, load_head

    cfg = load_identity_config()
    spec = cfg.embedders[cfg.gallery.embedder or cfg.embedder]
    assert spec.kind == "head" and spec.run
    device = pick_device(cfg.device)
    head, meta = load_head(spec.run, device, without=space)
    return apply(head, quick_features(match_id, meta["of"], cfg, lambda _: None), device)


def load_answers(match_id: str) -> list[dict[str, Any]]:
    path = answers_path(match_id)
    return list(json.loads(path.read_text()).get("answers", [])) if path.exists() else []


def save_answer(
    match_id: str,
    player: str,
    crops: Sequence[int],
    answer: str,
    not_crops: Collection[int] = (),
    source: str | None = None,
) -> Path:
    """Appends an answer about quick crops (`source`: where it was given, when not the quick
    page: a photo moved in `saha review check` or `saha review players` is "photo move")."""
    from saha_ml.ingest.sampler import golden_matches, test_matches

    if answer not in ANSWERS:
        raise ValueError(f"answer {answer!r}: one of {ANSWERS}")
    if match_id in golden_matches() or match_id in test_matches():
        raise ValueError("golden and test matches are never taught")
    crops = sorted({int(c) for c in crops})
    gone = sorted({int(c) for c in not_crops})
    if gone and answer != "yes":
        raise ValueError("crops are removed only from a yes answer")
    if not set(gone) <= set(crops):
        raise ValueError("removed crops must be in the row")
    path = answers_path(match_id)
    doc = (
        json.loads(path.read_text())
        if path.exists()
        else {"match_id": match_id, "by": "captain", "crops_created_at": created_at(match_id),
              "answers": []}
    )  # fmt: skip
    if doc.get("crops_created_at") != created_at(match_id):
        raise ValueError(f"{path} is about other quick crops of {match_id}")
    entry: dict[str, Any] = {
        "player": player, "crops": crops, "answer": answer, "not_crops": gone,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    }  # fmt: skip
    if source:
        entry["source"] = source
    doc["answers"].append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def crop_answers(match_id: str) -> dict[tuple[int, str], str]:
    """(crop id, player) -> its last answer: "yes" (kept in a yes row), "no" (in a no row or
    removed from a yes row: someone else) or "unsure"."""
    from saha_ml.identity.roster import canonical, load_roster

    roster = load_roster()
    out: dict[tuple[int, str], str] = {}
    for a in load_answers(match_id):
        name = canonical(a["player"], roster)
        gone = set(a.get("not_crops", []))
        for c in a["crops"]:
            out[(int(c), name)] = "no" if c in gone else a["answer"]
    return out


def quick_named(match_id: str, split_tracks: bool = False) -> list[tuple[str, np.ndarray]]:
    """The answers as the look head's named pieces: per player, the crops said to be them
    (one piece per yes answer: one person at many moments; with `split_tracks`, a clips match's
    answer is split into its tracks, one piece each), and each crop said not to be them alone
    under NOT + the name. A crop said to be two players is left out."""
    from saha_ml.identity.head import NOT
    from saha_ml.identity.roster import canonical, load_roster

    roster = load_roster()
    last = crop_answers(match_id)
    yes_for: dict[int, set[str]] = {}
    for (c, n), a in last.items():
        if a == "yes":
            yes_for.setdefault(c, set()).add(n)
    out: list[tuple[str, np.ndarray]] = []
    single: dict[str, set[int]] = {}  # crops kept alone (photos moved to them): pooled per player
    in_rows: set[tuple[int, str]] = set()
    for a in load_answers(match_id):
        name = canonical(a["player"], roster)
        if a["answer"] != "yes":
            continue
        kept = [
            int(c) for c in a["crops"]
            if last.get((int(c), name)) == "yes" and len(yes_for.get(int(c), ())) == 1
        ]  # fmt: skip
        if len(kept) >= 2:
            for part in _by_track(match_id, kept) if split_tracks else [kept]:
                if len(part) >= 2:
                    out.append((name, np.asarray(part)))
            in_rows.update((c, name) for c in kept)
        elif kept:
            single.setdefault(name, set()).update(kept)
    for name, cs in sorted(single.items()):
        cs = {c for c in cs if (c, name) not in in_rows}  # moved back: already in its row
        if len(cs) >= 2:
            out.append((name, np.asarray(sorted(cs))))
    seen: set[tuple[int, str]] = set()
    for (c, n), a in last.items():
        if a == "no" and (c, n) not in seen:
            seen.add((c, n))
            out.append((NOT + n, np.asarray([c])))
    return out


def _by_track(match_id: str, crops: list[int]) -> list[list[int]]:
    """Crops split by their clip track (one list if the quick crops aren't clips)."""
    table = load_quick(match_id)
    if table is None or "track" not in table.column_names:
        return [crops]
    track = table["track"].to_numpy()
    by: dict[int, list[int]] = {}
    for c in crops:
        by.setdefault(int(track[c]), []).append(c)
    return list(by.values())


def far_from_kept(frame: np.ndarray, kept: Sequence[int], gap: float) -> np.ndarray:
    """Per crop, whether it is at least `gap` frames from every crop in `kept` (those kept as a
    player: nearby seconds of them look the same, so a row shows new moments only)."""
    if not len(kept):
        return np.ones(len(frame), bool)
    at = np.sort(frame[np.asarray(kept)])
    i = np.searchsorted(at, frame)
    before = at[np.clip(i - 1, 0, len(at) - 1)]
    after = at[np.clip(i, 0, len(at) - 1)]
    return np.minimum(np.abs(frame - before), np.abs(frame - after)) >= gap


def spread(
    cands: Iterable[int], frame: np.ndarray, gap: float, want: int, skip: Callable[[int], bool]
) -> list[int]:
    """Up to `want` crops in the order given, each at least `gap` frames from those taken before
    it, leaving out those `skip` says."""
    chosen: list[int] = []
    for c in cands:
        if skip(c) or any(abs(int(frame[c]) - int(frame[o])) < gap for o in chosen):
            continue
        chosen.append(c)
        if len(chosen) == want:
            break
    return chosen


def kept_as(match_id: str, player: str) -> list[int]:
    """The quick crops of a match the captain kept as the player (yes, not removed)."""
    return [c for (c, n), a in crop_answers(match_id).items() if n == player and a == "yes"]


def quick_questions(
    match_id: str,
    players: Sequence[str],
    gallery: dict[str, Any],
    cfg: IdentityConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Per player, rows of quick crops that look most like them: the player first or second
    among our players at `teach.min_similarity` or more, most alike first, at least
    `quick.min_gap_s` apart and from every crop kept as them, none answered for them or said to
    be someone else."""
    crops = load_quick(match_id)
    if crops is None or not gallery["players"]:
        return {}
    fps = quick_fps(match_id)
    frame = crops["frame"].to_numpy()
    emb = gallery_space(match_id)
    names = list(gallery["players"])
    owners = np.asarray(gallery["owners"])
    sims = emb @ gallery["centroids"].T
    best = np.stack([sims[:, owners == n].max(1) for n in names], axis=1)  # crop x player
    order = np.argsort(-best, axis=1)
    last = crop_answers(match_id)
    taken = {c for (c, _), a in last.items() if a == "yes"}
    gap = cfg.quick.min_gap_s * fps
    out: dict[str, list[dict[str, Any]]] = {}
    for name in players:
        if name not in names:
            continue
        j = names.index(name)
        rank = np.argmax(order == j, axis=1)
        ok = (rank <= 1) & (best[:, j] >= cfg.teach.min_similarity)
        ok &= far_from_kept(frame, kept_as(match_id, name), gap)
        chosen = spread(
            (int(c) for c in np.flatnonzero(ok)[np.argsort(-best[ok, j])]),
            frame, gap, cfg.quick.crops_per_row * cfg.quick.rows_per_player,
            lambda c, name=name: (c, name) in last or c in taken,
        )  # fmt: skip
        rows = [chosen[i : i + cfg.quick.crops_per_row]
                for i in range(0, len(chosen), cfg.quick.crops_per_row)]  # fmt: skip
        out[name] = [quick_row(match_id, r, float(best[r, j].mean()), "gallery") for r in rows]
    return out


def quick_row(match_id: str, crops: list[int], similarity: float, basis: str) -> dict[str, Any]:
    """A row of quick crops as the teaching page's question. basis: "gallery" (looks from the
    checked matches) or "match" (the crops the captain said are the player on this match)."""
    return {
        "kind": "quick",
        "basis": basis,
        "match": match_id,
        "src": f"{match_id}~quick",
        "piece": ["q", crops[0]],
        "crops": crops,
        "frames": crops,
        "similarity": round(similarity, 3),
        "margin": 0.0,
        "number_reads": 0,
        "seconds": None,
        "row_named": False,
    }


def more_like_yes(
    match_id: str,
    player: str,
    emb: np.ndarray,
    frame: np.ndarray,
    fps: float,
    shown: Collection[int],
    cfg: IdentityConfig,
) -> dict[str, Any] | None:
    """The next row for a player on a quick match, found by the crops the captain said are them
    on this match (the same clothes and light, which looks from other matches lack): crops nearer
    one of those than to any crop said not to be them, at `teach.min_similarity` or more, most
    alike first, at least `quick.min_gap_s` from each other and from every crop kept as them
    (nearby seconds look the same: new moments only), none answered for them, said to be someone
    else or `shown` already. None if there is no such crop, or no yes yet. The page asks for at
    most `quick.more_rows` of these in a row, and stops at a "no" or a row mostly removed."""
    last = crop_answers(match_id)
    yes = [c for (c, n), a in last.items() if n == player and a == "yes"]
    if not yes:
        return None
    no = [c for (c, n), a in last.items() if n == player and a == "no"]
    taken = {c for (c, _), a in last.items() if a == "yes"}
    s_yes = (emb @ emb[yes].T).max(1)
    s_no = (emb @ emb[no].T).max(1) if no else np.full(len(emb), -1.0)
    gap = cfg.quick.min_gap_s * fps
    ok = (s_yes > s_no) & (s_yes >= cfg.teach.min_similarity) & far_from_kept(frame, yes, gap)
    chosen = spread(
        (int(c) for c in np.flatnonzero(ok)[np.argsort(-s_yes[ok])]), frame, gap,
        cfg.quick.crops_per_row, lambda c: c in taken or (c, player) in last or c in shown,
    )  # fmt: skip
    if not chosen:
        return None
    return quick_row(match_id, chosen, float(s_yes[chosen].mean()), "match")


def people(emb: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, list[list[int]]]:
    """The match's crops grouped by look into up to k people (k-means in the gallery's space): a
    group per crop, and per group its crops most like its centre first; the biggest group first
    (its number is its place in that order)."""
    import cv2

    k = max(1, min(k, len(emb)))
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, labels, centres = cv2.kmeans(
        np.ascontiguousarray(emb, np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.ravel()
    groups = []
    for g in range(k):
        idx = np.flatnonzero(labels == g)
        if len(idx):
            c = centres[g] / max(float(np.linalg.norm(centres[g])), 1e-9)
            groups.append([int(i) for i in idx[np.argsort(-(emb[idx] @ c))]])
    groups.sort(key=len, reverse=True)
    out = np.full(len(emb), -1)
    for g, idx in enumerate(groups):
        out[idx] = g
    return out, groups


def group_row(
    match_id: str,
    player: str,
    crops: list[int],
    frame: np.ndarray,
    fps: float,
    shown: Collection[int],
    cfg: IdentityConfig,
) -> dict[str, Any] | None:
    """A row of one look group's crops (most like its centre first, at least `quick.min_gap_s`
    apart and from every crop kept as the player, none answered for them, said to be someone else
    or shown already), for the captain to clean and answer: how a player is found on a match
    where no row showed them."""
    last = crop_answers(match_id)
    taken = {c for (c, _), a in last.items() if a == "yes"}
    gap = cfg.quick.min_gap_s * fps
    far = far_from_kept(frame, kept_as(match_id, player), gap)
    chosen = spread(
        crops, frame, gap, cfg.quick.crops_per_row,
        lambda c: not far[c] or c in taken or (c, player) in last or c in shown,
    )  # fmt: skip
    return quick_row(match_id, chosen, 0.0, "group") if chosen else None
