"""`saha identity clips <match>`: people followed through short clips of a match (M4).

The captain (2026-12-26) asked for many more examples of our players in other shirts and looks,
from the back and every angle ("the model is struggling when the players are backed"), without
downloading whole matches: from each match on the channel not used yet, a few 30 s clips (both
halves), one match left out for testing.

Only the clips are downloaded (yt-dlp cuts them at exact frames). The detector runs on every
`clips.stride`-th frame, and each person is followed through the clip by a cautious linker: a
detection joins a track when its box overlaps where the track's box was heading, or its centre is
near there (in box heights), and the track ends rather than guess (two candidates within
`clips.ambiguity`, a box another person's covers by more than `max_overlap`, or
`clips.max_misses` detected frames without it). A track is then one person turning, running and
facing away, so one answer names every angle of them, and the look head learns that all of a
track's crops are one person.

The crops are stored as quick crops (saha_ml/identity/quick.py), with the clip and the track of
each, so the teaching page, the look head and the gallery use them as they use quick crops; frame
numbers are the full video's:

    data/videos/<id>/clips/<start>s.mp4    the clips (video only)
    data/videos/<id>/clips.json            the video (id, title, length), the starts, when made
    data/matches/<id>/quick/crops.parquet  frame, box, score, kind, jpeg, clip, track
    data/matches/<id>/quick/crops.json     counts, settings, "source": "clips", fps

Names come from `saha review clips` (saha_ml/review/clips.py). A test match (`test_matches` in
golden.yaml) gets crops and the captain's names, which only ever score the models.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.identity.config import Clips, IdentityConfig, load_identity_config
from saha_ml.paths import data_dir, git_commit

CLIPS_INFO = "clips.json"


def clips_dir(match_id: str) -> Path:
    return data_dir() / "videos" / match_id / "clips"


def clip_starts(duration_s: float, cfg: Clips) -> list[int]:
    """Whole seconds where the clips start: at each share of the video in `at`, centred."""
    last = max(0.0, duration_s - cfg.duration_s)
    return sorted({int(min(last, max(0.0, f * duration_s - cfg.duration_s / 2))) for f in cfg.at})


def catalog_video(match_id: str) -> dict[str, Any]:
    """The channel's video for a match id (the day played, else the upload day), from
    `saha videos catalog`."""
    path = data_dir() / "videos" / "catalog.json"
    if not path.exists():
        raise RuntimeError("no video catalog: run `saha videos catalog` first")
    videos = json.loads(path.read_text())["videos"]
    found = [
        v for v in videos
        if v.get("match_id") == match_id or (v.get("played") or v.get("upload_date")) == match_id
    ]  # fmt: skip
    if len(found) != 1:
        raise RuntimeError(f"{match_id}: {len(found)} videos in the catalog (one wanted)")
    return found[0]


def download_clips(
    match_id: str, *, log: Callable[[str], None] = print
) -> tuple[list[Path], dict[str, Any]]:
    """Downloads the match's clips (those already there are kept). Returns them and clips.json."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError, download_range_func

    from saha_ml.ingest.settings import load_ingest_config
    from saha_ml.ingest.youtube import _options

    cfg = load_identity_config().clips
    video = catalog_video(match_id)
    duration = float(video["duration_s"])
    starts = clip_starts(duration, cfg)
    folder = clips_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in starts:
        out = folder / f"{s}s.mp4"
        paths.append(out)
        if out.exists():
            continue
        started = time.monotonic()
        tmp = folder / f"{s}s.part"
        shutil.rmtree(tmp, ignore_errors=True)
        options = _options(load_ingest_config().download) | {
            "format": cfg.format,
            "download_ranges": download_range_func(None, [(s, s + cfg.duration_s)]),
            "force_keyframes_at_cuts": True,  # cut at the exact frame (re-encoded)
            "outtmpl": {"default": str(tmp / "clip.%(ext)s")},
            "quiet": True,
            "noprogress": True,
        }
        for attempt in range(3):  # ffmpeg sometimes drops the stream: try again
            try:
                with YoutubeDL(options) as ydl:  # type: ignore[arg-type]
                    info = ydl.sanitize_info(ydl.extract_info(video["url"], download=True))
                break
            except DownloadError as exc:
                shutil.rmtree(tmp, ignore_errors=True)
                if attempt == 2:
                    raise RuntimeError(f"{match_id} clip at {s} s: {exc}") from exc
                log(f"{match_id}: clip at {s} s failed ({exc}), trying again")
        got = [Path(d["filepath"]) for d in info.get("requested_downloads") or []]
        if len(got) != 1 or not got[0].exists():
            raise RuntimeError(f"{match_id} clip at {s} s: yt-dlp reported {got}")
        got[0].replace(out)
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"{match_id}: clip at {s} s downloaded in {time.monotonic() - started:.0f} s")
    info = {
        "match_id": match_id,
        "youtube_id": video["youtube_id"],
        "url": video["url"],
        "title": video.get("title"),
        "duration_s": duration,
        "fps": float(video.get("fps") or 30),
        "starts": starts,
        "clip_s": cfg.duration_s,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path = folder.parent / CLIPS_INFO
    if path.exists():
        info["created_at"] = json.loads(path.read_text()).get("created_at", info["created_at"])
    path.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return paths, info


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) box overlaps (intersection over union)."""
    ix = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None
    )
    iy = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None
    )
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1.0)


def link_tracks(
    frames: list[np.ndarray], crowded: list[np.ndarray], cfg: Clips
) -> list[np.ndarray]:
    """A track id per detection of each detected frame (-1: in no track), cautiously.

    `frames`: per detected frame, the people's boxes (x1, y1, x2, y2); `crowded`: per frame,
    whether another person's box covers a box by more than max_overlap. A crowded box never
    joins or starts a track (who is who is unclear there), so a track ends where people overlap
    and a new one starts after."""
    out: list[np.ndarray] = []
    tracks: dict[int, dict[str, Any]] = {}  # id -> box, velocity, misses
    next_id = 0
    for boxes, busy in zip(frames, crowded, strict=True):
        ids = np.full(len(boxes), -1)
        live = list(tracks)
        if live and len(boxes):
            pred = np.stack([
                tracks[t]["box"] + tracks[t]["v"] * (tracks[t]["misses"] + 1) for t in live
            ])  # fmt: skip
            h_pred = np.maximum(pred[:, 3] - pred[:, 1], 1.0)
            h_box = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
            c_pred = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], 1)
            c_box = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
            dist = np.linalg.norm(c_pred[:, None] - c_box[None], axis=-1) / h_pred[:, None]
            ratio = np.maximum(h_pred[:, None] / h_box[None], h_box[None] / h_pred[:, None])
            iou = _iou(pred, boxes)
            ok = ((iou >= cfg.link_iou) | (dist <= cfg.link_dist)) & (ratio <= cfg.max_height_ratio)
            ok[:, busy] = False
            cost = np.where(ok, dist, np.inf)
            # a track or a box with two candidates about as good: no link (the track ends)
            for i in range(len(live)):
                c = np.sort(cost[i][np.isfinite(cost[i])])
                if len(c) > 1 and c[1] - c[0] < cfg.ambiguity:
                    cost[i] = np.inf
            for j in range(len(boxes)):
                c = np.sort(cost[:, j][np.isfinite(cost[:, j])])
                if len(c) > 1 and c[1] - c[0] < cfg.ambiguity:
                    cost[:, j] = np.inf
            while np.isfinite(cost).any():
                i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
                t = live[i]
                tr = tracks[t]
                step = tr["misses"] + 1
                tr["v"] = 0.5 * tr["v"] + 0.5 * (boxes[j] - tr["box"]) / step
                tr["box"], tr["misses"], tr["seen"] = boxes[j].astype(float), 0, True
                ids[j] = t
                cost[i, :] = np.inf
                cost[:, j] = np.inf
        for t in live:  # not seen in this frame
            if not tracks[t].pop("seen", False):
                tracks[t]["misses"] += 1
                if tracks[t]["misses"] > cfg.max_misses:
                    del tracks[t]
        for j in np.flatnonzero((ids < 0) & ~busy):  # new tracks
            tracks[next_id] = {"box": boxes[j].astype(float), "v": np.zeros(4), "misses": 0}
            ids[j] = next_id
            next_id += 1
        out.append(ids)
    return out


def run_clips(match_id: str, *, force: bool = False, log: Callable[[str], None] = print) -> Path:
    """Downloads the clips, follows each person through them, cuts their crops and embeds them."""
    import cv2

    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.config import load_detect_config
    from saha_ml.identity.quick import CROPS, INFO, answers_path, embed_quick, keep_boxes, quick_dir
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.team.colours import overlap_shares
    from saha_ml.track.config import load_track_config
    from saha_ml.track.detections import _model_info, _predict

    if match_id in golden_matches():
        raise RuntimeError(f"{match_id} is golden: never used here")
    folder = quick_dir(match_id)
    if (folder / CROPS).exists() and not force:
        log(f"{match_id}: clip crops already made")
        return embed_quick(match_id, log=log)
    if answers_path(match_id).exists():
        raise RuntimeError(f"{answers_path(match_id)} holds answers about these crops: keep them")
    paths, info = download_clips(match_id, log=log)
    cfg: IdentityConfig = load_identity_config()
    c = cfg.clips
    fps = info["fps"]
    stage = load_track_config().detect
    model, build = _model_info(stage)
    det = build(pick_device(load_detect_config().bakeoff.device))
    ch, cw = cfg.crop_size
    cols: dict[str, list[Any]] = {
        k: [] for k in ("frame", "x1", "y1", "x2", "y2", "score", "kind", "clip", "track")
    }
    jpegs: list[bytes] = []
    started = time.monotonic()
    n_tracks = 0
    for k, (path, start) in enumerate(zip(paths, info["starts"], strict=True)):
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"can't open {path}")
        images: list[np.ndarray] = []
        at: list[int] = []
        i = 0
        while True:
            ok = capture.grab()
            if not ok:
                break
            if i % c.stride == 0:
                _, img = capture.retrieve()
                images.append(img)
                at.append(i)
            i += 1
        capture.release()
        found: list[Any] = []
        for b in range(0, len(images), stage.batch):
            found += _predict(det, images[b : b + stage.batch])
        boxes, kinds, scores, busy = [], [], [], []
        for f in found:
            people = [d for d in f if d.kind != "ball" and d.score >= c.track_min_score]
            bx = np.array([[d.box.x1, d.box.y1, d.box.x2, d.box.y2] for d in people], float)
            bx = bx.reshape(-1, 4)
            boxes.append(bx)
            kinds.append(np.array([d.kind for d in people], object))
            scores.append(np.array([d.score for d in people], float))
            busy.append(overlap_shares(bx) > cfg.max_overlap if len(bx) else np.zeros(0, bool))
        ids = link_tracks(boxes, busy, c)
        first: dict[int, int] = {}
        for n, (img, local, bx, kd, sc, tid) in enumerate(
            zip(images, at, boxes, kinds, scores, ids, strict=True)
        ):
            keep = set(keep_boxes(bx, kd, sc, img.shape[1], img.shape[0], cfg).tolist())
            for j, t in enumerate(tid):
                if t < 0:
                    continue
                first.setdefault(int(t), n)
                if (n - first[int(t)]) % c.crop_every or j not in keep:
                    continue
                x1, y1, x2, y2 = np.round(bx[j]).astype(int)
                tile = cv2.resize(img[max(y1, 0) : y2, max(x1, 0) : x2], (cw, ch),
                                  interpolation=cv2.INTER_AREA)  # fmt: skip
                ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                if not ok:
                    continue
                jpegs.append(buf.tobytes())
                row = (round(start * fps) + local, *bx[j], sc[j], kd[j], k, k * 100_000 + int(t))
                for key, v in zip(cols, row, strict=True):
                    cols[key].append(v)
        n_tracks += len(first)
        log(f"{match_id}: clip {k + 1} of {len(paths)} ({start} s): {len(images)} frames, "
            f"{len(first)} tracks, {len(jpegs)} crops so far")  # fmt: skip
    table = pa.table({
        "frame": pa.array(cols["frame"], pa.int32()),
        **{k: pa.array(cols[k], pa.float32()) for k in ("x1", "y1", "x2", "y2", "score")},
        "kind": pa.array(cols["kind"], pa.string()),
        "jpeg": pa.array(jpegs, pa.binary()),
        "clip": pa.array(cols["clip"], pa.int16()),
        "track": pa.array(cols["track"], pa.int32()),
    })  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{CROPS}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(folder / CROPS)
    out = {
        "match_id": match_id,
        "source": "clips",
        "fps": fps,
        "starts": info["starts"],
        "clip_s": c.duration_s,
        "tracks": n_tracks,
        "crops": len(jpegs),
        "settings": c.model_dump(),
        "model": model,
        "seconds": round(time.monotonic() - started, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / INFO).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    log(f"{match_id}: {len(jpegs)} crops in {n_tracks} tracks, {out['seconds']:.0f} s")
    return embed_quick(match_id, log=log)


LABELS = Path("labels") / "clips.json"
NOT_OURS, TWO = "not ours", "two people"


def clip_labels(match_id: str) -> dict[str, Any] | None:
    """The captain's names of a clips match's tracks (`saha review clips`), or None:
    {"match_id", "saved_at", "by", "crops_created_at", "done": bool,
     "tracks": {"<track>": name | "not ours" | "two people"}, "prefill": {"<track>": name},
     "crops": {"<crop row>": name | "not ours" | "not sure"}}; `crops` (optional): single photos
    named otherwise than their track in `saha review players` (on a test match, where no quick
    answers are kept)."""
    from saha_ml.quality.run import match_dir

    path = match_dir(match_id) / LABELS
    return json.loads(path.read_text()) if path.exists() else None


def name_clip_crops(match_id: str, rows: list[int], to: str) -> str:
    """Names single photos (quick-crop rows) of a clips match otherwise than their track: a
    player, "not ours" or "not sure"; their track's own name drops the exception. Saved in the
    match's labels/clips.json (`crops`); returns when."""
    from saha_ml.quality.run import match_dir

    labels = clip_labels(match_id)
    t = track_table(match_id)
    if labels is None or t is None:
        raise ValueError(f"{match_id}: no named clips")
    track_of = {int(r): tid for tid, rs in zip(t["ids"], t["rows"], strict=True) for r in rs}
    crops = dict(labels.get("crops", {}))
    for r in rows:
        if int(r) not in track_of:
            raise ValueError(f"{match_id}: no crop {r}")
        if labels["tracks"].get(str(track_of[int(r)])) == to:
            crops.pop(str(int(r)), None)
        else:
            crops[str(int(r))] = to
    labels["crops"] = crops
    now = datetime.now(UTC).isoformat(timespec="seconds")
    labels["crops_saved_at"] = now
    path = match_dir(match_id) / LABELS
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return now


def track_table(match_id: str) -> dict[str, Any] | None:
    """Per track of a clips match: its crop rows (time order), clip, first and last frame, and
    pairs of tracks seen together (alive at once in one clip: two people). None if the match's
    quick crops aren't clips."""
    from saha_ml.identity.quick import load_quick

    table = load_quick(match_id)
    if table is None or "track" not in table.column_names:
        return None
    track = table["track"].to_numpy()
    frame = table["frame"].to_numpy()
    clip = table["clip"].to_numpy()
    ids = [int(t) for t in np.unique(track)]
    rows = []
    for t in ids:
        r = np.flatnonzero(track == t)
        rows.append(r[np.argsort(frame[r], kind="stable")])
    first = np.array([frame[r[0]] for r in rows])
    last = np.array([frame[r[-1]] for r in rows])
    clips = np.array([clip[r[0]] for r in rows])
    together = (
        (clips[:, None] == clips[None, :])
        & (first[:, None] <= last[None, :])
        & (first[None, :] <= last[:, None])
    )
    np.fill_diagonal(together, False)
    return {"ids": ids, "rows": rows, "first": first, "last": last, "clip": clips,
            "together": together}  # fmt: skip


def clip_free_data(match_id: str, feats: np.ndarray) -> dict[str, Any] | None:
    """The clips' tracks as the look head's free labels (saha_ml/identity/head.py): each track's
    crops are one person (from every angle it turned to), and two tracks alive at once in a clip
    are two people. Tracks the captain marked as holding two people are left out. None if the
    match's quick crops aren't clips."""
    t = track_table(match_id)
    if t is None:
        return None
    labels = clip_labels(match_id) or {}
    two = {int(k) for k, v in labels.get("tracks", {}).items() if v == TWO}
    usable = np.array(
        [len(r) >= 2 and i not in two for i, r in zip(t["ids"], t["rows"], strict=True)]
    )
    known: dict[int, set[int]] = {}
    for a in np.flatnonzero(usable):
        others = np.flatnonzero(t["together"][a] & usable)
        if len(others):
            known[int(a)] = {int(b) for b in others}
    if not known:
        return None
    rows = [r if u else r[:0] for r, u in zip(t["rows"], usable, strict=True)]
    return {"feats": feats, "rows": rows, "known": known, "piece_team": {}}


def group_tracks(match_id: str, gallery: dict[str, Any]) -> dict[str, Any]:
    """A clips match's tracks of `clips.min_track_crops` crops or more grouped into people by
    look (in the gallery's space; never two tracks alive at once in a clip), and each group named
    as a new match's would be: the gallery's player it clearly looks like (its bars), else none.
    Returns the track table, the tracks kept, their looks, the groups (lists of indices into the
    kept tracks, biggest first), each group's similarity to each gallery player and its name."""
    from saha_ml.identity.gallery import _centroid, apart_pairs, clear_players, suggest
    from saha_ml.identity.group import group_team
    from saha_ml.identity.quick import gallery_space

    cfg = load_identity_config()
    t = track_table(match_id)
    if t is None:
        raise RuntimeError(f"{match_id}: no clip crops (run `saha identity clips {match_id}`)")
    emb = gallery_space(match_id)
    keep = [i for i, r in enumerate(t["rows"]) if len(r) >= cfg.clips.min_track_crops]
    cents = (
        np.stack([_centroid(emb, list(t["rows"][i])) for i in keep]) if keep
        else np.zeros((0, emb.shape[1]))
    )  # fmt: skip
    size = np.array([len(t["rows"][i]) for i in keep], float)
    together = t["together"][np.ix_(keep, keep)] if keep else np.zeros((0, 0), bool)
    cannot = together.copy()
    apart = cfg.group.apart
    clear: list[str | None] = [None] * len(keep)
    if apart is not None and keep:
        # tracks that clearly look like two different named players are never one person
        sure = [k for k, i in enumerate(keep) if len(t["rows"][i]) >= apart.min_crops]
        for k, w in zip(
            sure,
            clear_players(cents[sure], gallery, apart.min_similarity, apart.min_margin),
            strict=True,
        ):
            clear[k] = w
        cannot |= apart_pairs(clear)
    # the bar comes from the tracks alive together only (certainly two people)
    label, _ = group_team(cents, size, cannot, np.argwhere(np.triu(together, 1)), cfg.group)
    by: dict[int, list[int]] = {}
    for k, g in enumerate(label):
        by.setdefault(int(g), []).append(k)
    groups = sorted(by.values(), key=lambda ks: -size[ks].sum())
    g_cent = {str(g): _centroid(cents, ks) for g, ks in enumerate(groups)}
    conflicts = {
        frozenset((str(a), str(b)))
        for a, ka in enumerate(groups) for b, kb in enumerate(groups)
        if a < b and together[np.ix_(ka, kb)].any()
    }  # fmt: skip
    names = list(gallery["players"])
    owners = np.asarray(gallery["owners"])
    sims = (
        np.array([[float((gallery["centroids"][owners == n] @ g_cent[str(g)]).max())
                   for n in names] for g in range(len(groups))])
        if names and groups else np.zeros((len(groups), len(names)))
    )  # fmt: skip
    named = suggest(
        g_cent, gallery, min_similarity=cfg.gallery.min_similarity,
        min_margin=cfg.gallery.min_margin, conflicts=conflicts, eliminate=cfg.gallery.eliminate,
        sizes={str(g): int(size[ks].sum()) for g, ks in enumerate(groups)}
        if cfg.gallery.biggest_first else None,
    ) if names and groups else {}  # fmt: skip
    return {
        "table": t,
        "keep": keep,
        "emb": emb,
        "groups": groups,
        "players": names,
        "sims": sims,
        "names": [named.get(str(g), {}).get("name") for g in range(len(groups))],
        "centroids": g_cent,
        "conflicts": conflicts,
        "clear": clear,
    }


def clip_scores(match_id: str, gallery: dict[str, Any]) -> dict[str, Any]:
    """A named clips match's tracks named as a new match's would be, from `gallery`, against the
    captain's names: shares of our players' crops (time on screen) named right, wrong and blank,
    right when named, strangers given one of our names; per player too."""
    from saha_ml.identity.roster import load_roster

    labels = clip_labels(match_id)
    if not labels or not labels.get("done"):
        raise RuntimeError(
            f"{match_id}: its clips aren't named and marked done on `saha review clips`"
        )
    players = {p["name"] for p in load_roster()}
    truth = labels["tracks"]
    g = group_tracks(match_id, gallery)
    t = g["table"]
    given: dict[int, str | None] = {}
    for gi, ks in enumerate(g["groups"]):
        for k in ks:
            given[t["ids"][g["keep"][k]]] = g["names"][gi]
    count = {"right": 0, "wrong": 0, "blank": 0}
    strangers = {"named": 0, "all": 0}
    per: dict[str, dict[str, int]] = {}
    wrong_as: dict[str, dict[str, int]] = {}
    tracks_ours = 0
    photo = labels.get("crops", {})  # single photos named otherwise than their track
    for i, tid in enumerate(t["ids"]):
        track_who = truth.get(str(tid))
        if track_who is None or track_who == TWO or tid not in given:
            continue
        name = given[tid]
        ours_here = False
        for r in t["rows"][i]:
            who = photo.get(str(int(r)), track_who)
            if who == NOT_OURS:
                strangers["all"] += 1
                strangers["named"] += 1 if name else 0
                continue
            if who not in players:  # "not sure", or not in the roster: unscored
                continue
            ours_here = True
            kind = "blank" if not name else "right" if name == who else "wrong"
            count[kind] += 1
            per.setdefault(who, {"right": 0, "wrong": 0, "blank": 0})[kind] += 1
            if kind == "wrong":
                wrong_as.setdefault(who, {}).setdefault(str(name), 0)
                wrong_as[who][str(name)] += 1
        tracks_ours += ours_here
    total = sum(count.values())
    named = count["right"] + count["wrong"]
    return {
        "results": {
            "named_right": count["right"] / total if total else None,
            "named_wrong": count["wrong"] / total if total else None,
            "blank": count["blank"] / total if total else None,
            "right_when_named": count["right"] / named if named else None,
            "strangers_named": strangers["named"] / strangers["all"] if strangers["all"] else None,
            "crops_ours": total,
            "tracks_ours": tracks_ours,
            "crops_not_ours": strangers["all"],
            "players": len(per),
        },
        "per_player": {
            p: {k: v / max(sum(c.values()), 1) for k, v in c.items()} | {"crops": sum(c.values())}
            for p, c in sorted(per.items())
        },
        "mistaken_for": wrong_as,
        "labels": {"saved_at": labels.get("saved_at"), "tracks": len(truth)},
    }


def eval_clips(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    """The look models on a clips match the captain named (a test match: never taught): each
    track named as a new match's would be, from the gallery, against the captain's names.
    Shares are of crops (one every `clips.crop_every` detected frames: time on screen)."""
    from saha_ml.identity.gallery import load_gallery
    from saha_ml.ingest.sampler import test_matches

    cfg = load_identity_config()
    sc = clip_scores(match_id, load_gallery())
    results = sc["results"]
    gcfg = cfg.gallery
    out = {
        "match_id": match_id,
        "test": match_id in test_matches(),
        "gallery": {
            "embedder": gcfg.embedder,
            "taught": gcfg.taught,
            "quick": gcfg.quick,
            "run": cfg.embedders[gcfg.embedder or cfg.embedder].run,
        },
        "labels": sc["labels"],
        "results": results,
        "per_player": sc["per_player"],
        "mistaken_for": sc["mistaken_for"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = data_dir() / "reports" / "identity" / f"clips_eval_{match_id}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "results.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    log(f"{match_id} clips ({out['gallery']['run']}): our players' time named right "
        f"{pct(results['named_right'])}, wrong {pct(results['named_wrong'])}, blank "
        f"{pct(results['blank'])}; right when named {pct(results['right_when_named'])}; "
        f"strangers given one of our names {pct(results['strangers_named'])} "
        f"({results['tracks_ours']} of our tracks, {results['players']} players)")  # fmt: skip
    return path
