"""`saha ball sample-clips` and `saha ball prefill`: short clips of consecutive frames for the
captain to label the ball on, one point per frame (ADR 0007, the multi-frame ball model).

data/datasets/<YYYY-MM-DD>_<name>/
    images/<match_id>_f<frame>.jpg   every frame of every clip, at full resolution
    manifest.csv   one row per image: match, frame, time, YouTube moment, clip, clip kind
    dataset.json   kind "ball-clips", frames per clip, the clips, settings, counts
    prefill.json   (`saha ball prefill`) the ball path's position per image, to correct, and
                   where the path has none or a fill, a trained ball model's dot (with
                   --model) or else the detector's confident sighting
    visual.json    optional: answers given by eye on zoomed crops, {clip: {index in the clip:
                   [x, y], or null / "?" for no ball visible / unsure}}; `saha ball prefill`
                   puts a point where the path has none, a fill or a model's or the
                   detector's own dot
                   (state "visual"), and takes that dot away for null (state "hidden").
                   The path's own sightings are kept either way.

Clips come from tracked matches (`saha run-match <id> --stage detect --stage track`), since
the ball path shows where the hard moments are. Six kinds:
- fast: the ball path lost the ball for `fast_gap_s` and found it again at least
  `fast_jump_px` away: most likely a long ball or a shot the detector lost in flight, which
  is what the multi-frame model is for;
- crowded: the ball seen with at least `crowded_people` people's feet within `crowded_px`;
- open: anywhere in good footage where the ball path saw the ball at least once, so the model
  also learns ordinary play (a stretch where the camera lost the ball gives none);
- near: the ball seen at least `near_min_y` down the picture, close to the camera (often
  behind the near glass), which the first ball model missed;
- foot: a trained ball model's dot on a player's feet while the detector saw the ball
  confidently elsewhere (`saha ball find-feet`, ball/feet.py): its commonest mistake;
- air: the ball seen high in the air (the positions stage: a trusted sighting that, placed as
  if on the turf, lands `air_past_m` past the boards or over the horizon) for `air_min_s`,
  and lost for `air_lost_s` or more of the half clip after or before: a long ball or a lob
  whose arc the ball path lost against the walls and lights (needs the positions stage).
The matches take turns, so every match gives clips. Clips never come within `min_gap_s` of
each other or of frames already in a dataset. With `holdout`, that many clips (the kinds
taking turns) go to <name>-holdout: labeled from scratch, never pre-filled or trained on, to
compare the ball model with the detector fairly. Golden matches are refused.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ball.config import ClipsConfig, load_ball_config
from saha_ml.ball.feet import foot_moments
from saha_ml.detect.base import Detection
from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.ingest.sampler import (
    frames_in_datasets,
    golden_matches,
    held_out_from,
    read_frame,
    test_matches,
)
from saha_ml.labeling.cvat import PREFILL_FILE
from saha_ml.paths import data_dir, git_commit
from saha_ml.quality.run import load_segments
from saha_ml.track.tracking import track_dir

KINDS = ("fast", "crowded", "open", "near", "foot", "air")
DATASET_KIND = "ball-clips"
VISUAL_FILE = "visual.json"


@dataclass(frozen=True)
class Clip:
    match_id: str
    start: int  # first frame
    end: int  # one past the last frame
    kind: str

    @property
    def id(self) -> str:
        return f"{self.match_id}_c{self.start:06d}"


def fast_moments(known: list[tuple[int, float, float]], fps: float, cfg: ClipsConfig) -> list[int]:
    """Middles of gaps in the ball path (frame, x, y of each known position, in order) that
    last `fast_gap_s` and end at least `fast_jump_px` from where they began."""
    lo, hi = (round(s * fps) for s in cfg.fast_gap_s)
    out = []
    for (fa, xa, ya), (fb, xb, yb) in pairwise(known):
        gap = fb - fa - 1
        if lo <= gap <= hi and np.hypot(xb - xa, yb - ya) >= cfg.fast_jump_px:
            out.append((fa + fb) // 2)
    return out


def air_moments(
    in_air: np.ndarray, seen: np.ndarray, n_frames: int, fps: float, cfg: ClipsConfig
) -> list[int]:
    """Ends (and starts) of runs of high frames (sorted frame numbers) at least `air_min_s`
    long, where the ball isn't seen (`seen`: sorted frames with a sighting) for `air_lost_s`
    or more of the half clip after the run (or before it): the ball seen in the air, then lost
    in its arc. Each such end is a clip centre, so the clip holds both."""
    if not len(in_air):
        return []
    min_run, lost, half = (round(v * fps) for v in (cfg.air_min_s, cfg.air_lost_s, cfg.clip_s / 2))
    seen_mask = np.zeros(n_frames, bool)
    seen_mask[seen[(seen >= 0) & (seen < n_frames)]] = True
    breaks = np.flatnonzero(np.diff(in_air) > 1)
    starts = np.r_[in_air[0], in_air[breaks + 1]]
    ends = np.r_[in_air[breaks], in_air[-1]]
    out = []
    for a, b in zip(starts, ends, strict=True):
        if b - a + 1 < min_run:
            continue
        if (~seen_mask[b + 1 : min(n_frames, b + 1 + half)]).sum() >= lost:
            out.append(int(b))
        elif (~seen_mask[max(0, a - half) : a]).sum() >= lost:
            out.append(int(a))
    return out


def crowded_moments(
    seen: list[tuple[int, float, float]],
    feet: dict[int, np.ndarray],
    cfg: ClipsConfig,
) -> list[int]:
    """Frames where the ball was seen with `crowded_people` feet (an (n, 2) array per frame)
    within `crowded_px` of it."""
    out = []
    for frame, x, y in seen:
        f = feet.get(frame)
        if f is None or len(f) < cfg.crowded_people:
            continue
        near = np.hypot(f[:, 0] - x, f[:, 1] - y) <= cfg.crowded_px
        if int(near.sum()) >= cfg.crowded_people:
            out.append(frame)
    return out


def near_moments(seen: list[tuple[int, float, float]], cfg: ClipsConfig) -> list[int]:
    """Frames where the ball was seen at least `near_min_y` down the picture."""
    return [frame for frame, _, y in seen if y >= cfg.near_min_y]


def good_ranges(match_id: str, fps: float) -> list[tuple[int, int]]:
    """[start, end) frames of the coverage pass's good footage."""
    return [
        (round(s["t_start"] * fps), round(s["t_end"] * fps))
        for s in load_segments(match_id)
        if s["status"] == "good"
    ]


def moments(match_id: str, cfg: ClipsConfig) -> dict[str, list[int]]:
    """Candidate clip centres of each kind in one tracked match."""
    folder = track_dir(match_id)
    if not (folder / "ball.parquet").exists():
        raise RuntimeError(
            f"{match_id}: no ball path; run `saha run-match {match_id} --stage detect --stage "
            "track` first"
        )
    fps = load_ingested(match_id).video.fps_value
    ball = pq.read_table(folder / "ball.parquet", columns=["frame", "img_x", "img_y", "conf"])
    b = ball.to_pydict()
    known = [
        (f, x, y)
        for f, x, y in zip(b["frame"], b["img_x"], b["img_y"], strict=True)
        if x is not None
    ]
    seen = [
        (f, x, y)
        for f, x, y, c in zip(b["frame"], b["img_x"], b["img_y"], b["conf"], strict=True)
        if c is not None
    ]
    people = pq.read_table(folder / "tracks.parquet", columns=["frame", "x1", "x2", "y2"])
    p = {k: people[k].to_numpy() for k in ("frame", "x1", "x2", "y2")}
    order = np.argsort(p["frame"], kind="stable")
    frames = p["frame"][order]
    xy = np.stack([(p["x1"][order] + p["x2"][order]) / 2, p["y2"][order]], axis=1)
    starts = np.flatnonzero(np.r_[True, frames[1:] != frames[:-1]])
    feet = {
        int(frames[s]): xy[s:e] for s, e in zip(starts, np.r_[starts[1:], len(frames)], strict=True)
    }
    step = max(1, round(cfg.open_every_s * fps))
    n = round(cfg.clip_s * fps)
    sighted = np.array(sorted(f for f, _, _ in seen), dtype=np.int64)

    def ball_seen(centre: int) -> bool:
        start = centre - n // 2  # as pick_clips places the clip
        i = int(np.searchsorted(sighted, start))
        return i < len(sighted) and sighted[i] < start + n

    return {
        "fast": fast_moments(known, fps, cfg),
        "crowded": crowded_moments(seen, feet, cfg),
        "open": [
            f for a, b_ in good_ranges(match_id, fps) for f in range(a, b_, step) if ball_seen(f)
        ],
        "near": near_moments(seen, cfg),
        "foot": foot_moments(match_id),
        "air": air_moments_of(match_id, sighted, fps, cfg),
    }


def air_moments_of(match_id: str, sighted: np.ndarray, fps: float, cfg: ClipsConfig) -> list[int]:
    """`air_moments` on the positions stage's ball (none without it): high where a trusted
    sighting, placed as if on the turf, lands `air_past_m` or more past the boards, or over the
    horizon. Only a ball well up in the air does that; the stage's own `in_air` also takes fast
    moves and short gaps, half of them balls on the turf by eye (2026-12-29)."""
    from saha_ml.pitch.geometry import load_pitch_geometry
    from saha_ml.pitch.positions import positions_dir

    path = positions_dir(match_id) / "ball.parquet"
    if not path.exists():
        return []
    t = pq.read_table(path, columns=["frame", "seen", "raw_x_m", "raw_y_m"])
    frames = t["frame"].to_numpy().astype(np.int64)
    seen = t["seen"].to_numpy(zero_copy_only=False).astype(bool)
    x, y = (t[c].to_numpy(zero_copy_only=False).astype(float) for c in ("raw_x_m", "raw_y_m"))
    pitch = load_pitch_geometry()
    with np.errstate(invalid="ignore"):
        past = np.where(np.isfinite(x), pitch.past_boards(x, y), np.inf)
    high = np.sort(frames[seen & (past >= cfg.air_past_m)])
    n = int(frames.max()) + 1 if len(frames) else 0
    return air_moments(high, sighted, n, fps, cfg)


def _too_near(clip: Clip, picked: list[Clip], taken: list[float], fps: float, gap_s: float) -> bool:
    gap = gap_s * fps
    for other in picked:
        if other.match_id == clip.match_id and (
            clip.start - other.end < gap and other.start - clip.end < gap
        ):
            return True
    first, last = clip.start / fps, (clip.end - 1) / fps
    return any(first - gap_s < t < last + gap_s for t in taken)


def pick_clips(
    found: dict[str, dict[str, list[int]]],
    counts: dict[str, int],
    *,
    fps: dict[str, float],
    good: dict[str, list[tuple[int, int]]],
    taken: dict[str, list[float]],
    cfg: ClipsConfig,
) -> list[Clip]:
    """`counts[kind]` clips of each kind, the matches taking turns, each fully inside good
    footage and at least `min_gap_s` from other clips and from taken frames."""
    rng = np.random.default_rng(cfg.seed)
    picked: list[Clip] = []
    for kind in KINDS:
        need = counts.get(kind, 0)
        queues = {
            m: [ks[kind][i] for i in rng.permutation(len(ks[kind]))]
            for m, ks in sorted(found.items())
            if ks.get(kind)
        }
        got = 0
        while got < need and any(queues.values()):
            for m, queue in queues.items():
                if got == need:
                    break
                while queue:
                    centre = queue.pop()
                    n = round(cfg.clip_s * fps[m])
                    start = centre - n // 2
                    clip = Clip(m, start, start + n, kind)
                    inside = any(a <= clip.start and clip.end <= b for a, b in good[m])
                    if inside and not _too_near(
                        clip, picked, taken.get(m, []), fps[m], cfg.min_gap_s
                    ):
                        picked.append(clip)
                        got += 1
                        break
        if got < need:
            raise RuntimeError(f"only {got} {kind} clips found, {need} wanted")
    return picked


def split_holdout(clips: list[Clip], n: int, seed: int) -> tuple[list[Clip], list[Clip]]:
    """(kept, held out): `n` clips set aside at random, the kinds taking turns."""
    if n <= 0:
        return clips, []
    if n >= len(clips):
        raise RuntimeError(f"only {len(clips)} clips: too few to hold out {n}")
    rng = np.random.default_rng(seed + 1)
    by_kind = {k: [c for c in clips if c.kind == k] for k in KINDS}
    for k in by_kind:
        rng.shuffle(by_kind[k])  # type: ignore[arg-type]
    held: list[Clip] = []
    while len(held) < n:
        for k in KINDS:
            if by_kind[k] and len(held) < n:
                held.append(by_kind[k].pop())
    return [c for c in clips if c not in held], held


def _write_dataset(
    out: Path, clips: list[Clip], info: dict[str, Any], cfg: ClipsConfig, log: Callable[[str], None]
) -> None:
    images = out / "images"
    images.mkdir(parents=True)
    rows = []
    for match in sorted({c.match_id for c in clips}):
        meta = load_ingested(match)
        fps = meta.video.fps_value
        yt = meta.source.youtube_id
        capture = cv2.VideoCapture(str(video_dir(match) / meta.video.path))
        try:
            for clip in sorted((c for c in clips if c.match_id == match), key=lambda c: c.start):
                image = read_frame(capture, clip.start)
                for frame in range(clip.start, clip.end):
                    if frame > clip.start:
                        ok, image = capture.read()
                        if not ok:
                            raise RuntimeError(f"{match}: cannot read frame {frame}")
                    file = f"{match}_f{frame:06d}.jpg"
                    cv2.imwrite(
                        str(images / file), image, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
                    )
                    rows.append(
                        {
                            "image": f"images/{file}",
                            "match_id": match,
                            "frame": frame,
                            "t_s": round(frame / fps, 3),
                            # video.mp4 is the YouTube video as-is: video time = YouTube time
                            "youtube": f"https://youtu.be/{yt}?t={int(frame / fps)}" if yt else "",
                            "clip": clip.id,
                            "kind": clip.kind,
                        }
                    )
        finally:
            capture.release()
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ordered = sorted(clips, key=lambda c: (c.match_id, c.start))
    info = {
        "name": out.name,
        "kind": DATASET_KIND,
        **info,
        "clip_frames": ordered[0].end - ordered[0].start,
        "clips": [
            {"id": c.id, "match_id": c.match_id, "start": c.start, "end": c.end, "kind": c.kind}
            for c in ordered
        ],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_images": len(rows),
        "per_match": dict(Counter(c.match_id for c in clips)),
        "per_kind": dict(Counter(c.kind for c in clips)),
        "git_commit": git_commit(),
        "config": cfg.model_dump(mode="json"),
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {len(clips)} clips, {len(rows)} frames, to {out} ({info['per_kind']})")


def sample_clips(
    name: str,
    counts: dict[str, int],
    *,
    holdout: int = 0,
    matches: list[str] | None = None,
    purpose: str = "",
    config: ClipsConfig | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    cfg = config or load_ball_config().clips
    gold = set(golden_matches())
    test = set(test_matches())
    if matches is None:
        root = data_dir() / "matches"
        matches = (
            sorted(p.name for p in root.glob("*") if (p / "track" / "ball.parquet").exists())
            if root.exists()
            else []
        )
        matches = [m for m in matches if m not in gold and m not in test]
    leaked = [m for m in matches if m in gold]
    if leaked:
        raise RuntimeError(f"{', '.join(leaked)} is a golden match: never used for training")
    testing = [m for m in matches if m in test]
    if testing and len(testing) < len(matches):
        raise RuntimeError(
            f"{', '.join(testing)}: test matches are sampled on their own (--match), since every "
            "clip from them is held out"
        )
    if testing and holdout:
        raise ValueError(
            "every clip from a test match is held out already: --holdout doesn't apply"
        )
    if not matches:
        raise RuntimeError(
            "no tracked matches: run `saha run-match <id> --stage detect --stage track`"
        )
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"bad dataset name {name!r}: letters, digits, - and _ only")
    unknown = set(counts) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown clip kinds {sorted(unknown)}; kinds: {', '.join(KINDS)}")

    datasets = data_dir() / "datasets"
    out = datasets / f"{date.today().isoformat()}_{name}"
    held_out = out.with_name(f"{out.name}-holdout") if holdout else None
    for path in (out, held_out):
        if path is not None and path.exists():
            raise RuntimeError(f"{path} already exists; datasets are never overwritten")

    taken = frames_in_datasets(datasets) if datasets.exists() else {}
    fps = {m: load_ingested(m).video.fps_value for m in matches}
    found = {m: moments(m, cfg) for m in matches}
    for m in matches:
        log(f"{m}: " + ", ".join(f"{len(found[m][k])} {k}" for k in KINDS) + " candidate moments")
    clips = pick_clips(
        found,
        counts,
        fps=fps,
        good={m: good_ranges(m, fps[m]) for m in matches},
        taken=taken,
        cfg=cfg,
    )
    common = {"golden": False, "matches": matches}
    if testing:  # one dataset, all of it held out: labeled from scratch, never trained on
        about = "test clips from a match no model trains on: labeled from scratch, never pre-filled"
        _write_dataset(
            out,
            clips,
            {"purpose": purpose or about, **common, "test_matches": testing, "holdout": None},
            cfg,
            log,
        )
        return out
    kept, held = split_holdout(clips, holdout, cfg.seed)
    _write_dataset(
        out,
        kept,
        {"purpose": purpose, **common, "holdout": held_out.name if held_out else None},
        cfg,
        log,
    )
    if held_out is not None:
        _write_dataset(
            held_out,
            held,
            {
                "purpose": f"held out from {out.name}: labeled from scratch, never pre-filled "
                "or trained on",
                **common,
                "holdout_of": out.name,
            },
            cfg,
            log,
        )
    return out


def read_manifest(dataset: Path) -> list[dict[str, str]]:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_clips_info(dataset: Path) -> dict[str, Any]:
    info: dict[str, Any] = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    if info.get("kind") != DATASET_KIND:
        raise RuntimeError(f"{dataset.name} is not a ball-clips dataset (`saha ball sample-clips`)")
    return info


def eye_answer(point: dict[str, Any], answer: tuple[float, float] | None) -> dict[str, Any]:
    """A pre-filled point after an answer by eye (VISUAL_FILE): the ball path's own sightings
    are kept; a fill, a model's or the detector's own dot or no dot becomes the point placed
    by eye (visual), or no ball (hidden) for None."""
    if point["state"] == "seen":
        return point
    if answer is None:
        return {"state": "hidden"}
    return {"state": "visual", "x": round(answer[0], 1), "y": round(answer[1], 1), "conf": None}


def model_sighting(point: dict[str, Any], dot: tuple[float, float, float] | None) -> dict[str, Any]:
    """A pre-filled image's point, or a trained ball model's own dot there (x, y, score, at
    the model's threshold) where the ball path has none (state "model"). The path's sightings
    and fills are kept: the path, rebuilt with the model's dots, already took the dots that
    fit the ball's movement."""
    if point["state"] != "none" or dot is None:
        return point
    return {
        "state": "model",
        "x": round(dot[0], 1),
        "y": round(dot[1], 1),
        "conf": round(float(dot[2]), 3),
    }


def detector_sighting(
    point: dict[str, Any], dets: list[Detection], min_score: float
) -> dict[str, Any]:
    """A pre-filled image's point, or the detector's most confident ball there instead when
    the ball path has none or only a straight-line fill and the ball scores `min_score` or more
    (state "detector"). Seen points and a model's dots are kept."""
    if point["state"] in ("seen", "model"):
        return point
    best = max((d for d in dets if d.kind == "ball"), key=lambda d: d.score, default=None)
    if best is None or best.score < min_score:
        return point
    b = best.box
    return {
        "state": "detector",
        "x": round((b.x1 + b.x2) / 2, 1),
        "y": round((b.y1 + b.y2) / 2, 1),
        "conf": round(float(best.score), 3),
    }


def visual_points(
    dataset: Path, rows: list[dict[str, str]]
) -> dict[str, tuple[float, float] | None]:
    """Image name -> the point placed by eye (VISUAL_FILE), or None where no ball is visible.
    Unsure answers ("?") are left out. Clips are indexed in manifest order."""
    path = dataset / VISUAL_FILE
    if not path.exists():
        return {}
    by_clip: dict[str, list[str]] = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(Path(r["image"]).name)
    return {
        by_clip[clip][int(k)]: (float(v[0]), float(v[1])) if isinstance(v, list) else None
        for clip, marks in json.loads(path.read_text(encoding="utf-8")).items()
        for k, v in marks.items()
        if v is None or isinstance(v, list)
    }


def path_with_model(
    dataset: Path, rows: list[dict[str, str]], ref: str, device: str | None
) -> tuple[
    dict[str, dict[str, Any] | None],
    dict[str, tuple[float, float, float] | None],
    dict[str, Any],
]:
    """With a trained ball model (`ref` as in `saha ball eval --model`, at the threshold
    chosen on its own validation clips): image name -> the ball step's row there (or None),
    the path rebuilt around each clip with the model's dots as `saha ball eval` scores
    "path + <model>"; image name -> the model's own best dot there (or None); and what was
    used, for the record."""
    from saha_ml.ball.evaluate import ball_rows_around_clips, best_dots, load_model
    from saha_ml.ball.train import LabeledClip
    from saha_ml.detect.backends import pick_device
    from saha_ml.track.config import load_track_config

    cfg = load_ball_config()
    net, threshold, name = load_model(ref, pick_device(device or cfg.train.device))
    by_clip: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(r)
    clips = []
    for clip_id, rs in by_clip.items():
        rs = sorted(rs, key=lambda r: int(r["frame"]))
        images = tuple(dataset / r["image"] for r in rs)
        clips.append(
            LabeledClip(dataset.name, clip_id, rs[0]["match_id"], rs[0]["kind"], images, ())
        )
    around = ball_rows_around_clips(clips, cfg.eval.path_pad_s, (net, threshold))
    path: dict[str, dict[str, Any] | None] = {}
    dots: dict[str, tuple[float, float, float] | None] = {}
    for clip in clips:
        names = [p.name for p in clip.images]
        path.update(zip(names, around[clip.id], strict=True))
        frames = [cv2.imread(str(p)) for p in clip.images]
        dots.update(zip(names, best_dots(net, frames), strict=True))
    used = {
        "name": name,
        "threshold": threshold,
        "path_pad_s": cfg.eval.path_pad_s,
        "ball_settings": load_track_config().ball.model_dump(),
    }
    return path, dots, used


def prefill(
    dataset: Path,
    *,
    config: ClipsConfig | None = None,
    allow_holdout: bool = False,
    model: str | None = None,
    model_on_holdout: bool = False,
    device: str | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Write prefill.json: for every image, the ball path's state there (seen, filled in, or
    none) and position, or else the detector's own sighting (`detector_sighting`). With a
    trained ball `model`, the path is rebuilt around each clip with its dots
    (`path_with_model`), and the model's own dot fills the path's holes (`model_sighting`).
    Held-out clips are labeled from scratch, and refused unless `allow_holdout` (the captain's
    choice, recorded as "holdout": true, and reported by `saha ball eval`: a ball both the
    pre-fill and the review missed isn't counted against the path or the detector). A model's
    dots on held-out clips only with `model_on_holdout`, for a model not being judged on them
    (2026-12-29: v2 on the air clips, where v3 and its successor are compared); the record
    names it, and `saha ball eval` notes it."""
    from saha_ml.track.detections import load_detections

    cfg = config or load_ball_config().clips
    info = load_clips_info(dataset)
    why = held_out_from(info)
    if why and not allow_holdout:
        raise RuntimeError(
            f"{dataset.name} is {why}: it is labeled from scratch, not pre-filled "
            "(unless --allow-holdout)"
        )
    if why and model and not model_on_holdout:
        raise RuntimeError(
            f"{dataset.name} is held out: a ball model's dots there would favour that model "
            "when it is scored on them (--model-on-holdout: only a model not being judged)"
        )
    rows = read_manifest(dataset)
    by_eye = visual_points(dataset, rows)
    around, dots, model_info = (
        path_with_model(dataset, rows, model, device) if model else ({}, {}, None)
    )
    paths: dict[str, dict[int, dict[str, Any]]] = {}
    seen_by: dict[str, dict[int, list[Detection]]] = {}
    sources: dict[str, Any] = {}
    for match in sorted({r["match_id"] for r in rows}):
        folder = track_dir(match)
        wanted = {int(r["frame"]) for r in rows if r["match_id"] == match}
        table = pq.read_table(folder / "ball.parquet").to_pylist()
        paths[match] = {r["frame"]: r for r in table if r["frame"] in wanted}
        by_frame = load_detections(match).by_frame
        seen_by[match] = {f: by_frame.get(f, []) for f in wanted}
        summary = json.loads((folder / "track.json").read_text())
        sources[match] = {
            "ball_settings": summary["settings"]["ball"],
            "created_at": summary["created_at"],
            "git_commit": summary["git_commit"],
        }
    images: dict[str, dict[str, Any]] = {}
    for r in rows:
        name = Path(r["image"]).name
        b = around[name] if model else paths[r["match_id"]].get(int(r["frame"]))
        if b is None or b["img_x"] is None:
            images[name] = {"state": "none"}
        else:
            state = "filled" if b["interpolated"] else "seen"
            images[name] = {
                "state": state,
                "x": round(b["img_x"], 1),
                "y": round(b["img_y"], 1),
                "conf": None if b["conf"] is None else round(b["conf"], 3),
            }
        images[name] = model_sighting(images[name], dots.get(name))
        images[name] = detector_sighting(
            images[name], seen_by[r["match_id"]][int(r["frame"])], cfg.prefill_detector_score
        )
        if name in by_eye:
            images[name] = eye_answer(images[name], by_eye[name])
    record = {
        "source": (
            "the ball path rebuilt around each clip with the ball model's dots (ml/saha_ml/"
            "track/ball.py, as `saha ball eval` scores path + model); where it has none, the "
            "model's own dot (model), or else"
            if model_info
            else "the ball path, track/ball.parquet (ml/saha_ml/track/ball.py), and where it "
            "has none or a fill,"
        )
        + " the detector's own ball (detect/)",
        "model": model_info,
        "visual": (
            f"{VISUAL_FILE}: answers by eye on zoomed crops, a point (visual) or no ball "
            "visible (hidden), over fills, a model's or the detector's own dots and frames "
            "with none"
            if by_eye
            else None
        ),
        "detector_min_score": cfg.prefill_detector_score,
        "holdout": bool(why),
        "tracks": sources,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "counts": dict(Counter(v["state"] for v in images.values())),
        "images": images,
    }
    path = dataset / PREFILL_FILE
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    log(f"pre-filled {len(images)} frames of {dataset.name}: {record['counts']}")
    return path
