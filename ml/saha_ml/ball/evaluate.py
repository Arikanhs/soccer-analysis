"""`saha ball eval`: how well each way of finding the ball does on the held-out clips (ADR 0007).

The held-out clips (`eval.datasets` in configs/ball.yaml) were labeled from scratch and are
never trained on. Each method gives at most one ball per frame, scored per frame against the
captain's labels (saha_ml/ball/metrics.py), overall and per clip kind:

- path: the track stage's ball path (track/ball.parquet), what the pipeline gives: a point
  where the ball was seen or filled in, none in its gaps. "path with <model>'s dots" when the
  matches were tracked with a ball model's dots (`ball_model.run`, track.json);
- detector: the detector's most confident ball box per frame (its centre), at the ball
  step's `start_score`;
- <run> or <run>/<folder>: a trained ball model (`saha ball train`), at the threshold chosen
  on its own validation clips (train.json), never on these;
- path, rebuilt around each clip: the track stage's ball step (track/ball.py) run again on
  the detector's balls of `path_pad_s` before to `path_pad_s` after each clip: the like-for-like
  baseline for the next one;
- path + <model>: the same, with the model's dots as candidates too (each at least the model's
  threshold; dots of at least `ball.model_start_score` start ball tracks, if
  `ball.model_starts_tracks`, and gaps are filled as `ball.model_fill_between_tracks` says,
  in configs/track.yaml);
  the model runs on those frames of the video.

Writes data/reports/ball/eval_<time>.json and prints a table.

`--on validation` scores one model on its own validation clips instead (train.json; set aside
from its training datasets, never trained on), with the path + model both ways, its dots
starting ball tracks or only continuing them: settings of the ball step are chosen there, never
on the held-out clips. Writes data/reports/ball/valid_<time>.json.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ball.clips import load_clips_info
from saha_ml.ball.config import load_ball_config
from saha_ml.ball.labels import latest_clips_export
from saha_ml.ball.metrics import Point, Scored, score
from saha_ml.ball.train import TRAIN_INFO, LabeledClip, load_labeled_clips, windows_of
from saha_ml.detect.wasb import DRAW_SIZE_PX, FRAMES_IN
from saha_ml.labeling.cvat import PREFILL_FILE
from saha_ml.paths import data_dir, git_commit, models_dir
from saha_ml.track.tracking import track_dir

Predictions = dict[str, list[Scored | None]]  # clip id -> the ball per frame
AROUND = "path, rebuilt around each clip"


def frame_of(path: Path) -> int:
    return int(path.stem.rsplit("_f", 1)[1])


def path_balls(clips: Sequence[LabeledClip]) -> Predictions:
    out: Predictions = {}
    by_match: dict[str, dict[int, Scored]] = {}
    for clip in clips:
        if clip.match_id not in by_match:
            t = pq.read_table(track_dir(clip.match_id) / "ball.parquet").to_pydict()
            by_match[clip.match_id] = {
                f: (x, y, 1.0)
                for f, x, y, gap in zip(
                    t["frame"], t["img_x"], t["img_y"], t["in_gap"], strict=True
                )
                if not gap and x is not None
            }
        known = by_match[clip.match_id]
        out[clip.id] = [known.get(frame_of(p)) for p in clip.images]
    return out


def pipeline_models(clips: Sequence[LabeledClip]) -> dict[str, str | None]:
    """The ball model whose dots each clip's match was tracked with (track.json), or None:
    the detector alone."""
    out: dict[str, str | None] = {}
    for match in sorted({c.match_id for c in clips}):
        path = track_dir(match) / "track.json"
        info = json.loads(path.read_text()) if path.exists() else {}
        out[match] = (info.get("ball") or {}).get("model")
    return out


def path_name(models: dict[str, str | None]) -> str:
    """ "path" for the detector alone; else it names the model, or each match's when they
    differ."""
    used = set(models.values())
    if used == {None}:
        return "path"
    if len(used) == 1:
        return f"path with {used.pop()}'s dots"
    return "path (" + ", ".join(f"{m}: {v or 'detector alone'}" for m, v in models.items()) + ")"


def detector_balls(clips: Sequence[LabeledClip]) -> Predictions:
    from saha_ml.track.detections import load_detections

    out: Predictions = {}
    cache: dict[str, Any] = {}
    for clip in clips:
        if clip.match_id not in cache:
            cache[clip.match_id] = load_detections(clip.match_id).by_frame
        by_frame = cache[clip.match_id]
        balls: list[Scored | None] = []
        for p in clip.images:
            dets = [d for d in by_frame.get(frame_of(p), []) if d.kind == "ball"]
            best = max(dets, key=lambda d: d.score, default=None)
            balls.append(
                None
                if best is None
                else ((best.box.x1 + best.box.x2) / 2, (best.box.y1 + best.box.y2) / 2, best.score)
            )
        out[clip.id] = balls
    return out


def find_model(ref: str) -> tuple[Path, dict[str, Any]]:
    """A training output: "<run>/<folder>", or "<run>" for its newest full training."""
    folder = models_dir() / ref
    if not (folder / TRAIN_INFO).exists():

        def full(info: dict[str, Any]) -> bool:
            return info["limit"] is None and info["epochs"] == info["run"]["epochs"]

        done = sorted(
            p.parent for p in folder.glob(f"*/{TRAIN_INFO}") if full(json.loads(p.read_text()))
        )
        if not done:
            raise FileNotFoundError(f"no full training in {folder}: run `saha ball train {ref}`")
        folder = done[-1]
    return folder, json.loads((folder / TRAIN_INFO).read_text())


def load_model(ref: str, device: str, min_score: float | None = None) -> tuple[Any, float, str]:
    """A trained ball model, its threshold (chosen on its own validation clips) and its name.
    Heatmap peaks below `min_score` (default: the threshold) are not kept."""
    from saha_ml.detect.config import load_detect_config
    from saha_ml.detect.wasb import WASBBallDetector, fetch_wasb

    folder, info = find_model(ref)
    if info["threshold"] is None:
        raise RuntimeError(f"{folder}: trained without validation clips, so no threshold")
    threshold = float(info["threshold"])
    wasb_cfg = load_detect_config().wasb
    fetch_wasb(wasb_cfg)
    model = WASBBallDetector(
        wasb_cfg,
        info["run"]["input"],
        device,
        min_score=threshold if min_score is None else min_score,
        weights=folder / info["weights"],
    )
    return model, threshold, str(folder.relative_to(models_dir()))


def model_balls(
    clips: Sequence[LabeledClip], ref: str, device: str
) -> tuple[Predictions, float, str]:
    model, threshold, name = load_model(ref, device, min_score=0.05)
    out: Predictions = {}
    for clip in clips:
        out[clip.id] = best_dots(model, [cv2.imread(str(p)) for p in clip.images])
    return out, threshold, name


def best_dots(model: Any, frames: Sequence[np.ndarray]) -> list[Scored | None]:
    """A loaded ball model's best dot in each of a clip's consecutive frames (or None), run on
    windows of FRAMES_IN frames that cover each frame once (the last may overlap)."""
    balls: list[Scored | None] = [None] * len(frames)
    for s in windows_of(len(frames)):
        for k, dets in enumerate(model.predict_clip(list(frames[s : s + FRAMES_IN]))):
            best = max(dets, key=lambda d: d.score, default=None)
            if best is not None:
                b = best.box
                balls[s + k] = ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, best.score)
    return balls


def read_frames(capture: cv2.VideoCapture, first: int, last: int) -> list[np.ndarray]:
    """Frames [first, last) of an open video."""
    from saha_ml.ingest.sampler import read_frame

    frames = [read_frame(capture, first)]
    for frame in range(first + 1, last):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {frame}")
        frames.append(image)
    return frames


def paths_around_clips(
    clips: Sequence[LabeledClip],
    pad_s: float,
    model: tuple[Any, float] | None = None,
    starts: bool | None = None,
) -> Predictions:
    """The ball step (track/ball.py) run again on `pad_s` before to `pad_s` after each clip,
    from the detector's balls and, with `model` (a loaded model and its threshold), its dots.
    `starts` overrides `ball.model_starts_tracks`."""
    return {
        clip_id: [
            None if r is None or r["img_x"] is None else (r["img_x"], r["img_y"], 1.0) for r in rows
        ]
        for clip_id, rows in ball_rows_around_clips(clips, pad_s, model, starts).items()
    }


def ball_rows_around_clips(
    clips: Sequence[LabeledClip],
    pad_s: float,
    model: tuple[Any, float] | None = None,
    starts: bool | None = None,
) -> dict[str, list[dict[str, Any] | None]]:
    """`paths_around_clips`, as the ball step's row (track/ball.parquet's columns) for each
    frame of each clip, or None."""
    from saha_ml.ingest.pipeline import load_ingested, video_dir
    from saha_ml.track import ball
    from saha_ml.track.config import load_track_config
    from saha_ml.track.detections import MatchDetections, load_detections

    stage = load_track_config().ball
    starts_tracks = stage.model_starts_tracks if starts is None else starts
    out: dict[str, list[dict[str, Any] | None]] = {}
    for match in sorted({c.match_id for c in clips}):
        dets = load_detections(match)
        meta = load_ingested(match)
        pad = round(pad_s * dets.fps)
        capture = None
        if model is not None:
            capture = cv2.VideoCapture(str(video_dir(match) / meta.video.path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open the video of {match}")
        try:
            for clip in (c for c in clips if c.match_id == match):
                first = max(0, frame_of(clip.images[0]) - pad)
                last = min(meta.video.n_frames, frame_of(clip.images[-1]) + 1 + pad)
                frames = [f for f in dets.frames if first <= f < last]
                window = MatchDetections(
                    frames,
                    {f: dets.by_frame[f] for f in frames if f in dets.by_frame},
                    dets.every_n,
                    dets.fps,
                )
                dots = None
                if model is not None and capture is not None:
                    net, threshold = model
                    images = read_frames(capture, first, last)
                    by_frame: dict[int, list[ball.Dot]] = {}
                    for s in windows_of(len(images)):
                        found = net.predict_clip(images[s : s + FRAMES_IN])
                        for k, ds in enumerate(found):
                            by_frame[first + s + k] = [(d.box.cx, d.box.cy, d.score) for d in ds]
                    start = max(threshold, stage.model_start_score) if starts_tracks else math.inf
                    dots = ball.ModelDots(by_frame, start, threshold, DRAW_SIZE_PX)
                tracks = ball.link(ball.candidates(window, stage, dots), stage, dets.fps)
                chosen = ball.chain(tracks, stage)
                within = dots is not None and not stage.model_fill_between_tracks
                rows = {
                    r["frame"]: r
                    for r in ball.ball_rows(chosen.tracks, frames, dets.fps, stage, within)
                }
                out[clip.id] = [rows.get(frame_of(p)) for p in clip.images]
        finally:
            if capture is not None:
                capture.release()
    return out


def summarize(
    clips: Sequence[LabeledClip], preds: Predictions, threshold: float, match_px: float
) -> dict[str, Any]:
    def pairs(cs: Sequence[LabeledClip]) -> list[tuple[Point | None, Scored | None]]:
        return [pair for c in cs for pair in zip(c.balls, preds[c.id], strict=True)]

    def scores(cs: Sequence[LabeledClip]) -> dict[str, Any]:
        return {
            "all": score(pairs(cs), threshold, match_px).as_dict(),
            "per_kind": {
                k: score(pairs([c for c in cs if c.kind == k]), threshold, match_px).as_dict()
                for k in sorted({c.kind for c in cs})
            },
        }

    out = {"threshold": threshold, **scores(clips)}
    # Per held-out dataset too, so a set keeps being comparable when another one joins it.
    datasets = sorted({c.dataset for c in clips})
    if len(datasets) > 1:
        out["per_dataset"] = {d: scores([c for c in clips if c.dataset == d]) for d in datasets}
    return out


SPLITS = ("test", "validation")


def starts_label(starts: bool, start_score: float) -> str:
    if not starts:
        return "its dots only continue tracks"
    if start_score > 0:
        return f"its dots of at least {start_score:.2f} also start tracks"
    return "its dots also start tracks"


def held_out_clips(
    log: Callable[[str], None],
) -> tuple[list[LabeledClip], dict[str, str], list[str]]:
    """The held-out clips (`eval.datasets`), their datasets' label exports, and the datasets
    labeled from a pre-fill."""
    from saha_ml.ingest.sampler import golden_matches, held_out_from

    clips: list[LabeledClip] = []
    sources = {}
    prefilled = []
    for name in load_ball_config().eval.datasets:
        dataset = data_dir() / "datasets" / name
        if not held_out_from(load_clips_info(dataset)):
            raise RuntimeError(f"{name} is not a held-out dataset: models may have seen it")
        clips += load_labeled_clips(dataset, forbidden_matches=golden_matches())
        sources[name] = latest_clips_export(dataset).name
        if (dataset / PREFILL_FILE).exists():
            prefilled.append(name)
            record = json.loads((dataset / PREFILL_FILE).read_text())
            used = (record.get("model") or {}).get("name")
            log(
                f"note: {name} was pre-filled before it was labeled (captain's choice), so the "
                "path and the detector"
                + (f", and {used}, whose dots it was pre-filled with," if used else "")
                + " may score a little high on it"
            )
    return clips, sources, prefilled


def validation_clips(
    ref: str, log: Callable[[str], None]
) -> tuple[list[LabeledClip], dict[str, str], list[str]]:
    """A trained model's own validation clips (train.json), as `held_out_clips`; the datasets
    are all those it trained on, so the benchmark matches its training record's."""
    from saha_ml.ingest.sampler import golden_matches

    folder, info = find_model(ref)
    want = set(info.get("valid_clips") or [])
    if not want:
        raise RuntimeError(f"{folder}: trained without validation clips")
    used = info["datasets"]
    used = used if isinstance(used, dict) else dict.fromkeys(used)
    clips: list[LabeledClip] = []
    sources = {}
    prefilled = []
    for name, export in sorted(used.items()):
        dataset = data_dir() / "datasets" / name
        found = load_labeled_clips(dataset, forbidden_matches=golden_matches())
        clips += [c for c in found if c.id in want]
        sources[name] = latest_clips_export(dataset).name
        if export and sources[name] != export:
            log(f"note: {name} was relabeled after training ({export}, now {sources[name]})")
        if (dataset / PREFILL_FILE).exists():
            prefilled.append(name)
    missing = sorted(want - {c.id for c in clips})
    if missing:
        raise RuntimeError(f"{len(missing)} validation clips not found, e.g. {missing[:3]}")
    if prefilled:
        log(
            "note: these clips were labeled from a pre-fill, so the path and the detector may "
            "score a little high on them"
        )
    return clips, sources, prefilled


def evaluate(
    models: Sequence[str] = (),
    *,
    on: str = "test",
    device: str | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.detect.backends import pick_device
    from saha_ml.track.config import load_track_config

    if on not in SPLITS:
        raise ValueError(f"--on {on!r}: test (the held-out clips) or validation")
    cfg = load_ball_config()
    if on == "validation":
        if len(models) != 1:
            raise ValueError("--on validation scores one --model, on its own validation clips")
        clips, sources, prefilled = validation_clips(models[0], log)
        what = f"validation clips of {models[0]}"
    else:
        clips, sources, prefilled = held_out_clips(log)
        what = "held-out clips"
    match_px = cfg.train.match_px
    stage = load_track_config().ball
    labeled = sum(b is not None for c in clips for b in c.balls)
    log(f"{len(clips)} {what}, {sum(len(c.images) for c in clips)} frames, ball in {labeled}")

    tracked_with = pipeline_models(clips)
    used = {m for m in tracked_with.values() if m is not None}
    results: dict[str, Any] = {
        path_name(tracked_with): {
            **summarize(clips, path_balls(clips), 0.0, match_px),
            "weights": used.pop() if len(used) == 1 else None,
        },
        "detector": summarize(clips, detector_balls(clips), stage.start_score, match_px),
    }
    pad_s = cfg.eval.path_pad_s
    if models:
        results[AROUND] = {
            **summarize(clips, paths_around_clips(clips, pad_s), 0.0, match_px),
            "weights": None,
        }
    dev = pick_device(device or cfg.train.device)
    names = []
    for ref in models:
        preds, threshold, name = model_balls(clips, ref, dev)
        names.append(name)
        results[name] = {**summarize(clips, preds, threshold, match_px), "weights": name}
        net, threshold, name = load_model(ref, dev)
        preds = paths_around_clips(clips, pad_s, (net, threshold))
        results[f"path + {name}"] = {**summarize(clips, preds, 0.0, match_px), "weights": name}
        if on == "validation":  # the other setting too: chosen here, never on the held-out clips
            other = not stage.model_starts_tracks
            preds = paths_around_clips(clips, pad_s, (net, threshold), starts=other)
            results[f"path + {name}, {starts_label(other, stage.model_start_score)}"] = {
                **summarize(clips, preds, 0.0, match_px),
                "weights": name,
            }

    kinds = sorted({c.kind for c in clips})
    width = max(32, *(len(n) for n in results))
    log(
        f"\n{'method':{width}s} {'F1':>6s} {'prec':>6s} {'recall':>6s} {'err px':>7s}  "
        + "  ".join(f"{k} recall" for k in kinds)
    )
    for name, r in results.items():
        a = r["all"]

        def f(v: float | None, spec: str = ".3f") -> str:
            return "-" if v is None else format(v, spec)

        log(
            f"{name:{width}s} {f(a['f1']):>6s} {f(a['precision']):>6s} {f(a['recall']):>6s} "
            f"{f(a['error_px'], '.1f'):>7s}  "
            + "  ".join(f"{f(r['per_kind'][k]['recall']):>{len(k) + 7}s}" for k in kinds)
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    prefix = "eval" if on == "test" else "valid"
    out = data_dir() / "reports" / "ball" / f"{prefix}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "split": on,
        **(
            {
                "model": names[0],
                "model_starts_tracks": stage.model_starts_tracks,
                "model_start_score": stage.model_start_score,
                "model_fill_between_tracks": stage.model_fill_between_tracks,
            }
            if on == "validation"
            else {}
        ),
        "datasets": sources,
        "prefilled": prefilled,  # datasets labeled from a pre-fill, not from scratch
        "clips": {c.id: c.kind for c in clips},
        "match_px": match_px,
        "path_pad_s": pad_s,
        "path_tracked_with": tracked_with,  # each match's track run: its ball model, or None
        "results": results,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    log(f"\nreport: {out}")
    return out
