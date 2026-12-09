"""`saha ball eval`: how well each way of finding the ball does on the held-out clips (ADR 0007).

The held-out clips (`eval.datasets` in configs/ball.yaml) were labeled from scratch and are
never trained on. Each method gives at most one ball per frame, scored per frame against the
captain's labels (saha_ml/ball/metrics.py), overall and per clip kind:

- path: the track stage's ball path (track/ball.parquet), what the pipeline uses today: a
  point where the ball was seen or filled in, none in its gaps;
- detector: the detector's most confident ball box per frame (its centre), at the ball
  step's `start_score`;
- <run> or <run>/<folder>: a trained ball model (`saha ball train`), at the threshold chosen
  on its own validation clips (train.json), never on these.

Writes data/reports/ball/eval_<time>.json and prints a table.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import pyarrow.parquet as pq

from saha_ml.ball.clips import load_clips_info
from saha_ml.ball.config import load_ball_config
from saha_ml.ball.labels import latest_clips_export
from saha_ml.ball.metrics import Point, Scored, score
from saha_ml.ball.train import TRAIN_INFO, LabeledClip, load_labeled_clips, windows_of
from saha_ml.detect.wasb import FRAMES_IN
from saha_ml.labeling.cvat import PREFILL_FILE
from saha_ml.paths import data_dir, git_commit, models_dir
from saha_ml.track.tracking import track_dir

Predictions = dict[str, list[Scored | None]]  # clip id -> the ball per frame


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


def model_balls(
    clips: Sequence[LabeledClip], ref: str, device: str
) -> tuple[Predictions, float, str]:
    from saha_ml.detect.config import load_detect_config
    from saha_ml.detect.wasb import WASBBallDetector, fetch_wasb

    folder, info = find_model(ref)
    if info["threshold"] is None:
        raise RuntimeError(f"{folder}: trained without validation clips, so no threshold")
    wasb_cfg = load_detect_config().wasb
    fetch_wasb(wasb_cfg)
    model = WASBBallDetector(
        wasb_cfg, info["run"]["input"], device, min_score=0.05, weights=folder / info["weights"]
    )
    out: Predictions = {}
    for clip in clips:
        frames = [cv2.imread(str(p)) for p in clip.images]
        balls: list[Scored | None] = [None] * len(frames)
        for s in windows_of(len(frames)):
            for k, dets in enumerate(model.predict_clip(frames[s : s + FRAMES_IN])):
                best = max(dets, key=lambda d: d.score, default=None)
                if best is not None:
                    b = best.box
                    balls[s + k] = ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, best.score)
        out[clip.id] = balls
    name = str(folder.relative_to(models_dir()))
    return out, float(info["threshold"]), name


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


def evaluate(
    models: Sequence[str] = (),
    *,
    device: str | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.detect.backends import pick_device
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.track.config import load_track_config

    cfg = load_ball_config()
    clips: list[LabeledClip] = []
    sources = {}
    prefilled = []
    for name in cfg.eval.datasets:
        dataset = data_dir() / "datasets" / name
        if not load_clips_info(dataset).get("holdout_of"):
            raise RuntimeError(f"{name} is not a held-out dataset: models may have seen it")
        clips += load_labeled_clips(dataset, forbidden_matches=golden_matches())
        sources[name] = latest_clips_export(dataset).name
        if (dataset / PREFILL_FILE).exists():
            prefilled.append(name)
            log(
                f"note: {name} was pre-filled before it was labeled (captain's choice), so the "
                "path and the detector may score a little high on it"
            )
    match_px = cfg.train.match_px
    labeled = sum(b is not None for c in clips for b in c.balls)
    log(
        f"{len(clips)} held-out clips, {sum(len(c.images) for c in clips)} frames, ball in {labeled}"
    )

    results: dict[str, Any] = {
        "path": summarize(clips, path_balls(clips), 0.0, match_px),
        "detector": summarize(
            clips, detector_balls(clips), load_track_config().ball.start_score, match_px
        ),
    }
    dev = pick_device(device or cfg.train.device)
    for ref in models:
        preds, threshold, name = model_balls(clips, ref, dev)
        results[name] = summarize(clips, preds, threshold, match_px)

    kinds = sorted({c.kind for c in clips})
    log(
        f"\n{'method':32s} {'F1':>6s} {'prec':>6s} {'recall':>6s} {'err px':>7s}  "
        + "  ".join(f"{k} recall" for k in kinds)
    )
    for name, r in results.items():
        a = r["all"]

        def f(v: float | None, spec: str = ".3f") -> str:
            return "-" if v is None else format(v, spec)

        log(
            f"{name:32s} {f(a['f1']):>6s} {f(a['precision']):>6s} {f(a['recall']):>6s} "
            f"{f(a['error_px'], '.1f'):>7s}  "
            + "  ".join(f"{f(r['per_kind'][k]['recall']):>{len(k) + 7}s}" for k in kinds)
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    out = data_dir() / "reports" / "ball" / f"eval_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "datasets": sources,
        "prefilled": prefilled,  # held-out datasets labeled from a pre-fill, not from scratch
        "clips": {c.id: c.kind for c in clips},
        "match_px": match_px,
        "results": results,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    log(f"\nreport: {out}")
    return out
