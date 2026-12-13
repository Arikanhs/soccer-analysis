"""`saha ball find-feet <model>`: moments where a trained ball model puts its dot on a player's
feet while the detector saw the ball confidently elsewhere. They become "foot" clips
(`saha ball sample-clips --foot N`): labeled like any clip (the real ball), they teach the next
model that a shoe isn't the ball.

The model reads 3 frames every `foot_every_s` over the match's good footage, at its own
threshold. A frame counts if its best dot is on someone's feet (the bottom `foot_band` of a
person's box, widened by `foot_margin_px`) and the detector has a ball of at least
`foot_detector_score` at least `foot_away_px` from that dot. Written to
data/matches/<id>/ball_feet/<run>_<folder>.json; `moments()` (clips.py) reads every such file.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.ball.config import ClipsConfig, load_ball_config
from saha_ml.detect.base import Box, Detection
from saha_ml.detect.wasb import FRAMES_IN
from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.ingest.sampler import golden_matches, test_matches
from saha_ml.paths import git_commit
from saha_ml.quality.run import load_segments, match_dir
from saha_ml.track.ball import Dot


def feet_dir(match_id: str) -> Path:
    return match_dir(match_id) / "ball_feet"


def on_feet(x: float, y: float, box: Box, cfg: ClipsConfig) -> bool:
    m = cfg.foot_margin_px
    return box.x1 - m <= x <= box.x2 + m and box.y2 - cfg.foot_band * box.h <= y <= box.y2 + m


def foot_frames(
    dots: Mapping[int, Sequence[Dot]], by_frame: Mapping[int, list[Detection]], cfg: ClipsConfig
) -> list[dict[str, Any]]:
    """The frames where the model's best dot is on someone's feet and the detector's confident
    ball is far from it, with both positions."""
    out = []
    for frame, ds in sorted(dots.items()):
        best = max(ds, key=lambda d: d[2], default=None)
        if best is None:
            continue
        x, y, score = best
        found = by_frame.get(frame, [])
        if not any(d.kind != "ball" and on_feet(x, y, d.box, cfg) for d in found):
            continue
        balls = [
            d
            for d in found
            if d.kind == "ball"
            and d.score >= cfg.foot_detector_score
            and np.hypot(d.box.cx - x, d.box.cy - y) >= cfg.foot_away_px
        ]
        if not balls:
            continue
        b = max(balls, key=lambda d: d.score)
        out.append(
            {
                "frame": frame,
                "dot": [round(x, 1), round(y, 1), round(score, 3)],
                "detector_ball": [round(b.box.cx, 1), round(b.box.cy, 1), round(b.score, 3)],
            }
        )
    return out


def foot_moments(match_id: str) -> list[int]:
    """Frames found by every `find_feet` run on the match so far."""
    frames: set[int] = set()
    folder = feet_dir(match_id)
    if folder.exists():
        for path in sorted(folder.glob("*.json")):
            frames.update(m["frame"] for m in json.loads(path.read_text())["moments"])
    return sorted(frames)


def find_feet(
    match_id: str,
    model: str,
    *,
    device: str | None = None,
    config: ClipsConfig | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.ball.clips import good_ranges
    from saha_ml.ball.evaluate import load_model
    from saha_ml.detect.backends import pick_device
    from saha_ml.track.detections import load_detections

    if match_id in golden_matches() or match_id in test_matches():
        raise RuntimeError(f"{match_id} is a golden or test match: never used for training")
    ball_cfg = load_ball_config()
    cfg = config or ball_cfg.clips
    load_segments(match_id)  # fails early without a coverage pass
    net, threshold, name = load_model(model, pick_device(device or ball_cfg.train.device))
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    dets = load_detections(match_id)
    step = max(FRAMES_IN, round(cfg.foot_every_s * fps))
    starts = sorted(
        s for a, b in good_ranges(match_id, fps) for s in range(a, b - FRAMES_IN + 1, step)
    )
    if not starts:
        raise RuntimeError(f"{match_id}: no good footage")
    wanted = {s + k for s in starts for k in range(FRAMES_IN)}
    window_ends = {s + FRAMES_IN - 1: s for s in starts}
    dots: dict[int, list[Dot]] = {}
    images: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open the video of {match_id}")
    started = time.monotonic()
    try:
        for frame in range(starts[-1] + FRAMES_IN):
            if not capture.grab():
                raise RuntimeError(f"{match_id}: cannot read frame {frame}")
            if frame not in wanted:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise RuntimeError(f"{match_id}: cannot read frame {frame}")
            images[frame] = image
            if frame in window_ends:
                s = window_ends[frame]
                found = net.predict_clip([images.pop(s + k) for k in range(FRAMES_IN)])
                for k, ds in enumerate(found):
                    dots[s + k] = [(d.box.cx, d.box.cy, d.score) for d in ds]
                if len(dots) % (FRAMES_IN * 600) == 0:
                    log(
                        f"  {frame / fps / 60:.0f} of {meta.video.duration_s / 60:.0f} min, "
                        f"{time.monotonic() - started:.0f} s"
                    )
    finally:
        capture.release()
    found_frames = foot_frames(dots, dets.by_frame, cfg)
    out = feet_dir(match_id) / f"{name.replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "match_id": match_id,
        "model": name,
        "threshold": threshold,
        "settings": {k: v for k, v in cfg.model_dump(mode="json").items() if k.startswith("foot_")},
        "frames_read": len(dots),
        "seconds": round(time.monotonic() - started),
        "moments": found_frames,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    log(
        f"{match_id}: the model read {len(dots)} frames in {record['seconds']} s; its dot was "
        f"on someone's feet with the detector's ball elsewhere in {len(found_frames)}: {out}"
    )
    return out
