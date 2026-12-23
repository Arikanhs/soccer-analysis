"""Pitch-keypoints stage (`saha run-match <id> --stage pitch-keypoints`): the pitch keypoint model
(`run.model` in configs/keypoints.yaml) over a match's video, on every `run.every_n_frames`-th
frame, saved chunk by chunk for the camera fit.

data/matches/<match_id>/pitch_keypoints/
    part-<first frame>.parquet   one row per keypoint per frame run: frame, keypoint (its index
                                 in pitch_keypoints.json "keypoints"), x, y (pixels of the source
                                 video) and score. Every keypoint is kept, whatever its score: the
                                 camera fit chooses which to trust.
    pitch_keypoints.json         the model, its threshold, the keypoint names, the frame step and
                                 which chunks are done

Chunks are the detect stage's (`detect.chunk_s` in track.yaml, aligned to frame 0), so a stopped
run picks up at the first missing chunk and an excerpt (`start_s`, `duration_s`) is reused by a
later full run. Frames are counted from frame 0, as the detector's are. Another model or frame
step makes the old chunks stale: `force` deletes them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.track.config import load_track_config
from saha_ml.track.detections import (
    _device_name,
    _write_json,
    chunk_bounds,
    processed_frames,
    wanted_chunks,
)

INFO = "pitch_keypoints.json"
SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("keypoint", pa.int8()),
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("score", pa.float32()),
    ]
)
ENOUGH = 4  # keypoints at the model's threshold that fix a frame without help (logged)


def keypoints_dir(match_id: str) -> Path:
    return match_dir(match_id) / "pitch_keypoints"


def _run(
    net: Any, frames: list[int], images: list[np.ndarray], view: Any, device: str
) -> list[tuple[int, int, float, float, float]]:
    """Every keypoint of the batched frames, one row each; empties the batch."""
    from saha_ml.pitch.train import predict_frames

    rows = [
        (f, k, x, y, s)
        for f, pred in zip(frames, predict_frames(net, images, view, device), strict=True)
        for k, (x, y, s) in enumerate(pred)
    ]
    frames.clear()
    images.clear()
    return rows


def run_pitch_keypoints(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    force: bool = False,
    model: tuple[Any, dict[str, Any], str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Run the configured keypoint model over the chunks covering [start_s, start_s +
    duration_s) (default: the whole match), skipping chunks already done. `model` (a network,
    its train.json and its name) replaces the configured one (tests)."""
    from saha_ml.pitch.config import KeypointRun, load_keypoints_config
    from saha_ml.pitch.model import full_view

    stage = load_keypoints_config().run
    if stage is None:
        raise RuntimeError("configs/keypoints.yaml has no `run`: no keypoint model to run")
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    n_frames = meta.video.n_frames
    from saha_ml.detect.backends import pick_device

    device = pick_device(stage.device)
    if model is None:
        from saha_ml.paths import models_dir
        from saha_ml.pitch.evaluate import load_model
        from saha_ml.pitch.train import find_run_folder

        folder = find_run_folder(stage.model)
        net, info = load_model(folder, device)
        name = str(folder.relative_to(models_dir()))
    else:
        net, info, name = model
        net = net.to(device)
    identity = {
        "run": name,
        "threshold": info["threshold"],
        "trained_at": info.get("created_at"),
        "every_n_frames": stage.every_n_frames,
    }
    names = list(info["keypoints"])
    size = KeypointRun.model_validate(info["run"]).size
    threshold = float(info["threshold"])

    out = keypoints_dir(match_id)
    info_path = out / INFO
    done: dict[str, Any] | None = json.loads(info_path.read_text()) if info_path.exists() else None
    if done is not None and done["model"] != identity:
        if not force:
            raise RuntimeError(f"{out} was made with another model or frame step: use --force")
        for chunk in done["chunks"].values():
            (out / chunk["file"]).unlink(missing_ok=True)
        done = None
    out.mkdir(parents=True, exist_ok=True)
    if done is None:
        done = {
            "match_id": match_id,
            "model": identity,
            "keypoints": names,
            "fps": fps,
            "n_frames": n_frames,
            "chunks": {},
        }

    first = 0 if start_s is None else max(0, round(start_s * fps))
    last = n_frames if duration_s is None else min(n_frames, first + round(duration_s * fps))
    chunk_s = load_track_config().detect.chunk_s
    todo = [
        (s, e)
        for s, e in wanted_chunks(chunk_bounds(n_frames, fps, chunk_s), first, last)
        if str(s) not in done["chunks"]
    ]
    log(f"{match_id}: {len(todo)} chunks for {name} ({len(done['chunks'])} already done)")
    if not todo:
        return out
    gpu = _device_name(device)
    log(f"  every {stage.every_n_frames} frames on {gpu}")
    video = video_dir(match_id) / meta.video.path
    view = full_view(size, (meta.video.width, meta.video.height))
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    from saha_ml.ingest.sampler import read_frame

    began_all = time.perf_counter()
    try:
        for n, (start, end) in enumerate(todo):
            began = time.perf_counter()
            wanted = set(processed_frames(start, end, stage.every_n_frames))
            rows: list[tuple[int, int, float, float, float]] = []
            frames: list[int] = []
            images: list[np.ndarray] = []

            for f in range(start, end):
                if f == start:
                    image: np.ndarray | None = read_frame(capture, start)
                elif f in wanted:
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(f"{video}: cannot read frame {f}")
                else:
                    if not capture.grab():
                        raise RuntimeError(f"{video}: cannot read frame {f}")
                    image = None
                if f in wanted and image is not None:
                    frames.append(f)
                    images.append(image)
                    if len(images) == stage.batch:
                        rows += _run(net, frames, images, view, device)
            if images:
                rows += _run(net, frames, images, view, device)
            table = pa.table(
                {key: [r[i] for r in rows] for i, key in enumerate(SCHEMA.names)}, schema=SCHEMA
            )
            part = f"part-{start:07d}.parquet"
            tmp = out / f"{part}.tmp"
            pq.write_table(table, tmp)
            tmp.replace(out / part)
            seconds = time.perf_counter() - began
            per_frame: dict[int, int] = {}
            for f, _, _, _, s in rows:
                per_frame[f] = per_frame.get(f, 0) + (s >= threshold)
            enough = sum(v >= ENOUGH for v in per_frame.values())
            done["chunks"][str(start)] = {
                "file": part,
                "start": start,
                "end": end,
                "frames_run": len(wanted),
                f"frames_with_{ENOUGH}": enough,
                "ms_per_frame": round(1000 * seconds / max(1, len(wanted)), 1),
                "device": device,
                "gpu": gpu,
                "done_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": git_commit(),
            }
            _write_json(info_path, done)
            elapsed = time.perf_counter() - began_all
            left = elapsed / (n + 1) * (len(todo) - n - 1) / 60
            log(
                f"  {start / fps / 60:5.1f}-{end / fps / 60:5.1f} min: {len(wanted)} frames, "
                f"{enough} with {ENOUGH}+ keypoints, {1000 * seconds / max(1, len(wanted)):.0f} "
                f"ms/frame; about {left:.0f} min left"
            )
    finally:
        capture.release()
    covered = sum(c["end"] - c["start"] for c in done["chunks"].values())
    log(f"{name} ran over {covered / n_frames:.0%} of the match: {out}")
    return out
