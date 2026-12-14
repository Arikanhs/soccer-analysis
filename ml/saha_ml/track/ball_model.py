"""Ball-model stage: a trained ball model (`saha ball train`, `ball_model.run` in track.yaml)
over a match's video, saved chunk by chunk, for the ball step (track/ball.py) to use as
candidates alongside the detector's balls.

data/matches/<match_id>/ball_model/
    part-<first frame>.parquet   one row per dot: frame, x, y, score (pixels of the source
                                 video; the model's heatmap peaks at or above its threshold)
    ball_model.json              the model, its threshold, and which chunks are done

Chunks are the detect stage's (`detect.chunk_s`, aligned to frame 0), so a stopped run picks
up at the first missing chunk and an excerpt (`start_s`, `duration_s`) is reused by a later
full run. The model reads 3 consecutive frames at a time and every frame of a chunk once; when
a chunk's length isn't a multiple of 3, its last window overlaps the one before and gives the
overlapped frames' dots. Another model makes the old chunks stale: `force` deletes them.
"""

from __future__ import annotations

import bisect
import json
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.detect.wasb import FRAMES_IN
from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.track.ball import Dot
from saha_ml.track.config import load_track_config
from saha_ml.track.detections import _device_name, _write_json, chunk_bounds, wanted_chunks

INFO = "ball_model.json"
SCHEMA = pa.schema(
    [("frame", pa.int32()), ("x", pa.float32()), ("y", pa.float32()), ("score", pa.float32())]
)


def ball_model_dir(match_id: str) -> Path:
    return match_dir(match_id) / "ball_model"


@dataclass(frozen=True)
class SavedDots:
    model: str  # <run>/<folder> under models/
    threshold: float  # the model's own (chosen on its validation clips): the dots' cut-off
    by_frame: dict[int, list[Dot]]
    chunks: tuple[tuple[int, int], ...]  # [start, end) frame ranges done, in order

    def covered(self, frames: Sequence[int]) -> int:
        """How many of `frames` (sorted) lie in a finished chunk."""
        return sum(
            bisect.bisect_left(frames, end) - bisect.bisect_left(frames, start)
            for start, end in self.chunks
        )


def _resolve(run: str) -> tuple[str, float, dict[str, Any]]:
    """The model's folder under models/, its threshold, and what identifies it."""
    from saha_ml.ball.evaluate import find_model
    from saha_ml.paths import models_dir

    folder, info = find_model(run)
    if info["threshold"] is None:
        raise RuntimeError(f"{folder}: trained without validation clips, so no threshold")
    name = str(folder.relative_to(models_dir()))
    threshold = float(info["threshold"])
    return name, threshold, {"run": name, "threshold": threshold, "trained_at": info["created_at"]}


def load_ball_dots(match_id: str, run: str) -> SavedDots | None:
    """The dots `run` left on the match (every finished chunk), or None if the stage hasn't
    run. Dots of another model are an error."""
    folder = ball_model_dir(match_id)
    info_path = folder / INFO
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    name, _, _ = _resolve(run)
    if info["model"]["run"] != name:
        raise RuntimeError(
            f"{folder} holds {info['model']['run']}'s dots, not {name}'s: run "
            f"`saha run-match {match_id} --stage ball-model --force`"
        )
    if not info["chunks"]:
        return None
    by_frame: dict[int, list[Dot]] = {}
    chunks = []
    for key in sorted(info["chunks"], key=int):
        chunk = info["chunks"][key]
        chunks.append((chunk["start"], chunk["end"]))
        t = pq.read_table(folder / chunk["file"]).to_pydict()
        for frame, x, y, score in zip(t["frame"], t["x"], t["y"], t["score"], strict=True):
            by_frame.setdefault(frame, []).append((x, y, score))
    return SavedDots(name, float(info["model"]["threshold"]), by_frame, tuple(chunks))


def run_ball_model(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    force: bool = False,
    model: tuple[Any, float, str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Run the configured ball model over the chunks covering [start_s, start_s + duration_s)
    (default: the whole match), skipping chunks already done. `model` (a loaded model with
    `predict_clip`, its threshold and its name) replaces the configured one (tests)."""
    cfg = load_track_config()
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    n_frames = meta.video.n_frames
    if model is None:
        if cfg.ball_model.run is None:
            raise RuntimeError("ball_model.run is null in track.yaml: no ball model to run")
        name, threshold, identity = _resolve(cfg.ball_model.run)
    else:
        net, threshold, name = model
        identity = {"run": name, "threshold": threshold, "trained_at": None}

    folder = ball_model_dir(match_id)
    info_path = folder / INFO
    info: dict[str, Any] | None = json.loads(info_path.read_text()) if info_path.exists() else None
    if info is not None and info["model"] != identity:
        if not force:
            raise RuntimeError(f"{folder} was made with another model: use --force to redo it")
        for chunk in info["chunks"].values():
            (folder / chunk["file"]).unlink(missing_ok=True)
        info = None
    folder.mkdir(parents=True, exist_ok=True)
    if info is None:
        info = {
            "match_id": match_id,
            "model": identity,
            "fps": fps,
            "n_frames": n_frames,
            "chunks": {},
        }

    first = 0 if start_s is None else max(0, round(start_s * fps))
    last = n_frames if duration_s is None else min(n_frames, first + round(duration_s * fps))
    todo = [
        (s, e)
        for s, e in wanted_chunks(chunk_bounds(n_frames, fps, cfg.detect.chunk_s), first, last)
        if str(s) not in info["chunks"]
    ]
    log(f"{match_id}: {len(todo)} chunks for {name} ({len(info['chunks'])} already done)")
    if not todo:
        return folder

    device = "given"
    if model is None:
        from saha_ml.ball.evaluate import load_model
        from saha_ml.detect.backends import pick_device

        device = pick_device(cfg.ball_model.device)
        net, _, _ = load_model(cfg.ball_model.run, device)
    gpu = _device_name(device)
    log(f"  on {gpu}")
    video = video_dir(match_id) / meta.video.path
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    from saha_ml.ball.train import windows_of  # as `saha ball eval` runs a model
    from saha_ml.ingest.sampler import read_frame

    try:
        for start, end in todo:
            began = time.perf_counter()
            ends = {s + FRAMES_IN - 1: s for s in windows_of(end - start)}
            recent: deque[np.ndarray] = deque(maxlen=FRAMES_IN)
            dots: dict[int, list[Dot]] = {}
            for i in range(end - start):
                if i == 0:
                    image = read_frame(capture, start)
                else:
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(f"{video}: cannot read frame {start + i}")
                recent.append(image)
                if i in ends:
                    s = ends[i]
                    for k, found in enumerate(net.predict_clip(list(recent))):
                        dots[start + s + k] = [(d.box.cx, d.box.cy, d.score) for d in found]
            rows = [(f, x, y, sc) for f in sorted(dots) for x, y, sc in dots[f]]
            table = pa.table(
                {key: [r[i] for r in rows] for i, key in enumerate(SCHEMA.names)}, schema=SCHEMA
            )
            part = f"part-{start:07d}.parquet"
            tmp = folder / f"{part}.tmp"
            pq.write_table(table, tmp)
            tmp.replace(folder / part)
            seconds = time.perf_counter() - began
            info["chunks"][str(start)] = {
                "file": part,
                "start": start,
                "end": end,
                "frames": end - start,
                "dots": len(rows),
                "ms_per_frame": round(1000 * seconds / max(1, end - start), 1),
                "device": device,
                "gpu": gpu,
                "done_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": git_commit(),
            }
            _write_json(info_path, info)
            log(
                f"  {start / fps / 60:5.1f}-{end / fps / 60:5.1f} min: {len(rows)} dots, "
                f"{1000 * seconds / max(1, end - start):.0f} ms/frame"
            )
    finally:
        capture.release()
    done = sum(c["end"] - c["start"] for c in info["chunks"].values())
    log(f"{name} ran over {done / n_frames:.0%} of the match: {folder}")
    return folder
