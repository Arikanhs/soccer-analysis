"""Detect stage: the detector over a match's full-resolution video, saved chunk by chunk.

data/matches/<match_id>/detect/
    part-<first frame>.parquet   one row per detection: frame, kind, score, x1, y1, x2, y2
    detect.json                  the model, settings, and which chunks are done (frames, speed)

Chunks are `chunk_s` long and aligned to the start of the video, so a run that stops picks up
at the first missing chunk, and an excerpt (`start_s`, `duration_s`) is reused by a later full
run. Changing the model or settings makes the old chunks stale: `force` deletes them.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.detect.base import Box, Detection, Detector
from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.track.config import DetectStage, load_track_config

INFO = "detect.json"
SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("kind", pa.dictionary(pa.int8(), pa.string())),
        ("score", pa.float32()),
        ("x1", pa.float32()),
        ("y1", pa.float32()),
        ("x2", pa.float32()),
        ("y2", pa.float32()),
    ]
)


def detect_dir(match_id: str) -> Path:
    return match_dir(match_id) / "detect"


def chunk_bounds(n_frames: int, fps: float, chunk_s: float) -> list[tuple[int, int]]:
    """[start, end) frame ranges of `chunk_s` seconds, aligned to frame 0."""
    size = max(1, round(chunk_s * fps))
    return [(s, min(s + size, n_frames)) for s in range(0, n_frames, size)]


def wanted_chunks(bounds: list[tuple[int, int]], first: int, last: int) -> list[tuple[int, int]]:
    """The chunks that overlap frames [first, last)."""
    return [(s, e) for s, e in bounds if s < last and e > first]


def processed_frames(start: int, end: int, every_n: int) -> range:
    """Frames of [start, end) the detector runs on: every `every_n`-th, counted from frame 0."""
    first = start + (-start) % every_n
    return range(first, end, every_n)


def to_table(frames: list[int], detections: list[list[Detection]]) -> pa.Table:
    cols: dict[str, list[Any]] = {name: [] for name in SCHEMA.names}
    for frame, dets in zip(frames, detections, strict=True):
        for d in dets:
            cols["frame"].append(frame)
            cols["kind"].append(d.kind)
            cols["score"].append(d.score)
            for key in ("x1", "y1", "x2", "y2"):
                cols[key].append(getattr(d.box, key))
    return pa.table(cols, schema=SCHEMA)


@dataclass(frozen=True)
class MatchDetections:
    frames: list[int]  # every processed frame, in order, with or without detections
    by_frame: dict[int, list[Detection]]
    every_n: int
    fps: float


def load_detections(match_id: str) -> MatchDetections:
    """Every finished chunk of a match's detect stage."""
    folder = detect_dir(match_id)
    info_path = folder / INFO
    if not info_path.exists():
        raise RuntimeError(f"{match_id}: run `saha run-match {match_id} --stage detect` first")
    info = json.loads(info_path.read_text())
    every_n = info["settings"]["every_n_frames"]
    frames: list[int] = []
    by_frame: dict[int, list[Detection]] = {}
    for key in sorted(info["chunks"], key=int):
        chunk = info["chunks"][key]
        frames += list(processed_frames(chunk["start"], chunk["end"], every_n))
        table = pq.read_table(folder / chunk["file"]).to_pydict()
        for i, frame in enumerate(table["frame"]):
            box = Box(table["x1"][i], table["y1"][i], table["x2"][i], table["y2"][i])
            by_frame.setdefault(frame, []).append(
                Detection(box, table["kind"][i], table["score"][i])
            )
    return MatchDetections(frames, by_frame, every_n, info["fps"])


def _fingerprint(settings: dict[str, Any], model: dict[str, Any]) -> str:
    text = json.dumps({"settings": settings, "model": model}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def _predict(detector: Detector, images: list[np.ndarray]) -> list[list[Detection]]:
    batch = getattr(detector, "predict_batch", None)
    if batch is not None:
        return batch(images)
    return [detector.predict(image) for image in images]


def _model_info(stage: DetectStage) -> tuple[dict[str, Any], Callable[[str], Detector]]:
    """What identifies the model (for the fingerprint), and how to build it on a device.
    Package versions are left out, so a match detected partly in Colab and partly on the Mac
    still matches; each chunk records its own."""
    from saha_ml.detect.bakeoff import _detector
    from saha_ml.detect.config import load_detect_config
    from saha_ml.detect.train import find_trained
    from saha_ml.paths import models_dir

    cfg = load_detect_config()
    cand = next((c for c in cfg.bakeoff.candidates if c.name == stage.candidate), None)
    if cand is None or cand.backend == "wasb":
        raise RuntimeError(f"detect.candidate {stage.candidate!r} is not a single-frame detector")
    trained = find_trained(cand.trained) if cand.trained else None
    model: dict[str, Any] = {"candidate": cand.model_dump(mode="json")}
    if trained is not None:
        folder, info = trained
        model["trained"] = str(folder.relative_to(models_dir()))
        model["trained_at"] = info["created_at"]
    eval_cfg = cfg.eval.model_copy(update={"min_score": stage.min_score})
    det_cfg = cfg.model_copy(update={"eval": eval_cfg})
    return model, lambda device: _detector(cand, det_cfg, device, trained)


def _device_name(device: str) -> str:
    """The GPU's model for CUDA (Colab gives different ones), else the device."""
    if device.startswith("cuda"):
        import torch

        return str(torch.cuda.get_device_name(0))
    return device


def run_detect(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    force: bool = False,
    detector: Detector | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Detect over the chunks covering [start_s, start_s + duration_s) (default: the whole
    match), skipping chunks already done. `detector` replaces the configured one (tests)."""
    stage = load_track_config().detect
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    n_frames = meta.video.n_frames
    settings = stage.model_dump(mode="json")
    if detector is None:
        model, build = _model_info(stage)
    else:
        model, build = {"candidate": "given"}, (lambda _device: detector)
    fingerprint = _fingerprint(settings, model)

    folder = detect_dir(match_id)
    info_path = folder / INFO
    info: dict[str, Any] | None = json.loads(info_path.read_text()) if info_path.exists() else None
    if info is not None and info["fingerprint"] != fingerprint:
        if not force:
            raise RuntimeError(
                f"{folder} was made with other settings or another model: use --force to redo it"
            )
        for chunk in info["chunks"].values():
            (folder / chunk["file"]).unlink(missing_ok=True)
        info = None
    folder.mkdir(parents=True, exist_ok=True)
    if info is None:
        info = {
            "match_id": match_id,
            "fingerprint": fingerprint,
            "settings": settings,
            "model": model,
            "fps": fps,
            "n_frames": n_frames,
            "chunks": {},
        }

    first = 0 if start_s is None else max(0, round(start_s * fps))
    last = n_frames if duration_s is None else min(n_frames, first + round(duration_s * fps))
    todo = [
        (s, e)
        for s, e in wanted_chunks(chunk_bounds(n_frames, fps, stage.chunk_s), first, last)
        if str(s) not in info["chunks"]
    ]
    log(
        f"{match_id}: {len(todo)} chunks to detect "
        f"({len(info['chunks'])} already done), every {stage.every_n_frames} frame(s)"
    )
    if not todo:
        return folder

    from saha_ml.detect.bakeoff import _versions

    versions = _versions()
    device = "given"
    if detector is None:
        from saha_ml.detect.backends import pick_device
        from saha_ml.detect.config import load_detect_config

        device = pick_device(load_detect_config().bakeoff.device)
    det = build(device)
    gpu = _device_name(device)
    log(f"  on {gpu}")
    video = video_dir(match_id) / meta.video.path
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video}")
    try:
        for start, end in todo:
            from saha_ml.ingest.sampler import read_frame

            began = time.perf_counter()
            wanted = processed_frames(start, end, stage.every_n_frames)
            frames: list[int] = []
            found: list[list[Detection]] = []
            batch: list[np.ndarray] = []
            batch_frames: list[int] = []
            image = read_frame(capture, start)
            for frame in range(start, end):
                if frame > start:
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(f"{video}: cannot read frame {frame}")
                if frame in wanted:
                    batch.append(image)
                    batch_frames.append(frame)
                if len(batch) == stage.batch or (frame == end - 1 and batch):
                    found += _predict(det, batch)
                    frames += batch_frames
                    batch, batch_frames = [], []
            name = f"part-{start:07d}.parquet"
            tmp = folder / f"{name}.tmp"
            pq.write_table(to_table(frames, found), tmp)
            os.replace(tmp, folder / name)
            seconds = time.perf_counter() - began
            info["chunks"][str(start)] = {
                "file": name,
                "start": start,
                "end": end,
                "frames": len(frames),
                "detections": sum(len(f) for f in found),
                "ms_per_frame": round(1000 * seconds / max(1, len(frames)), 1),
                "device": device,
                "gpu": gpu,
                "versions": versions,
                "done_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit": git_commit(),
            }
            _write_json(info_path, info)
            log(
                f"  {start / fps / 60:5.1f}-{end / fps / 60:5.1f} min: {len(frames)} frames, "
                f"{1000 * seconds / max(1, len(frames)):.0f} ms/frame"
            )
    finally:
        capture.release()
    done = sum(c["end"] - c["start"] for c in info["chunks"].values())
    log(f"detected {done / n_frames:.0%} of the match: {folder}")
    return folder
