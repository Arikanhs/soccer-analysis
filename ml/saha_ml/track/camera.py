"""How the camera moved between frames, for the people tracker (configs/track.yaml `camera`).

The camera turns to follow play, so every box on screen slides at once. Without help the
tracker's predicted boxes stay where the players were on screen, stop overlapping them, and
their tracks end. With camera-motion compensation, BoT-SORT moves each prediction by the
camera's movement before matching, so a player keeps their track through a pan.

The movement is measured once per match from the background, on the 360p proxy (same frames
and times as the video), with the `trackers` package's estimator (sparse optical flow and a
robust fit that ignores what moves on its own, like players). Each frame gets a 2x3 affine
mapping frame f-1's pixels to frame f's, in the video's pixels. Saved in
data/matches/<id>/camera/ and reused while the settings are the same.
"""

from __future__ import annotations

import json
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

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.track.config import CameraStage
from saha_ml.track.detections import _write_json

INFO = "camera.json"
TABLE = "camera.parquet"
COLUMNS = ("a", "b", "tx", "c", "d", "ty")  # [[a, b, tx], [c, d, ty]]
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def camera_dir(match_id: str) -> Path:
    return match_dir(match_id) / "camera"


@dataclass(frozen=True)
class CameraMotion:
    """steps[f] maps frame f-1's pixels to frame f's (steps[0] is the identity)."""

    steps: np.ndarray  # (n_frames, 2, 3)

    def between(self, a: int, b: int) -> np.ndarray | None:
        """The camera's movement from frame a to a later frame b (several steps composed when
        frames were skipped), or None where it wasn't measured."""
        if not 0 <= a < b < len(self.steps):
            return None
        m = np.eye(3)
        for f in range(a + 1, b + 1):
            m = np.vstack([self.steps[f], [0.0, 0.0, 1.0]]) @ m
        return m[:2]

    def speed_px(self) -> np.ndarray:
        """How far the picture moves each frame, in the video's pixels."""
        return np.hypot(self.steps[:, 0, 2], self.steps[:, 1, 2])


def _settings(cfg: CameraStage) -> dict[str, Any]:
    return {"method": cfg.method, "downscale": cfg.downscale}


def measure(match_id: str, cfg: CameraStage, *, log: Callable[[str], None] = print) -> CameraMotion:
    """Measure every frame of the proxy and save it."""
    from trackers.utils.cmc import CMC, CMCConfig

    meta = load_ingested(match_id)
    proxy = video_dir(match_id) / meta.proxy.path
    scale = meta.video.width / meta.proxy.width  # proxy pixels -> video pixels
    estimator = CMC(CMCConfig(method=cfg.method, downscale=cfg.downscale))
    capture = cv2.VideoCapture(str(proxy))
    if not capture.isOpened():
        raise RuntimeError(f"{match_id}: can't open {proxy}")
    steps: list[np.ndarray] = []
    started = time.monotonic()
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            step = estimator.estimate(image).astype(np.float64)
            step[:, 2] *= scale
            steps.append(IDENTITY.copy() if not steps else step)
            if len(steps) % (meta.video.n_frames // 10 or 1) == 0:
                log(f"  camera: {len(steps)} of {meta.video.n_frames} frames")
    finally:
        capture.release()
    if not steps:
        raise RuntimeError(f"{match_id}: no frames in {proxy}")
    seconds = time.monotonic() - started
    motion = CameraMotion(np.stack(steps))
    folder = camera_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    flat = motion.steps.reshape(len(steps), 6)
    table = {"frame": pa.array(np.arange(len(steps)), pa.int32())}
    table |= {name: pa.array(flat[:, i], pa.float64()) for i, name in enumerate(COLUMNS)}
    pq.write_table(pa.table(table), folder / TABLE)
    unchanged = float(np.mean(np.all(np.isclose(motion.steps, IDENTITY), axis=(1, 2))))
    _write_json(
        folder / INFO,
        {
            "match_id": match_id,
            "settings": _settings(cfg),
            "measured_on": meta.proxy.path,
            "scale_to_video": scale,
            "frames": len(steps),
            "ms_per_frame": round(1000 * seconds / len(steps), 2),
            "frames_unchanged": round(unchanged, 4),  # no movement, or nothing to measure
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
        },
    )
    log(f"  camera: {len(steps)} frames measured in {seconds / 60:.1f} min")
    return motion


def load_camera(match_id: str, cfg: CameraStage) -> CameraMotion | None:
    """The saved movement, if it was measured with these settings."""
    folder = camera_dir(match_id)
    if not (folder / INFO).exists() or not (folder / TABLE).exists():
        return None
    info = json.loads((folder / INFO).read_text())
    if info.get("settings") != _settings(cfg):
        return None
    t = pq.read_table(folder / TABLE).to_pydict()
    flat = np.column_stack([np.asarray(t[name], np.float64) for name in COLUMNS])
    return CameraMotion(flat.reshape(-1, 2, 3))


def camera_motion(
    match_id: str, cfg: CameraStage, *, log: Callable[[str], None] = print
) -> CameraMotion:
    """The saved movement, or measured now (about 5 ms a frame on the Mac)."""
    motion = load_camera(match_id, cfg)
    if motion is None:
        log(f"{match_id}: measuring how the camera moves, on the proxy")
        motion = measure(match_id, cfg, log=log)
    return motion
