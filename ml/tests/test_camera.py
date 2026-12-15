"""Camera-motion compensation: the camera's movement measured on a panning video, composed
over skipped frames, and the tracker keeping a player's track through pans with it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from saha_ml.detect.base import Box, Detection
from saha_ml.track import camera as cam
from saha_ml.track.camera import IDENTITY, CameraMotion
from saha_ml.track.config import TrackStage, load_track_config
from saha_ml.track.detections import MatchDetections
from saha_ml.track.tracking import Tracklet, new_tracks_by_camera, track_people

ROLES = ["player", "goalkeeper", "referee"]
CFG = load_track_config()


def _shift(dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


def test_movements_compose_over_skipped_frames() -> None:
    motion = CameraMotion(np.stack([IDENTITY, _shift(3), _shift(4, 1), _shift(-2)]))
    assert np.allclose(motion.between(0, 1), _shift(3))
    assert np.allclose(motion.between(0, 3), _shift(5, 1))  # three steps, one transform
    assert motion.between(2, 2) is None and motion.between(1, 9) is None  # nothing to apply
    assert np.allclose(motion.speed_px(), [0, 3, np.hypot(4, 1), 2])


def test_the_camera_is_measured_on_the_proxy_in_video_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A textured hall seen by a camera turning right: the picture slides 4 proxy pixels left a
    frame, 12 in a video three times as wide."""
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    rng = np.random.default_rng(0)
    hall = cv2.GaussianBlur(rng.integers(0, 255, (180, 800), np.uint8), (5, 5), 0)
    proxy = tmp_path / "proxy.mp4"
    writer = cv2.VideoWriter(str(proxy), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for f in range(20):
        writer.write(
            cv2.cvtColor(np.ascontiguousarray(hall[:, 4 * f : 4 * f + 320]), cv2.COLOR_GRAY2BGR)
        )
    writer.release()
    meta = SimpleNamespace(
        proxy=SimpleNamespace(path="proxy.mp4", width=320),
        video=SimpleNamespace(width=960, n_frames=20),
    )
    monkeypatch.setattr(cam, "load_ingested", lambda _: meta)
    monkeypatch.setattr(cam, "video_dir", lambda _: tmp_path)

    motion = cam.camera_motion("m-pan", CFG.camera, log=lambda _: None)
    assert motion.steps.shape == (20, 2, 3) and np.allclose(motion.steps[0], IDENTITY)
    assert np.median(motion.steps[1:, 0, 2]) == pytest.approx(-12, abs=1)
    assert np.abs(motion.steps[1:, 1, 2]).max() < 1.5  # no tilt
    info = json.loads((tmp_path / "data" / "matches" / "m-pan" / "camera" / cam.INFO).read_text())
    assert info["frames"] == 20 and info["scale_to_video"] == 3

    monkeypatch.setattr(cam, "measure", lambda *a, **k: pytest.fail("measured again"))
    again = cam.camera_motion("m-pan", CFG.camera, log=lambda _: None)  # saved, reused
    assert np.allclose(again.steps, motion.steps)


def _panning(n: int) -> tuple[MatchDetections, CameraMotion]:
    """Two players standing still while the camera starts and stops turning (still, 40 px a
    frame one way, still, the other way), and the detector misses 2 frames in 5."""
    content = [0.0] + [[0.0, -40.0, 0.0, 40.0][(f // 6) % 4] for f in range(1, n)]
    offset = np.cumsum(content)  # where a still point has slid to, on screen
    frames = [f for f in range(n) if f % 5 not in (1, 2)]
    by_frame = {
        f: [
            Detection(Box(700 + offset[f], 300, 730 + offset[f], 380), "player", 0.9),
            Detection(Box(900 + offset[f], 320, 930 + offset[f], 400), "player", 0.9),
        ]
        for f in frames
    }
    # every processed frame runs on: misses are empty frames, not gaps in detection
    for f in range(n):
        by_frame.setdefault(f, [])
    dets = MatchDetections(list(range(n)), by_frame, every_n=1, fps=30.0)
    return dets, CameraMotion(np.stack([_shift(c) for c in content]))


def test_players_keep_their_track_through_pans_with_compensation() -> None:
    dets, motion = _panning(96)
    stage = CFG.track.model_copy(update={"tracker": "botsort", "camera_motion": True})
    with_camera = {r.track_id for r in track_people(dets, ROLES, 0.7, stage, motion)}
    without = {r.track_id for r in track_people(dets, ROLES, 0.7, stage)}
    bytetrack = CFG.track.model_copy(update={"tracker": "bytetrack", "camera_motion": False})
    baseline = {r.track_id for r in track_people(dets, ROLES, 0.7, bytetrack)}
    assert len(with_camera) == 2  # one track each, all the way
    assert len(without) > 2 and len(baseline) > 2  # pans break them


def test_compensation_needs_botsort() -> None:
    raw = CFG.track.model_dump()
    with pytest.raises(ValueError, match="camera_motion needs tracker: botsort"):
        TrackStage.model_validate(raw | {"tracker": "bytetrack", "camera_motion": True})


def test_new_tracks_are_counted_by_camera_speed() -> None:
    n = 120  # 4 seconds: still, slow, pan, fast
    speed = np.repeat([0.0, 4.0, 10.0, 20.0], 30)
    motion = CameraMotion(np.stack([_shift(s) for s in speed]))
    dets = MatchDetections(list(range(n)), {}, every_n=1, fps=30.0)
    tls = [
        Tracklet(i, first, first + 5, 6, "player", 1.0, 0.9)
        for i, first in enumerate([2, 35, 70, 71, 95, 100, 110])
    ]
    by = new_tracks_by_camera(tls, dets, motion, [2, 6, 15])
    assert [b["px_per_frame"] for b in by] == ["below 2", "2-6", "6-15", "15 and over"]
    # second 0 starts the run, so it isn't counted
    assert [(b["seconds"], b["new_per_s"]) for b in by] == [(0, None), (1, 1.0), (1, 2.0), (1, 3.0)]
