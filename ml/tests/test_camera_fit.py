"""The camera fit (Phase M3): the camera model, the solvers, the smoother, and the stage end to end
on a synthetic camera that turns and zooms, with a stretch where no keypoints show."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saha_ml.pitch import fit as cf
from saha_ml.pitch import geometry as g
from saha_ml.pitch.labels import KeypointLabel

PITCH = g.load_pitch_geometry()
SIZE = (1920, 1080)
TRUE = g.Mounting((28.2, -0.8, 3.2), 0.03, -0.02, SIZE, 0.9, (("boundary_inset_m", 1.6),))
SEEN = PITCH.seen_from(TRUE)  # the near boards hide 0.9 m; the yellow line is 1.6 m in
NAMES = list(PITCH.keypoints)
XYZ = np.array([[*SEEN.keypoints[n], 0.0] for n in NAMES])


def _camera(t: np.ndarray) -> np.ndarray:
    """A camera turning and zooming over frames t: (len(t), 4)."""
    return np.column_stack(
        [
            0.95 * np.sin(t / 90),  # far enough to see where the lines meet the near boards
            0.30 + 0.05 * np.sin(t / 70),
            0.01 + 0.005 * np.sin(t / 50),
            np.log(1400) + 0.25 * np.sin(t / 120),
        ]
    )


def _seen(params: np.ndarray, m: g.Mounting = TRUE) -> tuple[np.ndarray, np.ndarray]:
    uv, front = g.project(XYZ, params, m)
    inside = (
        front
        & (uv[:, 0] > 5)
        & (uv[:, 0] < SIZE[0] - 5)
        & (uv[:, 1] > 5)
        & (uv[:, 1] < SIZE[1] - 5)
    )
    return uv, inside


def test_the_camera_model_goes_both_ways() -> None:
    p = np.array([math.radians(25), math.radians(14), math.radians(-1.5), math.log(1300)])
    uv, inside = _seen(p)
    assert inside.sum() >= 4
    back, hits = g.to_pitch(uv[inside], p, TRUE)
    assert hits.all() and np.abs(back - XYZ[inside, :2]).max() < 1e-6
    assert np.allclose(g.angles(g.rotation(*map(np.array, p[:3]))), p[:3])
    flat = g.Mounting(TRUE.position, 0.0, 0.0, SIZE)
    uv, inside = _seen(p, flat)
    import cv2

    h, _ = cv2.findHomography(XYZ[inside, :2], uv[inside], 0)
    r, f, c = g.decompose_homography(h, flat.centre)
    assert f == pytest.approx(1300, rel=1e-6) and np.allclose(c, TRUE.position, atol=1e-6)
    assert np.allclose(g.angles(r), p[:3], atol=1e-8)


def test_pitch_positions_are_arithmetic_on_dimensions_only() -> None:
    assert g.evaluate("length_m / 2 - 1", {"length_m": 50.0}) == 24.0
    with pytest.raises(ValueError):
        g.evaluate("__import__('os')", {})
    longer = PITCH.with_dims(length_m=PITCH.length + 2)
    assert longer.keypoints["post_r_far"][0] == pytest.approx(PITCH.length + 2)
    assert "width_m" in PITCH.used_dims() and "goal_height_m" not in PITCH.used_dims()
    for name, (x, y) in PITCH.keypoints.items():  # where the camera sees them
        if y == 0:  # a line's end at the near boards
            assert SEEN.keypoints[name] == (x, 0.9)
        elif name == "yellow_halfway_near":
            assert SEEN.keypoints[name] == pytest.approx((x, 1.6))
        elif name == "yellow_halfway_far":
            assert SEEN.keypoints[name] == pytest.approx((x, PITCH.width - 1.6))
        else:
            assert SEEN.keypoints[name] == (x, y)


def test_frames_are_fitted_through_a_wrong_keypoint() -> None:
    truth = _camera(np.arange(0, 300, 30.0))
    idx, xyz, uv = [], [], []
    for i, p in enumerate(truth):
        seen, inside = _seen(p)
        for k in np.flatnonzero(inside):
            idx.append(i)
            xyz.append(XYZ[k])
            uv.append(seen[k] + np.random.default_rng(i * 31 + k).normal(0, 0.5, 2))
    uv[0] = uv[0] + 80  # one keypoint the model put in the wrong place
    idx_a, xyz_a, uv_a = np.array(idx), np.array(xyz), np.array(uv)
    start = truth + np.array([0.05, -0.03, 0.01, 0.1])
    got = cf.fit_frames(start, TRUE, idx_a, xyz_a, uv_a, loss_px=4)
    assert np.abs(got[:, :3] - truth[:, :3]).max() < math.radians(0.1)
    assert np.abs(got[:, 3] - truth[:, 3]).max() < 0.005


def test_motion_steps_read_a_turn_and_a_zoom() -> None:
    a, b = _camera(np.array([100.0, 101.0]))
    grid = np.array([[x, y] for x in (300.0, 960, 1600) for y in (200.0, 540, 900)])
    rays, _ = g.to_pitch(grid, a, TRUE)  # turf points under the grid: their pixels in frame b
    moved, _ = g.project(np.column_stack([rays, np.zeros(len(rays))]), b, TRUE)
    design = np.column_stack([grid, np.ones(len(grid))])
    affine = np.linalg.lstsq(design, moved, rcond=None)[0].T  # frame a's pixels -> frame b's
    delta, rms = cf.motion_steps(np.stack([a, b]), affine[None], TRUE)
    assert np.abs(delta[0] - (b - a)).max() < 2e-4 and rms[0] < 1.0


def _write_match(root: Path, match_id: str, n: int, gap: range) -> np.ndarray:
    """Keypoints every 3rd frame (none in `gap`) and the measured movement of every frame."""
    truth = _camera(np.arange(n, dtype=float))
    rows = []
    rng = np.random.default_rng(7)
    for f in range(0, n, 3):
        uv, inside = _seen(truth[f])
        for k in range(len(NAMES)):
            score = 0.9 if inside[k] and f not in gap else 0.05
            x, y = uv[k] + rng.normal(0, 0.7, 2)
            rows.append((f, k, float(x), float(y), score))
    folder = root / "matches" / match_id / "pitch_keypoints"
    folder.mkdir(parents=True)
    cols = list(zip(*rows, strict=True))
    table = pa.table(
        {
            "frame": pa.array(cols[0], pa.int32()),
            "keypoint": pa.array(cols[1], pa.int8()),
            "x": pa.array(cols[2], pa.float32()),
            "y": pa.array(cols[3], pa.float32()),
            "score": pa.array(cols[4], pa.float32()),
        }
    )
    pq.write_table(table, folder / "part-0000000.parquet")
    info = {
        "model": {"run": "fake", "threshold": 0.5, "trained_at": None, "every_n_frames": 3},
        "keypoints": NAMES,
        "fps": 30.0,
        "n_frames": n,
        "chunks": {"0": {"file": "part-0000000.parquet", "start": 0, "end": n}},
    }
    (folder / "pitch_keypoints.json").write_text(json.dumps(info))
    grid = np.array([[x, y] for x in (300.0, 960, 1600) for y in (250.0, 540, 900)])
    steps = np.tile(np.array([[1.0, 0, 0], [0, 1, 0]]), (n, 1, 1))
    for f in range(1, n):
        ground, _ = g.to_pitch(grid, truth[f - 1], TRUE)
        moved, _ = g.project(np.column_stack([ground, np.zeros(len(ground))]), truth[f], TRUE)
        design = np.column_stack([grid, np.ones(len(grid))])
        steps[f] = np.linalg.lstsq(design, moved, rcond=None)[0].T
    return truth, steps


def test_the_stage_recovers_a_turning_zooming_camera_and_flags_a_long_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.track.camera import CameraMotion

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    n, gap = 900, range(450, 600)  # 30 s; 5 s without keypoints
    truth, steps = _write_match(tmp_path / "data", "m1", n, gap)
    video = SimpleNamespace(width=SIZE[0], height=SIZE[1], fps_value=30.0, n_frames=n)
    monkeypatch.setattr(
        "saha_ml.ingest.pipeline.load_ingested", lambda _: SimpleNamespace(video=video)
    )
    monkeypatch.setattr("saha_ml.track.camera.camera_motion", lambda *a, **k: CameraMotion(steps))
    cfg = cf.load_camera_fit_config()
    cfg = cfg.model_copy(update={"mounting": cfg.mounting.model_copy(update={"frames": 120})})
    folder = cf.run_camera_fit("m1", config=cfg, log=lambda _: None)
    info = json.loads((folder / cf.INFO).read_text())
    (mt,) = info["mountings"]
    assert np.allclose(mt["position"], TRUE.position, atol=0.05)
    assert mt["k1"] == pytest.approx(TRUE.k1, abs=0.01)
    assert mt["near_hidden_m"] == pytest.approx(0.9, abs=0.05)
    assert mt["dims"]["boundary_inset_m"] == pytest.approx(1.6, abs=0.05)
    check = mt["dimension_check"]
    assert abs(check["change_pct"]["length_m"]) < 1.0  # the right dimensions are kept

    fit = cf.load_camera_fit("m1")
    assert fit is not None
    err = np.abs(fit.params - truth)
    seen = np.ones(n, bool)
    seen[gap.start : gap.stop] = False
    assert err[seen, :3].max() < math.radians(0.15) and err[seen, 3].max() < 0.01
    assert err[~seen, :3].max() < math.radians(0.6)  # carried through the gap by the movement
    assert fit.confidence[gap.start + 75] < 0.5 and fit.flagged[gap.start + 75]
    assert not fit.flagged[seen].any()
    spot = np.array([[PITCH.length / 2, PITCH.width / 2]])
    uv, _ = g.project(np.array([[*spot[0], 0.0]]), truth[30], TRUE)
    back, _ = fit.to_pitch(30, uv)
    assert np.abs(back - spot).max() < 0.1
    assert info["summary"]["status_share"]["carried"] > 0.6  # 2 of 3 frames, plus the gap


def test_labels_are_scored_in_pixels_and_meters() -> None:
    from saha_ml.pitch.fit_eval import floor_errors, label_errors

    p = _camera(np.array([200.0]))[0]
    uv, inside = _seen(p)
    labels = {
        NAMES[k]: KeypointLabel(float(uv[k, 0]), float(uv[k, 1]), False)
        for k in np.flatnonzero(inside)
    }
    names, px, meters = label_errors(labels, p, TRUE, SEEN)
    assert len(names) == inside.sum() and px.max() < 1e-6 and meters.max() < 1e-6
    off = p + np.array([math.radians(0.3), 0, 0, 0])  # a camera turned 0.3 degrees too far
    _, px, meters = label_errors(labels, off, TRUE, SEEN)
    assert 3 < np.median(px) < 15 and np.median(meters) > 0.03
    fpx, fm = floor_errors(labels, off, TRUE, SEEN, loss_px=4)
    assert np.nanmax(fpx) < 0.01 and np.nanmax(fm) < 0.01  # refitted to the others: exact again


def test_a_remount_needs_two_windows_that_agree() -> None:
    a, b = np.array([28.3, -0.7, 2.8]), np.array([28.4, -1.7, 2.9])

    def windows(*spots: np.ndarray) -> list[tuple[int, np.ndarray]]:
        return [(i * 100, s) for i, s in enumerate(spots)]

    assert cf.remounts(windows(a, a, b, b, b), 0.6) == [200]  # halftime: the phone moved
    assert cf.remounts(windows(b, a, a, a), 0.6) == []  # a bad first window
    assert cf.remounts(windows(a, a, a, b), 0.6) == []  # a bad last window
    assert cf.remounts(windows(a, a, b, a, a), 0.6) == []  # a bad window in between
    far = b + np.array([0, 2, 0])
    assert cf.remounts(windows(a, a, b, far), 0.6) == []  # two bad windows apart
