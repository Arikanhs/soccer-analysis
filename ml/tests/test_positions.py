"""The positions stage (Phase M3): people and the ball placed on the pitch, and who is on the turf,
on a synthetic camera looking along the near boards to the right."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saha_ml.pitch import geometry as g
from saha_ml.pitch import positions as ps
from saha_ml.pitch.fit import CameraFit

SIZE = (1920, 1080)
M = g.Mounting((28.2, -0.8, 3.2), 0.03, -0.02, SIZE, 0.9)  # the near boards hide 0.9 m
P = np.array([0.9, 0.30, 0.01, np.log(1100)])  # turned to the right, looking down a little
N = 40  # frames with a camera; frame N has none
FIT = CameraFit(
    [M],
    np.r_[np.zeros(N, int), -1],
    np.tile(P, (N + 1, 1)),
    np.r_[np.ones(N), 0.0],
    np.r_[np.zeros(N, bool), True],
)
CFG = ps.PositionsConfig(
    edge_px=3,
    margin_m=1.0,
    near_band_m=0.3,
    head_height_m=1.75,
    head_inside_m=0.3,
    min_on_turf_s=0.5,  # 15 frames at 30 fps
    min_on_turf_share=0.5,
    ball_height_m=0.11,
    ball_margin_m=0.5,
    ball_max_speed_mps=35,
    ball_air_merge_s=0.3,
    ball_bridge_max_s=4.0,
    ball_min_median_conf=0.5,
    ball_smooth_px=1.0,
    ball_smooth_velocity_mps=20.0,
    smooth_box_px=1.0,
    smooth_min_m=0.05,
    smooth_head_share=0.1,
    smooth_velocity_mps=2.0,
    smooth_outlier_sigma=3.0,
    smooth_iterations=3,
    smooth_hidden_m=2.0,
    split_speed_mps=10.0,
    split_min_m=3.0,
    split_window_s=0.5,
    coverage_cell_m=1.0,
    coverage_every_n_frames=1,
)
PITCH = g.load_pitch_geometry()


def _pixel(x: float, y: float, z: float) -> np.ndarray:
    uv, front = g.project(np.array([[x, y, z]]), P, M)
    assert front[0] and 0 < uv[0, 0] < SIZE[0] and 0 < uv[0, 1] < SIZE[1]
    return uv[0]


def _row_where(u: float, y: float) -> float:
    """The image row in column u whose ray meets the turf y m from the near boards."""
    lo, hi = 0.0, 2.0 * SIZE[1]
    for _ in range(60):
        mid = (lo + hi) / 2
        ground, hit = g.to_pitch(np.array([[u, mid]]), P, M)
        if hit[0] and ground[0, 1] < y:
            hi = mid  # lower in the picture is nearer the camera
        else:
            lo = mid
    return (lo + hi) / 2


def _box(u: float, top: float, bottom: float) -> list[float]:
    return [u - 25, top, u + 25, bottom]


def _people() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, list[float]]] = []
    feet = _pixel(36, 12, 0)
    player = _box(feet[0], _pixel(36, 12, 1.75)[1], feet[1])
    for f in range(N - 1):
        rows.append((f, 1, player))
    # the player's feet hidden behind someone: the box ends where the turf is past the far boards
    rows.append((N - 1, 1, _box(feet[0], player[1], _row_where(feet[0], PITCH.width + 2))))
    # outside the near boards, on the camera's side: the feet show, by the boards
    u, v = _pixel(40, -0.4, 1.75)
    rows += [(f, 2, _box(u, v, _pixel(40, -0.4, 0)[1])) for f in range(N)]
    # a player standing at the near boards: the boards hide the feet, so they seem to be at the
    # hidden strip's edge; the head is over the turf
    u, v = _pixel(42, 0.7, 1.75)
    rows += [(f, 3, _box(u, v, _row_where(u, 0.95))) for f in range(N)]
    # a player by the camera, the feet out of frame
    u, v = _pixel(31, 1.4, 1.75)
    rows += [(f, 4, _box(u, v, SIZE[1])) for f in range(N)]
    # in the stands past the far boards
    u, v = _pixel(36, 27, 0)
    rows += [(f, 5, _box(u, _pixel(36, 27, 1.75)[1], v)) for f in range(N)]
    # a player seen for a moment, too short to judge the track
    u, v = _pixel(33, 8, 0)
    rows += [(f, 6, _box(u, _pixel(33, 8, 1.75)[1], v)) for f in range(5)]
    # a frame without a camera
    rows.append((N, 1, player))
    frame = np.array([r[0] for r in rows])
    track = np.array([r[1] for r in rows])
    boxes = np.array([r[2] for r in rows], float)
    return frame, track, boxes


def test_people_are_placed_by_the_feet_or_the_head_and_kept_on_the_turf() -> None:
    frame, track, boxes = _people()
    xy, status, kept = ps.place_people(frame, boxes, track, FIT, SIZE[1], 30.0, CFG, PITCH)
    names = np.array(ps.STATUSES)[status]

    def of(t: int) -> np.ndarray:
        return (track == t) & (frame < N)

    assert (names[of(1)][:-1] == "on_turf").all() and kept[of(1)].all()
    assert np.allclose(xy[of(1)][:-1], [36, 12], atol=1e-6)
    assert names[of(1)][-1] == "outside"  # kept: the track is a player's
    assert (names[of(2)] == "near_boards").all() and not kept[of(2)].any()
    assert np.allclose(xy[of(2)], [40, -0.4], atol=1e-6)  # by the head
    assert (names[of(3)] == "near_boards").all() and kept[of(3)].all()
    assert np.allclose(xy[of(3)], [42, 0.7], atol=1e-6)
    assert (names[of(4)] == "cut").all() and kept[of(4)].all()
    assert np.allclose(xy[of(4)], [31, 1.4], atol=1e-6)
    assert (names[of(5)] == "outside").all() and not kept[of(5)].any()
    assert (names[of(6)] == "on_turf").all() and kept[of(6)].all()
    last = frame == N
    assert names[last][0] == "no_camera" and not kept[last].any() and np.isnan(xy[last]).all()


def test_the_stage_writes_people_and_the_ball(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    video = SimpleNamespace(width=SIZE[0], height=SIZE[1], fps_value=30.0, n_frames=N + 1)
    monkeypatch.setattr(
        "saha_ml.ingest.pipeline.load_ingested", lambda _: SimpleNamespace(video=video)
    )
    monkeypatch.setattr("saha_ml.pitch.fit.load_camera_fit", lambda _: FIT)
    match = tmp_path / "data" / "matches" / "m1"
    (match / "camera_fit").mkdir(parents=True)
    (match / "camera_fit" / "camera_fit.json").write_text(json.dumps({"created_at": "now"}))
    (match / "track").mkdir()
    frame, track, boxes = _people()
    pq.write_table(
        pa.table(
            {
                "frame": pa.array(frame, pa.int32()),
                "track_id": pa.array(track, pa.int32()),
                "role": pa.array(["player"] * len(frame)),
                **{
                    c: pa.array(boxes[:, i], pa.float32())
                    for i, c in enumerate(("x1", "y1", "x2", "y2"))
                },
            }
        ),
        match / "track" / "tracks.parquet",
    )
    ball = _pixel(38, 9, 0.11)
    pq.write_table(
        pa.table(
            {
                "frame": pa.array([0, 1, 2, 3], pa.int32()),
                "img_x": pa.array([float(ball[0]), None, *[float(ball[0])] * 2], pa.float32()),
                "img_y": pa.array([float(ball[1]), None, *[float(ball[1])] * 2], pa.float32()),
                "conf": pa.array([0.9, None, 0.8, None], pa.float32()),
                "interpolated": pa.array([False, False, False, True]),
            }
        ),
        match / "track" / "ball.parquet",
    )
    folder = ps.run_positions("m1", config=CFG, log=lambda _: None)
    people = ps.load_people("m1").to_pydict()
    assert len(people["frame"]) == len(frame)
    assert sum(people["kept"]) == int((np.isin(track, [1, 3, 4, 6]) & (frame < N)).sum())
    assert people["camera_flagged"][-1] and not people["camera_flagged"][0]
    b = pq.read_table(folder / ps.BALL).to_pydict()
    assert b["frame"] == [0, 1, 2, 3] and b["interpolated"] == [False, False, False, True]
    assert b["seen"] == [True, False, True, True] and not any(b["in_air"] + b["weak"])
    # the lost frame is shown on the line between its neighbours
    assert np.allclose(np.column_stack([b["x_m"], b["y_m"]]), [38, 9], atol=0.01)
    assert np.isnan(b["raw_x_m"][1])
    info = json.loads((folder / ps.INFO).read_text())
    assert info["status"]["near_boards"] == 2 * N and info["status"]["no_camera"] == 1
    assert info["ball_placed"] == 3 and info["ball_seen"] == 3 and info["ball_detected"] == 3
    assert info["ball_shown"] == 4 and info["ball_shown_lost"] == 1
    seen = info["visibility"]
    # players 1, 3, 4 and 6 (the first 5 frames) of 12 on the pitch, at the 40 frames with a camera
    assert seen["player_visibility"] == pytest.approx((3 * N + 5) / (12 * N))
    assert seen["frames_flagged_share"] == 0 and seen["frames"] == N
    assert 0 < seen["pitch_in_picture"] < 1 and seen["zones"]["right third, near half"] > 0
    assert seen["zones"]["left third, far half"] == 0  # the camera looks right
    assert (folder / ps.COVERAGE).exists()


def test_the_minimap_draws_what_the_camera_sees() -> None:
    import cv2

    from saha_ml.render.minimap import MARGIN_M, Minimap, _footprint

    mini = Minimap(PITCH, 1280)
    assert mini.px((-MARGIN_M, PITCH.width + MARGIN_M)) == (0, 24)  # top left, under the caption
    assert mini.px((PITCH.length, 0))[1] > mini.px((PITCH.length, PITCH.width))[1]  # near: low
    seen = _footprint(P, M, SIZE)
    middle, hit = g.to_pitch(np.array([[SIZE[0] / 2, SIZE[1] / 2]]), P, M)
    assert hit[0]
    polygon = seen.astype(np.float32).reshape(-1, 1, 2)
    assert cv2.pointPolygonTest(polygon, tuple(map(float, middle[0])), False) > 0
    assert cv2.pointPolygonTest(polygon, (5.0, 20.0), False) < 0  # the far left: behind it


def test_tracks_are_smoothed_and_a_jump_is_ignored() -> None:
    rng = np.random.default_rng(1)
    n = 90  # 3 s at 30 fps, walking at 2 m/s along the pitch
    frame = np.r_[np.arange(n), np.arange(n)]
    track = np.r_[np.full(n, 1), np.full(n, 2)]
    truth = np.column_stack([10 + 2 * np.arange(n) / 30, np.full(n, 12.0)])
    xy = np.r_[truth, truth + np.array([0, 5])] + rng.normal(0, 0.15, (2 * n, 2))
    xy[40] += [0, 3]  # a foot hidden for a frame: 3 m off
    xy[n + 10] = np.nan  # not placed
    sigma = np.full(2 * n, 0.15)
    smooth, speed = ps.smooth_tracks(track, frame, xy, sigma, 30.0, CFG)
    err = np.hypot(*(smooth[:n] - truth).T)
    assert err.max() < 0.15 and err[40] < 0.1  # the jump is ignored
    assert np.abs(speed[5 : n - 5] - 2).max() < 0.5
    assert np.isnan(smooth[n + 10]).all() and np.isfinite(smooth[n + 11]).all()
    assert np.abs(smooth[n:, 1][np.isfinite(smooth[n:, 1])] - 17).max() < 0.15  # tracks apart


def test_a_ball_in_the_air_is_shown_between_where_it_left_and_landed() -> None:
    fps = 30.0
    frame = np.arange(120)
    xy = np.column_stack([10 + 5 * frame / fps, np.full(120, 8.0)])  # rolling at 5 m/s
    up = slice(40, 70)  # a cross: placed as if on the turf, it flies past the far boards
    xy[up, 1] = 8 + np.linspace(0, 40, 30)
    xy[55] = np.nan  # over the horizon
    air, shown = ps.ball_in_air(frame, xy, fps, CFG, PITCH)
    assert air[up].all() and not air[:39].any() and not air[71:].any()
    assert np.allclose(shown[~air], xy[~air])
    a, b = np.flatnonzero(air)[[0, -1]] + [-1, 1]
    w = (frame[up] - a) / (b - a)
    assert np.allclose(shown[up], (1 - w)[:, None] * xy[a] + w[:, None] * xy[b])


def test_a_lost_ball_is_bridged_only_over_a_short_stretch() -> None:
    fps = 30.0
    frame = np.arange(600)
    xy = np.column_stack([10 + 2 * frame / fps, np.full(600, 8.0)])  # rolling at 2 m/s
    xy[40:100] = np.nan  # lost for 2 s: bridged
    xy[200:400] = np.nan  # lost for 6.7 s: too long to guess
    air, shown = ps.ball_in_air(frame, xy, fps, CFG, PITCH)
    assert air[40:100].all() and air[200:400].all() and not air[:40].any()
    assert np.allclose(
        shown[40:100], np.column_stack([10 + 2 * frame[40:100] / fps, np.full(60, 8)])
    )
    assert np.isnan(shown[200:400]).all() and np.allclose(shown[400:], xy[400:])


def test_the_corners_are_rounded() -> None:
    L, W, r = PITCH.length, PITCH.width, PITCH.corner_radius
    assert r > 0
    assert PITCH.past_boards(0, W) == pytest.approx(r * (np.sqrt(2) - 1))
    assert PITCH.past_boards(L / 2, W + 1) == pytest.approx(1)
    assert PITCH.past_boards(L / 2, W / 2) == pytest.approx(-W / 2)
    assert np.abs(PITCH.past_boards(*PITCH.boards().T)).max() < 0.005  # chords of the arcs
    # in the far right corner: inside the curve, and behind it (though inside the rectangle)
    spots = np.array([(L - 3, W - 3), (L - 1, W - 1)])
    assert PITCH.past_boards(*spots[1]) > CFG.margin_m
    boxes = np.array(
        [_box(_pixel(x, y, 0)[0], _pixel(x, y, 1.75)[1], _pixel(x, y, 0)[1]) for x, y in spots]
    )
    _, status, _ = ps.box_status(np.zeros(2, int), boxes, FIT, SIZE[1], CFG, PITCH)
    assert list(np.array(ps.STATUSES)[status]) == ["on_turf", "outside"]
    air, _ = ps.ball_in_air(np.array([0, 30]), spots, 30.0, CFG, PITCH)
    assert list(air) == [False, True]


def test_only_a_confident_stretch_of_ball_sightings_is_trusted() -> None:
    seen = np.zeros(14, bool)
    seen[[0, 1, 2, 3, 4, 7, 8, 9, 12]] = True
    interpolated = np.zeros(14, bool)
    interpolated[[2, 12]] = True
    conf = np.full(14, np.nan)
    conf[[0, 1, 3, 4]] = [0.9, 0.8, 0.4, 0.95]  # the match ball, one weak frame among them
    conf[[7, 8, 9]] = [0.3, 0.6, 0.35]  # a painted spot: weak on the whole
    trusted = ps.trusted_ball(interpolated, conf, seen, CFG)
    assert trusted[:5].all() and not trusted[7:10].any()
    assert not trusted[12]  # filled in by the tracker, never detected
    assert not trusted[[5, 6, 10, 11, 13]].any()


def test_the_ball_on_the_turf_is_smoothed_and_a_weak_sighting_is_bridged() -> None:
    rng = np.random.default_rng(3)
    frames = np.arange(N)
    xs = 32 + 6 * frames / 30  # rolling at 6 m/s along y = 9
    pix = np.array([_pixel(x, 9, 0.11) for x in xs]) + rng.normal(0, 1.5, (N, 2))
    conf = np.full(N, 0.9)
    conf[20:24] = 0.3  # a stretch of weak sightings (a shoe), apart from the rest
    pix[[19, 24]] = np.nan
    conf[[19, 24]] = np.nan
    ball = ps.place_ball(frames, pix, np.zeros(N, bool), conf, FIT, 30.0, CFG, PITCH)
    assert not ball["seen"][19:25].any() and ball["seen"][:19].all() and ball["seen"][25:].all()
    truth = np.column_stack([xs, np.full(N, 9.0)])
    raw_err = np.hypot(*(ball["raw"] - truth)[ball["seen"]].T).mean()
    err = np.hypot(*(ball["shown"] - truth).T)
    assert err[ball["seen"]].mean() < raw_err

    def wiggle(xy: np.ndarray) -> float:  # off the line between its neighbours, on average
        return float(np.hypot(*(xy[1:-1] - (xy[2:] + xy[:-2]) / 2).T).mean())

    assert wiggle(ball["shown"][:19]) < wiggle(ball["raw"][:19]) / 2
    assert err[19:25].max() < 0.3  # bridged on the line between the trusted ends


def test_a_track_is_cut_where_the_tracker_swapped_two_people() -> None:
    fps, n = 30.0, 90
    frame = np.r_[np.arange(n), np.arange(n)]
    track = np.r_[np.full(n, 1), np.full(n, 2)]
    # track 1 swaps from someone at x = 30 to someone at x = 38 at frame 45: dot and head jump
    feet = np.column_stack([np.where(np.arange(n) < 45, 30.0, 38.0), np.full(n, 10.0)])
    head = feet + np.array([0.5, 0.3])
    # track 2: one person whose feet hide behind someone for a second, placed 5 m too far
    feet2 = np.column_stack([np.full(n, 20.0), np.full(n, 8.0)])
    feet2[40:70, 1] += 5
    head2 = np.column_stack([np.full(n, 20.2), np.full(n, 8.1)])
    xy = np.r_[feet, feet2]
    sigma = np.full(2 * n, 0.2)
    smooth, speed = ps.smooth_tracks(track, frame, xy, sigma, fps, CFG)
    piece = ps.split_tracks(track, frame, smooth, speed, np.r_[head, head2], fps, CFG)
    assert speed[track == 2].max() > CFG.split_speed_mps  # its dot moves impossibly fast too
    assert not piece[track == 2].any()  # but its head stays: not cut
    one = piece[track == 1]
    assert (one[:40] == 0).all() and (one[50:] == 1).all()


def test_feet_maybe_hidden_behind_someone_nearer_count_less() -> None:
    # in pixels: a far player whose feet fall inside a nearer player's box, and one apart
    frame = np.array([0, 0, 0, 1])
    boxes = np.array(
        [[100, 100, 150, 220], [110, 150, 170, 330], [400, 100, 450, 220], [100, 100, 150, 220]],
        float,
    )
    assert ps.feet_hidden(frame, boxes).tolist() == [True, False, False, False]
    # placed by the feet, a flagged position is smooth_hidden_m more uncertain
    feet = _pixel(36, 12, 0)
    box = np.array([_box(feet[0], _pixel(36, 12, 1.75)[1], feet[1])] * 2)
    status = np.full(2, ps.STATUSES.index("on_turf"))
    xy = np.array([[36.0, 12.0]] * 2)
    sigma = ps.place_sigma(np.array([0, 1]), box, status, xy, FIT, CFG, np.array([True, False]))
    assert sigma[1] < 0.5 and sigma[0] >= CFG.smooth_hidden_m


def test_a_ball_in_the_air_that_cant_be_placed_gets_its_line_of_sight() -> None:
    z = CFG.ball_height_m
    # balls 3 m and 0.5 m up over (36, 12), and one on the turf at (33, 8), not asked for
    pix = np.array([_pixel(36, 12, 3.0), _pixel(36, 12, 0.5), _pixel(33, 8, z)])
    line = ps.sight_lines(np.arange(3), pix, np.array([True, True, False]), FIT, CFG, PITCH)
    assert np.isnan(line[2]).all()
    ground, hit = g.to_pitch(pix[:2, None], P, M, z=z)
    for i in range(2):
        a, b = line[i, :2], line[i, 2:]
        # the ball is on it, seen from above, and it runs over the pitch only
        t = np.clip(np.dot([36, 12] - a, b - a) / np.dot(b - a, b - a), 0, 1)
        assert np.hypot(*(a + t * (b - a) - [36, 12])) < 0.1
        assert PITCH.past_boards(*a) <= 0.05 and PITCH.past_boards(*b) <= 0.05
        # it ends where the line of sight meets the turf, or at the boards if that's past them
        on_turf = hit[i, 0] and PITCH.past_boards(*ground[i, 0]) <= 0
        assert on_turf == (i == 1)
        if on_turf:
            assert np.allclose(b, ground[i, 0], atol=0.1)
        else:
            assert abs(PITCH.past_boards(*b)) < 0.06
