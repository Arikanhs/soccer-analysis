"""The ball step: stray detections dropped, short gaps filled, long ones marked, fast balls
followed, and rows in the contract's BallRow shape."""

from __future__ import annotations

from saha_ml.detect.base import Box, Detection
from saha_ml.schemas.internal import BallRow
from saha_ml.track import ball
from saha_ml.track.config import load_track_config
from saha_ml.track.detections import MatchDetections

STAGE = load_track_config().ball  # 30 fps: lost 15 frames, gaps filled up to 15 frames
FPS = 30.0


def _ball(x: float, y: float, score: float = 0.9) -> Detection:
    return Detection(Box(x - 8, y - 8, x + 8, y + 8), "ball", score)


def _rows(by_frame: dict[int, list[Detection]], n_frames: int) -> list[dict]:
    dets = MatchDetections(list(range(n_frames)), by_frame, every_n=1, fps=FPS)
    tracks = ball.link(ball.candidates(dets, STAGE), STAGE, FPS)
    chosen = ball.chain(tracks, STAGE)
    return ball.ball_rows(chosen.tracks, dets.frames, FPS, STAGE)


def test_a_stray_detection_is_dropped_and_the_ball_kept() -> None:
    by_frame = {f: [_ball(100 + 5 * f, 500)] for f in range(40)}
    by_frame[20].append(_ball(1700, 100, 0.95))  # a confident one-frame stray
    rows = _rows(by_frame, 40)
    assert all(r["img_x"] == 100 + 5 * r["frame"] for r in rows)
    for r in rows:
        BallRow.model_validate(r)


def test_short_gaps_are_filled_and_long_ones_marked() -> None:
    seen = [f for f in range(100) if not (10 <= f < 15 or 40 <= f < 80)]
    rows = _rows({f: [_ball(200 + 2 * f, 300)] for f in seen}, 100)
    by = {r["frame"]: r for r in rows}
    assert by[12]["interpolated"] and by[12]["img_x"] == 224 and by[12]["conf"] is None
    assert by[60]["in_gap"] and by[60]["img_x"] is None
    assert not by[0]["in_gap"] and by[0]["conf"] == 0.9
    counts = [sum(r[k] for r in rows) for k in ("interpolated", "in_gap")]
    assert counts == [5, 40]


def test_a_long_ball_stays_one_track() -> None:
    by_frame = {f: [_ball(100 + 120 * f, 400 + 10 * f, 0.6)] for f in range(14)}
    tracks = ball.link(
        ball.candidates(MatchDetections(list(range(14)), by_frame, 1, FPS), STAGE),
        STAGE,
        FPS,
    )
    assert len(tracks) == 1 and len(tracks[0].frames) == 14


def test_weak_candidates_continue_a_track_but_never_start_one() -> None:
    by_frame = {f: [_ball(300 + 3 * f, 300, 0.9 if f < 5 else 0.2)] for f in range(20)}
    by_frame.update({f: [_ball(1500, 900, 0.2)] for f in range(30, 40)})  # weak only
    rows = _rows(by_frame, 40)
    assert all(r["img_x"] is not None for r in rows[:20])
    assert all(r["in_gap"] for r in rows[30:])


def test_of_two_tracks_at_once_the_better_supported_wins() -> None:
    by_frame = {f: [_ball(400, 400 + f, 0.9), _ball(1500, 200, 0.4)] for f in range(30)}
    rows = _rows(by_frame, 30)
    assert {r["img_x"] for r in rows} == {400}


def test_two_boxes_on_one_ball_count_once() -> None:
    by_frame = {f: [_ball(500 + 4 * f, 500, 0.9), _ball(505 + 4 * f, 503, 0.6)] for f in range(30)}
    dets = MatchDetections(list(range(30)), by_frame, every_n=1, fps=FPS)
    tracks = ball.link(ball.candidates(dets, STAGE), STAGE, FPS)
    assert len(tracks) == 1


def test_the_path_takes_the_ball_over_a_steady_stray() -> None:
    # Evidence is the sum of scores: 60 x 0.4 = 24 for the steady object, 31 x 0.95 = 29.5 for
    # the ball, and they overlap in time. (A spare ball seen long and steadily could outweigh
    # the real one; in 2026-12-02 the long ball tracks all moved across the picture.)
    by_frame = {f: [_ball(1500, 200, 0.4)] for f in range(60)}
    for f in range(20, 51):
        by_frame[f].append(_ball(300 + 5 * f, 600, 0.95))
    rows = _rows(by_frame, 60)
    xs = [r["img_x"] for r in rows]
    assert xs[20:51] == [300 + 5 * f for f in range(20, 51)]
    assert all(x is None for x in xs[:20] + xs[51:])


def test_a_stray_between_sightings_does_not_spoil_the_track() -> None:
    # The case seen at 11:06 in 2026-12-02: the ball moving slowly, one frame with only a
    # stray 250 px away, then the ball again.
    by_frame = {f: [_ball(1400 + 3 * f, 410, 0.8)] for f in range(30) if f != 12}
    by_frame[12] = [_ball(1720, 428, 0.45)]
    rows = _rows(by_frame, 30)
    assert rows[12]["interpolated"] and abs(rows[12]["img_x"] - 1436) < 1
    assert all(r["img_x"] == 1400 + 3 * r["frame"] for r in rows if r["frame"] != 12)


def test_a_kick_starts_a_new_track_that_joins_the_path() -> None:
    by_frame = {f: [_ball(500, 500, 0.9)] for f in range(10)}  # at a player's feet
    by_frame.update({f: [_ball(500 + 110 * (f - 9), 500, 0.7)] for f in range(10, 18)})
    dets = MatchDetections(list(range(18)), by_frame, every_n=1, fps=FPS)
    tracks = ball.link(ball.candidates(dets, STAGE), STAGE, FPS)
    chosen = ball.chain(tracks, STAGE)
    assert len(chosen.tracks) == 2 and sum(len(t.frames) for t in chosen.tracks) == 18


def _dots(by_frame: dict[int, list[ball.Dot]], start: float = 0.5, keep: float = 0.3):
    return ball.ModelDots(by_frame, start_score=start, keep_score=keep, size_px=14.0)


def test_a_models_dots_fill_in_where_the_detector_misses() -> None:
    # The detector sees the ball at a player's feet, then loses it once it's kicked (blurred);
    # the ball model keeps finding it.
    dets = MatchDetections(
        list(range(30)), {f: [_ball(500, 500, 0.9)] for f in range(10)}, every_n=1, fps=FPS
    )
    model = _dots({f: [(500 + 60 * (f - 9), 500, 0.8)] for f in range(10, 30)})
    without = ball.chain(ball.link(ball.candidates(dets, STAGE), STAGE, FPS), STAGE)
    with_model = ball.chain(ball.link(ball.candidates(dets, STAGE, model), STAGE, FPS), STAGE)
    assert sum(len(t.frames) for t in without.tracks) == 10
    assert sum(len(t.frames) for t in with_model.tracks) == 30
    rows = ball.ball_rows(with_model.tracks, dets.frames, FPS, STAGE)
    assert rows[20]["img_x"] == 500 + 60 * 11 and rows[20]["conf"] == 0.8


def test_a_model_dot_on_a_detector_ball_counts_once() -> None:
    # A weak detector box (can't start a track alone) with a confident dot on it: one
    # candidate, at the box's centre, that may start a track, with the higher score.
    dets = MatchDetections([0], {0: [_ball(700, 300, 0.2)]}, every_n=1, fps=FPS)
    cands = ball.candidates(dets, STAGE, _dots({0: [(703, 302, 0.9)]}))
    assert cands == {0: [ball.Candidate(700, 300, 0.9, True)]}


def test_weak_model_dots_continue_a_track_but_never_start_one() -> None:
    dets = MatchDetections(list(range(40)), {}, every_n=1, fps=FPS)
    dots = {f: [(300 + 3 * f, 300, 0.9 if f < 5 else 0.4)] for f in range(20)}
    dots.update({f: [(1500, 900, 0.4)] for f in range(30, 40)})  # weak only
    tracks = ball.link(ball.candidates(dets, STAGE, _dots(dots)), STAGE, FPS)
    rows = ball.ball_rows(ball.chain(tracks, STAGE).tracks, dets.frames, FPS, STAGE)
    assert all(r["img_x"] is not None for r in rows[:20])
    assert all(r["in_gap"] for r in rows[30:])
    assert ball.candidates(dets, STAGE, _dots({0: [(10, 10, 0.29)]})) == {}  # under keep


def test_with_a_models_dots_gaps_are_filled_only_inside_one_track() -> None:
    # Two tracks with a 5-frame gap between them, slow enough to cross: the ball step fills
    # it, but with a ball model's dots (long tracks) a gap between two tracks stays a gap.
    by_frame = {f: [_ball(200 + 2 * f, 300)] for f in range(20)}
    by_frame.update({f: [_ball(800 + 2 * f, 300)] for f in range(25, 45)})
    by_frame.update(
        {f: [_ball(200 + 2 * f, 300)] for f in (50, 52, 53, 54)}
    )  # one track, a hole at 51
    dets = MatchDetections(list(range(55)), by_frame, every_n=1, fps=FPS)
    chosen = ball.chain(ball.link(ball.candidates(dets, STAGE), STAGE, FPS), STAGE).tracks
    across = {r["frame"]: r for r in ball.ball_rows(chosen, dets.frames, FPS, STAGE)}
    inside = {r["frame"]: r for r in ball.ball_rows(chosen, dets.frames, FPS, STAGE, True)}
    assert len(chosen) == 3
    assert across[22]["interpolated"] and inside[22]["in_gap"]
    assert across[51]["interpolated"] and inside[51]["interpolated"]


def test_a_track_running_on_past_a_kick_is_cut_where_the_next_one_starts() -> None:
    # the ball at a player's feet, then kicked away; a shoe keeps the old track going 4 frames
    by_frame = {f: [_ball(500, 500, 0.9)] for f in range(20)}
    by_frame.update({f: [_ball(560 + 60 * (f - 20), 500, 0.9)] for f in range(20, 40)})
    for f in range(20, 24):
        by_frame[f].append(_ball(505, 502, 0.2))
    dets = MatchDetections(list(range(40)), by_frame, every_n=1, fps=FPS)
    tracks = ball.link(ball.candidates(dets, STAGE), STAGE, FPS)
    assert len(tracks) == 2 and tracks[0].frames[-1] == 23 and tracks[1].frames[0] == 20
    chosen = ball.chain(tracks, STAGE)
    assert [(t.frames[0], t.frames[-1]) for t in chosen.tracks] == [(0, 19), (20, 39)]
    rows = ball.ball_rows(chosen.tracks, dets.frames, FPS, STAGE)
    assert [r["img_x"] for r in rows[18:22]] == [500, 500, 560, 620]
