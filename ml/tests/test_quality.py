"""The coverage pass on synthetic frames: no match video needed."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from saha_ml.quality.measure import FrameMeasures, histogram_change, measure_frame
from saha_ml.quality.segments import (
    Sample,
    classify,
    coverage_summary,
    majority_filter,
    merge_short,
    segments,
)
from saha_ml.quality.settings import load_quality_config
from saha_ml.schemas.match import SegmentStatus as S

CFG = load_quality_config()
TURF_BGR = (60, 140, 50)  # a typical artificial-turf green


def pitch_frame(players: int = 4, seed: int = 0) -> np.ndarray:
    """A 640x360 frame: textured turf with a white line and `players` dark figures."""
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), TURF_BGR, np.uint8)
    noise = rng.integers(-12, 12, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (320, 0), (320, 359), (235, 235, 235), 2)  # halfway line: not a player
    for i in range(players):
        x, y = 60 + i * 130, 120 + (i % 2) * 90
        cv2.rectangle(img, (x, y), (x + 14, y + 36), (30, 30, 160), -1)
    return img


def test_measures_on_a_pitch_frame() -> None:
    measures, _ = measure_frame(pitch_frame(players=4), CFG.turf, CFG.players)
    assert measures.turf_fraction > 0.9
    assert measures.player_blobs == 4  # the white line is not counted
    assert measures.mean_value > 100


def test_off_pitch_and_dark_frames() -> None:
    stands = np.full((360, 640, 3), (120, 110, 100), np.uint8)
    m, _ = measure_frame(stands, CFG.turf, CFG.players)
    assert m.turf_fraction < CFG.off_pitch.max_turf_fraction
    black = np.zeros((360, 640, 3), np.uint8)
    m, _ = measure_frame(black, CFG.turf, CFG.players)
    assert m.mean_value <= CFG.dark.max_mean_value


def test_blur_lowers_sharpness() -> None:
    sharp = pitch_frame()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    a, _ = measure_frame(sharp, CFG.turf, CFG.players)
    b, _ = measure_frame(blurred, CFG.turf, CFG.players)
    assert b.sharpness < 0.35 * a.sharpness


def test_histogram_change_flags_a_scene_change() -> None:
    _, h1 = measure_frame(pitch_frame(seed=1), CFG.turf, CFG.players)
    _, h2 = measure_frame(pitch_frame(seed=2), CFG.turf, CFG.players)
    _, h3 = measure_frame(np.full((360, 640, 3), (120, 110, 100), np.uint8), CFG.turf, CFG.players)
    assert histogram_change(None, h1) == 0.0
    assert histogram_change(h1, h2) < CFG.cut.min_histogram_change
    assert histogram_change(h1, h3) >= CFG.cut.min_histogram_change


def _sample(i: int, *, turf=0.8, sharp=100.0, value=120.0, blobs=5, change=0.0) -> Sample:
    return Sample(i * 6, i / 5, FrameMeasures(turf, sharp, value, blobs), change)


def test_classify_applies_rules_in_order() -> None:
    samples = [
        _sample(0),
        _sample(1, value=5),  # dark
        _sample(2, turf=0.02),  # off pitch
        _sample(3, sharp=10),  # blurry (median sharpness is 100)
        _sample(4, blobs=0),  # an empty pitch is not "ball lost" without a ball detector
        _sample(5),
        _sample(6),
    ]
    assert classify(samples, CFG) == [
        S.GOOD,
        S.REPLAY_OR_CUT,
        S.OFF_PITCH,
        S.BLURRY,
        S.GOOD,
        S.GOOD,
        S.GOOD,
    ]


def test_a_cut_marks_its_neighbourhood() -> None:
    samples = [_sample(i, change=1.0 if i == 10 else 0.0) for i in range(21)]
    statuses = classify(samples, CFG)
    marked = [i for i, s in enumerate(statuses) if s is S.REPLAY_OR_CUT]
    window = round(CFG.cut.window_s * 5)
    assert marked == list(range(10 - window, 10 + window + 1))


def test_smoothing_removes_flicker_and_short_runs() -> None:
    raw = [S.GOOD] * 10 + [S.BLURRY] + [S.GOOD] * 10 + [S.OFF_PITCH] * 3 + [S.GOOD] * 10
    filtered = majority_filter(raw, 5)
    assert S.BLURRY not in filtered
    merged = merge_short(filtered, 5)
    assert set(merged) == {S.GOOD}
    long_enough = merge_short([S.GOOD] * 10 + [S.OFF_PITCH] * 6 + [S.GOOD] * 10, 5)
    assert long_enough.count(S.OFF_PITCH) == 6


def test_segments_cover_the_whole_video() -> None:
    samples = [_sample(i) for i in range(50)]
    raw = [S.GOOD] * 20 + [S.OFF_PITCH] * 15 + [S.GOOD] * 15
    smoothed = list(raw)
    smoothed[20] = S.GOOD  # one disagreement inside the first segment
    rows = segments(samples, raw, smoothed, duration_s=10.0)
    assert [r.status for r in rows] == [S.GOOD, S.OFF_PITCH, S.GOOD]
    assert rows[0].t_start == 0.0 and rows[-1].t_end == 10.0
    assert all(a.t_end == b.t_start for a, b in itertools.pairwise(rows))
    assert rows[0].confidence == pytest.approx(20 / 21, abs=1e-3)
    summary = coverage_summary(rows)
    assert summary["coverage_pct"] == pytest.approx(100 * (4.2 + 3.0) / 10, abs=0.1)
    assert summary["off_pitch_s"] == pytest.approx(2.8, abs=0.01)
