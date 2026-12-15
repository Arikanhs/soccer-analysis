"""Foot moments: a ball model's dot on someone's feet while the detector saw the ball elsewhere."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saha_ml.ball import feet
from saha_ml.ball.config import load_ball_config
from saha_ml.detect.base import Box, Detection

CFG = load_ball_config().clips  # feet: bottom quarter of the box, 10 px margin; ball 0.5, 100 px


def _person(x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(Box(x1, y1, x2, y2), "player", 0.9)


def _ball(x: float, y: float, score: float = 0.9) -> Detection:
    return Detection(Box(x - 8, y - 8, x + 8, y + 8), "ball", score)


def test_feet_are_the_bottom_of_a_persons_box() -> None:
    box = Box(100, 200, 140, 400)  # 200 px tall: feet from y 350 down to 410
    assert feet.on_feet(120, 390, box, CFG)
    assert feet.on_feet(92, 405, box, CFG)  # within the margin
    assert not feet.on_feet(120, 300, box, CFG)  # the knees
    assert not feet.on_feet(120, 420, box, CFG)
    assert not feet.on_feet(80, 390, box, CFG)


def test_a_dot_on_feet_counts_only_with_the_detectors_ball_far_and_sure() -> None:
    person = _person(100, 200, 140, 400)
    dots = {f: [(120.0, 390.0, 0.8), (600.0, 500.0, 0.4)] for f in range(5)}
    by_frame = {
        0: [person, _ball(600, 500)],  # counts: the detector's ball is elsewhere
        1: [
            person,
            _ball(150, 395),
        ],  # the detector's ball is right there: maybe the model is right
        2: [person, _ball(600, 500, 0.3)],  # the detector isn't sure
        3: [person],  # no detector ball
        4: [_ball(600, 500)],  # nobody's feet there
    }
    found = feet.foot_frames(dots, by_frame, CFG)
    assert [m["frame"] for m in found] == [0]
    assert found[0]["dot"] == [120.0, 390.0, 0.8]
    assert found[0]["detector_ball"] == [600.0, 500.0, 0.9]


def test_foot_moments_gather_every_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    assert feet.foot_moments("m1") == []
    folder = feet.feet_dir("m1")
    folder.mkdir(parents=True)
    for name, frames in (("a.json", [30, 10]), ("b.json", [10, 50])):
        (folder / name).write_text(json.dumps({"moments": [{"frame": f} for f in frames]}))
    assert feet.foot_moments("m1") == [10, 30, 50]
