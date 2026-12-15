from __future__ import annotations

import pytest
from pydantic import ValidationError

from saha_ml.config import PitchConfig, eval_expr, load_pitch, load_rules, load_yaml
from saha_ml.paths import config_dir


def _pitch_data() -> dict:
    return load_yaml(config_dir() / "pitch" / "home_arena.yaml")


def test_home_pitch_loads_as_estimates() -> None:
    pitch = load_pitch()
    assert pitch.measured is False
    # about 130 x 60 ft, the venue's figures
    assert (pitch.length_m, pitch.width_m) == pytest.approx((130 * 0.3048, 60 * 0.3048), abs=0.05)
    assert pitch.dimensions.length_m.source == "reported"
    coords = pitch.keypoint_coords()
    assert coords["center_spot"] == (pitch.length_m / 2, pitch.width_m / 2)
    goal = pitch.dimensions.goal_width_m.value
    assert coords["post_r_far"][1] - coords["post_r_near"][1] == pytest.approx(goal)


def test_geometry_is_the_published_subset() -> None:
    pitch = load_pitch()
    geo = pitch.geometry()
    assert (geo.length_m, geo.width_m, geo.measured) == (pitch.length_m, pitch.width_m, False)
    assert geo.penalty_area is not None


def test_measured_flag_must_match_every_dimension() -> None:
    data = _pitch_data()
    data["measured"] = True  # but the dimensions are still estimates
    with pytest.raises(ValidationError, match="measured"):
        PitchConfig.model_validate(data)


def test_estimate_outside_its_range_is_rejected() -> None:
    data = _pitch_data()
    data["dimensions"]["goal_width_m"]["value"] = 9.0
    with pytest.raises(ValidationError, match="plausible range"):
        PitchConfig.model_validate(data)


def test_keypoint_off_the_pitch_is_rejected() -> None:
    data = _pitch_data()
    data["keypoints"].append({"name": "beyond", "x": "length_m + 1", "y": "0"})
    with pytest.raises(ValidationError, match="off the pitch"):
        PitchConfig.model_validate(data)


def test_expressions_allow_arithmetic_only() -> None:
    names = {"length_m": 50.0, "width_m": 29.0}
    assert eval_expr("length_m / 2 - (width_m - 9) / 4", names) == 20.0
    assert eval_expr(-3, names) == -3.0
    for bad in ("__import__('os')", "length_m ** 2", "goal_m", "open('x')", "1 if 1 else 2", "("):
        with pytest.raises(ValueError):
            eval_expr(bad, names)


def test_rules() -> None:
    rules = load_rules()
    assert rules.players_per_team == 6
    assert rules.rate_basis_min == 44
    assert rules.offside is False
    assert rules.restarts.kick_in and not rules.restarts.throw_in
    assert rules.ball_off_wall_in_play is True  # confirmed 2026-12-13
    assert rules.restarts.corner is True
    assert rules.rolling_substitutions is True
    assert rules.max_players_on_pitch == 7  # 6, plus one when 3 goals behind
    assert rules.penalty_shootout is True and rules.knockout_extra_time is False
