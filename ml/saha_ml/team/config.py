"""Settings of the teams stage (configs/teams.yaml)."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class Region(ConfigModel):
    """A part of a person's box, as shares of its width (x) and height (y) from the top left."""

    x0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)


class TurfHsv(ConfigModel):
    """Turf pixels, in OpenCV's HSV (hue 0-180)."""

    hue: tuple[int, int]
    min_saturation: int = Field(ge=0, le=255)
    min_value: int = Field(ge=0, le=255)


class TeamsConfig(ConfigModel):
    every_n_frames: int = Field(ge=1)
    max_overlap: float = Field(ge=0, le=1)
    min_height_to_width: float = Field(ge=0)
    shirt: Region
    shorts: Region
    turf: TurfHsv
    min_pixels: int = Field(ge=1)
    sample_pixels: int = Field(ge=1)
    palette_colours: int = Field(ge=2)
    min_boxes: int = Field(ge=1)
    kit_groups: int = Field(ge=2)
    shorts_weight: float = Field(ge=0)
    cut_window: int = Field(ge=1)
    cut_min_samples: int = Field(ge=1)
    cut_min_llr: float = Field(ge=0)
    role_cut_window_s: float = Field(gt=0)
    role_cut_min_s: float = Field(gt=0)
    team_min_delta_e: float = Field(gt=0)
    referee_max_at_once: float = Field(ge=1)
    referee_min_votes: float = Field(ge=0, le=1)
    referee_max_speed_mps: float = Field(gt=0)
    referee_min_delta_e: float = Field(gt=0)
    referee_max_from_halfway_m: float = Field(gt=0)
    gk_min_votes: float = Field(ge=0, le=1)
    gk_max_from_goal_m: float = Field(gt=0)
    side_window_s: float = Field(gt=0)
    side_min_boxes: int = Field(ge=1)
    halftime_search: tuple[float, float]
    # our usual shirts (CIELAB), for a match the captain hasn't said which team is ours
    our_usual_shirts_cielab: list[tuple[float, float, float]] = Field(default_factory=list)


def load_teams_config() -> TeamsConfig:
    return load_config("teams", TeamsConfig)
