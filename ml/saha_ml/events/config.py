"""Settings of the events stage (configs/events.yaml)."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class BallSettings(ConfigModel):
    velocity_half_window: int = Field(ge=1)
    change_half_window: int = Field(ge=1)
    min_change_mps: float = Field(gt=0)
    peak_half_window: int = Field(ge=1)


class TouchSettings(ConfigModel):
    reach_m: float = Field(gt=0)
    # More (min change m/s, reach m) pairs: a gentler change counts with the feet closer, a
    # sharper one with them further (placement errors grow with distance from the camera)
    tiers: list[tuple[float, float]] = Field(default_factory=list)
    ambiguous_m: float = Field(ge=0)
    merge_s: float = Field(ge=0)
    control_reach_m: float = Field(gt=0)
    control_s: float = Field(gt=0)


class StoppageSettings(ConfigModel):
    crowd_speed_mps: float = Field(gt=0)
    window_s: float = Field(gt=0)
    min_s: float = Field(ge=0)
    end_trim_s: float = Field(default=0.0, ge=0)  # play restarts before the crowd speeds up


class KeeperReleaseSettings(ConfigModel):
    # A keeper letting the ball go from the hands or the air, read in the picture (box heights
    # from the centre of the keeper's box): near, then away within `within_s` without coming back
    enabled: bool = False
    near_box_heights: float = Field(gt=0)
    away_box_heights: float = Field(gt=0)
    within_s: float = Field(gt=0)
    own_touch_s: float = Field(ge=0)  # not where the keeper has a touch this close
    other_touch_s: float = Field(ge=0)  # nor anyone else (a ball kicked past in front of them)
    max_lost_s: float = Field(ge=0)  # linked to the next touch with the ball lost this long


class BoardsSettings(ConfigModel):
    rebound_margin_m: float = Field(ge=0)


class ChainSettings(ConfigModel):
    max_link_s: float = Field(gt=0)
    max_lost_s: float = Field(ge=0)


class LongBallSettings(ConfigModel):
    """A long ball (longer than `min_s` from the kick to the next touch) is a pass only where its
    landing is seen in the picture: the ball seen (not filled in) in `seen_share` or more of the
    `landing_s` before that touch, and the toucher's box at least `edge_px` inside the picture."""

    enabled: bool = False
    min_s: float = Field(gt=0)
    landing_s: float = Field(gt=0)
    seen_share: float = Field(ge=0, le=1)
    edge_px: float = Field(ge=0)


class PassSettings(ConfigModel):
    min_travel_m: float = Field(ge=0)
    # The ball's mean speed from the kick to the next player's touch (straight line / time)
    min_speed_mps: float = Field(default=0.0, ge=0)
    # A long ball counts as a pass only where its landing is seen (None: every long ball counts)
    long_ball: LongBallSettings | None = None
    # The ball going from one team to the other counts as an intercepted pass; else it is a lost
    # ball (no pass): one camera can't tell a pass cut out from a dribble taken
    intercepted: bool = True
    out_margin_m: float = Field(ge=0)
    out_lost_s: float = Field(gt=0)


class ShotSettings(ConfigModel):
    min_speed_mps: float = Field(gt=0)
    max_distance_m: float = Field(gt=0)
    mouth_margin_m: float = Field(ge=0)
    after_s: float = Field(gt=0)
    block_s: float = Field(gt=0)
    goal_line_margin_m: float = Field(ge=0)


class PossessionSettings(ConfigModel):
    max_hold_s: float = Field(gt=0)


class HeatmapSettings(ConfigModel):
    cell_m: float = Field(gt=0)
    every_n_frames: int = Field(ge=1)


class ReviewSettings(ConfigModel):
    windows: int = Field(ge=1)
    window_s: float = Field(gt=0)
    edge_s: float = Field(ge=0)
    ranges_min: dict[str, tuple[float, float]] = Field(default_factory=dict)


class EvalSettings(ConfigModel):
    touch_tolerance_s: float = Field(gt=0)
    event_tolerance_s: float = Field(gt=0)


class NamesReview(ConfigModel):
    # `saha review names`: who played and our team's blank rows
    played_minutes: float = Field(ge=0)  # pre-ticked as played: named this long or more
    short_minutes: float = Field(ge=0)  # a player who played, named less: flagged
    min_row_minutes: float = Field(ge=0)  # a blank row shown: this much of it unnamed
    crops_per_row: int = Field(ge=1)
    candidates: int = Field(ge=1)  # most alike players offered per row


class NamesSettings(ConfigModel):
    # On a match whose identities the captain checked, their saved names and teams; else (and
    # with false) names as a new match gets them, from the other matches only
    checked: bool = False
    # Else, on a match with teaching answers (labels/teach.json), the captain's answers name the
    # pieces they answered, and blank rows whose answered pieces all say one player
    taught: bool = False
    # Where a taught name clashes (one name on two people more than clash_apart_m apart in a frame),
    # the less trusted piece loses it if that happens in clash_share or more of its boxes
    clash_apart_m: float = Field(default=2.0, gt=0)
    clash_share: float = Field(default=0.2, gt=0, le=1)
    review: NamesReview | None = None


class LearnSettings(ConfigModel):
    # `saha events learn` (Option A): passes and passers learned from the captain's labels
    train: list[str]  # development matches with checked minutes, never golden
    l2: float = Field(gt=0)  # the models' L2 penalty (standardized features)
    threshold: float = Field(gt=0, lt=1)  # a candidate is a pass at this probability or more
    reach_m: float = Field(gt=0)  # the kicker: players this close to the ball at a touch
    look_s: float = Field(gt=0)  # the kicker: how far before and after the touch to look


class EventsConfig(ConfigModel):
    ball: BallSettings
    touch: TouchSettings
    boards: BoardsSettings
    stoppage: StoppageSettings | None = None
    keeper_release: KeeperReleaseSettings | None = None
    chains: ChainSettings
    pass_: PassSettings = Field(alias="pass")
    shot: ShotSettings
    possession: PossessionSettings
    heatmap: HeatmapSettings
    names: NamesSettings = Field(default_factory=NamesSettings)
    learn: LearnSettings | None = None
    review: ReviewSettings
    eval: EvalSettings


def load_events_config() -> EventsConfig:
    return load_config("events", EventsConfig)
