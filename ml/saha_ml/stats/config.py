"""configs/stats.yaml: the stats stage's settings."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class DuelSettings(ConfigModel):
    reach_m: float = Field(gt=0)
    merge_s: float = Field(ge=0)
    resolve_s: float = Field(gt=0)
    past_m: float = Field(ge=0)
    clear_m: float = Field(gt=0)


class DistanceSettings(ConfigModel):
    bridge_max_s: float = Field(ge=0)
    bench_gap_s: float = Field(gt=0)
    estimate_min_visibility_pct: float = Field(ge=0, le=100)
    speed_window_s: float = Field(gt=0)
    top_speed_window_s: float = Field(gt=0)
    speed_cap_mps: float = Field(gt=0)
    sprint_speed_mps: float = Field(gt=0)
    sprint_min_s: float = Field(gt=0)


class StatsConfig(ConfigModel):
    rate_min_observed_min: float = Field(ge=0)
    duel: DuelSettings
    distance: DistanceSettings


def load_stats_config() -> StatsConfig:
    return load_config("stats", StatsConfig)
