"""configs/publish.yaml: what `saha publish` sends to the website, and where."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class CoverageSettings(ConfigModel):
    merge_gap_s: float = Field(ge=0)
    min_good_s: float = Field(ge=0)


class TitleSettings(ConfigModel):
    stage_words: list[str]


class PublishConfig(ConfigModel):
    site_url: str
    timeout_s: float = Field(gt=0)
    positions_fps: float = Field(gt=0, le=30)
    track_gap_s: float = Field(gt=0)
    coverage: CoverageSettings
    title: TitleSettings


def load_publish_config() -> PublishConfig:
    return load_config("publish", PublishConfig)
