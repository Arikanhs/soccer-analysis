"""configs/track.yaml: detection and tracking over a whole match."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class DetectStage(ConfigModel):
    candidate: str  # a candidate in detect.yaml (`bakeoff`)
    min_score: float = Field(ge=0, lt=1)
    every_n_frames: int = Field(ge=1)
    batch: int = Field(ge=1)
    chunk_s: float = Field(gt=0)


class TrackStage(ConfigModel):
    activation_score: float = Field(gt=0, le=1)
    min_consecutive_frames: int = Field(ge=1)
    high_score: float = Field(gt=0, le=1)
    min_iou: float = Field(gt=0, le=1)
    lost_buffer_s: float = Field(gt=0)


class BallStage(ConfigModel):
    min_score: float = Field(ge=0, lt=1)


class RenderStage(ConfigModel):
    width: int = Field(ge=320)


class TrackConfig(ConfigModel):
    detect: DetectStage
    track: TrackStage
    ball: BallStage
    render: RenderStage


def load_track_config() -> TrackConfig:
    return load_config("track", TrackConfig)
