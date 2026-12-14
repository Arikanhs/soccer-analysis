"""configs/track.yaml: detection and tracking over a whole match."""

from __future__ import annotations

from pydantic import Field, model_validator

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


class Kalman(ConfigModel):
    accel_px: float = Field(gt=0)
    measure_px: float = Field(gt=0)


class BallStage(ConfigModel):
    start_score: float = Field(ge=0, lt=1)
    keep_score: float = Field(ge=0, lt=1)
    link_px: float = Field(gt=0)
    max_speed_px: float = Field(gt=0)
    lost_s: float = Field(gt=0)
    min_frames: int = Field(ge=1)
    max_gap_s: float = Field(ge=0)
    kalman: Kalman
    model_starts_tracks: bool
    model_start_score: float = Field(ge=0, le=1)
    model_fill_between_tracks: bool

    @model_validator(mode="after")
    def _scores(self) -> BallStage:
        if self.keep_score > self.start_score:
            raise ValueError("ball: keep_score must not be above start_score")
        return self


class BallModelStage(ConfigModel):
    run: str | None  # a trained ball model, <run>/<folder>; None: the detector alone
    device: str  # auto, cuda, mps or cpu


class RenderStage(ConfigModel):
    width: int = Field(ge=320)


class TrackConfig(ConfigModel):
    detect: DetectStage
    ball_model: BallModelStage
    track: TrackStage
    ball: BallStage
    render: RenderStage


def load_track_config() -> TrackConfig:
    return load_config("track", TrackConfig)
