"""configs/ball.yaml: picking ball clips, and training the multi-frame ball model on them."""

from __future__ import annotations

from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config


class ClipsConfig(ConfigModel):
    clip_s: float = Field(gt=0)
    min_gap_s: float = Field(ge=0)
    seed: int
    fast_gap_s: tuple[float, float]
    fast_jump_px: float = Field(gt=0)
    crowded_people: int = Field(ge=1)
    crowded_px: float = Field(gt=0)
    open_every_s: float = Field(gt=0)
    near_min_y: float = Field(gt=0)
    jpeg_quality: int = Field(ge=50, le=100)
    prefill_detector_score: float = Field(gt=0, le=1)
    foot_every_s: float = Field(gt=0)
    foot_band: float = Field(gt=0, le=1)
    foot_margin_px: float = Field(ge=0)
    foot_detector_score: float = Field(gt=0, le=1)
    foot_away_px: float = Field(gt=0)
    air_past_m: float = Field(ge=0)
    air_min_s: float = Field(gt=0)
    air_lost_s: float = Field(gt=0)


class ColorJitter(ConfigModel):
    p: float = Field(ge=0, le=1)
    brightness: float = Field(ge=0, lt=1)
    contrast: float = Field(ge=0, lt=1)
    saturation: float = Field(ge=0, lt=1)


class TrainRun(ConfigModel):
    name: str
    init: str  # "wasb-soccer" (the authors' weights) or "scratch"
    input: int = Field(gt=0)  # frames are shrunk to this width, keeping 16:9
    crop: tuple[int, int]  # (width, height) of the random crops trained on, at `input` size
    epochs: int = Field(ge=1)
    batch: int = Field(ge=1)
    lr: float = Field(gt=0)
    lr_steps: list[int]  # epochs after which the learning rate drops tenfold

    @model_validator(mode="after")
    def _sizes(self) -> TrainRun:
        height = round(self.input * 9 / 16)
        if self.input % 8 or height % 8:
            raise ValueError(f"input {self.input}x{height}: both sides must be multiples of 8")
        w, h = self.crop
        if w % 8 or h % 8 or w > self.input or h > height:
            raise ValueError(f"crop {w}x{h}: multiples of 8, inside {self.input}x{height}")
        if self.init not in ("wasb-soccer", "scratch"):
            raise ValueError(f"init {self.init!r}: wasb-soccer or scratch")
        return self


class BallTrainConfig(ConfigModel):
    datasets: list[str]
    val_share: float = Field(ge=0, lt=1)
    seed: int
    device: str
    workers: int = Field(ge=0)
    target_radius: float = Field(gt=0)
    ball_crop_share: float = Field(ge=0, le=1)
    max_zoom: float = Field(ge=0, lt=1)
    hflip: float = Field(ge=0, le=1)
    color_jitter: ColorJitter
    match_px: float = Field(gt=0)
    runs: list[TrainRun]


class LabelsConfig(ConfigModel):
    same_click_px: float = Field(gt=0)


class BallEvalConfig(ConfigModel):
    datasets: list[str]
    path_pad_s: float = Field(ge=0)


class BallConfig(ConfigModel):
    clips: ClipsConfig
    labels: LabelsConfig
    train: BallTrainConfig
    eval: BallEvalConfig


def load_ball_config() -> BallConfig:
    return load_config("ball", BallConfig)
