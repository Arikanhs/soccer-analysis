"""configs/keypoints.yaml: training the pitch keypoint model."""

from __future__ import annotations

from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config

BACKBONES = ("resnet18", "resnet34", "resnet50")


class ColorJitter(ConfigModel):
    p: float = Field(ge=0, le=1)
    brightness: float = Field(ge=0, lt=1)
    contrast: float = Field(ge=0, lt=1)
    saturation: float = Field(ge=0, lt=1)


class Blur(ConfigModel):
    p: float = Field(ge=0, le=1)
    max_px: int = Field(ge=1)


class KeypointRun(ConfigModel):
    name: str
    backbone: str
    pretrained: bool
    input: int = Field(gt=0)  # frames are shrunk to this width, keeping 16:9
    crop: tuple[int, int]  # (width, height) of the random crops trained on, at `input` size
    channels: int = Field(ge=8)
    epochs: int = Field(ge=1)
    batch: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_epochs: int = Field(ge=0)
    amp: bool

    @model_validator(mode="after")
    def _valid(self) -> KeypointRun:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone {self.backbone!r}: one of {', '.join(BACKBONES)}")
        height = round(self.input * 9 / 16)
        if self.input % 16 or height % 4:
            raise ValueError(f"input {self.input}x{height}: width a multiple of 16")
        w, h = self.crop
        if w % 16 or h % 16 or w > self.input or h > height:
            raise ValueError(f"crop {w}x{h}: multiples of 16, inside {self.input}x{height}")
        return self

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) the frames are shrunk to."""
        return self.input, round(self.input * 9 / 16)


class KeypointTrainConfig(ConfigModel):
    datasets: list[str]
    val_share: float = Field(ge=0, lt=1)
    seed: int
    device: str
    workers: int = Field(ge=0)
    sigma: float = Field(gt=0)
    occluded: bool
    keypoint_crop_share: float = Field(ge=0, le=1)
    max_zoom: float = Field(ge=0)
    max_rotate_deg: float = Field(ge=0, le=45)
    hflip: float = Field(ge=0, le=1)
    color_jitter: ColorJitter
    blur: Blur
    match_px: float = Field(gt=0)
    runs: list[KeypointRun]


class KeypointStage(ConfigModel):
    """`run`: the pitch-keypoints stage of `saha run-match` (pitch/keypoints.py)."""

    model: str  # <run>/<folder> under models/
    every_n_frames: int = Field(ge=1)
    batch: int = Field(ge=1)
    device: str


class KeypointsConfig(ConfigModel):
    train: KeypointTrainConfig
    run: KeypointStage | None = None


def load_keypoints_config() -> KeypointsConfig:
    return load_config("keypoints", KeypointsConfig)
