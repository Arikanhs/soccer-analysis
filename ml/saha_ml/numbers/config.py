"""Settings of the numbers stage (configs/numbers.yaml)."""

from __future__ import annotations

from pydantic import Field, field_validator

from saha_ml.config import ConfigModel, load_config


class Model(ConfigModel):
    url: str
    folder: str


class Vote(ConfigModel):
    min_votes: int = Field(ge=1)
    min_share: float = Field(gt=0, le=1)


class Boxes(ConfigModel):
    min_height_px: float = Field(gt=0)


class NumbersConfig(ConfigModel):
    model: Model
    windows: dict[str, tuple[float, float, float, float]]
    batch_size: int = Field(ge=1)
    device: str
    min_confidence: float = Field(ge=0, le=1)
    vote: Vote
    boxes: Boxes | None = None  # also read every croppable box of our team, from the video

    @field_validator("windows")
    @classmethod
    def _inside(
        cls, v: dict[str, tuple[float, float, float, float]]
    ) -> dict[str, tuple[float, float, float, float]]:
        for name, (y0, y1, x0, x1) in v.items():
            if not (0 <= y0 < y1 <= 1 and 0 <= x0 < x1 <= 1):
                raise ValueError(f"window {name}: needs 0 <= y0 < y1 <= 1 and 0 <= x0 < x1 <= 1")
        if not v:
            raise ValueError("at least one window")
        return v


def load_numbers_config() -> NumbersConfig:
    return load_config("numbers", NumbersConfig)
