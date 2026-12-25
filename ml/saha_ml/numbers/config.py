"""Settings of the numbers stage (configs/numbers.yaml)."""

from __future__ import annotations

from pydantic import Field, field_validator, model_validator

from saha_ml.config import ConfigModel, load_config


class Model(ConfigModel):
    url: str
    folder: str
    tuned: str | None = None  # models/<run>/<folder> of `saha numbers train`; None: zero-shot


class Vote(ConfigModel):
    min_votes: int = Field(ge=1)
    min_share: float = Field(gt=0, le=1)


class Boxes(ConfigModel):
    min_height_px: float = Field(gt=0)


class Tune(ConfigModel):
    """`saha numbers train`: the reader taught our shirts with the captain's names."""

    torso: float = Field(gt=0.5, le=1)  # cached per box: its top share, full width
    zero_shot_min_confidence: float = Field(ge=0, le=1)  # the zero-shot reader's bar, to compare
    min_label_probability: float = Field(gt=0, lt=1)
    teacher_min_confidence: float = Field(gt=0, le=1)
    teacher_share: float = Field(ge=0, lt=1)
    jitter: float = Field(ge=0, lt=0.2)
    steps: int = Field(ge=1)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    seed: int = 0


class NumbersConfig(ConfigModel):
    model: Model
    windows: dict[str, tuple[float, float, float, float]]
    batch_size: int = Field(ge=1)
    device: str
    min_confidence: float = Field(ge=0, le=1)
    vote: Vote
    boxes: Boxes | None = None  # also read every croppable box of our team, from the video
    common_numbers: list[str] = Field(default_factory=list)  # count only if the look agrees
    tune: Tune | None = None

    @model_validator(mode="after")
    def _windows_on_the_torso(self) -> NumbersConfig:
        if self.tune is not None:
            for name, (_, y1, _, _) in self.windows.items():
                if y1 > self.tune.torso:
                    raise ValueError(f"window {name} goes below tune.torso, the cached share")
        return self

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
