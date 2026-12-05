"""configs/detect.yaml: scoring, the detector comparison, pre-filling and training."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config
from saha_ml.detect.metrics import EvalConfig
from saha_ml.detect.wasb import WASBConfig


class Candidate(ConfigModel):
    name: str
    backend: Literal["ultralytics", "rfdetr", "wasb"]
    model: str | None = None
    input: int | None = None
    # wasb: the three frames fed for a labeled frame t. past = t-2, t-1, t; centered = t-1, t,
    # t+1 (offline, the next frame is available too).
    clip: Literal["past", "centered"] = "centered"
    tiles: tuple[int, int] | None = None
    tile_kinds: list[str] | None = None  # kinds taken from the tiles; default all
    # A model fine-tuned by `saha detect train`: "<run>" (its newest training) or
    # "<run>/<YYYY-MM-DD>_<tag>", under models/. Its model and input come from train.json.
    trained: str | None = None

    @model_validator(mode="after")
    def _trained(self) -> Candidate:
        if self.trained is not None and self.backend == "wasb":
            raise ValueError(f"{self.name}: wasb models are not trained with `saha detect train`")
        return self


class BakeoffConfig(ConfigModel):
    datasets: list[str] = Field(min_length=1)
    device: str = "auto"
    warmup_frames: int = Field(ge=0)
    tile_overlap: float = Field(ge=0, lt=1)
    tile_nms_iou: float = Field(gt=0, le=1)
    candidates: list[Candidate]


class DropOutside(ConfigModel):
    outside_px: float = Field(ge=0)
    max_turf: float = Field(ge=0, le=1)
    hull_width: int = Field(gt=0)


class PrefillConfig(ConfigModel):
    candidate: str  # a bakeoff candidate, by name
    min_score: dict[str, float]  # per detector kind
    labels: dict[str, str]  # CVAT label per detector kind
    drop_outside: DropOutside | None = None

    @model_validator(mode="after")
    def _same_kinds(self) -> PrefillConfig:
        if set(self.min_score) != set(self.labels):
            raise ValueError("prefill: min_score and labels must list the same kinds")
        if len(set(self.labels.values())) != len(self.labels):
            raise ValueError("prefill: each kind needs its own CVAT label")
        return self


class TrainRun(ConfigModel):
    name: str  # also the folder under models/
    backend: Literal["ultralytics", "rfdetr"]
    model: str  # starting weights: an Ultralytics model name or an RF-DETR size
    input: int = Field(gt=0, multiple_of=32)
    epochs: int = Field(gt=0)
    batch: int = Field(gt=0)
    grad_accum: int = Field(default=1, gt=0)  # RF-DETR: batches per optimizer step


class TrainConfig(ConfigModel):
    datasets: list[str] = Field(min_length=1)
    classes: list[str] = Field(min_length=1)  # CVAT labels, in class-index order
    val_share: float = Field(gt=0, lt=1)
    seed: int
    device: str = "auto"
    runs: list[TrainRun] = Field(min_length=1)


class DetectConfig(ConfigModel):
    eval: EvalConfig
    bakeoff: BakeoffConfig
    wasb: WASBConfig
    prefill: PrefillConfig
    train: TrainConfig

    @model_validator(mode="after")
    def _consistent(self) -> DetectConfig:
        if self.prefill.candidate not in {c.name for c in self.bakeoff.candidates}:
            raise ValueError(f"prefill.candidate {self.prefill.candidate!r} is not a candidate")
        scoring = set(self.bakeoff.datasets) & set(self.train.datasets)
        if scoring:
            raise ValueError(f"train.datasets must not include scoring datasets: {sorted(scoring)}")
        missing = {*self.eval.person_labels, "ball"} - set(self.train.classes)
        if missing:
            raise ValueError(f"train.classes is missing {sorted(missing)}")
        return self


def load_detect_config() -> DetectConfig:
    return load_config("detect", DetectConfig)
