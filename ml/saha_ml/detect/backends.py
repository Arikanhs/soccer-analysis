"""Detector libraries behind our `Detector` interface (ADR 0002). Each import happens inside
its class, so the rest of the package works without them installed (`uv sync --group bakeoff`).

Weights go to models/pretrained/ (gitignored), not to the libraries' own cache folders."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from saha_ml.detect.base import Box, Detection
from saha_ml.paths import models_dir

# COCO class names -> our kinds. A COCO model has no goalkeeper or referee: all are "person".
COCO_KINDS = {"person": "person", "sports ball": "ball"}

Backend = Literal["ultralytics", "rfdetr"]


def pick_device(preference: str = "auto") -> str:
    if preference != "auto":
        return preference
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UltralyticsDetector:
    """Ultralytics YOLO (AGPL-3.0). `model` is a weights name such as yolo26x; `weights`, a
    fine-tuned model's file, replaces it. `kinds` maps the model's class names to ours."""

    def __init__(
        self,
        model: str,
        input_size: int | None,
        device: str,
        min_score: float,
        weights: Path | None = None,
        kinds: Mapping[str, str] = COCO_KINDS,
    ):
        # Never pip-install packages at runtime, and never send usage analytics. `sync` is a
        # persistent Ultralytics setting; it must be off before the first model is built.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics.utils import SETTINGS

        SETTINGS.update({"sync": False})
        from ultralytics import YOLO

        if weights is None:
            weights = models_dir() / "pretrained" / f"{model}.pt"
            weights.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(weights))  # downloads the official weights there if missing
        self._input = input_size or 640
        self._device = device
        self._min_score = min_score
        self._kinds = kinds

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        result = self._model.predict(
            frame_bgr, imgsz=self._input, conf=self._min_score, device=self._device, verbose=False
        )[0]
        names = result.names
        boxes = result.boxes
        out: list[Detection] = []
        for xyxy, score, cls in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(), strict=True
        ):
            kind = self._kinds.get(names[int(cls)])
            if kind:
                out.append(Detection(Box(*map(float, xyxy)), kind, float(score)))
        return out


class RFDETRDetector:
    """RF-DETR (Apache-2.0 for nano/small/medium/large). `model` is the size; `weights`, a
    fine-tuned checkpoint, replaces it. `kinds` maps the model's class names to ours."""

    SIZES = ("nano", "small", "medium", "large")

    def __init__(
        self,
        model: str,
        input_size: int | None,
        device: str,
        min_score: float,
        weights: Path | None = None,
        kinds: Mapping[str, str] = COCO_KINDS,
    ):
        os.environ.setdefault("RF_HOME", str(models_dir() / "pretrained" / "rfdetr"))
        import rfdetr

        if model not in self.SIZES:
            raise ValueError(f"RF-DETR size {model!r}: expected one of {self.SIZES}")
        cls = getattr(rfdetr, f"RFDETR{model.capitalize()}")
        kwargs: dict[str, object] = {"device": device}
        if input_size:
            kwargs["resolution"] = input_size
        if weights is None:
            self._model = cls(**kwargs)
        else:
            # Loaded with weights_only (safe unpickling); the class names come from the
            # checkpoint.
            self._model = cls.from_checkpoint(weights, **kwargs)
        self._min_score = min_score
        self._kinds = kinds

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        dets = self._model.predict(rgb, threshold=self._min_score)
        out: list[Detection] = []
        for xyxy, score, name in zip(
            dets.xyxy, dets.confidence, dets.data["class_name"], strict=True
        ):
            kind = self._kinds.get(str(name))
            if kind:
                out.append(Detection(Box(*map(float, xyxy)), kind, float(score)))
        return out


def build_detector(
    backend: Backend,
    model: str,
    input_size: int | None,
    device: str,
    min_score: float,
    weights: Path | None = None,
    kinds: Mapping[str, str] = COCO_KINDS,
) -> UltralyticsDetector | RFDETRDetector:
    if backend == "ultralytics":
        return UltralyticsDetector(model, input_size, device, min_score, weights, kinds)
    return RFDETRDetector(model, input_size, device, min_score, weights, kinds)
