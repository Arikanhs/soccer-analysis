"""The detector library behind our `Detector` interface (ADR 0002): RF-DETR, chosen by
measurement (ADR 0007). Ultralytics YOLO was the other candidate and was removed after round 2.
The import happens inside the class, so importing this package stays cheap.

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

Backend = Literal["rfdetr"]


def pick_device(preference: str = "auto") -> str:
    if preference != "auto":
        return preference
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
        return self.predict_batch([frame_bgr])[0]

    def predict_batch(self, frames_bgr: list[np.ndarray]) -> list[list[Detection]]:
        """Detections for several frames in one model call."""
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        results = self._model.predict(rgb if len(rgb) > 1 else rgb[0], threshold=self._min_score)
        if not isinstance(results, list):
            results = [results]
        return [self._convert(d) for d in results]

    def _convert(self, dets: object) -> list[Detection]:
        out: list[Detection] = []
        for xyxy, score, name in zip(
            dets.xyxy,  # type: ignore[attr-defined]
            dets.confidence,  # type: ignore[attr-defined]
            dets.data["class_name"],  # type: ignore[attr-defined]
            strict=True,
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
) -> RFDETRDetector:
    if backend != "rfdetr":
        raise ValueError(f"unknown detector backend {backend!r}")
    return RFDETRDetector(model, input_size, device, min_score, weights, kinds)
