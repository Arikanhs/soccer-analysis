"""Detections and the detector interface. The rest of the pipeline only sees these types and
never imports a detector library (ADR 0002), so switching detectors touches one module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Box:
    """Pixel corners: (x1, y1) top left, (x2, y2) bottom right."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def shifted(self, dx: float, dy: float) -> Box:
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)


@dataclass(frozen=True)
class Detection:
    box: Box
    # "person" or "ball" for COCO-pretrained models; our own labels after fine-tuning.
    kind: str
    score: float


class Detector(Protocol):
    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detections in one frame (OpenCV BGR, full resolution), in frame pixels."""
        ...


def iou(a: Box, b: Box) -> float:
    iw = min(a.x2, b.x2) - max(a.x1, b.x1)
    ih = min(a.y2, b.y2) - max(a.y1, b.y1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a.area + b.area - inter)


def nms(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    """Per-kind non-maximum suppression: keep the highest score, drop overlapping lower ones."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.score, reverse=True):
        if all(k.kind != d.kind or iou(k.box, d.box) < iou_threshold for k in kept):
            kept.append(d)
    return kept
