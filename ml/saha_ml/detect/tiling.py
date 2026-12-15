"""Tiled detection for small objects: run a detector on the whole frame and on overlapping
tiles (each at the model's input size, so a 13 px ball loses less to downscaling), then merge."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from saha_ml.detect.base import Detection, Detector, nms


def tile_grid(
    width: int, height: int, cols: int, rows: int, overlap: float
) -> list[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of `cols` x `rows` equal tiles covering the frame, neighbours
    overlapping by `overlap` of a tile."""

    def spans(length: int, n: int) -> list[tuple[int, int]]:
        if n == 1:
            return [(0, length)]
        size = math.ceil(length / (n - (n - 1) * overlap))
        starts = [round(i * (length - size) / (n - 1)) for i in range(n)]
        return [(s, s + size) for s in starts]

    return [(x1, y1, x2, y2) for y1, y2 in spans(height, rows) for x1, x2 in spans(width, cols)]


@dataclass
class TiledDetector:
    inner: Detector
    cols: int
    rows: int
    overlap: float
    nms_iou: float
    whole_frame: bool = True  # also run on the full frame, for objects cut by tile edges
    # Keep only these kinds from the tiles (None = all). People cut by a tile edge come out as
    # extra partial boxes, so people are best taken from the whole frame and the ball from both.
    tile_kinds: frozenset[str] | None = None

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        height, width = frame_bgr.shape[:2]
        dets = list(self.inner.predict(frame_bgr)) if self.whole_frame else []
        for x1, y1, x2, y2 in tile_grid(width, height, self.cols, self.rows, self.overlap):
            for d in self.inner.predict(frame_bgr[y1:y2, x1:x2]):
                if self.tile_kinds is None or d.kind in self.tile_kinds:
                    dets.append(Detection(d.box.shifted(x1, y1), d.kind, d.score))
        return nms(dets, self.nms_iou)
