"""The colour of each person's shirt and shorts, read from the proxy video.

For every `every_n_frames`-th frame, each box asked for is cut into two regions (`shirt`,
`shorts`); the turf showing through them is masked, and what is left gives a median colour in
CIELAB (L* 0-100, a* and b* around 0) and `sample_pixels` of its pixels, evenly spread. A box
overlapping another person's by more than `max_overlap` of its area is skipped: the colour would
be partly theirs.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from saha_ml.team.config import Region, TeamsConfig


def cielab(lab8: np.ndarray) -> np.ndarray:
    """OpenCV's 8-bit Lab (L 0-255, a and b offset by 128) -> CIELAB."""
    lab = np.asarray(lab8, float)
    return np.stack([lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128], -1)


def rgb(lab: np.ndarray) -> tuple[int, int, int]:
    """A CIELAB colour as 8-bit RGB (for drawing and reports)."""
    lab8 = np.array([lab[0] * 255 / 100, lab[1] + 128, lab[2] + 128])
    r, g, b = cv2.cvtColor(np.uint8([[np.clip(np.round(lab8), 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]
    return int(r), int(g), int(b)


def overlap_shares(boxes: np.ndarray) -> np.ndarray:
    """For each box, the largest share of its area that another box covers."""
    x1, y1, x2, y2 = (boxes[:, i : i + 1] for i in range(4))
    ix = np.clip(np.minimum(x2, x2.T) - np.maximum(x1, x1.T), 0, None)
    iy = np.clip(np.minimum(y2, y2.T) - np.maximum(y1, y1.T), 0, None)
    share = ix * iy / np.maximum((x2 - x1) * (y2 - y1), 1.0)
    np.fill_diagonal(share, 0.0)
    return share.max(1) if len(boxes) > 1 else np.zeros(len(boxes))


def region_colour(
    lab8: np.ndarray, hsv: np.ndarray, box: np.ndarray, region: Region, cfg: TeamsConfig
) -> tuple[np.ndarray, np.ndarray] | None:
    """Median 8-bit Lab of a region of a box (proxy pixels), turf masked, and `sample_pixels` of
    those pixels evenly spread; None if too few."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    height, width = lab8.shape[:2]
    a, b = max(int(x1 + region.x0 * w), 0), min(int(np.ceil(x1 + region.x1 * w)), width)
    c, d = max(int(y1 + region.y0 * h), 0), min(int(np.ceil(y1 + region.y1 * h)), height)
    if b - a < 2 or d - c < 2:
        return None
    px_hsv = hsv[c:d, a:b].reshape(-1, 3)
    px_lab = lab8[c:d, a:b].reshape(-1, 3)
    turf = (
        (px_hsv[:, 0] >= cfg.turf.hue[0])
        & (px_hsv[:, 0] <= cfg.turf.hue[1])
        & (px_hsv[:, 1] > cfg.turf.min_saturation)
        & (px_hsv[:, 2] > cfg.turf.min_value)
    )
    rest = px_lab[~turf]
    if len(rest) < cfg.min_pixels:
        return None
    pick = np.linspace(0, len(rest) - 1, cfg.sample_pixels).round().astype(int)
    return np.median(rest, 0), rest[pick]


def box_colours(
    proxy: Path,
    frame: np.ndarray,
    boxes: np.ndarray,
    wanted: np.ndarray,
    scale: float,
    cfg: TeamsConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows of `frame`/`boxes` (video pixels) that got a colour, with their shirt and shorts
    median colours in CIELAB, and pixels of both (n, 2, `sample_pixels`, 3; CIELAB). Only
    `wanted` rows on every `every_n_frames`-th frame are read; every box of the frame counts for
    the overlap. `scale`: proxy pixels per video pixel."""
    order = np.argsort(frame, kind="stable")
    sorted_frames = frame[order]
    targets = np.unique(frame[wanted & (frame % cfg.every_n_frames == 0)])
    capture = cv2.VideoCapture(str(proxy))
    if not capture.isOpened():
        raise RuntimeError(f"can't open {proxy}")
    rows: list[int] = []
    colours: list[np.ndarray] = []
    pixels: list[np.ndarray] = []
    at, i = 0, 0
    try:
        while i < len(targets):
            if not capture.grab():
                break
            if at == targets[i]:
                _, img = capture.retrieve()
                lab8 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                lo, hi = np.searchsorted(sorted_frames, [at, at + 1])
                here = order[lo:hi]
                overlap = overlap_shares(boxes[here])
                for j, r in enumerate(here):
                    if not wanted[r] or overlap[j] > cfg.max_overlap:
                        continue
                    box = boxes[r] * scale
                    shirt = region_colour(lab8, hsv, box, cfg.shirt, cfg)
                    shorts = region_colour(lab8, hsv, box, cfg.shorts, cfg)
                    if shirt is None or shorts is None:
                        continue
                    rows.append(int(r))
                    colours.append(np.concatenate([shirt[0], shorts[0]]))
                    pixels.append(np.stack([shirt[1], shorts[1]]))
                i += 1
            at += 1
    finally:
        capture.release()
    lab = cielab(np.asarray(colours, float).reshape(-1, 2, 3))
    px = cielab(np.asarray(pixels, np.uint8).reshape(-1, 2, cfg.sample_pixels, 3)).astype(
        np.float32
    )
    return np.asarray(rows, np.int64), lab[:, 0], lab[:, 1], px
