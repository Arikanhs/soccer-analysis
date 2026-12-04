"""Cheap per-frame measures for the coverage pass. Pure functions of one BGR frame (plus the
previous sample's histogram), so they are easy to test on synthetic images."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from saha_ml.quality.settings import PlayerSettings, TurfSettings

_HIST_BINS = [30, 16, 16]
_HIST_RANGES = [0, 180, 0, 256, 0, 256]


@dataclass(frozen=True)
class FrameMeasures:
    turf_fraction: float
    """Share of the frame that is turf-coloured."""
    sharpness: float
    """Variance of the Laplacian of the grey image (higher = sharper)."""
    mean_value: float
    """Mean HSV value (brightness), 0-255."""
    player_blobs: int
    """Player-sized blobs of non-turf colour inside the visible pitch."""


def turf_mask(hsv: np.ndarray, turf: TurfSettings) -> np.ndarray:
    low = np.array([turf.hue[0], turf.min_saturation, turf.min_value], dtype=np.uint8)
    high = np.array([turf.hue[1], 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, low, high)


def colour_histogram(hsv: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([hsv], [0, 1, 2], None, _HIST_BINS, _HIST_RANGES)
    return cv2.normalize(hist, hist).flatten()


def histogram_change(previous: np.ndarray | None, current: np.ndarray) -> float:
    """0 for identical colour content, up to 2 for opposite. 0 when there is no previous."""
    if previous is None:
        return 0.0
    return float(1.0 - cv2.compareHist(previous, current, cv2.HISTCMP_CORREL))


def pitch_hull(mask: np.ndarray, players: PlayerSettings) -> np.ndarray | None:
    """The visible pitch: the convex hull of the large turf regions (None if there are none),
    so spectators, boards and the stands outside it are left out. Pitch lines split the turf
    into regions, so the mask is closed first to bridge them. Settings are for proxy size."""
    h, w = mask.shape
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bridged = cv2.morphologyEx(
        clean, cv2.MORPH_CLOSE, np.ones((players.line_bridge_px,) * 2, np.uint8)
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= players.min_pitch_region * h * w]
    if not big:
        return None
    points = cv2.findNonZero(np.isin(labels, big).astype(np.uint8))
    return None if points is None else cv2.convexHull(points)


def count_player_blobs(mask: np.ndarray, players: PlayerSettings) -> int:
    """Blobs of non-turf colour inside the visible pitch (`pitch_hull`), sized and shaped
    roughly like a person. Thin lines are removed from the blobs by a small opening."""
    h, w = mask.shape
    hull = pitch_hull(mask, players)
    if hull is None:
        return 0
    pitch = np.zeros_like(mask)
    cv2.fillConvexPoly(pitch, hull, 255)
    others = cv2.bitwise_and(pitch, cv2.bitwise_not(mask))
    others = cv2.morphologyEx(others, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(others, connectivity=8)
    area = h * w
    count = 0
    for i in range(1, n):
        blob_area = stats[i, cv2.CC_STAT_AREA] / area
        if not players.min_blob_area <= blob_area <= players.max_blob_area:
            continue
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        # People are at least about as tall as they are wide; line fragments are flat.
        if bh >= 0.6 * bw:
            count += 1
    return count


def measure_frame(
    bgr: np.ndarray, turf: TurfSettings, players: PlayerSettings
) -> tuple[FrameMeasures, np.ndarray]:
    """Measures for one frame, plus its colour histogram (for cut detection)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = turf_mask(hsv, turf)
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    measures = FrameMeasures(
        turf_fraction=float(np.count_nonzero(mask)) / mask.size,
        sharpness=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        mean_value=float(hsv[:, :, 2].mean()),
        player_blobs=count_player_blobs(mask, players),
    )
    return measures, colour_histogram(hsv)
