"""Running from one ball-following camera (brief §4.3): what was seen, a lower bound across the
gaps, and an estimate only when a player was seen enough. Nothing here reads files."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from saha_ml.stats.config import DistanceSettings


@dataclass
class Running:
    on_s: float  # time on the pitch: sightings with no gap longer than bench_gap_s, per half
    visible_s: float
    visibility_pct: float | None
    visible_m: float
    minimum_m: float
    estimated_m: float | None
    top_speed_mps: float | None
    top_frame: int | None = None  # where the top speed's window starts
    on: list[tuple[int, int]] = field(default_factory=list)  # on the pitch: (first, last) frames
    sprints: list[dict] = field(default_factory=list)  # {frame, seconds, top_mps}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def running(frame: np.ndarray, x: np.ndarray, y: np.ndarray, speed: np.ndarray,
            piece: np.ndarray, flagged: np.ndarray, halftime_frame: int, fps: float,
            cfg: DistanceSettings, unsure: np.ndarray | None = None) -> Running:  # fmt: skip
    """One player's running from their rows (any order; one row per frame is kept). `unsure`:
    rows placed without their feet (by the head), left out of speeds: on 2026-11-11 30% of
    rows faster than 8 m/s were, against 12% of all rows."""
    if unsure is None:
        unsure = np.zeros(len(frame), bool)
    cols = (frame, x, y, speed, piece, flagged, unsure)
    order = np.argsort(frame, kind="stable")
    frame, x, y, speed, piece, flagged, unsure = (a[order] for a in cols)
    keep = np.r_[True, np.diff(frame) > 0]  # the same player twice in a frame: the first row
    frame, x, y, speed, piece, flagged, unsure = (
        a[keep] for a in (frame, x, y, speed, piece, flagged, unsure)
    )
    if not len(frame):
        return Running(0.0, 0.0, None, 0.0, 0.0, None, None)
    half = frame >= halftime_frame
    gap = np.diff(frame)
    same_half = half[1:] == half[:-1]
    # time on the pitch
    cut = np.r_[True, (gap > cfg.bench_gap_s * fps) | ~same_half]
    starts = np.flatnonzero(cut)
    ends = np.r_[starts[1:], len(frame)] - 1
    on_frames = int(np.sum(frame[ends] - frame[starts] + 1))
    on = [(int(frame[a]), int(frame[b])) for a, b in zip(starts, ends, strict=True)]
    # seen: consecutive frames of one piece, the camera fit not flagged, a believable step
    step = np.hypot(np.diff(x), np.diff(y))
    good = (gap == 1) & (piece[1:] == piece[:-1]) & ~flagged[1:] & ~flagged[:-1]
    good &= step * fps <= cfg.speed_cap_mps
    visible_m = float(step[good].sum())
    visible_s = float(good.sum() / fps)
    # across gaps: at least a straight line, if the gap is short and in one half
    bridge = (gap > 1) & (gap <= cfg.bridge_max_s * fps) & same_half
    minimum_m = visible_m + float(step[bridge].sum())
    visibility = 100 * int((~flagged).sum()) / on_frames if on_frames else None
    estimated = None
    if visibility is not None and visibility >= cfg.estimate_min_visibility_pct and visible_s:
        estimated = max(minimum_m, visible_m / visible_s * on_frames / fps)
    # speed: averaged within stretches of one piece, frame by frame; sprints and top speed
    # a frame over the cap breaks the stretch: averaged in, one 15-19 m/s jump read as a 9-10 m/s
    # top speed on 2026-11-11
    sure = ~unsure & ~flagged & np.isfinite(speed) & (speed <= cfg.speed_cap_mps)
    contiguous = np.r_[False, (gap == 1) & (piece[1:] == piece[:-1]) & sure[1:] & sure[:-1]]
    first = np.flatnonzero(~contiguous)
    stretches = list(zip(first.tolist(), [*first[1:].tolist(), len(frame)], strict=True))

    def averaged(window_s: float) -> np.ndarray:
        w = max(1, round(window_s * fps))
        out = np.full(len(frame), np.nan)
        for a, b in stretches:
            seg = speed[a:b].astype(float)
            if len(seg) >= w:
                out[a : a + len(seg) - w + 1] = np.convolve(seg, np.ones(w) / w, mode="valid")
        out[~sure] = np.nan
        return out

    smooth = averaged(cfg.speed_window_s)
    ok = np.isfinite(smooth) & (smooth <= cfg.speed_cap_mps)
    held = averaged(cfg.top_speed_window_s)
    held_ok = np.isfinite(held) & (held <= cfg.speed_cap_mps)
    top, top_frame = None, None
    if held_ok.any():
        k = int(np.flatnonzero(held_ok)[np.argmax(held[held_ok])])
        top, top_frame = float(held[k]), int(frame[k])
    sprints = []
    fast = ok & (smooth >= cfg.sprint_speed_mps)
    for a, b in _runs(fast):
        if frame[b - 1] - frame[a] + 1 >= cfg.sprint_min_s * fps and np.all(
            np.diff(frame[a:b]) == 1
        ):
            sprints.append({"frame": int(frame[a]), "seconds": round((b - a) / fps, 2),
                            "top_mps": round(float(np.max(smooth[a:b])), 2)})  # fmt: skip
    return Running(
        on_s=on_frames / fps, visible_s=visible_s, visibility_pct=visibility, visible_m=visible_m,
        minimum_m=minimum_m, estimated_m=estimated, top_speed_mps=top, top_frame=top_frame, on=on,
        sprints=sprints,
    )  # fmt: skip
