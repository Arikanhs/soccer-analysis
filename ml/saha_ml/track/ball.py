"""The ball step: at most one ball position per frame, from the detector's ball candidates.

1. Link: candidates are linked frame to frame into short ball tracks. A constant-velocity
   Kalman filter predicts where each track's ball goes next, and a candidate continues the
   track if it is within `link_px` (per frame since the track last saw the ball) of that
   prediction, nearest first. This is kept tight, so a track never jumps to a stray (which
   would also spoil its speed estimate); a kick or a long ball simply starts a new track. A
   track's second sighting may be anywhere within `max_speed_px`, as its speed isn't known
   yet. A candidate at least `start_score` confident that continues no track starts one;
   weaker ones (down to `keep_score`) only continue a track, which keeps the ball through a
   crowd, where the detector is less sure. A track not seen for `lost_s` ends.
2. Chain: tracks seen in fewer than `min_frames` frames are dropped (stray detections: a
   shoe, a head, a glove). The rest are joined into one path through the match, the one with
   the most evidence (sum of scores): tracks in a path don't overlap in time, and between one
   track's last sighting and the next one's first the ball needn't move faster than
   `max_speed_px` a frame. Long balls are the fastest, so this limit is generous.
3. Fill: a gap of up to `max_gap_s` between two sightings is filled in a straight line
   (`interpolated`) if the ball needn't move faster than `max_speed_px` to cross it. Other
   frames without a sighting are `in_gap`: position unknown (brief 7.3).

Positions are the candidates' centres, not smoothed: a kick shows as a sharp change of
direction, which touch detection needs. They are in pixels of the source video; pitch
coordinates come with the homography (Phase M3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np

from saha_ml.track.config import BallStage
from saha_ml.track.detections import MatchDetections

Candidate = tuple[float, float, float]  # x, y (centre, pixels), score


def candidates(dets: MatchDetections, keep_score: float) -> dict[int, list[Candidate]]:
    """Ball candidates per frame. Two boxes on one ball (closer than its size) count once:
    the more confident."""
    out: dict[int, list[Candidate]] = {}
    for frame in dets.frames:
        balls = sorted(
            (d for d in dets.by_frame.get(frame, []) if d.kind == "ball" and d.score >= keep_score),
            key=lambda d: -d.score,
        )
        found: list[Candidate] = []
        sizes: list[float] = []
        for d in balls:
            size = max(d.box.w, d.box.h)
            if all(
                np.hypot(d.box.cx - x, d.box.cy - y) > max(size, other)
                for (x, y, _), other in zip(found, sizes, strict=True)
            ):
                found.append((d.box.cx, d.box.cy, d.score))
                sizes.append(size)
        if found:
            out[frame] = found
    return out


class Kalman:
    """Constant velocity in the image: state (x, y, vx, vy), steps of one frame."""

    def __init__(self, x: float, y: float, accel_px: float, measure_px: float) -> None:
        self.state = np.array([x, y, 0.0, 0.0])
        self.cov = np.diag([measure_px**2, measure_px**2, 50.0**2, 50.0**2])
        self.accel = accel_px
        self.r = np.eye(2) * measure_px**2

    def predict(self, steps: int) -> np.ndarray:
        """Where the ball is expected `steps` frames after the last update (no change)."""
        return self.state[:2] + steps * self.state[2:]

    def update(self, steps: int, x: float, y: float) -> None:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = steps
        q1 = np.array([[steps**4 / 4, steps**3 / 2], [steps**3 / 2, steps**2]])
        q = np.zeros((4, 4))
        q[np.ix_([0, 2], [0, 2])] = q1
        q[np.ix_([1, 3], [1, 3])] = q1
        state = f @ self.state
        cov = f @ self.cov @ f.T + q * self.accel**2
        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1.0
        s = h @ cov @ h.T + self.r
        gain = cov @ h.T @ np.linalg.inv(s)
        self.state = state + gain @ (np.array([x, y]) - h @ state)
        self.cov = (np.eye(4) - gain @ h) @ cov


@dataclass
class BallTrack:
    frames: list[int]
    points: list[Candidate]
    kalman: Kalman = field(repr=False)

    @property
    def last(self) -> int:
        return self.frames[-1]

    @property
    def evidence(self) -> float:
        return sum(p[2] for p in self.points)


def link(cands: dict[int, list[Candidate]], stage: BallStage, fps: float) -> list[BallTrack]:
    """Ball tracks, in the order they started."""
    lost = max(1, round(stage.lost_s * fps))
    done: list[BallTrack] = []
    active: list[BallTrack] = []
    for frame in sorted(cands):
        done += [t for t in active if frame - t.last > lost]
        active = [t for t in active if frame - t.last <= lost]
        found = cands[frame]
        pairs = []
        for ti, t in enumerate(active):
            steps = frame - t.last
            guess = t.kalman.predict(steps)
            fresh = len(t.frames) == 1 and steps == 1
            gate = stage.max_speed_px if fresh else stage.link_px * steps
            for ci, (x, y, _) in enumerate(found):
                off = float(np.hypot(x - guess[0], y - guess[1]))
                if off <= gate:
                    pairs.append((off, ti, ci))
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, ci in sorted(pairs):
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            t = active[ti]
            x, y, _ = found[ci]
            t.kalman.update(frame - t.last, x, y)
            t.frames.append(frame)
            t.points.append(found[ci])
        for ci, (x, y, score) in enumerate(found):
            if ci not in used_c and score >= stage.start_score:
                k = Kalman(x, y, stage.kalman.accel_px, stage.kalman.measure_px)
                active.append(BallTrack([frame], [(x, y, score)], k))
    done += active
    return sorted(done, key=lambda t: t.frames[0])


@dataclass(frozen=True)
class Chosen:
    tracks: list[BallTrack]  # the path: in time order, not overlapping
    dropped_short: int
    dropped_off_path: int


def _can_follow(a: BallTrack, b: BallTrack, max_speed_px: float) -> bool:
    if a.last >= b.frames[0]:
        return False
    (xa, ya, _), (xb, yb, _) = a.points[-1], b.points[0]
    return bool(np.hypot(xb - xa, yb - ya) <= max_speed_px * (b.frames[0] - a.last))


def chain(tracks: list[BallTrack], stage: BallStage) -> Chosen:
    """The path of tracks with the most evidence (a longest path over tracks in time order).
    After a gap long enough for the ball to cross the picture, any track can follow."""
    long = sorted(
        (t for t in tracks if len(t.frames) >= stage.min_frames), key=lambda t: t.frames[0]
    )
    best: list[float] = []
    before: list[int | None] = []
    for i, t in enumerate(long):
        score, prev = 0.0, None
        for j in range(i):
            if best[j] > score and _can_follow(long[j], t, stage.max_speed_px):
                score, prev = best[j], j
        best.append(score + t.evidence)
        before.append(prev)
    path: list[BallTrack] = []
    i = int(np.argmax(best)) if best else None
    while i is not None:
        path.append(long[i])
        i = before[i]
    path.reverse()
    return Chosen(path, len(tracks) - len(long), len(long) - len(path))


def ball_rows(
    chosen: list[BallTrack], frames: list[int], fps: float, stage: BallStage
) -> list[dict[str, Any]]:
    """One row per processed frame, in the shape of `schemas.internal.BallRow`."""
    seen: dict[int, Candidate] = {}
    for t in chosen:
        seen.update(zip(t.frames, t.points, strict=True))
    order = sorted(seen)
    filled: dict[int, tuple[float, float]] = {}
    max_gap = round(stage.max_gap_s * fps)
    for a, b in pairwise(order):
        span = b - a
        if span <= 1 or span > max_gap:
            continue
        (xa, ya, _), (xb, yb, _) = seen[a], seen[b]
        if np.hypot(xb - xa, yb - ya) > stage.max_speed_px * span:
            continue
        for f in range(a + 1, b):
            w = (f - a) / span
            filled[f] = (xa + w * (xb - xa), ya + w * (yb - ya))
    rows = []
    for f in frames:
        row: dict[str, Any] = {
            "frame": f,
            "t": f / fps,
            "img_x": None,
            "img_y": None,
            "pitch_x": None,
            "pitch_y": None,
            "conf": None,
            "interpolated": False,
            "in_gap": False,
        }
        if f in seen:
            row["img_x"], row["img_y"], row["conf"] = seen[f]
        elif f in filled:
            row["img_x"], row["img_y"] = filled[f]
            row["interpolated"] = True
        else:
            row["in_gap"] = True
        rows.append(row)
    return rows
