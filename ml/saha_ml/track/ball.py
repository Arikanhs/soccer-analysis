"""The ball step: at most one ball position per frame, from the detector's ball candidates and,
when given, a trained ball model's dots (`saha ball train`).

1. Link: candidates are linked frame to frame into short ball tracks. A constant-velocity
   Kalman filter predicts where each track's ball goes next, and a candidate continues the
   track if it is within `link_px` (per frame since the track last saw the ball) of that
   prediction, nearest first. This is kept tight, so a track never jumps to a stray (which
   would also spoil its speed estimate); a kick or a long ball simply starts a new track. A
   track's second sighting may be anywhere within `max_speed_px`, as its speed isn't known
   yet. A candidate at least `start_score` confident that continues no track starts one;
   weaker ones (down to `keep_score`) only continue a track, which keeps the ball through a
   crowd, where the detector is less sure. A track not seen for `lost_s` ends. A ball
   model's dots are candidates too, from the model's own threshold (`ModelDots`); only dots
   of at least `model_start_score` may start a track, and none if `model_starts_tracks` is
   off. A dot on a ball the detector found as well counts once, at the detector's position.
2. Chain: tracks seen in fewer than `min_frames` frames are dropped (stray detections: a
   shoe, a head, a glove). The rest are joined into one path through the match, the one with
   the most evidence (sum of scores): tracks in a path don't overlap in time, and between one
   track's last sighting and the next one's first the ball needn't move faster than
   `max_speed_px` a frame. Long balls are the fastest, so this limit is generous.
3. Fill: a gap of up to `max_gap_s` between two sightings is filled in a straight line
   (`interpolated`) if the ball needn't move faster than `max_speed_px` to cross it. With a
   ball model's dots, only between two sightings of one track (unless
   `model_fill_between_tracks`): its tracks are long, so a gap between two of them is a kick
   or another object, not the ball in a straight line. Other frames without a sighting are
   `in_gap`: position unknown (brief 7.3).

Positions are the candidates' centres, not smoothed: a kick shows as a sharp change of
direction, which touch detection needs. They are in pixels of the source video; pitch
coordinates come with the homography (Phase M3).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np

from saha_ml.track.config import BallStage
from saha_ml.track.detections import MatchDetections

Dot = tuple[float, float, float]  # x, y (centre, pixels), score


class Candidate(NamedTuple):
    x: float  # centre, pixels
    y: float
    score: float
    starts: bool  # confident enough to start a ball track


@dataclass(frozen=True)
class ModelDots:
    """A trained ball model's dots per frame, with the model's own scores: a dot at least
    `start_score` may start a ball track, weaker ones down to `keep_score` only continue one."""

    by_frame: dict[int, Sequence[Dot]]
    start_score: float
    keep_score: float
    size_px: float  # how close two dots must be to count as one ball


def _same_ball(
    found: Sequence[Candidate], sizes: Sequence[float], x: float, y: float, size: float
) -> int | None:
    """The candidate already found that (x, y) is on, if any: closer than either's size."""
    for i, (c, other) in enumerate(zip(found, sizes, strict=True)):
        if np.hypot(x - c.x, y - c.y) <= max(size, other):
            return i
    return None


def candidates(
    dets: MatchDetections, stage: BallStage, model: ModelDots | None = None
) -> dict[int, list[Candidate]]:
    """Ball candidates per frame. Two on one ball (closer than its size) count once: the more
    confident detector box, which a model dot on it may let start a track, and whose score
    becomes the higher of the two."""
    out: dict[int, list[Candidate]] = {}
    for frame in dets.frames:
        balls = sorted(
            (
                d
                for d in dets.by_frame.get(frame, [])
                if d.kind == "ball" and d.score >= stage.keep_score
            ),
            key=lambda d: -d.score,
        )
        found: list[Candidate] = []
        sizes: list[float] = []
        for d in balls:
            size = max(d.box.w, d.box.h)
            if _same_ball(found, sizes, d.box.cx, d.box.cy, size) is None:
                found.append(Candidate(d.box.cx, d.box.cy, d.score, d.score >= stage.start_score))
                sizes.append(size)
        if model is not None:
            dots = sorted(
                (p for p in model.by_frame.get(frame, ()) if p[2] >= model.keep_score),
                key=lambda p: -p[2],
            )
            for x, y, score in dots:
                starts = score >= model.start_score
                i = _same_ball(found, sizes, x, y, model.size_px)
                if i is None:
                    found.append(Candidate(x, y, score, starts))
                    sizes.append(model.size_px)
                else:
                    c = found[i]
                    found[i] = c._replace(score=max(c.score, score), starts=c.starts or starts)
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
        return sum(p.score for p in self.points)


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
            for ci, c in enumerate(found):
                off = float(np.hypot(c.x - guess[0], c.y - guess[1]))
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
            t.kalman.update(frame - t.last, found[ci].x, found[ci].y)
            t.frames.append(frame)
            t.points.append(found[ci])
        for ci, c in enumerate(found):
            if ci not in used_c and c.starts:
                k = Kalman(c.x, c.y, stage.kalman.accel_px, stage.kalman.measure_px)
                active.append(BallTrack([frame], [c], k))
    done += active
    return sorted(done, key=lambda t: t.frames[0])


@dataclass(frozen=True)
class Chosen:
    tracks: list[BallTrack]  # the path: in time order, not overlapping
    dropped_short: int
    dropped_off_path: int


def _join(a: BallTrack, b: BallTrack, stage: BallStage) -> int | None:
    """How many of a's last sightings to drop so that b can follow a on the path, or None if it
    can't: the ball must be able to get from where a was last to where b starts
    (`max_speed_px`). Around a kick, the old track may pick up a few more sightings after the
    new one starts (a shoe, or a model dot apart from the detector's box): then a ends where b
    starts, if enough of it is left to be a track (`min_frames`). Dropping them all would lose
    seconds of ball on one side of the kick."""
    keep = bisect_left(a.frames, b.frames[0])
    if keep < min(len(a.frames), stage.min_frames):
        return None
    pa, pb = a.points[keep - 1], b.points[0]
    if np.hypot(pb.x - pa.x, pb.y - pa.y) > stage.max_speed_px * (b.frames[0] - a.frames[keep - 1]):
        return None
    return len(a.frames) - keep


def chain(tracks: list[BallTrack], stage: BallStage) -> Chosen:
    """The path of tracks with the most evidence (a longest path over tracks in time order).
    After a gap long enough for the ball to cross the picture, any track can follow. A track
    that runs on past the start of the next one is cut there (`_join`)."""
    long = sorted(
        (t for t in tracks if len(t.frames) >= stage.min_frames), key=lambda t: t.frames[0]
    )
    best: list[float] = []
    before: list[int | None] = []
    cut: list[int] = []  # how many of the previous track's last sightings the path drops
    for i, t in enumerate(long):
        score, prev, drop = 0.0, None, 0
        for j in range(i):
            if best[j] <= score:
                continue
            d = _join(long[j], t, stage)
            if d is None:
                continue
            s = best[j] - sum(p.score for p in long[j].points[len(long[j].points) - d :])
            if s > score:
                score, prev, drop = s, j, d
        best.append(score + t.evidence)
        before.append(prev)
        cut.append(drop)
    path: list[BallTrack] = []
    i = int(np.argmax(best)) if best else None
    drop = 0
    while i is not None:
        t = long[i]
        if drop:
            t = BallTrack(t.frames[:-drop], t.points[:-drop], t.kalman)
        path.append(t)
        drop = cut[i]
        i = before[i]
    path.reverse()
    return Chosen(path, len(tracks) - len(long), len(long) - len(path))


def ball_rows(
    chosen: list[BallTrack],
    frames: list[int],
    fps: float,
    stage: BallStage,
    within_tracks: bool = False,
) -> list[dict[str, Any]]:
    """One row per processed frame, in the shape of `schemas.internal.BallRow`. With
    `within_tracks`, gaps are filled only between two sightings of one track."""
    seen: dict[int, Candidate] = {}
    owner: dict[int, int] = {}
    for i, t in enumerate(chosen):
        seen.update(zip(t.frames, t.points, strict=True))
        owner.update(dict.fromkeys(t.frames, i))
    order = sorted(seen)
    filled: dict[int, tuple[float, float]] = {}
    max_gap = round(stage.max_gap_s * fps)
    for a, b in pairwise(order):
        span = b - a
        if span <= 1 or span > max_gap or (within_tracks and owner[a] != owner[b]):
            continue
        pa, pb = seen[a], seen[b]
        if np.hypot(pb.x - pa.x, pb.y - pa.y) > stage.max_speed_px * span:
            continue
        for f in range(a + 1, b):
            w = (f - a) / span
            filled[f] = (pa.x + w * (pb.x - pa.x), pa.y + w * (pb.y - pa.y))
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
            row["img_x"], row["img_y"], row["conf"] = seen[f].x, seen[f].y, seen[f].score
        elif f in filled:
            row["img_x"], row["img_y"] = filled[f]
            row["interpolated"] = True
        else:
            row["in_gap"] = True
        rows.append(row)
    return rows
