"""Positions stage (`saha run-match <id> --stage positions`, configs/positions.yaml): the people the
track stage kept, and the ball, placed on the pitch in meters with the fitted cameras
(pitch/fit.py). People who aren't on the turf (the bench, spectators, staff) are dropped.

A person is placed where the bottom middle of their box (the feet) meets the turf, unless the feet
can't be trusted: then where the top middle of their box (the head) is, `head_height_m` above
the turf. That is rough: a person shorter or taller than that is placed a little too far or too
near, by about 10% of their distance from the camera per 0.17 m. Each box gets a status:

- `on_turf`: the feet are on the pitch, clear of the near boards. Placed by the feet; kept.
- `near_boards`: the feet are within `near_band_m` of the strip the near boards hide from the
  phone (`near_hidden_m` of the mounting), or past the near boards. A spectator behind the boards
  looks just like a player standing at them there, as the boards hide both one's feet. Their heads
  tell them apart: placed by the head, kept if it is over the turf (`head_inside_m` or more in
  from the near boards).
- `cut`: the box touches the bottom of the picture, so the feet are out of frame: a player close
  to the camera, or someone at the boards by the camera. Placed and kept as `near_boards`.
- `outside`: the feet are more than `margin_m` past the far or end boards or a rounded corner
  (`corner_radius_m` in the pitch config), or above the horizon:
  a spectator in the stands, or a player whose feet are hidden behind someone. Placed by the
  head, and kept only in a player's track: one with its feet on the turf for at least
  `min_on_turf_s` and for `min_on_turf_share` of the boxes whose feet show.
- `no_camera`: the frame has no fitted camera. Not placed, not kept.

Each track is smoothed over time. A position counts by how precise it is; feet that may be
hidden behind someone nearer (`feet_hidden`) count much less (`smooth_hidden_m`), since the
box then ends above them and the person is placed metres too far. Where its dot would have to move impossibly fast, to a spot
metres away, and the head moves as far, the tracker has swapped two people (two players
crossing in a crowd, or one leaving the picture as another comes in): the track is cut there
into pieces (`split_*`), and each piece is smoothed on its own. M4 names pieces, not tracks.

The ball is placed with its centre `ball_height_m` above the turf: exact on the ground; a ball
in the air is placed too far from the camera. Only a confident stretch of the track stage's
sightings is trusted (`ball_min_median_conf`); a weak one (a shoe, a painted spot) counts as
lost. On the turf the ball is smoothed over time like a player. Across a stretch in the air or
lost (often a high ball the camera didn't follow), it is shown on the straight line from where
it was last on the turf to where it was next, for up to `ball_bridge_max_s`.

Visibility (the brief's 4.3: how much running the camera can see). Per-player visibility needs
to know who is who (M4); until then the stage measures the average over the players, which is
the same thing averaged: each frame's players (and goalkeepers) kept on the turf, at most the
number on the pitch (2 x the rules' `players_per_team`), over that number, averaged over the
frames with a camera. Also with only the frames whose camera isn't flagged counted as seen, and
the share of the pitch in the picture: per square of `coverage_cell_m`, on every
`coverage_every_n_frames`-th frame, drawn in coverage.png.

data/matches/<match_id>/positions/
    people.parquet   one row per box the track stage kept: frame, track_id, piece (0, 1, ...:
                     the track cut where the tracker swapped two people), role, x_m, y_m
                     (smoothed per piece; nan when not placed), speed_mps, raw_x_m, raw_y_m,
                     sigma_m, feet_hidden (maybe behind someone nearer), status, kept (on
                     the turf), camera confidence and flag
    ball.parquet     one row per frame: frame, x_m, y_m (where to show the ball: smoothed,
                     or bridged; nan when unknown), seen (a trusted sighting), weak (a sighting
                     not trusted), in_air, raw_x_m, raw_y_m (as if on the turf, every
                     sighting), interpolated, sight_x0_m .. sight_y1_m (a ball in the air
                     not shown: its line of sight over the pitch), camera confidence and flag
    positions.json   counts per status, visibility, the settings, the inputs
    coverage.png     how often each part of the pitch is in the picture
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field

from saha_ml.config import ConfigModel, load_config
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir

INFO = "positions.json"
PEOPLE = "people.parquet"
BALL = "ball.parquet"
COVERAGE = "coverage.png"
STATUSES = ("on_turf", "near_boards", "outside", "cut", "no_camera")
PLAYER_ROLES = ("player", "goalkeeper")
# The reference sequential ramp (blue, light -> dark: rarely -> always in the picture).
RAMP = ["cce3fd", "b6d5f8", "9dc8f7", "84b9f3", "6aabf1", "519ced", "338ced", "257de0",
        "2370cd", "1b64be", "1757ac", "0f4a96", "0e3d7e"]  # fmt: skip


class PositionsConfig(ConfigModel):
    edge_px: float = Field(ge=0)
    margin_m: float = Field(ge=0)
    near_band_m: float = Field(ge=0)
    head_height_m: float = Field(gt=0)
    head_inside_m: float
    min_on_turf_s: float = Field(ge=0)
    min_on_turf_share: float = Field(ge=0, le=1)
    ball_height_m: float = Field(ge=0)
    ball_margin_m: float = Field(ge=0)
    ball_max_speed_mps: float = Field(gt=0)
    ball_air_merge_s: float = Field(ge=0)
    ball_bridge_max_s: float = Field(ge=0)
    ball_min_median_conf: float = Field(ge=0, le=1)
    ball_smooth_px: float = Field(gt=0)
    ball_smooth_velocity_mps: float = Field(gt=0)
    smooth_box_px: float = Field(gt=0)
    smooth_min_m: float = Field(gt=0)
    smooth_head_share: float = Field(ge=0)
    smooth_velocity_mps: float = Field(gt=0)
    smooth_outlier_sigma: float = Field(gt=0)
    smooth_iterations: int = Field(ge=1)
    smooth_hidden_m: float = Field(ge=0)
    split_speed_mps: float = Field(gt=0)
    split_min_m: float = Field(ge=0)
    split_window_s: float = Field(gt=0)
    coverage_cell_m: float = Field(gt=0)
    coverage_every_n_frames: int = Field(ge=1)


def load_positions_config() -> PositionsConfig:
    return load_config("positions", PositionsConfig)


def positions_dir(match_id: str) -> Path:
    return match_dir(match_id) / "positions"


def place_people(
    frame: np.ndarray,
    boxes: np.ndarray,
    track: np.ndarray,
    fit: Any,
    height: int,
    fps: float,
    cfg: PositionsConfig,
    pitch: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boxes (N, 4: x1, y1, x2, y2) at video frames `frame` of tracks `track`: where they stand
    on the pitch (N, 2; nan where not placed), status index into STATUSES (N,), and kept (N,)."""
    xy, status, over_turf = box_status(frame, boxes, fit, height, cfg, pitch)
    return xy, status, keep_boxes(status, over_turf, track, fps, cfg)


def box_status(
    frame: np.ndarray,
    boxes: np.ndarray,
    fit: Any,
    height: int,
    cfg: PositionsConfig,
    pitch: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each box's place on the pitch (nan where not placed), status (index into STATUSES), and
    whether its head is over the turf (see the module's notes)."""
    from saha_ml.pitch.geometry import to_pitch

    on_turf, near, outside, cut = (STATUSES.index(s) for s in STATUSES[:4])
    n = len(frame)
    xy = np.full((n, 2), np.nan)
    status = np.full(n, STATUSES.index("no_camera"))
    over_turf = np.zeros(n, bool)
    which = np.where(frame < len(fit.which), fit.which[np.minimum(frame, len(fit.which) - 1)], -1)
    middle = (boxes[:, 0] + boxes[:, 2]) / 2
    feet_px = np.column_stack([middle, boxes[:, 3]])
    head_px = np.column_stack([middle, boxes[:, 1]])

    r = pitch.corner_radius

    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # at most margin_m past the boards (the corners rounded); behind the near boards' straight
        # part is the near band's, not outside: the feet there are hidden
        with np.errstate(invalid="ignore"):
            near_side = (y < pitch.width / 2) & (x >= r) & (x <= pitch.length - r)
            return (pitch.past_boards(x, y) <= cfg.margin_m) | near_side

    for mi, m in enumerate(fit.mountings):
        rows = np.flatnonzero(which == mi)
        if not len(rows):
            continue
        params = fit.params[frame[rows]]
        feet, f_hit = (a[:, 0] for a in to_pitch(feet_px[rows, None, :], params, m))
        head, h_hit = (
            a[:, 0] for a in to_pitch(head_px[rows, None, :], params, m, z=cfg.head_height_m)
        )
        st = np.where(f_hit & inside(*feet.T), on_turf, outside)
        st[(st == on_turf) & (feet[:, 1] < m.near_hidden_m + cfg.near_band_m)] = near
        st[boxes[rows, 3] >= height - cfg.edge_px] = cut
        status[rows] = st
        over_turf[rows] = h_hit & inside(*head.T) & (head[:, 1] >= cfg.head_inside_m)
        xy[rows[h_hit]] = head[h_hit]
        by_feet = st == on_turf
        xy[rows[by_feet]] = feet[by_feet]
    return xy, status, over_turf


def place_sigma(
    frame: np.ndarray,
    boxes: np.ndarray,
    status: np.ndarray,
    xy: np.ndarray,
    fit: Any,
    cfg: PositionsConfig,
    hidden: np.ndarray | None = None,
) -> np.ndarray:
    """How uncertain each placed position is (m): `smooth_box_px` pixels of the row it was
    placed from (the feet, or the head) at that spot on the pitch; for a head, also
    `smooth_head_share` of the distance from the camera (people aren't all `head_height_m`
    tall); for feet that may be `hidden` behind someone nearer, also `smooth_hidden_m`; at
    least `smooth_min_m`. Far from the camera a pixel is a lot of pitch."""
    from saha_ml.pitch.geometry import to_pitch

    sigma = np.full(len(frame), np.nan)
    which = np.where(frame < len(fit.which), fit.which[np.minimum(frame, len(fit.which) - 1)], -1)
    middle = (boxes[:, 0] + boxes[:, 2]) / 2
    by_feet = status == STATUSES.index("on_turf")
    for mi, m in enumerate(fit.mountings):
        for feet in (True, False):
            rows = np.flatnonzero((which == mi) & np.isfinite(xy[:, 0]) & (by_feet == feet))
            if not len(rows):
                continue
            z = 0.0 if feet else cfg.head_height_m
            v = boxes[rows, 3] if feet else boxes[rows, 1]
            params = fit.params[frame[rows]]
            a, ha = to_pitch(np.column_stack([middle[rows], v])[:, None], params, m, z=z)
            b, hb = to_pitch(np.column_stack([middle[rows], v + 1])[:, None], params, m, z=z)
            per_px = np.where(ha[:, 0] & hb[:, 0], np.hypot(*(b - a)[:, 0].T), 1e3)
            s = cfg.smooth_box_px * per_px
            if not feet:
                dist = np.hypot(*(xy[rows] - np.asarray(m.position[:2])).T)
                s = np.hypot(s, cfg.smooth_head_share * dist)
            elif hidden is not None:
                s = np.where(hidden[rows], np.hypot(s, cfg.smooth_hidden_m), s)
            sigma[rows] = np.hypot(s, cfg.smooth_min_m)
    return sigma


def feet_hidden(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Whether each box's feet (the middle of its bottom edge) fall inside the box of someone
    nearer the camera (a lower bottom edge) in the same frame: they may be hidden behind that
    person, so the box ends higher than the feet and the person is placed too far. Often they
    aren't (two people close together): about half the time, by eye on 2026-11-11."""
    out = np.zeros(len(frame), bool)
    order = np.argsort(frame, kind="stable")
    f = frame[order]
    starts = np.r_[0, np.flatnonzero(np.diff(f)) + 1] if len(f) else np.array([], int)
    ends = np.r_[starts[1:], len(f)] if len(f) else np.array([], int)
    for a, b in zip(starts, ends, strict=True):
        if b - a < 2:
            continue
        rows = order[a:b]
        x1, y1, x2, y2 = boxes[rows].T
        cx = (x1 + x2) / 2
        inside = (
            (cx[:, None] > x1[None]) & (cx[:, None] < x2[None])
            & (y2[:, None] > y1[None]) & (y2[:, None] < y2[None])
        )  # fmt: skip
        np.fill_diagonal(inside, False)
        out[rows] = inside.any(1)
    return out


def _rts(
    starts: np.ndarray,
    lengths: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    r: np.ndarray,
    q: float,
    v0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """A constant-velocity Kalman filter and Rauch-Tung-Striebel smoother over many tracks at
    once: observations z (M, 2) at times t (M,) with variances r (M,), each track a run
    [start, start + length) of them. The velocity wanders by sqrt(q) m/s per second (white
    acceleration, the same on both axes). Returns smoothed positions and velocities (M, 2)."""
    n = len(t)
    mf = np.zeros((n, 2, 2))  # filtered (axis, [position, velocity])
    pf = np.zeros((n, 2, 2))  # its covariance ([position, velocity]^2), shared by both axes
    mp = np.zeros((n, 2, 2))  # predicted
    pp = np.zeros((n, 2, 2))
    dts = np.zeros(n)
    for k in range(int(lengths.max(initial=0))):
        i = starts[lengths > k] + k
        if k == 0:
            mp[i, :, 0], mp[i, :, 1] = z[i], 0.0
            pp[i] = [[1e6, 0.0], [0.0, v0**2]]
        else:
            dt = t[i] - t[i - 1]
            dts[i] = dt
            m0, p0 = mf[i - 1], pf[i - 1]
            mp[i, :, 0] = m0[:, :, 0] + dt[:, None] * m0[:, :, 1]
            mp[i, :, 1] = m0[:, :, 1]
            a, b, d = p0[:, 0, 0], p0[:, 0, 1], p0[:, 1, 1]
            pp[i, 0, 0] = a + 2 * dt * b + dt**2 * d + q * dt**3 / 3
            pp[i, 0, 1] = pp[i, 1, 0] = b + dt * d + q * dt**2 / 2
            pp[i, 1, 1] = d + q * dt
        s = pp[i, 0, 0] + r[i]
        gain = pp[i, :, 0] / s[:, None]  # (k, 2)
        innov = z[i] - mp[i, :, 0]  # (k, 2 axes)
        mf[i] = mp[i] + innov[:, :, None] * gain[:, None, :]
        pf[i] = pp[i] - gain[:, :, None] * gain[:, None, :] * s[:, None, None]
    ms = mf.copy()
    for k in range(int(lengths.max(initial=0)) - 2, -1, -1):
        i = starts[lengths > k + 1] + k
        nx = i + 1
        dt = dts[nx]
        p, q2 = pf[i], pp[nx]
        # G = P F^T inv(Pp), F = [[1, dt], [0, 1]]
        pft = np.stack([p[:, :, 0] + dt[:, None] * p[:, :, 1], p[:, :, 1]], -1)  # (k, 2, 2): P F^T
        det = q2[:, 0, 0] * q2[:, 1, 1] - q2[:, 0, 1] ** 2
        inv = (
            np.stack(
                [
                    np.stack([q2[:, 1, 1], -q2[:, 0, 1]], -1),
                    np.stack([-q2[:, 1, 0], q2[:, 0, 0]], -1),
                ],
                1,
            )
            / det[:, None, None]
        )
        gain = pft @ inv
        ms[i] = mf[i] + np.einsum("kij,kaj->kai", gain, ms[nx] - mp[nx])
    return ms[:, :, 0], ms[:, :, 1]


def smooth_tracks(
    track: np.ndarray,
    frame: np.ndarray,
    xy: np.ndarray,
    sigma: np.ndarray,
    fps: float,
    cfg: PositionsConfig,
    velocity_mps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Each track's positions smoothed over time (N, 2; nan where not placed) and its speed
    (m/s): `_rts` with each position's uncertainty `sigma`, robustly, `smooth_iterations` times:
    a position far from the smoothed path (`smooth_outlier_sigma`) counts less (Cauchy), so a
    one-frame jump (a foot lifted, someone in front) is ignored. The velocity wanders by
    `velocity_mps` per second (default: a player's, `smooth_velocity_mps`)."""
    out = np.full((len(track), 2), np.nan)
    speed = np.full(len(track), np.nan)
    have = np.isfinite(xy[:, 0]) & np.isfinite(sigma)
    order = np.lexsort((frame, track))
    order = order[have[order]]
    if not len(order):
        return out, speed
    starts = np.r_[0, np.flatnonzero(np.diff(track[order])) + 1]
    lengths = np.diff(np.r_[starts, len(order)])
    t = frame[order] / fps
    z = xy[order]
    r = sigma[order] ** 2
    w = np.ones(len(order))
    v = cfg.smooth_velocity_mps if velocity_mps is None else velocity_mps
    for _ in range(cfg.smooth_iterations):
        pos, vel = _rts(starts, lengths, t, z, r / w, v**2, v)
        d2 = ((z - pos) ** 2).sum(1) / (2 * r)
        w = 1 / (1 + d2 / cfg.smooth_outlier_sigma**2)
    out[order] = pos
    speed[order] = np.hypot(*vel.T)
    return out, speed


def trusted_ball(
    interpolated: np.ndarray, conf: np.ndarray, seen: np.ndarray, cfg: PositionsConfig
) -> np.ndarray:
    """Which of the track stage's ball sightings to trust: those in a stretch (frames in a row
    with a ball) whose detections have a median confidence of at least `ball_min_median_conf`.
    The real ball comes in long confident stretches; a shoe, a painted spot or a ball in the
    stands, in short or weak ones."""
    out = np.zeros(len(seen), bool)
    idx = np.flatnonzero(seen)
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if not len(run):
            continue
        c = conf[run][~interpolated[run] & np.isfinite(conf[run])]
        out[run] = len(c) > 0 and float(np.median(c)) >= cfg.ball_min_median_conf
    return out


def ball_air(
    frames: np.ndarray, xy: np.ndarray, fps: float, cfg: PositionsConfig, pitch: Any
) -> np.ndarray:
    """Which of the ball's positions (placed as if on the turf) are of a ball in the air, or
    unknown (nan). A ball in the air is placed too far from the camera: past the boards
    (`ball_margin_m`), over the horizon, or rushing away faster than `ball_max_speed_mps`.
    Stretches less than `ball_air_merge_s` apart are one."""
    n = len(frames)
    if not n:
        return np.zeros(0, bool)
    x, y = xy[:, 0], xy[:, 1]
    with np.errstate(invalid="ignore"):
        air = ~np.isfinite(x) | (pitch.past_boards(x, y) > cfg.ball_margin_m)
        # speed between placed positions, across any lost frames between them
        ok = np.flatnonzero(np.isfinite(x))
        gap = np.diff(frames[ok]) / fps
        fast = np.hypot(*np.diff(xy[ok], axis=0).T) / gap > cfg.ball_max_speed_mps
    near = gap <= cfg.ball_air_merge_s
    air[ok[1:][fast & near]] = True
    air[ok[:-1][fast & near]] = True
    # join stretches in the air that are close in time
    idx = np.flatnonzero(air)
    for a, b in pairwise(idx):
        if b - a > 1 and (frames[b] - frames[a]) / fps < cfg.ball_air_merge_s:
            air[a:b] = True
    return air


def bridge_gaps(frames: np.ndarray, xy: np.ndarray, fps: float, max_s: float) -> np.ndarray:
    """`xy` with each stretch of unknown (nan) positions of at most `max_s` between two known
    ones filled in on the straight line between them."""
    shown = xy.copy()
    gone = np.flatnonzero(~np.isfinite(xy[:, 0]))
    for run in np.split(gone, np.flatnonzero(np.diff(gone) > 1) + 1):
        if not len(run):
            continue
        a, b = run[0] - 1, run[-1] + 1
        if a < 0 or b >= len(frames) or (frames[b] - frames[a]) / fps > max_s:
            continue
        w = ((frames[run] - frames[a]) / (frames[b] - frames[a]))[:, None]
        shown[run] = (1 - w) * xy[a] + w * xy[b]
    return shown


def ball_in_air(
    frames: np.ndarray,
    xy: np.ndarray,
    fps: float,
    cfg: PositionsConfig,
    pitch: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """`ball_air`, and where to show the ball: its place on the turf, and across a stretch in
    the air or lost of at most `ball_bridge_max_s`, the straight line from where it was last on
    the turf to where it was next (nan beyond that). A lost frame comes back as in the air: the
    caller knows which frames had no ball at all."""
    air = ball_air(frames, xy, fps, cfg, pitch)
    ground = xy.copy()
    ground[air] = np.nan
    return air, bridge_gaps(frames, ground, fps, cfg.ball_bridge_max_s)


def ball_sigma(frames: np.ndarray, pix: np.ndarray, fit: Any, cfg: PositionsConfig) -> np.ndarray:
    """How uncertain each ball position is (m): `ball_smooth_px` pixels of its row at that spot
    on the pitch, at least `smooth_min_m`."""
    from saha_ml.pitch.geometry import to_pitch

    sigma = np.full(len(frames), np.nan)
    which = np.where(frames < len(fit.which), fit.which[np.minimum(frames, len(fit.which) - 1)], -1)
    for mi, m in enumerate(fit.mountings):
        rows = np.flatnonzero((which == mi) & np.isfinite(pix[:, 0]))
        if not len(rows):
            continue
        params = fit.params[frames[rows]]
        z = cfg.ball_height_m
        a, ha = to_pitch(pix[rows, None, :], params, m, z=z)
        b, hb = to_pitch((pix[rows] + [0.0, 1.0])[:, None, :], params, m, z=z)
        per_px = np.where(ha[:, 0] & hb[:, 0], np.hypot(*(b - a)[:, 0].T), np.nan)
        sigma[rows] = np.maximum(cfg.ball_smooth_px * per_px, cfg.smooth_min_m)
    return sigma


def place_ball(
    frames: np.ndarray,
    pix: np.ndarray,
    interpolated: np.ndarray,
    conf: np.ndarray,
    fit: Any,
    fps: float,
    cfg: PositionsConfig,
    pitch: Any,
) -> dict[str, np.ndarray]:
    """The ball on the pitch, frame by frame (rows of the track stage's ball path, pixels nan
    where it has none): placed as if on the turf (`raw`); `seen` where its sighting is trusted
    (`trusted_ball`); in the air (`ball_air`); smoothed on the turf (each stretch on the turf
    its own track, the ball's velocity wandering by `ball_smooth_velocity_mps` per second); and
    `shown`: that, with stretches in the air, lost or not trusted of at most
    `ball_bridge_max_s` bridged (`bridge_gaps`)."""
    from saha_ml.pitch.geometry import to_pitch

    has = np.isfinite(pix[:, 0])
    raw = np.full((len(frames), 2), np.nan)
    which = np.where(frames < len(fit.which), fit.which[np.minimum(frames, len(fit.which) - 1)], -1)
    for mi, m in enumerate(fit.mountings):
        rows = np.flatnonzero((which == mi) & has)
        if len(rows):
            g, h = to_pitch(pix[rows, None, :], fit.params[frames[rows]], m, z=cfg.ball_height_m)
            raw[rows[h[:, 0]]] = g[h[:, 0], 0]
    seen = trusted_ball(interpolated, conf, has, cfg)
    trusted = np.where(seen[:, None], raw, np.nan)
    air = ball_air(frames, trusted, fps, cfg, pitch)
    ground = seen & ~air & np.isfinite(trusted[:, 0])
    stretch = np.cumsum(np.r_[True, np.diff(ground.astype(int)) != 0])
    smooth = np.full_like(raw, np.nan)
    if ground.any():
        sigma = ball_sigma(frames[ground], pix[ground], fit, cfg)
        smooth[ground], _ = smooth_tracks(
            stretch[ground], frames[ground], trusted[ground], sigma, fps, cfg,
            cfg.ball_smooth_velocity_mps,
        )  # fmt: skip
    return {
        "raw": raw,
        "seen": seen,
        "in_air": air & seen,
        "smooth": smooth,
        "shown": bridge_gaps(frames, smooth, fps, cfg.ball_bridge_max_s),
    }


def sight_lines(
    frames: np.ndarray,
    pix: np.ndarray,
    show: np.ndarray,
    fit: Any,
    cfg: PositionsConfig,
    pitch: Any,
    step_m: float = 0.05,
    reach_m: float = 120.0,
) -> np.ndarray:
    """For each row with `show`, the camera's line of sight to the ball over the pitch, seen
    from above (n, 4: x0, y0, x1, y1 m; nan elsewhere): from where it enters the turf's outline
    to where it leaves it, or meets the turf (`ball_height_m` up) if that is sooner. One camera
    knows the direction to a ball in the air, not how far or how high it is: it is somewhere on
    this line. Working out where failed (docs/evaluation.md)."""
    from saha_ml.pitch.geometry import rays, to_pitch

    out = np.full((len(frames), 4), np.nan)
    which = np.where(frames < len(fit.which), fit.which[np.minimum(frames, len(fit.which) - 1)], -1)
    s = np.arange(0.0, reach_m, step_m)
    for mi, m in enumerate(fit.mountings):
        rows = np.flatnonzero((which == mi) & show & np.isfinite(pix[:, 0]))
        if not len(rows):
            continue
        params = fit.params[frames[rows]]
        d = rays(pix[rows, None, :], params, m)[:, 0, :2]
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        c = np.asarray(m.position[:2], float)
        g, hit = to_pitch(pix[rows, None, :], params, m, z=cfg.ball_height_m)
        far = np.where(hit[:, 0], np.hypot(*(g[:, 0] - c).T), reach_m)
        px = c[0] + s[None, :] * u[:, :1]
        py = c[1] + s[None, :] * u[:, 1:]
        inside = (pitch.past_boards(px, py) <= 0) & (s[None, :] <= far[:, None])
        ok = inside.any(1)
        first = np.argmax(inside, 1)
        last = inside.shape[1] - 1 - np.argmax(inside[:, ::-1], 1)
        k = np.flatnonzero(ok)
        out[rows[k]] = np.column_stack(
            [px[k, first[k]], py[k, first[k]], px[k, last[k]], py[k, last[k]]]
        )
    return out


def keep_boxes(
    status: np.ndarray,
    over_turf: np.ndarray,
    track: np.ndarray,
    fps: float,
    cfg: PositionsConfig,
) -> np.ndarray:
    """Which boxes are of people on the turf (see the module's notes)."""
    on_turf, near, outside, cut = (STATUSES.index(s) for s in STATUSES[:4])
    _, idx = np.unique(track, return_inverse=True)
    n_on = np.bincount(idx, status == on_turf)[idx]
    n_feet = np.bincount(idx, np.isin(status, [on_turf, near, outside]))[idx]
    player = (n_on >= round(cfg.min_on_turf_s * fps)) & (n_on >= cfg.min_on_turf_share * n_feet)
    return (
        (status == on_turf)
        | (np.isin(status, [near, cut]) & over_turf)
        | ((status == outside) & player)
    )


def head_positions(
    frame: np.ndarray, boxes: np.ndarray, fit: Any, cfg: PositionsConfig
) -> np.ndarray:
    """Where each box's person stands by the head (the top middle, `head_height_m` up): rough,
    but it doesn't depend on the feet showing. nan where it can't be placed."""
    from saha_ml.pitch.geometry import to_pitch

    out = np.full((len(frame), 2), np.nan)
    which = np.where(frame < len(fit.which), fit.which[np.minimum(frame, len(fit.which) - 1)], -1)
    head_px = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]])
    for mi, m in enumerate(fit.mountings):
        rows = np.flatnonzero(which == mi)
        if len(rows):
            g, h = to_pitch(head_px[rows, None, :], fit.params[frame[rows]], m, z=cfg.head_height_m)
            out[rows[h[:, 0]]] = g[h[:, 0], 0]
    return out


def split_tracks(
    track: np.ndarray,
    frame: np.ndarray,
    smooth: np.ndarray,
    speed: np.ndarray,
    head: np.ndarray,
    fps: float,
    cfg: PositionsConfig,
) -> np.ndarray:
    """A piece number per box (0, 1, ... within its track): each track is cut where the tracker
    most likely swapped two people. There its smoothed dot moves faster than `split_speed_mps`
    and ends at least `split_min_m` from where it was, and so does the person's head (medians
    over `split_window_s` before and after the fast stretch). With the head, a person whose
    feet were hidden behind someone nearer, and so placed too far for a while, isn't cut: their
    head stays put. Two people swapped side by side aren't found here either (M4: their kits)."""
    piece = np.zeros(len(track), np.int32)
    w = round(cfg.split_window_s * fps)
    order = np.lexsort((frame, track))
    starts = np.r_[0, np.flatnonzero(np.diff(track[order])) + 1] if len(order) else []
    ends = np.r_[starts[1:], len(order)] if len(order) else []
    for a, b in zip(starts, ends, strict=True):
        rows = order[a:b]
        f, v = frame[rows], speed[rows]
        fast = np.flatnonzero(np.isfinite(v) & (v > cfg.split_speed_mps))
        if not len(fast):
            continue
        cuts = []
        for run in np.split(fast, np.flatnonzero(np.diff(f[fast]) > 3) + 1):
            f0, f1 = f[run[0]], f[run[-1]]
            before = (f >= f0 - w) & (f < f0)
            after = (f > f1) & (f <= f1 + w)

            def moved(xy: np.ndarray, before=before, after=after) -> float:
                b0 = before & np.isfinite(xy[:, 0])
                a0 = after & np.isfinite(xy[:, 0])
                if b0.sum() < 3 or a0.sum() < 3:
                    return 0.0
                return float(np.hypot(*(np.median(xy[a0], 0) - np.median(xy[b0], 0))))

            if moved(smooth[rows]) >= cfg.split_min_m and moved(head[rows]) >= cfg.split_min_m:
                cuts.append(f[run[np.argmax(v[run])]])
        for c in cuts:
            piece[rows[f >= c]] += 1
    return piece


def players_seen(
    frame: np.ndarray,
    role: np.ndarray,
    kept: np.ndarray,
    xy: np.ndarray,
    fit: Any,
    on_pitch: int,
) -> dict[str, Any]:
    """The average per-player visibility (see the module's notes)."""
    n = len(fit.which)
    camera = np.flatnonzero(fit.which >= 0)
    if not len(camera):
        return {"players_on_pitch": on_pitch, "frames": 0}
    player = np.isin(role, PLAYER_ROLES) & kept & np.isfinite(xy[:, 0]) & (frame < n)
    per_frame = np.bincount(frame[player], minlength=n)[:n][camera]
    good = ~fit.flagged[camera]
    seen = np.minimum(per_frame, on_pitch)
    return {
        "players_on_pitch": on_pitch,
        "frames": len(camera),
        "player_visibility": float(seen.mean() / on_pitch),
        "player_visibility_good_camera": float((seen * good).mean() / on_pitch),
        "players_per_frame_median": float(np.median(per_frame)),
        "frames_over_on_pitch_share": float((per_frame > on_pitch).mean()),
        "frames_flagged_share": float((~good).mean()),
    }


def zone_names(length: float, width: float) -> list[tuple[str, tuple[float, float, float, float]]]:
    """The pitch in thirds along its length and halves across it: (name, (x0, x1, y0, y1))."""
    t = length / 3
    return [
        (f"{side} third, {half} half", (i * t, (i + 1) * t, y0, y1))
        for i, side in enumerate(("left", "middle", "right"))
        for half, y0, y1 in (("near", 0.0, width / 2), ("far", width / 2, width))
    ]


def pitch_coverage(fit: Any, pitch: Any, size: tuple[int, int], cfg: PositionsConfig) -> dict:
    """How often each square of the pitch is in the picture, over every
    `coverage_every_n_frames`-th frame with a camera: the grid (rows from the near boards) and
    the share per zone."""
    from saha_ml.pitch.geometry import project

    cell = cfg.coverage_cell_m
    xs = np.arange(cell / 2, pitch.length, cell)
    ys = np.arange(cell / 2, pitch.width, cell)
    gx, gy = np.meshgrid(xs, ys)
    turf = pitch.past_boards(gx, gy) <= 0  # not the squares behind a rounded corner
    points = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    frames = np.flatnonzero(fit.which >= 0)[:: cfg.coverage_every_n_frames]
    seen = np.zeros(gx.size)
    for mi, m in enumerate(fit.mountings):
        mine = frames[fit.which[frames] == mi]
        for chunk in np.array_split(mine, max(1, len(mine) // 200)):
            if not len(chunk):
                continue
            uv, front = project(points[None], fit.params[chunk], m)
            inside = (
                front
                & (uv[..., 0] >= 0)
                & (uv[..., 0] < size[0])
                & (uv[..., 1] >= 0)
                & (uv[..., 1] < size[1])
            )
            seen += inside.sum(0)
    grid = (seen / max(len(frames), 1)).reshape(gx.shape)
    grid[~turf] = np.nan
    zones = {}
    for name, (x0, x1, y0, y1) in zone_names(pitch.length, pitch.width):
        mask = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1) & turf
        zones[name] = float(grid[mask].mean())
    return {
        "cell_m": cell,
        "frames": len(frames),
        "pitch_in_picture": float(np.nanmean(grid)),
        "zones": zones,
        "grid": grid,
    }


def coverage_image(coverage: dict, pitch: Any, title: str, px_per_m: int = 20) -> np.ndarray:
    """The coverage grid drawn on the pitch from above, near boards at the bottom."""
    import cv2

    grid = coverage["grid"]
    ramp = np.array([[int(h[i : i + 2], 16) for i in (4, 2, 0)] for h in RAMP], float)  # BGR
    pos = np.clip(np.nan_to_num(grid), 0, 1) * (len(ramp) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(ramp) - 1)
    colours = ramp[lo] + (pos - lo)[..., None] * (ramp[hi] - ramp[lo])
    colours[~np.isfinite(grid)] = 255  # behind a rounded corner: not turf
    cell = coverage["cell_m"]
    pad, top, bottom = 30, 56, 70
    w = round(pitch.length * px_per_m) + 2 * pad
    h = round(pitch.width * px_per_m) + top + bottom
    image = np.full((h, w, 3), 255, np.uint8)
    rows = cv2.resize(
        colours[::-1].astype(np.uint8),
        (round(pitch.length * px_per_m), round(pitch.width * px_per_m)),
        interpolation=cv2.INTER_NEAREST,
    )
    image[top : top + rows.shape[0], pad : pad + rows.shape[1]] = rows

    def px(xy: np.ndarray) -> np.ndarray:
        return np.round(
            np.column_stack([pad + xy[:, 0] * px_per_m, top + (pitch.width - xy[:, 1]) * px_per_m])
        ).astype(np.int32)

    ink, muted = (40, 40, 40), (110, 110, 110)
    for line in pitch.markings():
        cv2.polylines(image, [px(line)], False, muted, 1, cv2.LINE_AA)
    for name, (x0, x1, y0, y1) in zone_names(pitch.length, pitch.width):
        u, v = px(np.array([[(x0 + x1) / 2, (y0 + y1) / 2]]))[0]
        text = f"{100 * coverage['zones'][name]:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        org = (int(u - tw / 2), int(v + th / 2))
        cv2.putText(
            image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 5, cv2.LINE_AA
        )
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv2.LINE_AA)
    cv2.putText(image, title, (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        f"Share of frames each {cell:g} m square is in the picture; per zone, its average. "
        "Near boards (the camera's) at the bottom.",
        (pad, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, muted, 1, cv2.LINE_AA,
    )  # fmt: skip
    bar_w, y = 300, h - bottom + 24
    bar = np.linspace(0, len(ramp) - 1, bar_w)
    b_lo = np.floor(bar).astype(int)
    b_hi = np.minimum(b_lo + 1, len(ramp) - 1)
    strip = ramp[b_lo] + (bar - b_lo)[:, None] * (ramp[b_hi] - ramp[b_lo])
    image[y : y + 14, pad : pad + bar_w] = strip[None].astype(np.uint8)
    for frac, label in ((0, "never"), (0.5, "half the time"), (1, "always")):
        u = pad + round(frac * (bar_w - 1))
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        u = min(max(u - tw // 2, pad), pad + bar_w - tw)
        cv2.putText(image, label, (u, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    return image


def run_positions(
    match_id: str, *, config: PositionsConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.pitch.fit import INFO as FIT_INFO
    from saha_ml.pitch.fit import camera_fit_dir, load_camera_fit
    from saha_ml.pitch.geometry import load_pitch_geometry
    from saha_ml.track.tracking import track_dir

    started = time.monotonic()
    cfg = config or load_positions_config()
    fit = load_camera_fit(match_id)
    if fit is None:
        raise RuntimeError(f"{match_id}: no camera fit yet; run the camera-fit stage")
    tracks_path = track_dir(match_id) / "tracks.parquet"
    if not tracks_path.exists():
        raise RuntimeError(f"{match_id}: no tracks yet; run the track stage")
    video = load_ingested(match_id).video
    fps = video.fps_value
    pitch = load_pitch_geometry()
    fit_info = json.loads((camera_fit_dir(match_id) / FIT_INFO).read_text())
    conf_all = np.concatenate([fit.confidence, [0.0]])
    flag_all = np.concatenate([fit.flagged, [True]])

    t = pq.read_table(tracks_path)
    frame = t["frame"].to_numpy().astype(np.int64)
    boxes = np.column_stack([t[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]).astype(float)
    track = t["track_id"].to_numpy()
    xy, status, kept = place_people(frame, boxes, track, fit, video.height, fps, cfg, pitch)
    # Swaps are found on the plain smoothing (the one `split_*` was chosen on): weighing hidden
    # feet down also smooths some real swaps under `split_speed_mps` (2 of 7 on 2026-12-02).
    plain_xy, plain_speed = smooth_tracks(
        track, frame, xy, place_sigma(frame, boxes, status, xy, fit, cfg), fps, cfg
    )
    head = head_positions(frame, boxes, fit, cfg)
    piece = split_tracks(track, frame, plain_xy, plain_speed, head, fps, cfg)
    # then each piece is smoothed on its own (a swap isn't drawn as a sprint), feet that may be
    # hidden counting less
    hidden = feet_hidden(frame, boxes)
    sigma = place_sigma(frame, boxes, status, xy, fit, cfg, hidden)
    _, pieces = np.unique(np.column_stack([track, piece]), axis=0, return_inverse=True)
    smooth_xy, speed = smooth_tracks(pieces.ravel(), frame, xy, sigma, fps, cfg)
    at = np.where(frame < len(fit.confidence), frame, len(fit.confidence))
    people = pa.table(
        {
            "frame": pa.array(frame, pa.int32()),
            "track_id": t["track_id"],
            "piece": pa.array(piece, pa.int16()),
            "role": t["role"],
            "x_m": pa.array(np.round(smooth_xy[:, 0], 3), pa.float32()),
            "y_m": pa.array(np.round(smooth_xy[:, 1], 3), pa.float32()),
            "speed_mps": pa.array(np.round(speed, 2), pa.float32()),
            "raw_x_m": pa.array(np.round(xy[:, 0], 3), pa.float32()),
            "raw_y_m": pa.array(np.round(xy[:, 1], 3), pa.float32()),
            "sigma_m": pa.array(np.round(sigma, 3), pa.float32()),
            "feet_hidden": pa.array(hidden),
            "status": pa.array([STATUSES[s] for s in status]).dictionary_encode(),
            "kept": pa.array(kept),
            "camera_confidence": pa.array(np.round(conf_all[at], 3), pa.float32()),
            "camera_flagged": pa.array(flag_all[at]),
        }
    )

    b = pq.read_table(track_dir(match_id) / "ball.parquet").to_pydict()
    bf = np.array(b["frame"], np.int64)
    detected = np.array([v is not None for v in b["img_x"]])
    pix = np.array(
        [
            [np.nan, np.nan] if u is None else [u, v]
            for u, v in zip(b["img_x"], b["img_y"], strict=True)
        ],
        float,
    ).reshape(-1, 2)
    bconf = np.array([np.nan if c is None else c for c in b["conf"]], float)
    binterp = np.array(b["interpolated"], bool)
    placed = place_ball(bf, pix, binterp, bconf, fit, fps, cfg, pitch)
    bxy, shown, seen_ball = placed["raw"], placed["shown"], placed["seen"]
    # a ball in the air that can't be drawn (no landing seen to bridge to): its line of sight
    unplaced = placed["in_air"] & ~np.isfinite(shown[:, 0])
    sight = sight_lines(bf, pix, unplaced, fit, cfg, pitch)
    bat = np.where(bf < len(fit.confidence), bf, len(fit.confidence))
    ball = pa.table(
        {
            "frame": pa.array(bf, pa.int32()),
            "x_m": pa.array(np.round(shown[:, 0], 3), pa.float32()),
            "y_m": pa.array(np.round(shown[:, 1], 3), pa.float32()),
            "seen": pa.array(seen_ball),
            "weak": pa.array(detected & ~seen_ball),
            "in_air": pa.array(placed["in_air"]),
            "raw_x_m": pa.array(np.round(bxy[:, 0], 3), pa.float32()),
            "raw_y_m": pa.array(np.round(bxy[:, 1], 3), pa.float32()),
            "interpolated": pa.array(binterp),
            **{
                f"sight_{c}_m": pa.array(np.round(sight[:, i], 3), pa.float32())
                for i, c in enumerate(("x0", "y0", "x1", "y1"))
            },
            "camera_confidence": pa.array(np.round(conf_all[bat], 3), pa.float32()),
            "camera_flagged": pa.array(flag_all[bat]),
        }
    )
    in_air = placed["in_air"]

    folder = positions_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in ((PEOPLE, people), (BALL, ball)):
        tmp = folder / f"{name}.tmp"
        pq.write_table(table, tmp)
        tmp.replace(folder / name)
    from saha_ml.config import load_rules

    on_pitch = 2 * load_rules().players_per_team
    seen = players_seen(frame, np.asarray(t["role"].to_pylist(), object), kept, xy, fit, on_pitch)
    coverage = pitch_coverage(fit, pitch, (video.width, video.height), cfg)
    import cv2

    cv2.imwrite(
        str(folder / COVERAGE),
        coverage_image(coverage, pitch, f"{match_id}: where the camera looks"),
    )
    counts = {s: int((status == i).sum()) for i, s in enumerate(STATUSES)}
    frames_with = np.unique(frame)
    kept_per_frame = np.bincount(
        np.searchsorted(frames_with, frame[kept]), minlength=len(frames_with)
    )
    info = {
        "match_id": match_id,
        "boxes": len(frame),
        "status": counts,
        "kept": int(kept.sum()),
        "dropped": int((~kept).sum()),
        "kept_per_frame_median": float(np.median(kept_per_frame)) if len(frames_with) else None,
        "track_cuts": int(np.count_nonzero(np.diff(piece[np.lexsort((frame, track))]) > 0)),
        "tracks_cut": len(np.unique(track[piece > 0])),
        "ball_frames": len(bf),
        "ball_detected": int(detected.sum()),
        "ball_seen": int(seen_ball.sum()),
        "ball_placed": int(np.isfinite(bxy[:, 0]).sum()),
        "ball_in_air": int(in_air.sum()),
        "ball_shown": int(np.isfinite(shown[:, 0]).sum()),
        "ball_shown_lost": int((np.isfinite(shown[:, 0]) & ~seen_ball).sum()),
        "ball_sight_lines": int(np.isfinite(sight[:, 0]).sum()),
        "visibility": {
            **seen,
            "pitch_in_picture": coverage["pitch_in_picture"],
            "zones": coverage["zones"],
            "coverage_frames": coverage["frames"],
        },
        "settings": cfg.model_dump(),
        "pitch": pitch.config_id,
        "camera_fit": {
            "created_at": fit_info.get("created_at"),
            "git_commit": fit_info.get("git_commit"),
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    share = {s: f"{100 * c / max(len(frame), 1):.1f}%" for s, c in counts.items() if c}
    log(
        f"{match_id}: {len(frame)} boxes: {', '.join(f'{s} {v}' for s, v in share.items())}; "
        f"kept {kept.sum()} ({100 * kept.mean():.1f}%), median {info['kept_per_frame_median']:g} "
        f"a frame; ball placed in {info['ball_placed']} frames, shown in {info['ball_shown']} "
        f"({info['ball_shown_lost']} of them lost and bridged); players seen "
        f"{100 * seen.get('player_visibility', 0):.0f}% ({100 * seen.get('player_visibility_good_camera', 0):.0f}% "
        f"with a good camera), pitch in the picture {100 * coverage['pitch_in_picture']:.0f}%; "
        f"{time.monotonic() - started:.0f} s"
    )
    return folder


def load_people(match_id: str) -> pa.Table:
    path = positions_dir(match_id) / PEOPLE
    if not path.exists():
        raise RuntimeError(f"{match_id}: no positions yet; run the positions stage")
    return pq.read_table(path)
