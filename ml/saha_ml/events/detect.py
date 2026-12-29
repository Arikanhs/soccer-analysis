"""Touches and rebounds from the ball's path and the people on the pitch (brief §7.7, v1 rules).

A touch is a moment the ball's velocity changes sharply (a kick, a stop, a deflection) with a
player's feet within reach, or the ball staying at one player's feet for a moment (a soft
reception). A sharp change with nobody in reach near the boards is a rebound off them. Everything
is in meters on the pitch, per frame of the match; nothing here reads files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from saha_ml.events.config import EventsConfig

REFEREE = "referee"


@dataclass(frozen=True)
class Ball:
    """The ball per frame (index = frame): x, y in meters (nan where unknown); `valid` where it is
    on the turf and trusted (not in the air); `known` where any position is shown for it."""

    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    known: np.ndarray


@dataclass(frozen=True)
class People:
    """Everyone on the pitch, one row per person per frame, sorted by frame. `person`: who they
    are as far as the stage knows (a name, else a look group, else a track piece); `team`: "A",
    "B" or "referee"; `role`: player, goalkeeper or referee; `row`: their row in the positions
    stage's people table."""

    frame: np.ndarray
    x: np.ndarray
    y: np.ndarray
    person: np.ndarray
    team: np.ndarray
    role: np.ndarray
    row: np.ndarray
    speed: np.ndarray | None = None  # m/s per row, where known

    def at(self, frame: int) -> slice:
        a = int(np.searchsorted(self.frame, frame, side="left"))
        b = int(np.searchsorted(self.frame, frame, side="right"))
        return slice(a, b)


@dataclass(frozen=True)
class Touch:
    frame: int
    x: float
    y: float
    row: int  # the toucher's row in the positions stage's people table
    person: str
    team: str
    role: str
    dist: float  # ball to the toucher's feet, meters
    second: float  # ball to the next nearest player, meters (inf: nobody else)
    change: float  # the change of the ball's velocity, m/s (0 for a control touch)
    kind: str  # "kick" or "control"

    @property
    def confidence(self) -> float:
        """How sure the touch is: close to the feet, nobody else as close, a clear change."""
        near = max(0.0, 1.0 - self.dist / 2.0)
        alone = 1.0 if not np.isfinite(self.second) else min(1.0, (self.second - self.dist) / 1.0)
        sharp = 1.0 if self.kind == "control" else min(1.0, self.change / 8.0)
        return round(
            float(
                np.clip(0.2 + 0.8 * near * (0.5 + 0.5 * max(alone, 0)) * (0.6 + 0.4 * sharp), 0, 1)
            ),
            3,
        )


@dataclass(frozen=True)
class Rebound:
    frame: int
    x: float
    y: float
    change: float


RELEASE = "release"  # a keeper letting the ball go from the hands or the air (keeper_release)


@dataclass(frozen=True)
class Picture:
    """The ball and the people in the video's pixels: the ball per frame (index = frame; nan
    where the track stage didn't see it), and each person's box per row of the positions stage's
    people table (x1, y1, x2, y2; `People.row` indexes it)."""

    ball_x: np.ndarray
    ball_y: np.ndarray
    boxes: np.ndarray
    width: int = 1920  # the video's size in pixels
    height: int = 1080


def keeper_releases(picture: Picture, people: People, touches: list[Touch], cfg: EventsConfig,
                    fps: float) -> list[Touch]:  # fmt: skip
    """Touches by a keeper where, in the picture, the ball was near them and then left: within
    near_box_heights of their box's centre, then seen at away_box_heights or more within
    within_s without coming back near; at the last frame it was near. None where that keeper has
    a touch within own_touch_s or anyone else within other_touch_s. The touch is placed at the
    keeper's feet (the ball in the hands or the air has no place on the turf)."""
    st = cfg.keeper_release
    if st is None or not st.enabled:
        return []
    n = len(picture.ball_x)
    t_frame = np.asarray([t.frame for t in touches], int)
    t_person = np.asarray([t.person for t in touches], object)
    window = round(st.within_s * fps)
    out: list[Touch] = []
    keepers = np.flatnonzero(people.role == "goalkeeper")
    for who in np.unique(people.person[keepers]):
        rows = keepers[people.person[keepers] == who]
        rows = rows[np.argsort(people.frame[rows], kind="stable")]
        f = people.frame[rows]
        inside = f < n
        rows, f = rows[inside], f[inside]
        seen = np.isfinite(picture.ball_x[f]) & np.isfinite(picture.ball_y[f])
        rows, f = rows[seen], f[seen]
        if not len(f):
            continue
        b = picture.boxes[people.row[rows]]
        h = np.maximum(b[:, 3] - b[:, 1], 1.0)
        d = np.hypot(picture.ball_x[f] - (b[:, 0] + b[:, 2]) / 2,
                     picture.ball_y[f] - (b[:, 1] + b[:, 3]) / 2) / h  # fmt: skip
        near = d < st.near_box_heights
        for i in np.flatnonzero(near):
            if i + 1 < len(f) and near[i + 1]:
                continue  # not the last sighting near them
            j, gone = i + 1, False
            while j < len(f) and f[j] - f[i] <= window and not near[j]:
                if d[j] >= st.away_box_heights:
                    gone = True
                    break
                j += 1
            if not gone:
                continue
            fr = int(f[i])
            close = np.abs(t_frame - fr)
            own = (t_person == who) & (close <= st.own_touch_s * fps)
            other = (t_person != who) & (close <= st.other_touch_s * fps)
            if own.any() or other.any():
                continue
            r = rows[i]
            out.append(Touch(
                frame=fr, x=float(people.x[r]), y=float(people.y[r]), row=int(people.row[r]),
                person=str(who), team=str(people.team[r]), role=str(people.role[r]), dist=0.0,
                second=float("inf"), change=0.0, kind=RELEASE,
            ))  # fmt: skip
    return out


def velocity(ball: Ball, half: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """The ball's velocity (m/s) per frame, from `half` frames each side; nan unless both ends
    are valid."""
    n = len(ball.x)
    vx, vy = np.full(n, np.nan), np.full(n, np.nan)
    if n <= 2 * half:
        return vx, vy
    i = np.arange(half, n - half)
    good = ball.valid[i - half] & ball.valid[i + half]
    j = i[good]
    dt = 2 * half / fps
    vx[j] = (ball.x[j + half] - ball.x[j - half]) / dt
    vy[j] = (ball.y[j + half] - ball.y[j - half]) / dt
    return vx, vy


def velocity_change(vx: np.ndarray, vy: np.ndarray, half: int) -> np.ndarray:
    """|v(after) - v(before)| per frame, `half` frames each side; nan where either is unknown."""
    n = len(vx)
    dv = np.full(n, np.nan)
    if n <= 2 * half:
        return dv
    i = np.arange(half, n - half)
    dv[i] = np.hypot(vx[i + half] - vx[i - half], vy[i + half] - vy[i - half])
    return dv


def peaks(values: np.ndarray, threshold: float, half: int) -> np.ndarray:
    """Frames where `values` reaches `threshold` and is the largest within `half` frames each
    side (the first of equal ones)."""
    v = np.where(np.isfinite(values), values, -np.inf)
    out = []
    for i in np.flatnonzero(v >= threshold):
        lo, hi = max(0, i - half), min(len(v), i + half + 1)
        window = v[lo:hi]
        if v[i] == window.max() and i - lo == int(np.argmax(window)):
            out.append(i)
    return np.asarray(out, int)


def nearest(people: People, frame: int, x: float, y: float) -> tuple[int, float, float]:
    """The nearest non-referee to (x, y) at `frame`: (its index in `people`, distance, the next
    nearest's distance); index -1 when nobody is there, or when the referee is nearer than every
    player (the referee holding or placing the ball: play is stopped)."""
    s = people.at(frame)
    idx = np.arange(s.start, s.stop)
    if not len(idx):
        return -1, np.inf, np.inf
    d_all = np.hypot(people.x[idx] - x, people.y[idx] - y)
    ref = people.team[idx] == REFEREE
    if ref.any() and (ref.all() or d_all[ref].min() < d_all[~ref].min()):
        return -1, np.inf, np.inf
    idx, d = idx[~ref], d_all[~ref]
    order = np.argsort(d)
    second = float(d[order[1]]) if len(order) > 1 else np.inf
    return int(idx[order[0]]), float(d[order[0]]), second


def _touch(people: People, k: int, frame: int, ball: Ball, dist: float, second: float,
           change: float, kind: str) -> Touch:  # fmt: skip
    return Touch(
        frame=frame, x=float(ball.x[frame]), y=float(ball.y[frame]), row=int(people.row[k]),
        person=str(people.person[k]), team=str(people.team[k]), role=str(people.role[k]),
        dist=dist, second=second, change=change, kind=kind,
    )  # fmt: skip


def control_touches(ball: Ball, people: People, cfg: EventsConfig, fps: float) -> list[Touch]:
    """A touch where the ball stays within control_reach_m of one player for control_s: at the
    start of that stretch."""
    need = max(1, round(cfg.touch.control_s * fps))
    out: list[Touch] = []
    run_who, run_start, run_len, run_info = None, -1, 0, None
    for f in np.flatnonzero(ball.valid):
        k, d, second = nearest(people, int(f), float(ball.x[f]), float(ball.y[f]))
        who = str(people.person[k]) if k >= 0 and d <= cfg.touch.control_reach_m else None
        contiguous = run_len and f == run_start + run_len
        if who is not None and who == run_who and contiguous:
            run_len += 1
        else:
            if run_who is not None and run_len >= need and run_info is not None:
                out.append(run_info)
            run_who, run_start, run_len = who, int(f), 1 if who is not None else 0
            run_info = _touch(people, k, int(f), ball, d, second, 0.0, "control") if who else None
    if run_who is not None and run_len >= need and run_info is not None:
        out.append(run_info)
    return out


def merge(touches: list[Touch], window: int) -> list[Touch]:
    """Touches in time order; one player's touches within `window` frames of the last kept one
    are one (the kick is kept over a control touch, else the earlier one)."""
    out: list[Touch] = []
    for t in sorted(touches, key=lambda t: (t.frame, t.kind != "kick")):
        if out and out[-1].person == t.person and t.frame - out[-1].frame <= window:
            if out[-1].kind == "control" and t.kind == "kick":
                out[-1] = t
            continue
        out.append(t)
    return out


def stopped(people: People, n: int, cfg: EventsConfig, fps: float) -> np.ndarray:
    """Frames where play looks stopped: everyone but the referee moving slowly (the mean over
    `window_s` of each frame's median speed under `crowd_speed_mps`) for `min_s` or longer. All
    false where the settings or the speeds are missing."""
    out = np.zeros(n, bool)
    st = cfg.stoppage
    if st is None or people.speed is None or not n:
        return out
    ok = (people.team != REFEREE) & np.isfinite(people.speed) & (people.frame < n)
    med = np.full(n, np.nan)
    fr, sp = people.frame[ok], people.speed[ok]
    if len(fr):
        bounds = np.flatnonzero(np.diff(fr)) + 1
        starts = np.r_[0, bounds]
        stops = np.r_[bounds, len(fr)]
        for a, b in zip(starts, stops, strict=True):
            med[fr[a]] = np.median(sp[a:b])
    w = max(1, round(st.window_s * fps))
    have = np.isfinite(med)
    kernel = np.ones(w)
    total = np.convolve(np.where(have, med, 0.0), kernel, mode="same")
    count = np.convolve(have.astype(float), kernel, mode="same")
    mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    slow = np.isfinite(mean) & (mean < st.crowd_speed_mps)
    need = round(st.min_s * fps)
    edges = np.flatnonzero(np.diff(np.r_[0, slow.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a >= need:
            out[a : max(a, b - round(st.end_trim_s * fps))] = True
    return out


def detect_touches(
    ball: Ball, people: People, cfg: EventsConfig, fps: float, is_near_boards,
    picture: Picture | None = None,
) -> tuple[list[Touch], list[Rebound]]:  # fmt: skip
    """Touches and rebounds over a match. `is_near_boards(x, y, margin)` tells whether a point
    is within `margin` meters of the boards. With `picture` and keeper_release enabled, keepers'
    releases are touches too."""
    vx, vy = velocity(ball, cfg.ball.velocity_half_window, fps)
    dv = velocity_change(vx, vy, cfg.ball.change_half_window)
    tiers = sorted([(cfg.ball.min_change_mps, cfg.touch.reach_m), *cfg.touch.tiers])
    halt = stopped(people, len(ball.x), cfg, fps)
    kicks: list[Touch] = []
    rebounds: list[Rebound] = []
    for f in peaks(dv, tiers[0][0], cfg.ball.peak_half_window):
        if not ball.valid[f] or halt[f]:
            continue
        x, y = float(ball.x[f]), float(ball.y[f])
        k, d, second = nearest(people, int(f), x, y)
        reach = max(r for c, r in tiers if dv[f] >= c)
        if k >= 0 and d <= reach:
            kicks.append(_touch(people, k, int(f), ball, d, second, float(dv[f]), "kick"))
        elif dv[f] >= cfg.ball.min_change_mps and is_near_boards(x, y, cfg.boards.rebound_margin_m):
            rebounds.append(Rebound(frame=int(f), x=x, y=y, change=float(dv[f])))
    controls = [t for t in control_touches(ball, people, cfg, fps) if not halt[t.frame]]
    touches = merge(kicks + controls, round(cfg.touch.merge_s * fps))
    if picture is not None:
        released = [t for t in keeper_releases(picture, people, touches, cfg, fps)
                    if not halt[t.frame]]  # fmt: skip
        touches = sorted(touches + released, key=lambda t: t.frame)
    return touches, rebounds
