"""Passes, shots and possession from touches (brief §4.2 Tier A, v1 rules).

Consecutive touches are linked when they are close in time and the ball isn't lost between them.
The ball going from one player to another (who has it, then who has it next), kicked away (a
few meters, at a pass's speed), is a pass: complete to a teammate; to an opponent, an
intercepted pass only where `pass.intercepted` is set, else a lost ball (no event). A kick
followed by the ball lost at the boards is a pass out of play. A fast kick aimed into the goal mouth a team attacks is a shot instead. Possession
runs from a team's touch to the other team's next one, capped while nobody touches the ball.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from saha_ml.events.config import EventsConfig, LongBallSettings
from saha_ml.events.detect import REFEREE, RELEASE, Ball, Picture, Rebound, Touch

COMPLETE, INTERCEPTED, OUT = "complete", "intercepted", "out"
GOAL, SAVED, BLOCKED, OFF_TARGET = "goal", "saved", "blocked", "off_target"
GOALKEEPER = "goalkeeper"


@dataclass(frozen=True)
class Sides:
    """Which goal each team defends: team A defends the low-x goal before `halftime_frame` if
    `a_low[0]`, and after it if `a_low[1]`."""

    halftime_frame: int
    a_low: tuple[bool, bool]

    def defends_low(self, team: str, frame: int) -> bool:
        low = self.a_low[0] if frame < self.halftime_frame else self.a_low[1]
        return low if team == "A" else not low


@dataclass(frozen=True)
class Geometry:
    length: float
    width: float
    goal_width: float


@dataclass
class Event:
    type: str  # "pass" or "shot"
    frame: int
    frame_end: int | None
    team: str
    person: str
    row: int
    x: float
    y: float
    end_x: float | None
    end_y: float | None
    outcome: str
    recipient: str | None = None
    via_wall: bool = False
    confidence: float = 0.5
    touches: list[int] = field(default_factory=list)  # indices into the touch list


def linked(ball: Ball, a: Touch, b: Touch, cfg: EventsConfig, fps: float) -> bool:
    """Two consecutive touches belong to one passage of play: close in time, ball not lost (after
    a keeper's release, lost up to keeper_release.max_lost_s: a throw or a punt)."""
    if (b.frame - a.frame) / fps > cfg.chains.max_link_s:
        return False
    lost = ~ball.known[a.frame : b.frame + 1]
    max_lost = cfg.chains.max_lost_s
    if a.kind == RELEASE and cfg.keeper_release is not None:
        max_lost = max(max_lost, cfg.keeper_release.max_lost_s)
    return longest_run(lost) / fps <= max_lost


def longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def ball_out(ball: Ball, t: Touch, until: int, cfg: EventsConfig, fps: float, near_boards) -> bool:
    """After touch `t`, the ball's last known spot before `until` is near the boards and it is
    then lost for out_lost_s or more."""
    seg = ball.known[t.frame : until]
    if not len(seg):
        return False
    last = t.frame + int(np.flatnonzero(seg)[-1]) if seg.any() else t.frame
    lost = until - last - 1
    if lost / fps < cfg.pass_.out_lost_s:
        return False
    return bool(near_boards(float(ball.x[last]), float(ball.y[last]), cfg.pass_.out_margin_m))


def shot_of(ball: Ball, t: Touch, sides: Sides, geo: Geometry, cfg: EventsConfig, fps: float) -> tuple[float, float] | None:  # fmt: skip
    """If the ball leaves touch `t` fast, toward the goal `t.team` attacks and aimed inside the
    mouth, the point on the goal line it is aimed at; else None."""
    if t.team in (REFEREE, ""):
        return None
    after = max(2, round(cfg.shot.after_s * fps))
    f1 = min(len(ball.x) - 1, t.frame + after)
    seg = np.arange(t.frame, f1 + 1)
    seg = seg[ball.valid[seg]]
    if len(seg) < 3:
        return None
    dx, dy = ball.x[seg[-1]] - ball.x[seg[0]], ball.y[seg[-1]] - ball.y[seg[0]]
    speed = float(np.hypot(dx, dy) / ((seg[-1] - seg[0]) / fps))
    if speed < cfg.shot.min_speed_mps:
        return None
    goal_x = geo.length if sides.defends_low(t.team, t.frame) else 0.0
    if (goal_x - t.x) * dx <= 0:
        return None  # not toward that goal
    if np.hypot(goal_x - t.x, geo.width / 2 - t.y) > cfg.shot.max_distance_m:
        return None
    aim_y = t.y + dy * (goal_x - t.x) / dx
    if abs(aim_y - geo.width / 2) > geo.goal_width / 2 + cfg.shot.mouth_margin_m:
        return None
    return goal_x, float(aim_y)


def build_events(
    touches: list[Touch], rebounds: list[Rebound], ball: Ball, sides: Sides, geo: Geometry,
    cfg: EventsConfig, fps: float, near_boards, picture: Picture | None = None,
) -> list[Event]:  # fmt: skip
    """Passes and shots, in time order. With `pass.long_ball` on, a long ball is a pass only
    where its landing is seen in `picture`."""
    long_ball = cfg.pass_.long_ball
    if long_ball is not None and long_ball.enabled and picture is None:
        raise ValueError(
            "pass.long_ball is on: the picture (the ball and boxes in pixels) is needed"
        )
    events: list[Event] = []
    rebound_frames = np.asarray([r.frame for r in rebounds], int)
    n = len(touches)
    for i, t in enumerate(touches):
        if t.team in (REFEREE, ""):
            continue
        nxt = touches[i + 1] if i + 1 < n else None
        link = nxt is not None and linked(ball, t, nxt, cfg, fps)
        aim = shot_of(ball, t, sides, geo, cfg, fps) if t.kind == "kick" else None
        if aim is not None:
            outcome, end, conf = OFF_TARGET, aim, t.confidence
            if link and nxt is not None and nxt.team not in (t.team, REFEREE):
                if nxt.role == GOALKEEPER:
                    outcome, end = SAVED, (nxt.x, nxt.y)
                elif (nxt.frame - t.frame) / fps <= cfg.shot.block_s:
                    outcome, end = BLOCKED, (nxt.x, nxt.y)
            elif reaches_goal(ball, t, aim, geo, cfg, fps):
                outcome, conf = (
                    GOAL,
                    min(conf, 0.5),
                )  # one camera: a goal is always confirmed by a person
            events.append(Event(
                type="shot", frame=t.frame, frame_end=nxt.frame if link and nxt else None,
                team=t.team, person=t.person, row=t.row, x=t.x, y=t.y, end_x=end[0], end_y=end[1],
                outcome=outcome, confidence=conf, touches=[i] + ([i + 1] if link else []),
            ))  # fmt: skip
            continue
        if link and nxt is not None and nxt.person != t.person and nxt.team != REFEREE:
            travel = float(np.hypot(nxt.x - t.x, nxt.y - t.y))
            if travel < cfg.pass_.min_travel_m:
                continue  # a tackle or a scramble, not a pass (duels: the stats stage)
            if nxt.team != t.team and not cfg.pass_.intercepted:
                continue  # a lost ball: a pass cut out or a dribble taken, not told apart
            if travel / max((nxt.frame - t.frame) / fps, 1 / fps) < cfg.pass_.min_speed_mps:
                continue  # the ball crawled or was lost on the way: not kicked to them
            if (long_ball is not None and long_ball.enabled and picture is not None
                    and (nxt.frame - t.frame) / fps > long_ball.min_s
                    and not landing_seen(picture, nxt, long_ball, fps)):  # fmt: skip
                continue  # a long ball whose landing isn't seen: not known to reach them
            wall = bool(((rebound_frames > t.frame) & (rebound_frames < nxt.frame)).any())
            events.append(Event(
                type="pass", frame=t.frame, frame_end=nxt.frame, team=t.team, person=t.person,
                row=t.row, x=t.x, y=t.y, end_x=nxt.x, end_y=nxt.y,
                outcome=COMPLETE if nxt.team == t.team else INTERCEPTED,
                recipient=nxt.person if nxt.team == t.team else None, via_wall=wall,
                confidence=round(min(t.confidence, nxt.confidence), 3), touches=[i, i + 1],
            ))  # fmt: skip
        elif t.kind == "kick" and not link:
            until = nxt.frame if nxt is not None else len(ball.x)
            if ball_out(ball, t, until, cfg, fps, near_boards):
                last = t.frame + int(np.flatnonzero(ball.known[t.frame : until])[-1])
                events.append(Event(
                    type="pass", frame=t.frame, frame_end=last, team=t.team, person=t.person,
                    row=t.row, x=t.x, y=t.y, end_x=float(ball.x[last]), end_y=float(ball.y[last]),
                    outcome=OUT, confidence=round(t.confidence * 0.8, 3), touches=[i],
                ))  # fmt: skip
    return events


def landing_seen(picture: Picture, touch: Touch, lb: LongBallSettings, fps: float) -> bool:
    """Where a long ball lands on `touch`: the ball seen in the picture in lb.seen_share or more
    of the lb.landing_s before it, and the toucher's box lb.edge_px or more inside the picture."""
    a = max(0, touch.frame - round(lb.landing_s * fps))
    seen = np.isfinite(picture.ball_x[a : touch.frame])
    if not len(seen) or seen.mean() < lb.seen_share:
        return False
    x1, y1, x2, y2 = picture.boxes[touch.row]
    return bool(min(x1, y1, picture.width - x2, picture.height - y2) >= lb.edge_px)


def reaches_goal(ball: Ball, t: Touch, aim: tuple[float, float], geo: Geometry,
                 cfg: EventsConfig, fps: float) -> bool:  # fmt: skip
    """The ball, after the shot and before it is lost for good, reaches the goal line inside the
    mouth."""
    goal_x = aim[0]
    horizon = min(len(ball.x), t.frame + round(3 * fps))
    seg = np.arange(t.frame, horizon)
    seg = seg[ball.known[seg]]
    for f in seg:
        if abs(ball.x[f] - goal_x) <= cfg.shot.goal_line_margin_m:
            return abs(ball.y[f] - geo.width / 2) <= geo.goal_width / 2
    return False


def possession(touches: list[Touch], ball: Ball, cfg: EventsConfig, fps: float) -> dict[str, float]:
    """Seconds of possession per team ("A", "B"): from each touch to the next touch, capped at
    max_hold_s and cut where the ball is lost longer than chains.max_lost_s."""
    held = {"A": 0.0, "B": 0.0}
    cap = round(cfg.possession.max_hold_s * fps)
    lost_cap = round(cfg.chains.max_lost_s * fps)
    team_touches = [t for t in touches if t.team in held]
    for i, t in enumerate(team_touches):
        end = team_touches[i + 1].frame if i + 1 < len(team_touches) else len(ball.x)
        end = min(end, t.frame + cap)
        run = 0
        for f in range(t.frame, end):
            run = run + 1 if not ball.known[f] else 0
            if run > lost_cap:
                end = f - run + 1
                break
        held[t.team] += max(0, end - t.frame) / fps
    return held
