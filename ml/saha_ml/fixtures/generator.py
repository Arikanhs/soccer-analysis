"""Synthetic fixture matches so the website can be built before real data exists.

Everything in it is invented, and match.json says `synthetic: true`. It copies the *shape*
of real pipeline output: 6v6, 2 x 22 min, rolling substitutions, gaps in coverage, the
priority-stat events and downsampled positions. It links to one of our real YouTube
videos so the embed loads, but the events do not line up with that footage.

Counts come from saha_ml.stats.counts (the real definition). Distance, observed minutes
and possession come from simple fixture-only code below; the real versions are Phase M6.
"""

from __future__ import annotations

import bisect
import dataclasses
import datetime as dt
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from saha_ml import __version__
from saha_ml.config import PitchConfig, load_pitch, load_rules
from saha_ml.jsonio import to_json_text
from saha_ml.paths import contract_dir
from saha_ml.schemas import (
    AttackDirection,
    CountStats,
    Coverage,
    CoverageSegment,
    DistanceStats,
    EventsDoc,
    EventSubtype,
    EventType,
    MatchDoc,
    MatchEvent,
    Opponent,
    Outcome,
    Participant,
    Period,
    PeriodPositions,
    PipelineInfo,
    PlayerStats,
    PlayingPosition,
    PositionsDoc,
    PositionTrack,
    RateStats,
    Role,
    RosterDoc,
    RosterPlayer,
    Score,
    SegmentStatus,
    Source,
    SourceVideo,
    StatsDoc,
    StatsSettings,
    Team,
    TeamStats,
    other_team,
)
from saha_ml.stats.counts import count_events, zero_counts


@dataclass(frozen=True)
class FixtureSpec:
    """One synthetic match. Everything else (roster, rotation, pitch) is shared."""

    match_id: str
    seed: int
    date: dt.date
    competition: str
    opponent: str


FIXTURES: tuple[FixtureSpec, ...] = (
    # Seed 14 was picked so this match includes goals scored during lost footage and a card.
    FixtureSpec(
        "fixture-demo-001",
        14,
        dt.date(2026, 12, 2),
        "Demo Cup, quarter-final (synthetic data)",
        "Demo Opponents FC",
    ),
    FixtureSpec(
        "fixture-demo-002",
        4,
        dt.date(2026, 11, 19),
        "Demo Cup, group stage (synthetic data)",
        "Sample Athletic",
    ),
    FixtureSpec(
        "fixture-demo-003",
        6,
        dt.date(2026, 11, 5),
        "Demo Cup, group stage (synthetic data)",
        "Test Rovers",
    ),
)
MATCH_ID = FIXTURES[0].match_id
SEED = FIXTURES[0].seed
YOUTUBE_ID = "yTW5cxUMdMc"  # our real 2026-12-02 match (public); the events below are synthetic
PERIOD_S = 22 * 60.0
YOUTUBE_OFFSETS = {1: 15.0, 2: 1380.0}  # made up: real kickoff times come from ingest (M1)
SOURCE_FPS = 30.0
SIM_FPS = 4  # internal simulation rate
EXPORT_FPS = 2  # positions.json rate, which keeps the fixture small

HALF_VIEW_M = 17.0  # the camera sees about this far either side of where it points
TAU_S = 0.6  # how quickly players steer toward where they want to be
ACCEL_MPS2 = 5.0

US, OPP = Team.US, Team.OPPONENT
Point = tuple[float, float]

# Made-up roster: real names never go into git.
ROSTER: list[tuple[str, str, int, list[PlayingPosition]]] = [
    ("pl01", "Volkan S.", 1, [PlayingPosition.GOALKEEPER]),
    ("pl02", "Cem B.", 12, [PlayingPosition.GOALKEEPER]),
    ("pl03", "Emre Ç.", 4, [PlayingPosition.DEFENDER]),
    ("pl04", "Barış Ö.", 5, [PlayingPosition.DEFENDER]),
    ("pl05", "Oğuz Ş.", 8, [PlayingPosition.MIDFIELDER]),
    ("pl06", "İlker Y.", 10, [PlayingPosition.MIDFIELDER, PlayingPosition.FORWARD]),
    ("pl07", "Gökhan Ü.", 9, [PlayingPosition.FORWARD]),
    ("pl08", "Serkan A.", 7, [PlayingPosition.MIDFIELDER]),
    ("pl09", "Uğur D.", 3, [PlayingPosition.DEFENDER]),
    ("pl10", "Kaan T.", 11, [PlayingPosition.FORWARD]),
    ("pl11", "Mert K.", 14, [PlayingPosition.MIDFIELDER]),
    ("pl12", "Tolga İ.", 23, [PlayingPosition.DEFENDER, PlayingPosition.MIDFIELDER]),
]
OPPONENT_SHIRTS: dict[str, int | None] = {
    "opp:1": 1,
    "opp:4": 4,
    "opp:5": 5,
    "opp:8": 8,
    "opp:10": 10,
    "opp:9": 9,
    "opp:u1": None,  # number never readable
}

# Formation slots (fraction of length, fraction of width) in the team's own attacking frame,
# and how strongly each slot follows the ball up and down the pitch.
SLOTS: dict[int, Point] = {
    0: (0.05, 0.50),
    1: (0.24, 0.28),
    2: (0.24, 0.72),
    3: (0.47, 0.25),
    4: (0.47, 0.75),
    5: (0.70, 0.50),
}
SLOT_SHIFT: dict[int, float] = {1: 0.35, 2: 0.35, 3: 0.55, 4: 0.55, 5: 0.6}

# (ref, slot, period, start_s, end_s): who was on the pitch when (rolling substitutions).
STINTS: list[tuple[str, int, int, float, float]] = [
    ("us:pl01", 0, 1, 0, PERIOD_S),
    ("us:pl01", 0, 2, 0, PERIOD_S),
    ("us:pl03", 1, 1, 0, PERIOD_S),
    ("us:pl03", 1, 2, 0, PERIOD_S),
    ("us:pl04", 2, 1, 0, PERIOD_S),
    ("us:pl04", 2, 2, 0, 700),
    ("us:pl09", 2, 2, 700, PERIOD_S),
    ("us:pl05", 3, 1, 0, 780),
    ("us:pl08", 3, 1, 780, PERIOD_S),
    ("us:pl08", 3, 2, 0, 600),
    ("us:pl05", 3, 2, 600, PERIOD_S),
    ("us:pl06", 4, 1, 0, PERIOD_S),
    ("us:pl06", 4, 2, 0, PERIOD_S),
    ("us:pl07", 5, 1, 0, PERIOD_S),
    ("us:pl07", 5, 2, 0, 1020),
    ("us:pl10", 5, 2, 1020, PERIOD_S),
    ("opp:1", 0, 1, 0, PERIOD_S),
    ("opp:1", 0, 2, 0, PERIOD_S),
    ("opp:4", 1, 1, 0, PERIOD_S),
    ("opp:4", 1, 2, 0, PERIOD_S),
    ("opp:5", 2, 1, 0, PERIOD_S),
    ("opp:5", 2, 2, 0, PERIOD_S),
    ("opp:8", 3, 1, 0, PERIOD_S),
    ("opp:8", 3, 2, 0, 660),
    ("opp:u1", 3, 2, 660, PERIOD_S),
    ("opp:10", 4, 1, 0, PERIOD_S),
    ("opp:10", 4, 2, 0, PERIOD_S),
    ("opp:9", 5, 1, 0, PERIOD_S),
    ("opp:9", 5, 2, 0, PERIOD_S),
]

CONFIDENCE: dict[EventType, tuple[float, float]] = {
    EventType.TOUCH: (0.6, 0.97),
    EventType.PASS: (0.55, 0.95),
    EventType.CARRY: (0.5, 0.9),
    EventType.SHOT: (0.6, 0.97),
    EventType.SAVE: (0.6, 0.95),
    EventType.DUEL: (0.45, 0.9),
    EventType.FOUL: (0.4, 0.8),
}


@dataclass(frozen=True)
class Stint:
    ref: str
    slot: int
    period: int
    start: float
    end: float


@dataclass(frozen=True)
class SimPlayer:
    ref: str
    team: Team
    slot: int
    vmax: float
    wander: tuple[float, float, float, float]  # phase x, phase y, period x (s), period y (s)


@dataclass(eq=False)  # identity semantics: used as dict keys while linking related events
class RawEvent:
    type: EventType
    period: int
    t: float
    team: Team
    player: str | None
    subtype: EventSubtype | None = None
    outcome: Outcome | None = None
    t_end: float | None = None
    recipient: str | None = None
    opponent: str | None = None
    xy: Point | None = None
    end: Point | None = None
    via_wall: bool = False
    xg: float | None = None
    related: list[RawEvent] = field(default_factory=list)
    source: Source = Source.AUTO


@dataclass
class _State:
    period: int
    t: float
    team: Team
    carrier: SimPlayer
    ball: Point
    restart: EventSubtype | None
    live_start: float = 0.0
    just_carried: bool = False


def fixture_xg(distance_m: float, angle_rad: float) -> float:
    """Toy geometric xG for the fixture only (the real model is fitted in Phase M6)."""
    z = -1.1 - 0.11 * distance_m + 1.6 * angle_rad
    return min(0.75, max(0.01, 1 / (1 + math.exp(-z))))


class MatchSim:
    """Possession-by-possession simulation. Every position is in the our-attack frame."""

    def __init__(self, rng: random.Random, pitch: PitchConfig, stints: list[Stint]) -> None:
        self.rng = rng
        self.length = pitch.length_m
        self.width = pitch.width_m
        self.goal_half = pitch.dimensions.goal_width_m.value / 2
        self.stints = stints
        self.players: dict[str, SimPlayer] = {}
        for s in stints:
            if s.ref in self.players:
                continue
            keeper = s.slot == 0
            self.players[s.ref] = SimPlayer(
                ref=s.ref,
                team=US if s.ref.startswith("us:") else OPP,
                slot=s.slot,
                vmax=5.5 if keeper else rng.uniform(6.8, 8.6),
                wander=(
                    rng.uniform(0, math.tau),
                    rng.uniform(0, math.tau),
                    rng.uniform(14, 26),
                    rng.uniform(14, 26),
                ),
            )
        self.raw: list[RawEvent] = []
        self.ball_keys: dict[int, list[tuple[float, float, float]]] = {1: [], 2: []}
        self.involvements: list[tuple[int, str, float, float, Point | None]] = []
        self.live: list[tuple[int, Team, float, float]] = []
        self.cards = 0

    # --- geometry -----------------------------------------------------------------

    def frame(self, team: Team, p: Point) -> Point:
        """Our-attack frame <-> the team's own attacking frame (a 180° turn, self-inverse)."""
        return p if team == US else (self.length - p[0], self.width - p[1])

    def clamp(self, p: Point, margin: float = 0.6) -> Point:
        return (
            min(self.length - margin, max(margin, p[0])),
            min(self.width - margin, max(margin, p[1])),
        )

    def advance(self, p: Point, team: Team, distance: float, spread: float) -> Point:
        """Move `distance` meters roughly toward the team's attacking end."""
        x, y = self.frame(team, p)
        angle = self.rng.gauss(0.0, spread)
        moved = (
            min(self.length - 1.5, max(1.0, x + distance * math.cos(angle))),
            min(self.width - 0.8, max(0.8, y + distance * math.sin(angle))),
        )
        return self.frame(team, moved)

    def goal_angle(self, x: float, y: float) -> float:
        """Angle the goal mouth subtends from (x, y), in the shooter's frame."""
        dx = max(0.3, self.length - x)
        return abs(
            math.atan2(self.width / 2 + self.goal_half - y, dx)
            - math.atan2(self.width / 2 - self.goal_half - y, dx)
        )

    def out_point(self, start: Point, target: Point) -> Point:
        """Where a ball travelling from `start` through `target` leaves the pitch."""
        dx, dy = target[0] - start[0], target[1] - start[1]
        hits = []
        if dx > 1e-9:
            hits.append((self.length - start[0]) / dx)
        if dx < -1e-9:
            hits.append(-start[0] / dx)
        if dy > 1e-9:
            hits.append((self.width - start[1]) / dy)
        if dy < -1e-9:
            hits.append(-start[1] / dy)
        s = min(hits) if hits else 1.0
        return (
            min(self.length, max(0.0, start[0] + dx * s)),
            min(self.width, max(0.0, start[1] + dy * s)),
        )

    # --- who is where -------------------------------------------------------------

    def on_pitch(self, team: Team, period: int, t: float) -> list[SimPlayer]:
        t = min(t, PERIOD_S - 1e-6)
        found = [
            self.players[s.ref]
            for s in self.stints
            if s.period == period and s.start <= t < s.end and self.players[s.ref].team == team
        ]
        return sorted(found, key=lambda p: p.slot)

    def keeper(self, team: Team, period: int, t: float) -> SimPlayer:
        return next(p for p in self.on_pitch(team, period, t) if p.slot == 0)

    def anchor(self, pl: SimPlayer, ball: Point) -> Point:
        """Where a player stands given the ball: formation slot shifted toward play."""
        bx, by = self.frame(pl.team, ball)
        if pl.slot == 0:
            x = min(8.0, max(1.0, 1.5 + bx / self.length * 6.0))
            y = self.width / 2 + (by - self.width / 2) * 0.35
        else:
            fx, fy = SLOTS[pl.slot]
            shift = (bx - self.length / 2) * SLOT_SHIFT[pl.slot]
            x = min(self.length - 2.0, max(3.0, fx * self.length + shift))
            y = min(self.width - 1.0, max(1.0, fy * self.width + (by - fy * self.width) * 0.3))
        return self.frame(pl.team, (x, y))

    def nearest(self, team: Team, period: int, t: float, point: Point) -> SimPlayer:
        outfield = [p for p in self.on_pitch(team, period, t) if p.slot != 0]
        return min(outfield, key=lambda p: (math.dist(self.anchor(p, point), point), p.ref))

    # --- bookkeeping --------------------------------------------------------------

    def key(self, period: int, t: float, p: Point) -> None:
        self.ball_keys[period].append((t, p[0], p[1]))

    def involve(self, period: int, pl: SimPlayer, t0: float, t1: float, at: Point | None) -> None:
        """Player heads for `at` (or follows the ball if None) between t0 and t1."""
        self.involvements.append((period, pl.ref, t0, t1, at))

    def emit(
        self,
        type_: EventType,
        st: _State,
        *,
        t: float | None = None,
        team: Team | None = None,
        player: SimPlayer | None = None,
        recipient: SimPlayer | None = None,
        opponent: SimPlayer | None = None,
        **fields: object,
    ) -> RawEvent:
        ev = RawEvent(
            type=type_,
            period=st.period,
            t=st.t if t is None else t,
            team=team if team is not None else (player.team if player else st.team),
            player=player.ref if player else None,
            recipient=recipient.ref if recipient else None,
            opponent=opponent.ref if opponent else None,
            **fields,  # type: ignore[arg-type]
        )
        self.raw.append(ev)
        return ev

    def close_live(self, st: _State, at: float) -> None:
        end = min(at, PERIOD_S)
        if end > st.live_start:
            self.live.append((st.period, st.team, st.live_start, end))

    def switch(self, st: _State, team: Team, at: float) -> None:
        if team != st.team:
            self.close_live(st, at)
            st.team, st.live_start = team, at

    def restart(
        self,
        st: _State,
        team: Team,
        kind: EventSubtype,
        at: Point | None,
        dead: tuple[float, float],
    ) -> None:
        """Ball dead for a while, then `team` restarts play with `kind`."""
        self.close_live(st, st.t)
        st.t += self.rng.uniform(*dead)
        if kind == EventSubtype.GOAL_KICK:
            taker = self.keeper(team, st.period, st.t)
            spot = self.frame(team, (2.5, self.width / 2))
        elif kind == EventSubtype.KICK_OFF:
            spot = (self.length / 2, self.width / 2)
            taker = self.nearest(team, st.period, st.t, spot)
        else:
            assert at is not None
            spot = self.clamp(at, 0.4)
            taker = self.nearest(team, st.period, st.t, spot)
        self.key(st.period, st.t, spot)
        self.involve(st.period, taker, st.t - 3.0, st.t + 0.3, spot)
        st.team, st.ball, st.carrier, st.restart, st.live_start = team, spot, taker, kind, st.t

    # --- play ---------------------------------------------------------------------

    def play_period(self, period: int, kickoff_team: Team) -> None:
        spot = (self.length / 2, self.width / 2)
        st = _State(
            period=period,
            t=0.0,
            team=kickoff_team,
            carrier=self.nearest(kickoff_team, period, 0.0, spot),
            ball=spot,
            restart=EventSubtype.KICK_OFF,
        )
        self.key(period, 0.0, spot)
        while st.t < PERIOD_S:
            self.turn(st)
        self.close_live(st, PERIOD_S)

    def turn(self, st: _State) -> None:
        """The carrier controls the ball, then passes, shoots, takes someone on or carries it."""
        c = st.carrier
        touch = self.emit(EventType.TOUCH, st, player=c, xy=st.ball)
        self.key(st.period, st.t, st.ball)
        hold = 0.0 if st.restart else self.rng.uniform(0.6, 2.0)
        self.involve(st.period, c, st.t - 0.3, st.t + hold, None)
        st.t += hold
        if st.t >= PERIOD_S:
            return
        action = self.choose_action(st)
        subtype = st.restart or EventSubtype.OPEN_PLAY
        st.restart = None
        if action == "shot":
            self.do_shot(st, touch, subtype)
        elif action == "duel":
            self.do_duel(st, touch)
        elif action == "carry":
            self.do_carry(st, touch, subtype)
        else:
            self.do_pass(st, touch, subtype)

    def choose_action(self, st: _State) -> Literal["pass", "shot", "duel", "carry"]:
        carried, st.just_carried = st.just_carried, False
        if st.restart in (EventSubtype.KICK_OFF, EventSubtype.KICK_IN, EventSubtype.GOAL_KICK):
            return "pass"
        if st.carrier.slot == 0:
            return "pass"
        x, y = self.frame(st.carrier.team, st.ball)
        goal_dist = math.hypot(self.length - x, self.width / 2 - y)
        if st.restart == EventSubtype.FREE_KICK:
            return "shot" if goal_dist < 14 and self.rng.random() < 0.5 else "pass"
        p_shot = 0.0 if goal_dist > 20 else 0.06 + 0.5 * (1 - goal_dist / 20) ** 2
        p_duel = 0.13
        p_carry = 0.0 if carried else 0.16
        r = self.rng.random()
        if r < p_shot:
            return "shot"
        if r < p_shot + p_duel:
            return "duel"
        if r < p_shot + p_duel + p_carry:
            return "carry"
        return "pass"

    def do_pass(self, st: _State, touch: RawEvent, subtype: EventSubtype) -> None:
        c = st.carrier
        mates = [p for p in self.on_pitch(c.team, st.period, st.t) if p.ref != c.ref]
        bx = self.frame(c.team, st.ball)[0]
        weights = []
        for p in mates:
            anchor = self.anchor(p, st.ball)
            ax = self.frame(c.team, anchor)[0]
            forward = 1.5 if ax > bx + 2 else 1.0
            weights.append(
                math.exp(-math.dist(anchor, st.ball) / 11.0)
                * forward
                * (0.2 if p.slot == 0 else 1.0)
            )
        mate = self.rng.choices(mates, weights)[0]
        ax, ay = self.anchor(mate, st.ball)
        target = self.clamp((ax + self.rng.gauss(0, 1.5), ay + self.rng.gauss(0, 1.5)))
        dist = max(1.0, math.dist(target, st.ball))
        base = 0.84 if c.team == US else 0.76
        into_final_third = self.frame(c.team, target)[0] > 0.72 * self.length
        p_ok = base - 0.012 * max(0.0, dist - 8) - (0.07 if into_final_third else 0.0)
        if subtype in (EventSubtype.KICK_OFF, EventSubtype.GOAL_KICK):
            p_ok += 0.08
        p_ok = min(0.95, max(0.4, p_ok))
        speed = self.rng.uniform(7.0, 12.0)
        r = self.rng.random()
        other = other_team(c.team)
        if r < p_ok:
            arrive = st.t + dist / speed
            # via_wall stays false: whether the ball is in play off the boards is unconfirmed.
            self.emit(
                EventType.PASS,
                st,
                player=c,
                recipient=mate,
                subtype=subtype,
                outcome=Outcome.COMPLETE,
                xy=st.ball,
                end=target,
                t_end=arrive,
                related=[touch],
            )
            self.involve(st.period, mate, st.t, arrive + 0.3, target)
            self.key(st.period, arrive, target)
            st.t, st.ball, st.carrier = arrive, target, mate
        elif r < p_ok + (1 - p_ok) * 0.68:
            frac = self.rng.uniform(0.35, 0.9)
            cut = (
                st.ball[0] + (target[0] - st.ball[0]) * frac,
                st.ball[1] + (target[1] - st.ball[1]) * frac,
            )
            t_cut = st.t + dist * frac / speed
            interceptor = self.nearest(other, st.period, st.t, cut)
            pass_ev = self.emit(
                EventType.PASS,
                st,
                player=c,
                subtype=subtype,
                outcome=Outcome.INTERCEPTED,
                xy=st.ball,
                end=cut,
                t_end=t_cut,
                related=[touch],
            )
            self.emit(
                EventType.INTERCEPTION, st, t=t_cut, player=interceptor, xy=cut, related=[pass_ev]
            )
            self.involve(st.period, interceptor, t_cut - 1.0, t_cut + 0.3, cut)
            self.key(st.period, t_cut, cut)
            self.switch(st, other, t_cut)
            st.t, st.ball, st.carrier = t_cut, cut, interceptor
        else:
            angle = math.atan2(target[1] - st.ball[1], target[0] - st.ball[0]) + self.rng.gauss(
                0, 0.5
            )
            aim = (st.ball[0] + math.cos(angle), st.ball[1] + math.sin(angle))
            out = self.out_point(st.ball, aim)
            t_out = st.t + math.dist(out, st.ball) / speed
            self.emit(
                EventType.PASS,
                st,
                player=c,
                subtype=subtype,
                outcome=Outcome.OUT,
                xy=st.ball,
                end=out,
                t_end=t_out,
                related=[touch],
            )
            self.key(st.period, t_out, out)
            st.t = t_out
            out_x = self.frame(c.team, out)[0]
            if out_x >= self.length - 1e-6:  # over the goal line it was attacking
                self.restart(st, other, EventSubtype.GOAL_KICK, None, dead=(6, 10))
            elif out_x <= 1e-6:  # over its own goal line; corners are unconfirmed, so a kick-in
                near_side = 0.4 if out[1] < self.width / 2 else self.width - 0.4
                spot = self.frame(c.team, (1.0, near_side))
                self.restart(st, other, EventSubtype.KICK_IN, spot, dead=(5, 9))
            else:
                self.restart(st, other, EventSubtype.KICK_IN, out, dead=(5, 9))

    def do_duel(self, st: _State, touch: RawEvent) -> None:
        c = st.carrier
        other = other_team(c.team)
        defender = self.nearest(other, st.period, st.t, st.ball)
        weights = (0.42, 0.40, 0.14, 0.04) if c.team == US else (0.36, 0.46, 0.14, 0.04)
        outcome = self.rng.choices(
            [Outcome.ATTACKER_WON, Outcome.DEFENDER_WON, Outcome.CONTESTED, Outcome.FOUL], weights
        )[0]
        t_end = st.t + self.rng.uniform(1.0, 2.2)
        duel = self.emit(
            EventType.DUEL,
            st,
            player=c,
            opponent=defender,
            subtype=EventSubtype.GROUND,
            outcome=outcome,
            xy=st.ball,
            t_end=t_end,
            related=[touch],
        )
        self.involve(st.period, defender, st.t - 1.0, t_end, None)
        self.involve(st.period, c, st.t, t_end, None)
        if outcome == Outcome.ATTACKER_WON:
            beyond = self.advance(st.ball, c.team, self.rng.uniform(2.5, 5.0), spread=0.6)
            self.key(st.period, t_end, beyond)
            st.t, st.ball = t_end, beyond
        elif outcome == Outcome.DEFENDER_WON:
            won = self.clamp(
                (st.ball[0] + self.rng.gauss(0, 0.8), st.ball[1] + self.rng.gauss(0, 0.8))
            )
            self.key(st.period, t_end, won)
            self.switch(st, other, t_end)
            st.t, st.ball, st.carrier = t_end, won, defender
        elif outcome == Outcome.CONTESTED:
            self.loose_ball(st, st.ball, t_end, related=[duel])
        else:
            foul = self.emit(
                EventType.FOUL,
                st,
                t=st.t + 0.5,
                player=defender,
                opponent=c,
                xy=st.ball,
                related=[duel],
            )
            if self.cards < 2 and self.rng.random() < 0.25:
                self.cards += 1
                self.emit(  # cards come from the match sheet: no location
                    EventType.CARD,
                    st,
                    t=st.t + 0.5,
                    player=defender,
                    subtype=EventSubtype.YELLOW,
                    source=Source.HUMAN,
                    related=[foul],
                )
            st.t = t_end
            self.restart(st, c.team, EventSubtype.FREE_KICK, st.ball, dead=(8, 14))

    def do_carry(self, st: _State, touch: RawEvent, subtype: EventSubtype) -> None:
        c = st.carrier
        end = self.advance(st.ball, c.team, self.rng.uniform(3.0, 8.0), spread=0.7)
        t_end = st.t + math.dist(end, st.ball) / self.rng.uniform(3.5, 5.5)
        self.emit(
            EventType.CARRY,
            st,
            player=c,
            subtype=subtype,
            xy=st.ball,
            end=end,
            t_end=t_end,
            related=[touch],
        )
        self.involve(st.period, c, st.t, t_end, None)
        self.key(st.period, t_end, end)
        st.t, st.ball, st.just_carried = t_end, end, True

    def do_shot(self, st: _State, touch: RawEvent, subtype: EventSubtype) -> None:
        c = st.carrier
        other = other_team(c.team)
        x, y = self.frame(c.team, st.ball)
        xg = fixture_xg(math.hypot(self.length - x, self.width / 2 - y), self.goal_angle(x, y))
        r = self.rng.random()
        if r < 0.03:
            outcome = Outcome.WOODWORK
        elif r < 0.17:
            outcome = Outcome.BLOCKED
        elif r < 0.53:
            outcome = Outcome.OFF_TARGET
        elif self.rng.random() < min(0.65, 0.18 + 1.1 * xg):
            outcome = Outcome.GOAL
        else:
            outcome = Outcome.SAVED
        side = self.rng.choice((-1, 1))
        keeper = self.keeper(other, st.period, st.t)
        if outcome == Outcome.GOAL:
            end = self.frame(
                c.team, (self.length, self.width / 2 + self.rng.uniform(-0.9, 0.9) * self.goal_half)
            )
        elif outcome == Outcome.SAVED:
            end = self.anchor(keeper, st.ball)
        elif outcome == Outcome.OFF_TARGET:
            wide = self.goal_half + self.rng.uniform(0.3, 4.0)
            end = self.frame(c.team, (self.length, self.width / 2 + side * wide))
        elif outcome == Outcome.WOODWORK:
            end = self.frame(c.team, (self.length, self.width / 2 + side * self.goal_half))
        else:
            end = self.advance(st.ball, c.team, self.rng.uniform(1.5, 3.0), spread=0.2)
        t_end = st.t + math.dist(end, st.ball) / self.rng.uniform(14.0, 22.0)
        shot = self.emit(
            EventType.SHOT,
            st,
            player=c,
            subtype=subtype,
            outcome=outcome,
            xy=st.ball,
            end=end,
            t_end=t_end,
            xg=round(xg, 3),
            related=[touch],
        )
        self.key(st.period, t_end, end)
        st.t = t_end
        if outcome == Outcome.GOAL:
            self.restart(st, other, EventSubtype.KICK_OFF, None, dead=(25, 40))
        elif outcome == Outcome.SAVED:
            self.emit(EventType.SAVE, st, player=keeper, xy=end, related=[shot])
            self.involve(st.period, keeper, st.t - 1.0, st.t + 0.5, end)
            if self.rng.random() < 0.6:  # held: the keeper restarts play
                self.switch(st, other, st.t)
                st.carrier, st.ball = keeper, end
            else:
                self.loose_ball(st, end, st.t, related=[shot])
        elif outcome == Outcome.OFF_TARGET:
            self.restart(st, other, EventSubtype.GOAL_KICK, None, dead=(6, 10))
        else:
            if outcome == Outcome.BLOCKED:
                blocker = self.nearest(other, st.period, st.t, end)
                self.emit(EventType.BLOCK, st, player=blocker, xy=end, related=[shot])
                self.involve(st.period, blocker, st.t - 1.2, st.t + 0.3, end)
            self.loose_ball(st, end, st.t, related=[shot])

    def loose_ball(self, st: _State, at: Point, t: float, related: list[RawEvent]) -> None:
        team = self.rng.choice((US, OPP))
        spot = self.clamp((at[0] + self.rng.gauss(0, 1.5), at[1] + self.rng.gauss(0, 1.5)))
        t_won = t + self.rng.uniform(0.6, 1.6)
        winner = self.nearest(team, st.period, t, spot)
        self.emit(EventType.RECOVERY, st, t=t_won, player=winner, xy=spot, related=related)
        self.involve(st.period, winner, t, t_won, spot)
        self.key(st.period, t_won, spot)
        self.switch(st, team, t_won)
        st.t, st.ball, st.carrier = t_won, spot, winner

    # --- positions ----------------------------------------------------------------

    def ball_series(self, period: int, n: int) -> list[Point]:
        keys = sorted(self.ball_keys[period], key=lambda k: k[0])
        times = [k[0] for k in keys]
        out: list[Point] = []
        for i in range(n):
            t = i / SIM_FPS
            j = bisect.bisect_right(times, t)
            if j == 0:
                out.append((keys[0][1], keys[0][2]))
            elif j == len(keys):
                out.append((keys[-1][1], keys[-1][2]))
            else:
                t0, x0, y0 = keys[j - 1]
                t1, x1, y1 = keys[j]
                f = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                out.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
        return out

    def positions(self, period: int) -> tuple[list[Point], dict[str, list[Point | None]]]:
        """True positions at SIM_FPS (None while off the pitch), and the ball."""
        n = round(PERIOD_S * SIM_FPS) + 1
        dt_s = 1.0 / SIM_FPS
        ball = self.ball_series(period, n)
        targets: dict[str, dict[int, Point | None]] = {}
        for per, ref, t0, t1, at in self.involvements:
            if per != period:
                continue
            slots = targets.setdefault(ref, {})
            for k in range(
                max(0, math.ceil(t0 * SIM_FPS)), min(n - 1, math.floor(t1 * SIM_FPS)) + 1
            ):
                slots[k] = at
        tracks: dict[str, list[Point | None]] = {}
        for ref, pl in self.players.items():
            series: list[Point | None] = [None] * n
            own = targets.get(ref, {})
            phase_x, phase_y, period_x, period_y = pl.wander
            for s in self.stints:
                if s.ref != ref or s.period != period:
                    continue
                k0 = math.ceil(s.start * SIM_FPS)
                k1 = n - 1 if s.end >= PERIOD_S else math.ceil(s.end * SIM_FPS) - 1
                pos = self.anchor(pl, ball[k0])
                vel = (0.0, 0.0)
                for k in range(k0, k1 + 1):
                    t = k * dt_s
                    if k in own:
                        at = own[k]
                        target = ball[k] if at is None else at
                    else:
                        ax, ay = self.anchor(pl, ball[k])
                        target = (
                            ax + 2.0 * math.sin(math.tau * t / period_x + phase_x),
                            ay + 1.6 * math.sin(math.tau * t / period_y + phase_y),
                        )
                    want = _clip(
                        ((target[0] - pos[0]) / TAU_S, (target[1] - pos[1]) / TAU_S), pl.vmax
                    )
                    dv = _clip((want[0] - vel[0], want[1] - vel[1]), ACCEL_MPS2 * dt_s)
                    vel = (vel[0] + dv[0], vel[1] + dv[1])
                    pos = (
                        min(self.length - 0.3, max(0.3, pos[0] + vel[0] * dt_s)),
                        min(self.width - 0.3, max(0.3, pos[1] + vel[1] * dt_s)),
                    )
                    series[k] = pos
            tracks[ref] = series
        return ball, tracks


def _clip(v: Point, limit: float) -> Point:
    norm = math.hypot(*v)
    return v if norm <= limit else (v[0] * limit / norm, v[1] * limit / norm)


def _r1(v: float) -> float:
    return round(v, 1)


class _Coverage:
    """Coverage segments of the fixture, with the same lookup rule as MatchDoc.segment_at."""

    def __init__(self, segments: list[CoverageSegment]) -> None:
        self.segments = sorted(segments, key=lambda s: (s.period, s.t_start))

    def status_at(self, period: int, t: float) -> SegmentStatus:
        for seg in self.segments:
            if seg.period == period and seg.t_start <= t <= seg.t_end:
                return seg.status
        raise ValueError(f"no coverage segment at period {period}, t={t}")

    def good_samples(self, period: int, n: int) -> list[bool]:
        return [self.status_at(period, k / SIM_FPS) == SegmentStatus.GOOD for k in range(n)]

    def good_seconds(self, period: int, a: float, b: float) -> float:
        return sum(
            max(0.0, min(b, s.t_end) - max(a, s.t_start))
            for s in self.segments
            if s.period == period and s.status == SegmentStatus.GOOD
        )


def _coverage_segments(rng: random.Random) -> list[CoverageSegment]:
    """A few bad stretches per period (ball lost, blur, ...), good footage in between."""
    statuses = [
        SegmentStatus.BALL_LOST,
        SegmentStatus.BLURRY,
        SegmentStatus.OFF_PITCH,
        SegmentStatus.REPLAY_OR_CUT,
    ]
    out: list[CoverageSegment] = []
    for period in (1, 2):
        bad: list[tuple[float, float, SegmentStatus]] = []
        wanted = rng.randint(4, 6)
        for _ in range(200):
            if len(bad) == wanted:
                break
            length = rng.uniform(60, 90) if rng.random() < 0.15 else rng.uniform(8, 50)
            start = round(rng.uniform(30, PERIOD_S - length - 30), 1)
            end = round(start + length, 1)
            if any(start < e + 15 and end > s - 15 for s, e, _ in bad):
                continue
            bad.append((start, end, rng.choices(statuses, [0.5, 0.25, 0.15, 0.10])[0]))
        cursor = 0.0
        for start, end, status in sorted(bad):
            out.append(_segment(rng, period, cursor, start, SegmentStatus.GOOD))
            out.append(_segment(rng, period, start, end, status))
            cursor = end
        out.append(_segment(rng, period, cursor, PERIOD_S, SegmentStatus.GOOD))
    return out


def _segment(
    rng: random.Random, period: int, start: float, end: float, status: SegmentStatus
) -> CoverageSegment:
    lo, hi = (0.9, 0.99) if status == SegmentStatus.GOOD else (0.6, 0.95)
    return CoverageSegment(
        period=period,
        t_start=start,
        t_end=end,
        status=status,
        confidence=round(rng.uniform(lo, hi), 2),
    )


def _finalize_events(raw: list[RawEvent], cov: _Coverage, rng: random.Random) -> list[MatchEvent]:
    """Drop what bad footage hides, give ids, link related events, add YouTube times."""
    ordered = sorted(
        enumerate(raw), key=lambda item: (item[1].period, round(item[1].t, 2), item[0])
    )
    kept: list[RawEvent] = []
    for _, ev in ordered:
        t = round(ev.t, 2)
        if t > PERIOD_S:
            continue
        if ev.source == Source.AUTO and cov.status_at(ev.period, t) != SegmentStatus.GOOD:
            if ev.type == EventType.SHOT and ev.outcome == Outcome.GOAL:
                # The camera missed it, but every goal reaches the match sheet.
                ev = dataclasses.replace(
                    ev,
                    source=Source.HUMAN,
                    xy=None,
                    end=None,
                    xg=None,
                    t_end=None,
                    via_wall=False,
                    related=[],
                )
            else:
                continue
        kept.append(ev)
    ids = {ev: f"e{n:05d}" for n, ev in enumerate(kept, start=1)}
    events: list[MatchEvent] = []
    for ev in kept:
        human = ev.source == Source.HUMAN
        t = round(ev.t, 2)
        t_end = None if ev.t_end is None else max(t, round(min(ev.t_end, PERIOD_S), 2))
        youtube_t = round(YOUTUBE_OFFSETS[ev.period] + t, 2)
        player = ev.player
        if not human and player is not None and rng.random() < 0.02:
            player = None  # identity not resolved for this one
        lo, hi = CONFIDENCE.get(ev.type, (0.5, 0.9))
        events.append(
            MatchEvent(
                id=ids[ev],
                type=ev.type,
                subtype=ev.subtype,
                outcome=ev.outcome,
                period=ev.period,
                t=t,
                t_end=t_end,
                youtube_t=youtube_t,
                frame=None if human else round(youtube_t * SOURCE_FPS),
                team=ev.team,
                player=player,
                recipient=ev.recipient,
                opponent=ev.opponent,
                x=_r1(ev.xy[0]) if ev.xy else None,
                y=_r1(ev.xy[1]) if ev.xy else None,
                end_x=_r1(ev.end[0]) if ev.end else None,
                end_y=_r1(ev.end[1]) if ev.end else None,
                via_wall=ev.via_wall,
                xg=ev.xg,
                related_event_ids=[ids[r] for r in ev.related if r in ids],
                confidence=1.0 if human else round(rng.uniform(lo, hi), 2),
                source=ev.source,
                verified=human or rng.random() < 0.15,
            )
        )
    return events


def _dropouts(base: list[bool], rng: random.Random, p_start: float, max_len: int) -> list[bool]:
    """Short runs of missed detections on top of `base` visibility."""
    out: list[bool] = []
    left = 0
    for ok in base:
        if left > 0:
            out.append(False)
            left -= 1
        elif ok and rng.random() < p_start:
            left = rng.randint(1, max_len) - 1
            out.append(False)
        else:
            out.append(ok)
    return out


def _visibility(
    ball: list[Point],
    tracks: dict[str, list[Point | None]],
    good: list[bool],
    period: int,
    seed: int,
) -> tuple[list[bool], dict[str, list[bool]]]:
    """What the ball-following camera saw: nothing in bad footage, players near the ball."""
    alpha = (1 / SIM_FPS) / (1.2 + 1 / SIM_FPS)  # the camera lags the ball by ~1 s
    cam: list[float] = []
    cx = ball[0][0]
    for p in ball:
        cx += alpha * (p[0] - cx)
        cam.append(cx)
    ball_vis = _dropouts(good, random.Random(f"{seed}:{period}:ball"), 0.03, 8)
    vis: dict[str, list[bool]] = {}
    for ref, series in tracks.items():
        base = [
            p is not None and good[k] and abs(p[0] - cam[k]) <= HALF_VIEW_M
            for k, p in enumerate(series)
        ]
        vis[ref] = _dropouts(base, random.Random(f"{seed}:{period}:{ref}"), 0.015, 8)
    return ball_vis, vis


def _smooth(speeds: list[float]) -> list[float]:
    return [
        sum(speeds[max(0, i - 1) : i + 2]) / len(speeds[max(0, i - 1) : i + 2])
        for i in range(len(speeds))
    ]


def _runs_above(values: list[float], threshold: float, min_len: int) -> int:
    count = length = 0
    for v in [*values, -math.inf]:
        if v > threshold:
            length += 1
        else:
            count += length >= min_len
            length = 0
    return count


@dataclass
class _Motion:
    """Fixture-only distance bookkeeping for one player (the real version is Phase M6)."""

    on: int = 0
    on_good: int = 0
    visible: int = 0
    visible_m: float = 0.0
    bridged_m: float = 0.0
    visible_steps: int = 0
    runs: list[list[float]] = field(default_factory=list)

    def add(self, series: list[Point | None], vis: list[bool], good: list[bool]) -> None:
        last_seen: Point | None = None
        prev_visible = False
        run: list[float] = []
        for k, p in enumerate(series):
            if p is None:  # off the pitch
                if run:
                    self.runs.append(run)
                run, last_seen, prev_visible = [], None, False
                continue
            self.on += 1
            self.on_good += good[k]
            if vis[k]:
                self.visible += 1
                prev = series[k - 1]
                if prev_visible and prev is not None:
                    step = math.dist(prev, p)
                    self.visible_m += step
                    self.visible_steps += 1
                    run.append(step * SIM_FPS)
                elif last_seen is not None:
                    self.bridged_m += math.dist(last_seen, p)  # ran at least this far unseen
                last_seen, prev_visible = p, True
            else:
                if run:
                    self.runs.append(run)
                run, prev_visible = [], False
        if run:
            self.runs.append(run)

    def distance(
        self, settings: StatsSettings, scale: Literal["measured", "estimated"]
    ) -> DistanceStats:
        if self.on == 0:
            return DistanceStats(
                scale=scale,
                visibility_pct=None,
                visible_m=None,
                minimum_m=None,
                estimated_m=None,
                sprints=None,
                top_speed_mps=None,
            )
        visibility = 100 * self.visible / self.on
        minimum = self.visible_m + self.bridged_m
        estimated = None
        if visibility >= settings.distance_estimate_min_visibility_pct and self.visible_steps:
            pace = self.visible_m / (self.visible_steps / SIM_FPS)
            estimated = max(minimum, pace * self.on / SIM_FPS)
        smoothed = [_smooth(run) for run in self.runs]
        speeds = [v for run in smoothed for v in run]
        min_len = math.ceil(settings.sprint_min_duration_s * SIM_FPS)
        return DistanceStats(
            scale=scale,
            visibility_pct=round(visibility, 1),
            visible_m=round(self.visible_m),
            minimum_m=round(minimum),
            estimated_m=round(estimated) if estimated is not None else None,
            sprints=sum(_runs_above(run, settings.sprint_speed_mps, min_len) for run in smoothed),
            top_speed_mps=round(min(max(speeds), 10.0), 1) if speeds else None,
        )


def _export_period(
    period: int,
    ball: list[Point],
    ball_vis: list[bool],
    tracks: dict[str, list[Point | None]],
    vis: dict[str, list[bool]],
) -> PeriodPositions:
    """Downsample to EXPORT_FPS; one track per stint, null where not visible."""
    step = SIM_FPS // EXPORT_FPS
    samples = range(0, len(ball), step)
    n_out = len(samples)
    out = [
        PositionTrack(
            ref="ball",
            start=0,
            x=[_r1(ball[k][0]) if ball_vis[k] else None for k in samples],
            y=[_r1(ball[k][1]) if ball_vis[k] else None for k in samples],
        )
    ]
    for ref, series in tracks.items():
        j = 0
        while j < n_out:
            if series[j * step] is None:
                j += 1
                continue
            start = j
            while j < n_out and series[j * step] is not None:
                j += 1
            ks = [i * step for i in range(start, j)]
            points = [series[k] if vis[ref][k] else None for k in ks]
            out.append(
                PositionTrack(
                    ref=ref,
                    start=start,
                    x=[_r1(p[0]) if p else None for p in points],
                    y=[_r1(p[1]) if p else None for p in points],
                )
            )
    return PeriodPositions(period=period, t0=0.0, n_samples=n_out, tracks=out)


def _participants(sim: MatchSim) -> list[Participant]:
    shirts = {pid: shirt for pid, _, shirt, _ in ROSTER}
    out = []
    for ref, pl in sim.players.items():
        role = Role.GOALKEEPER if pl.slot == 0 else Role.OUTFIELD
        if pl.team == US:
            pid = ref.removeprefix("us:")
            out.append(
                Participant(ref=ref, team=US, player_id=pid, shirt_number=shirts[pid], role=role)
            )
        else:
            out.append(
                Participant(
                    ref=ref, team=OPP, player_id=None, shirt_number=OPPONENT_SHIRTS[ref], role=role
                )
            )
    return sorted(out, key=lambda p: (p.team != US, p.role != Role.GOALKEEPER, p.ref))


@dataclass(frozen=True)
class FixtureBundle:
    roster: RosterDoc
    match: MatchDoc
    events: EventsDoc
    stats: StatsDoc
    positions: PositionsDoc


def build_fixture(spec: FixtureSpec = FIXTURES[0]) -> FixtureBundle:
    seed = spec.seed
    pitch = load_pitch("home_arena")
    rules = load_rules("halisaha_6v6")
    rng = random.Random(seed)
    sim = MatchSim(rng, pitch, [Stint(*row) for row in STINTS])
    sim.play_period(1, US)
    sim.play_period(2, OPP)

    segments = _coverage_segments(rng)
    cov = _Coverage(segments)
    events = _finalize_events(sim.raw, cov, rng)
    participants = _participants(sim)
    score = {US: 0, OPP: 0}
    for ev in events:
        if ev.type == EventType.SHOT and ev.outcome == Outcome.GOAL:
            score[ev.team] += 1
    good_s = sum(s.t_end - s.t_start for s in segments if s.status == SegmentStatus.GOOD)

    match = MatchDoc(
        match_id=spec.match_id,
        synthetic=True,
        date=spec.date,
        competition=spec.competition,
        venue_id=pitch.venue_id,
        opponent=Opponent(name=spec.opponent),
        score=Score(us=score[US], opponent=score[OPP], verified=True),
        periods=[
            Period(
                period=p,
                duration_s=PERIOD_S,
                our_direction=AttackDirection.POSITIVE_X if p == 1 else AttackDirection.NEGATIVE_X,
                youtube_id=YOUTUBE_ID,
                youtube_offset_s=YOUTUBE_OFFSETS[p],
            )
            for p in (1, 2)
        ],
        source_video=SourceVideo(origin="youtube", fps=SOURCE_FPS, width=1920, height=1080),
        pitch=pitch.geometry(),
        participants=participants,
        coverage=Coverage(coverage_pct=round(100 * good_s / (2 * PERIOD_S), 1), segments=segments),
        pipeline=PipelineInfo(
            name="saha-fixtures",
            version=__version__,
            git_commit=None,
            processed_at=dt.datetime(2026, 12, 3, tzinfo=dt.UTC),
        ),
    )

    settings = StatsSettings(
        rate_basis_min=rules.rate_basis_min,
        rate_min_observed_min=10.0,
        distance_estimate_min_visibility_pct=60.0,
        sprint_speed_mps=6.5,
        sprint_min_duration_s=1.0,
    )
    motions = {ref: _Motion() for ref in sim.players}
    periods = []
    for period in (1, 2):
        ball, tracks = sim.positions(period)
        good = cov.good_samples(period, len(ball))
        ball_vis, vis = _visibility(ball, tracks, good, period, seed)
        for ref, series in tracks.items():
            motions[ref].add(series, vis[ref], good)
        periods.append(_export_period(period, ball, ball_vis, tracks, vis))

    scale: Literal["measured", "estimated"] = "measured" if pitch.measured else "estimated"
    player_counts, team_counts = count_events(events)
    players = []
    for part in participants:
        motion = motions[part.ref]
        observed = round(motion.on_good / SIM_FPS / 60, 1)
        raw = player_counts.get(part.ref, zero_counts())
        if observed >= settings.rate_min_observed_min:
            per44 = {k: round(v * settings.rate_basis_min / observed, 2) for k, v in raw.items()}
        else:
            per44 = dict.fromkeys(raw)
        players.append(
            PlayerStats(
                ref=part.ref,
                team=part.team,
                player_id=part.player_id,
                observed_min=observed,
                counts=CountStats(**raw),
                per44=RateStats(**per44),
                distance=motion.distance(settings, scale),
            )
        )
    possession = {US: 0.0, OPP: 0.0}
    for period, team, a, b in sim.live:
        possession[team] += cov.good_seconds(period, a, b)
    us_pct = round(100 * possession[US] / (possession[US] + possession[OPP]), 1)
    stats = StatsDoc(
        match_id=spec.match_id,
        settings=settings,
        players=players,
        teams=[
            TeamStats(
                team=US,
                goals=score[US],
                possession_pct=us_pct,
                counts=CountStats(**team_counts[US]),
            ),
            TeamStats(
                team=OPP,
                goals=score[OPP],
                possession_pct=round(100 - us_pct, 1),
                counts=CountStats(**team_counts[OPP]),
            ),
        ],
    )

    roster = RosterDoc(
        team_name="Demo FC",
        players=[
            RosterPlayer(
                player_id=pid, display_name=name, shirt_number=shirt, positions=pos, active=True
            )
            for pid, name, shirt, pos in ROSTER
        ],
    )
    return FixtureBundle(
        roster=roster,
        match=match,
        events=EventsDoc(match_id=spec.match_id, events=events),
        stats=stats,
        positions=PositionsDoc(match_id=spec.match_id, fps=EXPORT_FPS, periods=periods),
    )


def render_fixtures() -> dict[Path, str]:
    """Every fixture file and its content: the shared roster, then one folder per match."""
    base = contract_dir() / "fixtures"
    files: dict[Path, str] = {}
    for spec in FIXTURES:
        fx = build_fixture(spec)
        files[base / "roster.json"] = to_json_text(fx.roster.model_dump(mode="json"))
        files.update(_match_files(base / spec.match_id, fx))
    return files


def _match_files(match_dir: Path, fx: FixtureBundle) -> dict[Path, str]:
    return {
        match_dir / "match.json": to_json_text(fx.match.model_dump(mode="json")),
        match_dir / "events.json": to_json_text(fx.events.model_dump(mode="json")),
        match_dir / "stats.json": to_json_text(
            fx.stats.model_dump(mode="json"), inline_threshold=10_000
        ),
        match_dir / "positions.json": to_json_text(
            fx.positions.model_dump(mode="json"), inline_separators=(",", ":")
        ),
    }
