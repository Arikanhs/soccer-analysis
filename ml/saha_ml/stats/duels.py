"""The duel engine, v1 rules (brief §4.0): a dribble and a tackle are one event seen from two
sides. A carrier's touch with an opponent within reach is a duel; its outcome comes from who
touches the ball next and where the carrier ends up. Nothing here reads files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from saha_ml.events.chains import Sides
from saha_ml.events.detect import REFEREE, People
from saha_ml.stats.config import DuelSettings

ATTACKER_WON, DEFENDER_WON, CONTESTED = "attacker_won", "defender_won", "contested"


@dataclass
class Duel:
    frame: int  # the carrier's first touch with the defender close
    frame_end: int  # their last
    carrier: str
    carrier_team: str
    defender: str
    defender_team: str
    x: float
    y: float
    outcome: str
    distance_m: float  # carrier to defender at the first touch


def _where(people: People, frame: int, person: str) -> tuple[float, float] | None:
    s = people.at(frame)
    hit = np.flatnonzero(people.person[s] == person)
    if not len(hit):
        return None
    k = s.start + int(hit[0])
    return float(people.x[k]), float(people.y[k])


def _closest_opponent(people: People, frame: int, team: str, x: float, y: float):
    s = people.at(frame)
    idx = np.arange(s.start, s.stop)
    opp = idx[(people.team[idx] != team) & (people.team[idx] != REFEREE) & (people.team[idx] != "")]
    if not len(opp):
        return None
    d = np.hypot(people.x[opp] - x, people.y[opp] - y)
    k = int(np.argmin(d))
    return int(opp[k]), float(d[k])


def find_duels(touches: list[dict], people: People, sides: Sides, cfg: DuelSettings,
               fps: float) -> list[Duel]:  # fmt: skip
    """`touches`: the events stage's touches in time order (frame, person, team, x_m, y_m)."""
    cand: list[tuple[int, int, float]] = []  # (touch index, defender row, distance)
    for i, t in enumerate(touches):
        if t["team"] not in ("A", "B"):
            continue
        hit = _closest_opponent(people, t["frame"], t["team"], t["x_m"], t["y_m"])
        if hit is not None and hit[1] <= cfg.reach_m:
            cand.append((i, hit[0], hit[1]))
    # touches of one carrier against one defender close in time: one duel
    episodes: list[list[tuple[int, int, float]]] = []
    for c in cand:
        i, k, _ = c
        if episodes:
            j, kk, _ = episodes[-1][-1]
            same = (touches[j]["person"] == touches[i]["person"]
                    and people.person[kk] == people.person[k])  # fmt: skip
            if same and (touches[i]["frame"] - touches[j]["frame"]) / fps <= cfg.merge_s:
                episodes[-1].append(c)
                continue
        episodes.append([c])
    duels = []
    won_by = -1  # the touch that won the last duel for its defender: not a new duel itself
    for ep in episodes:
        if ep[0][0] == won_by:
            ep = ep[1:]
        if not ep:
            continue
        i0, k0, d0 = ep[0]
        i1 = ep[-1][0]
        t0, t1 = touches[i0], touches[i1]
        carrier, team = t0["person"], t0["team"]
        defender, dteam = str(people.person[k0]), str(people.team[k0])
        outcome = CONTESTED
        j_next = next(
            (j for j in range(i1 + 1, len(touches))
             if touches[j]["person"] != carrier and touches[j]["team"] != REFEREE),
            None,
        )  # fmt: skip
        nxt = touches[j_next] if j_next is not None else None
        last_own = max(
            (j for j in range(i1, len(touches)) if touches[j]["person"] == carrier
             and (nxt is None or touches[j]["frame"] < nxt["frame"])),
            default=i1,
        )  # fmt: skip
        soon = nxt is not None and (nxt["frame"] - t1["frame"]) / fps <= cfg.resolve_s
        if soon and nxt["team"] == dteam:
            outcome = DEFENDER_WON
            won_by = j_next
        elif (soon and nxt["team"] == team) or last_own > i1:
            tl = touches[last_own]
            d_at = _where(people, tl["frame"], defender)
            if d_at is not None:
                toward = 1.0 if sides.defends_low(team, tl["frame"]) else -1.0
                past = (tl["x_m"] - d_at[0]) * toward >= cfg.past_m
                clear = np.hypot(tl["x_m"] - d_at[0], tl["y_m"] - d_at[1]) >= cfg.clear_m
                if past or clear:
                    outcome = ATTACKER_WON
        duels.append(Duel(
            frame=int(t0["frame"]), frame_end=int(t1["frame"]), carrier=carrier, carrier_team=team,
            defender=defender, defender_team=dteam, x=float(t0["x_m"]), y=float(t0["y_m"]),
            outcome=outcome, distance_m=round(d0, 2),
        ))  # fmt: skip
    return duels
