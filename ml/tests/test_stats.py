"""The stats stage's rules on made-up data: running, sprints, duels, the title's score, shots."""

from __future__ import annotations

import math

import numpy as np
import pytest

from saha_ml.events.chains import Sides
from saha_ml.events.detect import People
from saha_ml.stats.config import load_stats_config
from saha_ml.stats.distance import running
from saha_ml.stats.duels import ATTACKER_WON, CONTESTED, DEFENDER_WON, find_duels
from saha_ml.stats.run import shot_geometry, slug, title_score

FPS = 10.0
CFG = load_stats_config()
SIDES = Sides(halftime_frame=10**9, a_low=(True, False))  # team A attacks toward x = 56


def run_of(frames: np.ndarray, x: np.ndarray, y: np.ndarray | None = None, piece: int = 1, **kw):
    y = np.full(len(frames), 12.0) if y is None else y
    speed = np.r_[0.0, np.hypot(np.diff(x), np.diff(y)) * FPS / np.maximum(np.diff(frames), 1)]
    n = len(frames)
    return running(frames, x, y, speed, np.full(n, piece), np.zeros(n, bool), 10**9, FPS,
                   CFG.distance, **kw)  # fmt: skip


def test_steady_jog_is_seen_whole() -> None:
    f = np.arange(600)  # 60 s at 2 m/s
    r = run_of(f, 5 + 0.2 * f)
    assert r.visible_m == pytest.approx(119.8, abs=0.5)
    assert r.visibility_pct == pytest.approx(100)
    assert r.estimated_m == pytest.approx(r.visible_m, rel=0.01)
    assert r.top_speed_mps == pytest.approx(2.0, abs=0.01)
    assert r.sprints == []


def test_short_gap_is_bridged_and_estimated() -> None:
    # seen 0-30 s jogging 1 m/s, off screen 20 s, seen again 50-80 s 15 m further on
    a = np.arange(300)
    b = np.arange(500, 800)
    f = np.r_[a, b]
    x = np.r_[0.1 * a, 29.9 + 15 + 0.1 * (b - 500)]
    r = run_of(f, x)
    assert r.visible_m == pytest.approx(59.8, abs=0.5)
    assert r.minimum_m == pytest.approx(r.visible_m + 15, abs=0.5)  # the straight line across
    assert r.on_s == pytest.approx(80, abs=0.2)
    assert r.visibility_pct == pytest.approx(75, abs=0.5)
    assert r.estimated_m == pytest.approx(80, abs=1)  # 1 m/s seen, 80 s on the pitch
    far = run_of(f, np.r_[0.1 * a, 29.9 + 40 + 0.1 * (b - 500)])  # 40 m in 20 s: faster than seen
    assert far.estimated_m == pytest.approx(far.minimum_m)  # never under the lower bound


def test_long_gap_is_the_bench() -> None:
    a = np.arange(300)
    b = np.arange(300 + 1500, 300 + 1800)  # 150 s away: off the pitch
    r = run_of(np.r_[a, b], np.r_[0.1 * a, 0.1 * (b - 1500)])
    assert r.on_s == pytest.approx(60, abs=0.3)
    assert r.minimum_m == pytest.approx(r.visible_m)  # nothing bridged


def test_little_visibility_gives_no_estimate() -> None:
    a = np.arange(100)
    b = np.arange(250, 350)  # seen 20 s of 35 s
    r = run_of(np.r_[a, b], np.r_[0.1 * a, 15 + 0.1 * (b - 250)])
    assert (
        r.visibility_pct is not None and r.visibility_pct < CFG.distance.estimate_min_visibility_pct
    )
    assert r.estimated_m is None
    assert r.minimum_m > r.visible_m


def test_a_sprint_counts_once() -> None:
    v = np.r_[np.full(100, 2.0), np.full(20, 7.5), np.full(100, 2.0)]  # 2 s at 7.5 m/s
    x = np.cumsum(v) / FPS
    r = run_of(np.arange(len(v)), x)
    assert len(r.sprints) == 1
    assert r.top_speed_mps == pytest.approx(7.5, abs=0.05)


def test_a_one_frame_jump_is_no_top_speed() -> None:
    x = 0.3 * np.arange(200)  # 3 m/s
    x[100:] += 1.8  # one 18 m/s step: the tracker jumped
    r = run_of(np.arange(200), x)
    assert r.top_speed_mps == pytest.approx(3.0, abs=0.01)
    assert r.visible_m == pytest.approx(0.3 * 198, abs=0.5)  # the jump isn't run


def test_feet_hidden_rows_are_left_out_of_speeds() -> None:
    v = np.r_[np.full(50, 2.0), np.full(20, 8.0), np.full(50, 2.0)]
    unsure = np.zeros(len(v), bool)
    unsure[50:70] = True
    r = run_of(np.arange(len(v)), np.cumsum(v) / FPS, unsure=unsure)
    assert r.top_speed_mps == pytest.approx(2.0, abs=0.01)
    assert r.sprints == []


def people_moving(rows: list[tuple[str, str, list[tuple[float, float]]]]) -> People:
    """(person, team, a position per frame)."""
    n = len(rows[0][2])
    frame, x, y, person, team = [], [], [], [], []
    for f in range(n):
        for p, t, path in rows:
            frame.append(f)
            x.append(path[f][0])
            y.append(path[f][1])
            person.append(p)
            team.append(t)
    return People(
        frame=np.asarray(frame), x=np.asarray(x, float), y=np.asarray(y, float),
        person=np.asarray(person, object), team=np.asarray(team, object),
        role=np.asarray(["player"] * len(frame), object), row=np.arange(len(frame)),
    )  # fmt: skip


def touch(frame: int, person: str, team: str, x: float, y: float) -> dict:
    return {"frame": frame, "person": person, "team": team, "x_m": x, "y_m": y}


def still(x: float, y: float, n: int = 60) -> list[tuple[float, float]]:
    return [(x, y)] * n


def test_defender_wins_the_ball() -> None:
    people = people_moving([("a1", "A", still(20, 12)), ("b1", "B", still(21, 12)),
                            ("a2", "A", still(10, 5))])  # fmt: skip
    touches = [touch(10, "a1", "A", 20.3, 12), touch(20, "b1", "B", 20.8, 12)]
    duels = find_duels(touches, people, SIDES, CFG.duel, FPS)
    assert [(d.carrier, d.defender, d.outcome) for d in duels] == [("a1", "b1", DEFENDER_WON)]


def test_carrier_gets_past() -> None:
    # a1 touches with b1 close, carries on toward x = 56 and touches again 3 m past b1
    path = [(20 + 0.1 * f, 12.0) for f in range(60)]
    people = people_moving([("a1", "A", path), ("b1", "B", still(21, 12)),
                            ("a2", "A", still(35, 12))])  # fmt: skip
    touches = [touch(5, "a1", "A", 20.6, 12), touch(40, "a1", "A", 24.1, 12),
               touch(55, "a2", "A", 35, 12)]  # fmt: skip
    duels = find_duels(touches, people, SIDES, CFG.duel, FPS)
    assert len(duels) == 1 and duels[0].outcome == ATTACKER_WON


def test_no_one_near_is_no_duel_and_a_lost_ball_is_contested() -> None:
    people = people_moving([("a1", "A", still(20, 12)), ("b1", "B", still(24, 12))])
    assert find_duels([touch(10, "a1", "A", 20.2, 12)], people, SIDES, CFG.duel, FPS) == []
    near = people_moving([("a1", "A", still(20, 12)), ("b1", "B", still(21, 12))])
    duels = find_duels([touch(10, "a1", "A", 20.2, 12)], near, SIDES, CFG.duel, FPS)
    assert [d.outcome for d in duels] == [CONTESTED]  # nobody touched it next


def test_title_score_and_shot_geometry() -> None:
    assert title_score("Match (4-6 Win!!!)") == (6, 4)
    assert title_score("Match (3-8 WIN)") == (8, 3)
    assert title_score("Match (7-4 loss)") == (4, 7)
    assert title_score("Match (2-2 draw)") == (2, 2)
    assert title_score("Match highlights") is None
    dist, ang = shot_geometry(46, 12.5, True, 56, 25, 4.4)  # 10 m out, central
    assert dist == pytest.approx(10)
    assert ang == pytest.approx(math.degrees(2 * math.atan(2.2 / 10)), abs=0.01)
    dist, _ = shot_geometry(10, 12.5, False, 56, 25, 4.4)  # the low goal
    assert dist == pytest.approx(10)
    assert slug("Ali Veli-2") == "ali-veli-2"
