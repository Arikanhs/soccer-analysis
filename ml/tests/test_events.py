"""The events stage's rules on made-up plays: touches, passes, shots, rebounds, possession."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from saha_ml.events.chains import (
    COMPLETE,
    GOAL,
    INTERCEPTED,
    SAVED,
    Geometry,
    Sides,
    build_events,
    possession,
)
from saha_ml.events.config import LongBallSettings, load_events_config
from saha_ml.events.detect import RELEASE, Ball, People, Picture, detect_touches, keeper_releases

FPS = 30.0
GEO = Geometry(length=56.0, width=25.0, goal_width=4.4)
SIDES = Sides(halftime_frame=10**9, a_low=(True, False))  # team A attacks toward x = 56
CFG = load_events_config()


def near_boards(x: float, y: float, margin: float) -> bool:
    return min(x, GEO.length - x, y, GEO.width - y) < margin


def ball_path(points: list[tuple[int, float, float]], n: int) -> Ball:
    """The ball moving in straight lines between (frame, x, y) points, still after the last."""
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    for (f0, x0, y0), (f1, x1, y1) in itertools.pairwise(points):
        s = np.linspace(0, 1, f1 - f0 + 1)
        x[f0 : f1 + 1], y[f0 : f1 + 1] = x0 + s * (x1 - x0), y0 + s * (y1 - y0)
    f_last, x_last, y_last = points[-1]
    x[f_last:], y[f_last:] = x_last, y_last
    known = np.isfinite(x)
    return Ball(x=x, y=y, valid=known.copy(), known=known)


def standing(players: list[tuple[str, str, str, float, float]], n: int) -> People:
    """People standing still all along: (person, team, role, x, y)."""
    frame, x, y, person, team, role = [], [], [], [], [], []
    for f in range(n):
        for p, t, r, px, py in players:
            frame.append(f)
            x.append(px)
            y.append(py)
            person.append(p)
            team.append(t)
            role.append(r)
    return People(
        frame=np.asarray(frame), x=np.asarray(x, float), y=np.asarray(y, float),
        person=np.asarray(person, object), team=np.asarray(team, object),
        role=np.asarray(role, object), row=np.arange(len(frame)),
    )  # fmt: skip


def run(ball: Ball, people: People, cfg=CFG):
    touches, rebounds = detect_touches(ball, people, cfg, FPS, near_boards)
    events = build_events(touches, rebounds, ball, SIDES, GEO, cfg, FPS, near_boards)
    return touches, rebounds, events


def with_pass(**kw):
    return CFG.model_copy(update={"pass_": CFG.pass_.model_copy(update=kw)})


def test_pass_to_a_teammate_is_complete() -> None:
    # held by p1, kicked at frame 30 at about 10 m/s, stopped by p2 about 10 m away
    ball = ball_path([(0, 20.3, 12), (30, 20.3, 12), (60, 30.0, 12)], 120)
    people = standing([("p1", "A", "player", 20, 12), ("p2", "A", "player", 30.3, 12),
                       ("p3", "B", "player", 25, 20)], 120)  # fmt: skip
    touches, _, events = run(ball, people)
    assert [t.person for t in touches][-2:] == ["p1", "p2"]
    passes = [e for e in events if e.type == "pass"]
    assert len(passes) == 1 and passes[0].outcome == COMPLETE and passes[0].recipient == "p2"
    assert abs(passes[0].frame - 30) <= CFG.ball.peak_half_window


def test_ball_to_an_opponent_is_a_lost_ball_unless_intercepted_passes_count() -> None:
    ball = ball_path([(0, 20.3, 12), (30, 20.3, 12), (60, 30.0, 12)], 120)
    people = standing([("p1", "A", "player", 20, 12), ("q1", "B", "player", 30.3, 12)], 120)
    _, _, events = run(ball, people, with_pass(intercepted=False))
    assert not [e for e in events if e.type == "pass"]  # a lost ball: no pass
    _, _, events = run(ball, people, with_pass(intercepted=True))
    passes = [e for e in events if e.type == "pass"]
    assert len(passes) == 1 and passes[0].outcome == INTERCEPTED and passes[0].recipient is None


def test_ball_crawling_to_a_teammate_is_no_pass() -> None:
    # about 10 m in 5 s (2 m/s): rolled or lost on the way, not kicked to them
    ball = ball_path([(0, 20.3, 12), (30, 20.3, 12), (180, 30.0, 12)], 240)
    people = standing([("p1", "A", "player", 20, 12), ("p2", "A", "player", 30.3, 12)], 240)
    touches, _, events = run(ball, people, with_pass(min_speed_mps=3.0))
    assert [t.person for t in touches][-2:] == ["p1", "p2"]
    assert not [e for e in events if e.type == "pass"]
    _, _, events = run(ball, people, with_pass(min_speed_mps=0.0))
    assert len([e for e in events if e.type == "pass"]) == 1


def test_long_ball_is_a_pass_only_where_its_landing_is_seen() -> None:
    # about 25 m in 5 s (5 m/s, kicked): a long ball upfield to a teammate
    n = 60 + int(5 * FPS)
    land = 30 + int(5 * FPS)
    ball = ball_path([(0, 10.3, 12), (30, 10.3, 12), (land, 35.0, 12)], n)
    people = standing([("p1", "A", "player", 10, 12), ("p2", "A", "player", 35.3, 12)], n)
    touches, rebounds, events = run(ball, people)
    assert [t.person for t in touches][-2:] == ["p1", "p2"]
    assert len([e for e in events if e.type == "pass"]) == 1  # off by default: a pass
    boxes = np.tile([800.0, 300, 840, 400], (len(people.row), 1))
    bx, by = np.full(n, np.nan), np.full(n, np.nan)
    bx[: land - int(0.2 * FPS)] = 900.0  # in the picture until 0.2 s before the landing
    by[: land - int(0.2 * FPS)] = 400.0
    on = CFG.model_copy(update={"pass_": CFG.pass_.model_copy(update={
        "long_ball": LongBallSettings(enabled=True, min_s=3.0, landing_s=1.0, seen_share=0.5,
                                      edge_px=2)})})  # fmt: skip
    seen = Picture(ball_x=bx, ball_y=by, boxes=boxes)

    def passes(picture: Picture, cfg=on) -> int:
        ev = build_events(
            touches, rebounds, ball, SIDES, GEO, cfg, FPS, near_boards, picture=picture
        )
        return len([e for e in ev if e.type == "pass"])

    assert passes(seen) == 1  # seen in 80% of its last second
    unseen = Picture(ball_x=np.where(np.arange(n) < land - FPS, bx, np.nan), ball_y=by, boxes=boxes)
    assert passes(unseen) == 0  # lost in its last second: not known to reach them
    cut = boxes.copy()
    cut[people.row[people.person == "p2"]] = [0.0, 300, 40, 400]  # the teammate at the edge
    assert passes(Picture(ball_x=bx, ball_y=by, boxes=cut)) == 0
    short = on.model_copy(update={"pass_": on.pass_.model_copy(update={
        "long_ball": on.pass_.long_ball.model_copy(update={"min_s": 6.0})})})  # fmt: skip
    assert passes(unseen, short) == 1  # not a long ball under a 6 s bar


def test_one_players_touches_are_no_pass() -> None:
    # p1 pushes the ball 1 m ahead twice: a dribble
    ball = ball_path(
        [(0, 20.3, 12), (30, 20.3, 12), (40, 21.3, 12), (70, 21.3, 12), (80, 22.3, 12)], 140
    )
    people = standing([("p1", "A", "player", 21.0, 12)], 140)
    touches, _, events = run(ball, people)
    assert touches and {t.person for t in touches} == {"p1"}
    assert not [e for e in events if e.type == "pass"]


def test_shot_into_the_mouth_is_a_goal_to_confirm() -> None:
    # A attacks toward x = 56: a 15 m/s kick from 11 m out, straight at the goal
    ball = ball_path([(0, 45.3, 12.5), (30, 45.3, 12.5), (52, 56.0, 12.5)], 120)
    people = standing([("p1", "A", "player", 45, 12.5), ("q1", "B", "player", 40, 5)], 120)
    _, _, events = run(ball, people)
    shots = [e for e in events if e.type == "shot"]
    assert len(shots) == 1 and shots[0].outcome == GOAL and shots[0].confidence <= 0.5


def test_shot_stopped_by_the_keeper_is_saved() -> None:
    ball = ball_path([(0, 45.3, 12.5), (30, 45.3, 12.5), (50, 54.7, 12.5)], 120)
    people = standing([("p1", "A", "player", 45, 12.5), ("k", "B", "goalkeeper", 55.0, 12.5)], 120)
    _, _, events = run(ball, people)
    shots = [e for e in events if e.type == "shot"]
    assert len(shots) == 1 and shots[0].outcome == SAVED


def test_kick_away_from_the_goal_is_no_shot() -> None:
    ball = ball_path([(0, 45.3, 12.5), (30, 45.3, 12.5), (52, 34.6, 12.5)], 120)
    people = standing([("p1", "A", "player", 45, 12.5)], 120)
    _, _, events = run(ball, people)
    assert not [e for e in events if e.type == "shot"]


def test_ball_off_the_boards_is_a_rebound_not_a_touch() -> None:
    ball = ball_path([(0, 30, 6.0), (20, 30, 0.4), (40, 30, 6.0)], 80)
    people = standing([("p1", "A", "player", 10, 12)], 80)
    touches, rebounds, _ = run(ball, people)
    assert rebounds and not [t for t in touches if t.kind == "kick"]


def test_referee_nearest_the_ball_is_no_touch() -> None:
    ball = ball_path([(0, 20.3, 12), (30, 20.3, 12), (60, 30.0, 12)], 100)
    people = standing(
        [("ref", "referee", "referee", 20.1, 12), ("p1", "A", "player", 20.8, 12)], 100
    )
    touches, _, _ = run(ball, people)
    assert not [t for t in touches if t.person == "p1" and t.frame < 40]


def with_release(**kw):
    return CFG.model_copy(
        update={"keeper_release": CFG.keeper_release.model_copy(update={"enabled": True, **kw})}
    )


def keeper_throw(n: int = 150) -> tuple[Ball, People, Picture]:
    """Keeper k (team A) holds the ball for 1 s (in the picture inside their box, nowhere on
    the turf), throws it at frame 30 (in the picture it flies away), and it lands 2 s later and
    rolls 5 m into teammate p2, 30 m from the keeper, who stops it."""
    people = standing([("k", "A", "goalkeeper", 5.0, 12), ("p2", "A", "player", 35.3, 12),
                       ("q1", "B", "player", 20, 3)], n)  # fmt: skip
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    x[90:106], y[90:106] = np.linspace(30.0, 35.3, 16), 12.0
    x[106:], y[106:] = 35.3, 12.0
    known = np.isfinite(x)
    ball = Ball(x=x, y=y, valid=known.copy(), known=known)
    boxes = np.tile([100.0, 100, 140, 200], (len(people.row), 1))  # 160 px tall at the keeper
    boxes[people.row[people.person == "k"]] = [900.0, 400, 960, 560]
    bx, by = np.full(n, np.nan), np.full(n, np.nan)
    bx[:31], by[:31] = 930.0, 470.0  # in the hands
    bx[31:61], by[31:61] = 930 + np.linspace(170, 900, 30), 470.0  # thrown: leaving the box
    return ball, people, Picture(ball_x=bx, ball_y=by, boxes=boxes)


def test_keeper_release_is_a_touch_and_a_pass_only_when_enabled() -> None:
    ball, people, picture = keeper_throw()
    touches, _ = detect_touches(ball, people, CFG, FPS, near_boards, picture=picture)
    assert {t.person for t in touches} == {"p2"}  # off by default: the throw isn't seen
    cfg = with_release()
    touches, rebounds = detect_touches(ball, people, cfg, FPS, near_boards, picture=picture)
    assert (touches[0].person, touches[0].kind) == ("k", RELEASE)
    assert touches[0].frame == 30 and (touches[0].x, touches[0].y) == (5.0, 12.0)
    events = build_events(touches, rebounds, ball, SIDES, GEO, cfg, FPS, near_boards)
    passes = [e for e in events if e.type == "pass"]
    assert len(passes) == 1 and passes[0].person == "k" and passes[0].recipient == "p2"
    assert passes[0].outcome == COMPLETE
    # the ball lost longer than keeper_release.max_lost_s: not linked, no pass
    events = build_events(touches, rebounds, ball, SIDES, GEO, with_release(max_lost_s=1.0), FPS,
                          near_boards)  # fmt: skip
    assert not [e for e in events if e.type == "pass"]


def test_no_keeper_release_next_to_a_touch() -> None:
    from saha_ml.events.detect import Touch

    _, people, picture = keeper_throw()
    cfg = with_release()
    assert [t.frame for t in keeper_releases(picture, people, [], cfg, FPS)] == [30]
    kick = Touch(20, 6.0, 12.0, 0, "p3", "A", "player", 0.3, 5.0, 9.0, "kick")
    assert not keeper_releases(picture, people, [kick], cfg, FPS)  # kicked past the keeper
    own = Touch(45, 5.0, 12.0, 0, "k", "A", "goalkeeper", 0.3, 5.0, 9.0, "kick")
    assert not keeper_releases(picture, people, [own], cfg, FPS)  # the touch rule saw it already


def test_possession_runs_to_the_other_teams_touch() -> None:
    from saha_ml.events.detect import Touch

    ball = ball_path([(0, 20, 12), (599, 30, 12)], 600)
    mk = lambda f, team: Touch(f, 20, 12, 0, team, team, "player", 0.3, 5, 6, "kick")  # noqa: E731
    held = possession([mk(0, "A"), mk(150, "B")], ball, CFG, FPS)
    assert abs(held["A"] - 5.0) < 1e-6
    assert abs(held["B"] - CFG.possession.max_hold_s) < 1e-6  # nobody touched it again


def test_review_windows_are_spread_by_time_clear_of_halftime() -> None:
    from saha_ml.events.labels import pick_windows

    windows = pick_windows(3000.0, 1500.0, CFG, "a-match-without-a-range")
    r = CFG.review
    assert len(windows) == r.windows
    for w in windows:
        assert w["end_s"] - w["start_s"] == r.window_s
        assert w["start_s"] >= r.edge_s and w["end_s"] <= 3000 - r.edge_s
        assert w["end_s"] <= 1500 - r.edge_s or w["start_s"] >= 1500 + r.edge_s
    starts = [w["start_s"] for w in windows]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)


def test_eval_matches_times_one_to_one_closest_first() -> None:
    from saha_ml.events.evaluate import match_times, prf

    pairs = match_times([10.0, 10.3, 20.0], [10.25, 30.0], 0.5)
    assert pairs == [(1, 0)]  # 10.3 is closer to 10.25 than 10.0; each used once
    s = prf(3, 2, len(pairs))
    assert s["precision"] == 1 / 3 and s["recall"] == 1 / 2


def test_eval_pass_outcome_from_the_next_labelled_item() -> None:
    from saha_ml.events.evaluate import held, outcomes

    def it(t, kind="touch", team="ours", action="other", window=0):
        return {"t": t, "kind": kind, "team": team, "action": action, "window": window}

    items = [
        it(1, action="pass"), it(2),  # to a teammate
        it(3, action="pass"), it(4, team="theirs"),  # to an opponent
        it(5, team="theirs", action="pass"), it(6, kind="out", team=""),  # out
        it(7, action="pass"), it(8, window=1),  # the next item is in another minute
    ]  # fmt: skip
    assert outcomes(items) == {0: "complete", 2: "intercepted", 4: "out", 6: None}
    h = held([(1, "ours"), (4, "theirs"), (6, "out")], [(0.0, 10.0)], 8.0)
    assert h == {"ours": 3.0, "theirs": 2.0}


def test_eval_goal_scored_by_the_touch_before_it() -> None:
    from saha_ml.events.evaluate import goal_kicks, outcomes
    from saha_ml.events.labels import check_items

    def it(t, kind="touch", team="theirs", action="other", window=0):
        return {"id": t, "t": t, "kind": kind, "team": team, "action": action, "window": window}

    items = [
        it(1, action="pass"), it(2, action="shot"), it(3.5, kind="goal"),  # a shot goes in
        it(5, team="ours", action="pass"), it(6, kind="goal", team="ours"),  # a pass goes in: out
        it(7, kind="goal", window=1),  # no touch before it in its minute: not scored
    ]  # fmt: skip
    assert goal_kicks(items) == [2, 5]
    assert outcomes(items)[3] == "out"
    saved = check_items([{**i, "action": None} if i["kind"] == "goal" else i for i in items], set())
    assert [(i["kind"], i["team"]) for i in saved if i["kind"] == "goal"] == [
        ("goal", "theirs"),
        ("goal", "ours"),
        ("goal", "theirs"),
    ]


def test_no_touch_while_play_is_stopped() -> None:
    from saha_ml.events.config import StoppageSettings
    from saha_ml.events.detect import stopped

    n = 600
    frames = np.repeat(np.arange(n), 4)
    speed = np.where(frames < 300, 0.4, 3.0)  # everyone walking for 10 s, then running
    people = People(
        frame=frames, x=np.zeros(len(frames)), y=np.zeros(len(frames)),
        person=np.array(["p"] * len(frames), object), team=np.array(["A"] * len(frames), object),
        role=np.array(["player"] * len(frames), object), row=np.arange(len(frames)), speed=speed,
    )  # fmt: skip
    cfg = CFG.model_copy(
        update={
            "stoppage": StoppageSettings(crowd_speed_mps=1.1, window_s=1, min_s=6, end_trim_s=1)
        }
    )
    halt = stopped(people, n, cfg, FPS)
    assert halt[30:200].all() and not halt[280:].any()  # trimmed a second before play restarts


def test_pass_labels_from_the_touch_check_and_pass_scores() -> None:
    from saha_ml.events.evaluate import pass_scores
    from saha_ml.events.labels import check_passes, passes_from_touches

    def it(t, team="ours", action="other", kind="touch"):
        return {"id": str(t), "t": t, "kind": kind, "team": team, "player": None, "action": action}

    doc = {
        "windows": [{"start_s": 0.0, "end_s": 60.0, "done": True}],
        "items": [it(1, action="pass"), it(2), it(3, action="pass"), it(4, team="theirs"),
                  it(5, team="theirs", action="pass"), it(6, kind="out", team=""),
                  it(70, action="pass")],  # outside the minute
    }  # fmt: skip
    passes = passes_from_touches(doc)
    assert [(p["t"], p["outcome"]) for p in passes] == [
        (1, "complete"),
        (3, "intercepted"),
        (5, "out"),
    ]
    assert check_passes(passes, set())[0]["source"] == "touches"
    mine = check_passes([{"id": "c1", "t": 7, "team": "", "outcome": "", "source": "claude",
                          "by": "claude", "note": "seen on still frames"}], set())[0]  # fmt: skip
    assert (mine["source"], mine["by"], mine["note"]) == (
        "claude",
        "claude",
        "seen on still frames",
    )
    # the stage: a pass to a teammate at 1.2 (right), one at 3.1 (labelled to an opponent: wrong
    # as a pass to a teammate), one at 30 (no pass there)
    pe = [{"t": 1.2, "outcome": "complete"}, {"t": 3.1, "outcome": "complete"},
          {"t": 30.0, "outcome": "complete"}]  # fmt: skip
    s = pass_scores(pe, [(p["t"], p["outcome"]) for p in passes], 0.7)
    assert (s["matched"], s["predicted"], s["labelled"]) == (2, 3, 3)
    c = s["completed"]
    assert (c["matched"], c["predicted"], c["labelled"]) == (1, 3, 1)


def test_the_captains_teaching_answers_name_pieces_and_blank_rows(monkeypatch) -> None:
    from saha_ml.events import run
    from saha_ml.identity import roster, teach

    monkeypatch.setattr(roster, "load_roster", lambda: [])
    answers = [
        {"piece": [1, 0], "player": "Ann", "answer": "yes"},  # blank row G1: all say Ann
        {"piece": [2, 0], "player": "Ann", "answer": "yes"},
        {"piece": [3, 0], "player": "Bo", "answer": "yes"},  # G2 mixes Bo and Cy: pieces only
        {"piece": [4, 0], "player": "Cy", "answer": "yes"},
        {"piece": [6, 0], "player": "Dee", "answer": "no"},  # G3 is Dee by look, not this piece
        {"piece": [7, 0], "player": "Ann", "answer": "yes"},  # two yeses: unsure
        {"piece": [7, 0], "player": "Bo", "answer": "yes"},
    ]
    monkeypatch.setattr(teach, "load_answers", lambda m: answers)
    from saha_ml.review import names as page

    monkeypatch.setattr(page, "row_answers", lambda m: ({}, set()))
    track = np.array([1, 2, 9, 3, 4, 5, 6, 8, 7])
    piece = np.zeros(9, int)
    group = np.array(["G1", "G1", "G1", "G2", "G2", "G2", "G3", "G3", "G4"], object)
    names, trust, rows = run.taught_people("m", track, piece, group, {"G3": "Dee"})
    assert rows == {"G1": "Ann"}
    assert names.tolist() == ["Ann", "Ann", "Ann", "Bo", "Cy", None, run.NOT_THEM, None, None]
    a, r, s = run.ANSWERED, run.ROW_ANSWERED, run.SUGGESTED
    assert trust.tolist() == [a, a, r, a, a, s, s, s, s]
    monkeypatch.setattr(teach, "load_answers", lambda m: [])
    assert run.taught_people("m", track, piece, group, {}) is None


def test_a_name_the_captain_answered_wins_a_clash() -> None:
    from saha_ml.events.run import ANSWERED, SUGGESTED, clashing_pieces

    # Ann answered on piece (1, 0); a guess also names (2, 0) Ann, 10 m away in 3 of its 4
    # frames; (3, 0), Ann 1 m away, is one person tracked twice; Bo isn't one of ours.
    frame = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 7, 7])
    person = np.array(["Ann"] * 10 + ["Bo", "Bo"], object)
    key = [(1, 0)] * 4 + [(2, 0)] * 4 + [(3, 0)] * 2 + [(4, 0), (5, 0)]
    x = np.array([0, 0, 0, 0, 10, 10, 10, 0, 1, 1, 0, 20], float)
    trust = np.array([ANSWERED] * 4 + [SUGGESTED] * 8)
    y = np.zeros(12)
    args = (person, trust, key, frame, x, y, {"Ann"}, 2.0)
    assert clashing_pieces(*args, share=0.5) == {(2, 0)}
    assert clashing_pieces(*args, share=0.8) == set()


def test_rows_named_on_the_names_page_win_and_not_ours_rows_lose_names(
    tmp_path, monkeypatch
) -> None:
    from saha_ml.events import run
    from saha_ml.identity import roster, teach
    from saha_ml.review import names

    monkeypatch.setattr(roster, "load_roster", lambda: [])
    monkeypatch.setattr(names, "names_path", lambda m: tmp_path / "names.json")
    state = {
        "roster": ["Ann", "Bo"],
        "rows": [
            {"group": "G1", "pieces": [[1, 0], [2, 0]]},
            {"group": "G2", "pieces": [[3, 0]]},
            {"group": "G3", "pieces": [[4, 0]]},
        ],
    }
    body = {"played": ["Ann", "Zed"], "rows": {"G1": "Bo", "G2": "not ours", "G3": "", "G9": "Ann"}}
    names.save_names("m", body, state)
    assert names.played_players("m") == ["Ann"]  # Zed isn't in the roster
    assert names.row_answers("m") == ({(1, 0): "Bo", (2, 0): "Bo"}, {(3, 0)})
    # the teaching answers said Ann for piece (1, 0): the page's later answer wins
    monkeypatch.setattr(
        teach, "load_answers", lambda m: [{"piece": [1, 0], "player": "Ann", "answer": "yes"}]
    )
    track, piece = np.array([1, 2, 3, 4]), np.zeros(4, int)
    group = np.array(["G1", "G1", "G2", "G3"], object)
    out, trust, rows = run.taught_people("m", track, piece, group, {"G2": "Ann"})
    assert out.tolist() == ["Bo", "Bo", run.NOT_THEM, None] and rows == {"G1": "Bo"}
    assert trust.tolist() == [run.ANSWERED, run.ANSWERED, run.SUGGESTED, run.SUGGESTED]
    with pytest.raises(ValueError, match="roster"):
        names.save_names("m", {"rows": {"G1": "Nobody"}}, state)


def test_the_gallery_offers_only_the_players_who_played() -> None:
    from saha_ml.identity.gallery import only_players

    gallery = {
        "players": ["Ann", "Bo"],
        "owners": ["Ann", "Bo", "Ann"],
        "matches": ["m1", "m1", "m2"],
        "centroids": np.eye(3),
    }
    out = only_players(gallery, {"Ann"})
    assert out["players"] == ["Ann"] and out["owners"] == ["Ann", "Ann"]
    assert out["matches"] == ["m1", "m2"] and out["centroids"].tolist() == [[1, 0, 0], [0, 0, 1]]
