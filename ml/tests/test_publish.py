"""`saha publish`: the pieces that turn pipeline outputs into the contract's files."""

import itertools

import numpy as np

from saha_ml.publish.build import coverage_runs, parse_title, tracks_of, unbridge_crowds

STAGES = ["semi-final", "quarter final", "final"]


def test_title_gives_the_opponent_and_the_stage() -> None:
    assert parse_title("Lions FC vs Our U. (4-6 Win!!!)", "Our", STAGES) == ("Lions FC", None)
    assert parse_title("11-11-26 Comets vs Our U. (7-4 loss)", "Our", STAGES) == ("Comets", None)
    assert parse_title("2026-12-09 Semi-final Rovers vs Our U. (3-2 loss)", "Our", STAGES) == (
        "Rovers",
        "Semi-final",
    )
    assert parse_title("12-2-2026 Our U. vs Hawks (8-1 Win!) - Quarter Final", "Our", STAGES) == (
        "Hawks",
        "Quarter Final",
    )
    # both sides or neither ours: no opponent rather than a guess
    assert parse_title("Our A vs Our B (1-1 draw)", "Our", STAGES)[0] is None
    assert parse_title("Training session", "Our", STAGES) == (None, None)


def test_coverage_is_good_where_the_ball_is_known() -> None:
    fps = 10
    known = np.zeros(200, bool)
    known[10:60] = True  # 5 s
    known[62:90] = True  # a 0.2 s gap: bridged
    known[120:125] = True  # 0.5 s alone: too short to count
    runs = coverage_runs(known, fps, merge_gap_s=1.0, min_good_s=2.0)
    assert runs == [(0, 10, False), (10, 90, True), (90, 200, False)]
    assert runs[0][0] == 0 and runs[-1][1] == len(known)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(runs))


def test_tracks_bridge_short_gaps_and_split_at_long_ones() -> None:
    samples = np.array([3, 4, 6, 20, 21])
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    tracks = tracks_of(samples, x, x, max_gap=5)
    assert [(s, xs) for s, xs, _ in tracks] == [(3, [1.0, 2.0, None, 3.0]), (20, [4.0, 5.0])]


def test_a_player_just_subbed_off_does_not_crowd_the_pitch() -> None:
    seen = [1.0, 1.0, 1.0]
    tracks = [(f"us:p{k}", 0, seen, seen) for k in range(7)]
    # an 8th player seen at samples 0 and 2 only: bridging sample 1 would make 8
    tracks.append(("us:sub", 0, [1.0, None, 1.0], [1.0, None, 1.0]))
    out = unbridge_crowds(tracks, n=3, max_on=7)
    sub = [(s, xs) for ref, s, xs, _ in out if ref == "us:sub"]
    assert sub == [(0, [1.0]), (2, [1.0])]
    assert unbridge_crowds(tracks[:7], n=3, max_on=7) == tracks[:7]
