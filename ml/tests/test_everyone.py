"""`saha review players`: every labelled photo of each player, and single photos renamed."""

from __future__ import annotations

import json

import numpy as np


def test_piece_photos_follow_removals_and_moves():
    from saha_ml.identity.everyone import NAMES, TRAINING, _piece_photos

    owners = {"1:0": "Player A", "2:0": None}  # 2:0 holds two people
    rows = {"1:0": [0, 1, 2], "2:0": [3, 4], "3:0": [5]}
    frames = np.array([10, 20, 30, 50, 60, 70])
    removed = {(1, 0, "Player A"): {20, 30}}  # 30 removed because it was moved
    moves = {
        "1:0": {30: ("Player B", "Player A")},
        "2:0": {50: ("Player A", "two people")},
        "3:0": {70: ("not sure", "Player C")},
    }
    out = _piece_photos("m", TRAINING, NAMES, owners, rows, frames, removed, set(),
                        {"Player A", "Player B", "Player C"}, 30.0, moves)  # fmt: skip
    got = [(p.unit, p.frame, p.player, p.owner) for p in out]
    assert got == [
        ("1:0", 10, "Player A", "Player A"),
        ("1:0", 30, "Player B", "Player A"),
        ("2:0", 50, "Player A", None),
    ]


def _roster(tmp_path, monkeypatch):
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    (tmp_path / "roster.json").write_text(
        json.dumps({"players": [{"name": "Player A"}, {"name": "Player B"}]})
    )


def test_quick_crops_moved_alone_are_pooled_once(tmp_path, monkeypatch):
    import saha_ml.identity.quick as quick
    from saha_ml.identity.head import NOT

    _roster(tmp_path, monkeypatch)
    answers = [
        {"player": "Player A", "crops": [1, 2, 3], "answer": "yes"},
        {"player": "Player A", "crops": [3], "answer": "no", "source": "photo move"},
        {"player": "Player B", "crops": [3], "answer": "yes", "source": "photo move"},
        {"player": "Player B", "crops": [7], "answer": "yes", "source": "photo move"},
        {"player": "Player B", "crops": [1], "answer": "yes", "source": "photo move"},
        {"player": "Player B", "crops": [1], "answer": "no", "source": "photo move"},
        {"player": "Player A", "crops": [1], "answer": "yes", "source": "photo move"},  # back
    ]
    monkeypatch.setattr(quick, "load_answers", lambda m: answers)
    got = sorted((n, list(map(int, c))) for n, c in quick.quick_named("m"))
    assert got == [
        ("Player A", [1, 2]),
        ("Player B", [3, 7]),
        (NOT + "Player A", [3]),
        (NOT + "Player B", [1]),
    ]


def test_clip_photos_named_otherwise_than_their_track(tmp_path, monkeypatch):
    import saha_ml.identity.clips as clips

    _roster(tmp_path, monkeypatch)
    d = tmp_path / "matches" / "m" / "labels"
    d.mkdir(parents=True)
    (d / "clips.json").write_text(json.dumps({"tracks": {"5": "Player A"}, "done": True}))
    monkeypatch.setattr(clips, "track_table", lambda m: {"ids": [5], "rows": [np.array([10, 11])]})
    clips.name_clip_crops("m", [10], "Player B")
    clips.name_clip_crops("m", [11], "not ours")
    assert clips.clip_labels("m")["crops"] == {"10": "Player B", "11": "not ours"}
    clips.name_clip_crops("m", [10], "Player A")  # its track's name: no exception left
    assert clips.clip_labels("m")["crops"] == {"11": "not ours"}


def test_pieces_picked_from_different_days_first():
    from saha_ml.identity.head import _pick_pieces

    rows = np.arange(2)
    pieces = [(0, rows)] * 50 + [(1, rows), (2, rows)]  # day a has 50 pieces, b and c one each
    days = ["a", "b", "c"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        got = _pick_pieces(pieces, 3, rng, days)
        assert sorted(days[pieces[j][0]] for j in got) == ["a", "b", "c"]
        assert len(set(got)) == 3
    got = _pick_pieces([(0, rows)] * 5, 3, rng, ["a"])  # one day only: filled from it
    assert len(set(got)) == 3


def test_clip_answers_split_into_tracks(tmp_path, monkeypatch):
    import pyarrow as pa

    import saha_ml.identity.quick as quick

    _roster(tmp_path, monkeypatch)
    answers = [{"player": "Player A", "crops": [0, 1, 2, 3, 4], "answer": "yes"}]
    monkeypatch.setattr(quick, "load_answers", lambda m: answers)
    monkeypatch.setattr(quick, "load_quick", lambda m: pa.table({"track": [7, 7, 8, 8, 9]}))
    assert [list(c) for _, c in quick.quick_named("m")] == [[0, 1, 2, 3, 4]]
    assert [list(c) for _, c in quick.quick_named("m", split_tracks=True)] == [[0, 1], [2, 3]]
