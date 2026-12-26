"""`saha review check`: same-name pairs on screen together, and fixes to the saved identities."""

from __future__ import annotations

import json

from saha_ml.identity.check import NOT_OURS, TWO, apply_fix, load_check, together_frames


def test_same_name_together_only_with_boxes_apart():
    name = {"1:0": "Player A", "2:0": "Player A", "3:0": "Player B"}
    far, near = (0, 0, 10, 20), (100, 0, 110, 20)
    rows = [
        (0, "1:0", far), (0, "2:0", near), (0, "3:0", (200, 0, 210, 20)),  # A twice, apart
        (1, "1:0", far), (1, "2:0", far),  # the same box twice: one person followed twice
        (2, "1:0", far),
    ]  # fmt: skip
    common, frames_of = together_frames(rows, name, 0.3)
    assert common == {("1:0", "2:0"): [0]}
    assert frames_of == {"1:0": 3, "2:0": 2, "3:0": 1}


def _labels(tmp_path, monkeypatch, match: str) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    (tmp_path / "roster.json").write_text(
        json.dumps({"players": [{"name": "Player A"}, {"name": "Player B"}, {"name": "Player C"}]})
    )
    d = tmp_path / "matches" / match / "labels"
    d.mkdir(parents=True)
    (d / "identities.json").write_text(json.dumps({
        "match_id": match, "ours": "A",
        "groups": [
            {"id": "A1", "team": "A", "name": "Player A", "pieces": [[1, 0], [2, 0]]},
            {"id": "A2", "team": "A", "name": "Player B", "pieces": [[3, 0]]},
            {"id": "B1", "team": "B", "name": None, "pieces": [[9, 0]]},
        ],
    }))  # fmt: skip


def _groups(tmp_path, match):
    labels = json.loads((tmp_path / "matches" / match / "labels" / "identities.json").read_text())
    return {
        g["id"]: (g["team"], g["name"], sorted(map(tuple, g["pieces"]))) for g in labels["groups"]
    }


def test_fixes_move_pieces_and_keep_moves_back(tmp_path, monkeypatch):
    match = "2099-02-01"
    _labels(tmp_path, monkeypatch, match)
    assert apply_fix(match, "2:0", "player b")["name"] == "Player B"  # to the named row
    g = _groups(tmp_path, match)
    assert g["A1"][2] == [(1, 0)] and g["A2"][2] == [(2, 0), (3, 0)]
    assert load_check(match)["moved"] == {"2:0": "A1"}
    apply_fix(match, "2:0", "Player C")  # no row with that name: a new one
    g = _groups(tmp_path, match)
    assert g["check-row-1"] == ("A", "Player C", [(2, 0)])
    assert load_check(match)["moved"] == {"2:0": "A1"}  # still from where it was first
    apply_fix(match, "2:0", NOT_OURS)
    g = _groups(tmp_path, match)
    assert g["check-not-ours"] == ("B", None, [(2, 0)]) and "check-row-1" not in g
    apply_fix(match, "2:0", TWO)
    assert _groups(tmp_path, match)["mixed"] == ("mixed", None, [(2, 0)])
    assert apply_fix(match, "2:0", "Player A")["name"] == "Player A"  # the name it had
    g = _groups(tmp_path, match)
    assert g["A1"][2] == [(1, 0), (2, 0)]  # back in its own row
    assert load_check(match)["moved"] == {}
