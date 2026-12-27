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


def _crops(monkeypatch, rows: dict[str, list[int]], frames: list[int]) -> None:
    import numpy as np

    import saha_ml.identity.check as check

    monkeypatch.setattr(check, "piece_crops", lambda m: (rows, np.asarray(frames)))


def test_photo_moves_go_to_another_player_and_back(tmp_path, monkeypatch):
    import numpy as np

    from saha_ml.identity.check import REMOVE, apply_photos, photo_adds, photo_moves
    from saha_ml.identity.teach import removed_frames

    match = "2099-02-02"
    _labels(tmp_path, monkeypatch, match)
    rows, frames = {"1:0": [0, 1, 2, 3], "3:0": [4, 5]}, [10, 20, 30, 40, 50, 60]
    _crops(monkeypatch, rows, frames)
    apply_photos(match, "identities", "1:0", [0, 1], "player b", "Player A")
    apply_photos(match, "identities", "1:0", [3], REMOVE, "Player A")
    assert photo_moves(match) == {
        "1:0": {
            10: ("Player B", "Player A"),
            20: ("Player B", "Player A"),
            40: (REMOVE, "Player A"),
        }
    }
    assert removed_frames(match) == {(1, 0, "Player A"): {10, 20, 40}}  # out of A's looks
    assert photo_adds(match, rows, np.asarray(frames)) == {"Player B": [[0, 1]]}
    apply_photos(match, "identities", "1:0", [1], "Player A", "Player A")  # one back
    assert removed_frames(match) == {(1, 0, "Player A"): {10, 40}}
    assert photo_adds(match, rows, np.asarray(frames)) == {"Player B": [[0]]}


def test_boxes_take_the_move_of_their_nearest_crop(tmp_path, monkeypatch):
    from saha_ml.identity.check import NOT_OURS, apply_photos, box_moves

    match = "2099-02-03"
    _labels(tmp_path, monkeypatch, match)
    _crops(monkeypatch, {"1:0": [0, 1, 2]}, [10, 20, 30])
    apply_photos(match, "identities", "1:0", [1], "Player C", "Player A")
    apply_photos(match, "identities", "1:0", [2], NOT_OURS, "Player A")
    out = box_moves(match, [1, 1, 1, 1, 1, 3], [0, 0, 0, 0, 0, 0], [9, 15, 19, 26, 40, 20])
    assert list(out) == [None, None, "Player C", NOT_OURS, NOT_OURS, None]  # 15: tie, earlier


def test_teach_piece_fix_and_quick_photo_move(tmp_path, monkeypatch):
    import saha_ml.identity.quick as quick
    from saha_ml.identity.check import NOT_OURS, apply_photos, apply_teach_fix
    from saha_ml.identity.teach import answered

    match = "2099-02-04"
    _labels(tmp_path, monkeypatch, match)
    apply_teach_fix(match, "5:0", "Player B", "Player A")
    assert answered(match, "yes") == {"Player B": [(5, 0)]}
    assert answered(match, "no") == {"Player A": [(5, 0)]}
    apply_teach_fix(match, "6:0", NOT_OURS, "Player A")
    assert answered(match, "no") == {"Player A": [(5, 0), (6, 0)]}

    saved = []
    monkeypatch.setattr(quick, "crop_answers", lambda m: {(7, "Player A"): "yes"})
    monkeypatch.setattr(
        quick, "save_answer", lambda m, n, c, a, *rest, source=None: saved.append((n, c, a, source))
    )
    apply_photos(match, "quick", "q7", [7], "Player B", "Player A")
    assert saved == [("Player A", [7], "no", "photo move"), ("Player B", [7], "yes", "photo move")]
