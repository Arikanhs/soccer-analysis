"""Identity (Phase M4): crops per piece, the free check of embedders, grouping pieces into
players under constraints, the free grouping check, and the gallery's name suggestions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from saha_ml.identity import freecheck as fc
from saha_ml.identity.config import Bakeoff, Group
from saha_ml.identity.crops import pick_crops
from saha_ml.identity.gallery import suggest
from saha_ml.identity.group import constrained_linkage, unreachable

BAKEOFF = Bakeoff(
    matches=["m"], min_gap_s=1.0, min_together_s=1.0, max_together_iou=0.3, min_piece_crops=6,
    max_pairs=100_000,
)  # fmt: skip
GROUP = Group(
    min_common_frames=3, max_common_iou=0.3, max_speed_mps=8.0, position_slack_m=3.0,
    link_quantile=0.9,
)  # fmt: skip


def test_crops_are_spread_over_a_piece_and_the_tallest_of_each_slice() -> None:
    frame = np.arange(20)
    track = np.array([1] * 12 + [2] * 8)
    piece = np.zeros(20, int)
    h = np.array([10, 30, 20, 10, 50, 20, 10, 10, 40, 10, 10, 20, 5, 6, 7, 8, 9, 10, 11, 12])
    boxes = np.column_stack([np.zeros(20), np.zeros(20), np.ones(20), h]).astype(float)
    rows = pick_crops(np.arange(20), frame, track, piece, boxes, per_piece=3)
    assert rows.tolist() == [1, 4, 8, 14, 17, 19]  # slices 0-3, 4-7, 8-11; 12-14, 15-17, 18-19


def test_pieces_seen_together_are_two_people_unless_their_boxes_coincide() -> None:
    frame = np.r_[np.arange(10), np.arange(10), np.arange(10), np.arange(10)]
    track = np.repeat([1, 2, 3, 4], 10)
    piece = np.zeros(40, int)
    team = np.array(["A"] * 30 + ["B"] * 10, object)
    boxes = np.zeros((40, 4))
    boxes[:, 2:] = 10
    boxes[10:20, [0, 2]] += 100  # track 2 far from track 1
    # track 3 sits on track 1's box (a second track on the same person); track 4 is team B
    pairs = fc.together(frame, track, piece, team, boxes, min_frames=5, max_iou=0.3)
    assert pairs == {((1, 0), (2, 0)), ((2, 0), (3, 0))}


def test_the_free_check_scores_an_embedding_that_tells_people_apart() -> None:
    rng = np.random.default_rng(0)
    people = rng.normal(size=(4, 16))
    key, frame, emb = [], [], []
    for p in range(4):
        for i in range(8):
            key.append((p, 0))
            frame.append(i * 30)
            emb.append(people[p] + rng.normal(0, 0.3, 16))
    emb = np.asarray(emb)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pairs = {((0, 0), (1, 0)), ((2, 0), (3, 0)), ((0, 0), (2, 0))}
    good = fc.free_check(np.asarray(key), np.asarray(frame), emb, pairs, 30.0, BAKEOFF)
    assert good["auc"] > 0.95 and good["rank1"] == 1.0 and good["rank1_pieces"] == 4
    noise = rng.normal(size=emb.shape)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    bad = fc.free_check(np.asarray(key), np.asarray(frame), noise, pairs, 30.0, BAKEOFF)
    assert bad["auc"] < 0.7


def test_linkage_merges_alike_items_but_never_across_a_constraint() -> None:
    # items 0-2 alike, 3-4 alike; 1 and 2 were seen together
    v = np.array([[1, 0], [0.99, 0.1], [0.98, -0.1], [0, 1], [0.1, 0.99]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cannot = np.zeros((5, 5), bool)
    cannot[1, 2] = cannot[2, 1] = True
    label = constrained_linkage(v @ v.T, np.ones(5), cannot, threshold=0.9)
    assert label[3] == label[4] and label[0] != label[3]
    assert label[1] != label[2]  # never one group
    assert label[0] in (label[1], label[2])
    # a high bar merges nothing
    assert len(set(constrained_linkage(v @ v.T, np.ones(5), cannot, 0.9999))) == 5


def test_a_piece_too_far_to_reach_in_time_is_someone_else() -> None:
    first = np.array([0, 100, 400])
    last = np.array([90, 200, 500])
    start = np.array([[0, 0], [40, 0], [5, 0]], float)
    end = np.array([[1, 0], [41, 0], [6, 0]], float)
    far = unreachable(first, last, start, end, fps=10.0, cfg=GROUP)
    # 0 ends at x=1, 1 starts at x=40 one second later: 39 m in 1 s, too far
    assert far[0, 1] and far[1, 0]
    # 0 to 2: 4 m in 31 s; 1 to 2: 36 m in 20 s, reachable
    assert not far[0, 2] and not far[1, 2]


def test_names_are_suggested_only_when_clear_and_never_to_two_seen_together() -> None:
    gallery = {
        "players": ["P", "Q"],
        "owners": ["P", "Q", "Q"],
        "matches": ["m1", "m1", "m2"],
        "centroids": np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]),
    }
    groups = {
        "A1": np.array([0.0, 1.0]),
        "A2": np.array([0.1, 0.995]),  # Q too, never seen with A1
        "A3": np.array([0.2, 0.98]),  # Q too, but seen together with A1: someone else
        "A4": np.array([0.9, 0.436]),  # P 0.90, Q 0.89: no clear player
    }
    out = suggest(
        groups, gallery, min_similarity=0.8, min_margin=0.15, conflicts={frozenset(("A1", "A3"))}
    )
    assert out["A1"]["name"] == "Q" and out["A2"]["name"] == "Q"  # one player split in two rows
    assert out["A1"]["similarity"] == 1.0 and out["A1"]["margin"] == 1.0
    assert "A3" not in out and "A4" not in out


def test_the_bigger_row_gets_a_name_and_players_seen_elsewhere_are_ruled_out() -> None:
    gallery = {
        "players": ["P", "Q", "R"],
        "owners": ["P", "Q", "R"],
        "matches": ["m1", "m1", "m1"],
        "centroids": np.eye(3),
    }
    groups = {
        "A1": np.array([1.0, 0.0, 0.0]),  # P 1.00, a small row
        "A2": np.array([0.98, 0.2, 0.0]),  # P 0.98, a big row on screen with A1
        "A3": np.array([0.0, 0.90, 0.88]),  # Q 0.90 or R 0.88: too close
        "A4": np.array([0.0, 0.0, 1.0]),  # clearly R, on screen with A3
    }
    sizes = {"A1": 2, "A2": 50, "A3": 10, "A4": 10}
    seen = {frozenset(("A1", "A2")), frozenset(("A3", "A4"))}
    kw = {"min_similarity": 0.8, "min_margin": 0.05, "conflicts": seen}
    plain = suggest(groups, gallery, **kw)
    assert plain["A1"]["name"] == "P" and "A2" not in plain and "A3" not in plain
    out = suggest(groups, gallery, **kw, sizes=sizes, eliminate=True)
    assert out["A2"]["name"] == "P" and "A1" not in out and out["A4"]["name"] == "R"
    assert out["A3"]["name"] == "Q" and out["A3"]["ruled_out"] == ["R"]
    assert out["A3"]["source"] == "look, others ruled out"


def test_a_shirt_number_counts_only_on_matches_before_it_was_given_up() -> None:
    from saha_ml.numbers.vote import worn_on

    player = {"name": "P", "number": 13, "number_until": "2026-12-29"}
    assert worn_on(player, "2026-10-21") and not worn_on(player, "2027-01-05")
    assert worn_on(player, None) and worn_on(player, "a-clip-match")
    assert worn_on({"name": "Q", "number": 4}, "2027-01-05")


def test_identity_scores_count_boxes_one_group_to_one_person() -> None:
    from saha_ml.identity.evaluate import score

    label = np.array(["p", "p", "p", "p", "q", "q", None, "r"], object)
    group = np.array(["A1", "A1", "A2", "A2", "A1", "A3", "A1", None], object)
    s = score(label, group)
    assert s["boxes"] == 6 and s["people"] == 2 and s["groups"] == 3
    # A1 holds p p q: purity 2/3; A2 p p: 1; A3 q: 1 -> (2 + 2 + 1) / 6
    assert abs(s["purity"] - 5 / 6) < 1e-9
    # p: 2 in A1, 2 in A2 -> 2; q: 1 and 1 -> 1 -> 3 / 6
    assert abs(s["completeness"] - 3 / 6) < 1e-9
    # one to one: p-A1 (2) or p-A2 (2), q-A3 (1) or q-A1 (1) -> 3 / 6
    assert abs(s["identity_accuracy"] - 3 / 6) < 1e-9


def test_a_long_piece_is_split_in_two_without_its_middle() -> None:
    from saha_ml.identity.groupcheck import SPLIT, split_pieces

    frame = np.arange(30)
    box = {
        "frame": frame,
        "track": np.ones(30, np.int64),
        "piece": np.zeros(30, np.int64),
        "team": np.array(["A"] * 30, object),
        "kept": np.ones(30, bool),
        "xy": np.zeros((30, 2)),
        "boxes": np.zeros((30, 4)),
    }
    pieces = {
        "track_id": np.array([1]),
        "piece": np.array([0]),
        "team": np.array(["A"], object),
        "role": np.array(["player"], object),
        "boxes": np.array([30]),
        "first_frame": np.array([0]),
        "last_frame": np.array([29]),
    }
    crop_key = np.array([[1, 0]] * 9)
    crop_frame = np.array([0, 3, 6, 10, 13, 16, 22, 25, 29])
    box2, pieces2, key2, keep, split = split_pieces(box, pieces, crop_key, crop_frame, 9)
    assert split == [(1, 0)]
    assert keep.tolist() == [True] * 3 + [False] * 3 + [True] * 3
    assert key2[-3:, 1].tolist() == [SPLIT] * 3
    assert not box2["kept"][7:22].any() and box2["kept"][:7].all() and box2["kept"][22:].all()
    assert (box2["piece"][22:] == SPLIT).all() and (box2["piece"][:7] == 0).all()
    assert pieces2["piece"].tolist() == [0, SPLIT]
    assert pieces2["last_frame"].tolist() == [6, 29] and pieces2["first_frame"].tolist() == [0, 22]
    assert pieces2["boxes"].tolist() == [7, 8]
    assert box["kept"].all()  # the inputs are untouched


def test_the_eval_leaves_out_pieces_holding_two_people(monkeypatch, tmp_path) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from saha_ml.identity import evaluate, gallery
    from saha_ml.ingest import sampler

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(gallery, "suggest_names", lambda match_id: {})
    monkeypatch.setattr(sampler, "golden_matches", lambda: [])
    folder = tmp_path / "matches" / "m"
    (folder / "identity").mkdir(parents=True)
    (folder / "labels").mkdir()
    # pieces (1,0) (2,0) one person, grouped together; (3,0) holds two people
    boxes = {
        "frame": [0, 1, 2, 3, 4, 5],
        "track_id": [1, 1, 2, 2, 3, 3],
        "piece": [0, 0, 0, 0, 0, 0],
        "group": ["A1", "A1", "A1", "A1", "A2", "A2"],
    }
    pq.write_table(pa.table(boxes), folder / "identity" / "boxes.parquet")
    (folder / "identity" / "groups.json").write_text("{}")
    labels = {
        "ours": "A",
        "groups": [
            {"id": "A1", "team": "A", "name": "", "pieces": [[1, 0], [2, 0]]},
            {"id": "mixed", "team": "mixed", "name": "", "pieces": [[3, 0]]},
        ],
    }
    (folder / "labels" / "identities.json").write_text(json.dumps(labels))
    out = evaluate.run_eval("m", log=lambda _: None)
    result = json.loads((out / "results.json").read_text())["results"]
    assert result["all"]["boxes"] == 4 and result["all"]["identity_accuracy"] == 1.0
    assert abs(result["mixed_share"] - 2 / 6) < 1e-9


def test_a_piece_is_cut_where_its_crops_change_person() -> None:
    from saha_ml.identity.config import Cut
    from saha_ml.identity.split import PART, cut_pieces, find_cuts

    cut = Cut(min_change=0.3, min_side=2, max_cuts=2, team_margin=0.05)
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    assert find_cuts(np.array([x, x, x, y, y]), cut) == [3]
    assert find_cuts(np.array([x, x, x, x]), cut) == []
    assert find_cuts(np.array([x, x, y]), cut) == []  # 2 crops a side at least

    # track 1 piece 0, frames 0-9 (team A); crops at 0, 2, 4 look like x, at 6, 8 like y;
    # track 2 (team B, looks like y) stands on track 1's box at frame 5: the swap
    frame = np.r_[np.arange(10), np.arange(10)]
    boxes = np.tile([0.0, 0.0, 10.0, 20.0], (20, 1))
    boxes[10:, [0, 2]] += 100
    boxes[15] = [1, 0, 11, 20]
    box = {
        "frame": frame,
        "track": np.repeat([1, 2], 10),
        "piece": np.zeros(20, np.int64),
        "team": np.array(["A"] * 10 + ["B"] * 10, object),
        "kept": np.ones(20, bool),
        "boxes": boxes,
    }
    pieces = {
        "track_id": np.array([1, 2]),
        "piece": np.array([0, 0]),
        "team": np.array(["A", "B"], object),
        "role": np.array(["player", "player"], object),
        "boxes": np.array([10, 10]),
        "first_frame": np.array([0, 0]),
        "last_frame": np.array([9, 9]),
    }
    key = np.array([[1, 0]] * 5 + [[2, 0]] * 3)
    crop_frame = np.array([0, 2, 4, 6, 8, 1, 3, 9])
    emb = np.array([x, x, x, y, y, y, y, y])
    box2, pieces2, key2, report = cut_pieces(box, pieces, key, crop_frame, emb, cut)
    assert report["pieces_cut"] == 1 and report["parts_moved_team"] == 1
    assert box2["piece"][:10].tolist() == [0] * 5 + [PART] * 5  # cut where track 2 stood on it
    assert key2[:, 1].tolist() == [0, 0, 0, PART, PART, 0, 0, 0]
    assert pieces2["piece"].tolist() == [0, 0, PART]
    assert pieces2["last_frame"].tolist() == [4, 9, 9] and pieces2["first_frame"][2] == 5
    assert pieces2["boxes"].tolist() == [5, 10, 5]
    assert pieces2["team"].tolist() == ["A", "B", "B"]  # the later part looks like team B
    assert box2["team"][5:10].tolist() == ["B"] * 5 and box["team"][5] == "A"


def test_each_group_gets_its_most_alike_group_it_could_still_join() -> None:
    from saha_ml.identity.group import nearest_groups

    v = np.array([[1, 0], [0.9, 0.1], [0.8, 0.6], [0, 1]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    label = np.array([0, 0, 2, 3])
    cannot = np.zeros((4, 4), bool)
    out = nearest_groups(v @ v.T, np.ones(4), cannot, label)
    assert out[0][0][0] == 2 and out[3][0][0] == 2 and out[2][0][0] == 0
    assert [o for o, _ in out[0]] == [2, 3]  # most alike first
    cannot[1, 2] = cannot[2, 1] = True  # seen together: group 2 can't join group 0
    out = nearest_groups(v @ v.T, np.ones(4), cannot, label)
    assert [o for o, _ in out[2]] == [3] and out[0][0][0] == 3


def test_identity_eval_history_leads_with_our_team(tmp_path: Path) -> None:
    from saha_ml.progress import from_identity_eval

    def team(acc: float, people: int) -> dict[str, float | int]:
        return {"purity": 0.9, "completeness": acc, "identity_accuracy": acc, "boxes": 10,
                "people": people, "groups": 2 * people}  # fmt: skip

    report = {
        "match_id": "2026-10-21", "golden": True, "created_at": "2026-12-24T06:00:00+00:00",
        "labels": {"actions": {"moved": 3}}, "identity": {"embedder": "head"},
        "results": {"all": team(0.8, 40), "A": team(0.5, 11), "B": team(1.0, 29),
                    "our_team": "A", "named_accuracy": None},
    }  # fmt: skip
    path = tmp_path / "results.json"
    path.write_text(json.dumps(report))
    (e,) = from_identity_eval(path)
    assert e["metrics"]["identity_accuracy"] == 0.5 and e["labeled"]["people"] == 11
    assert e["subject"].endswith("our team")
    del report["results"]["our_team"]  # an older report: all teams together
    path.write_text(json.dumps(report))
    (e,) = from_identity_eval(path)
    assert e["metrics"]["identity_accuracy"] == 0.8 and "unchecked" in e["notes"][-1]


def test_typed_names_take_the_roster_spelling() -> None:
    from saha_ml.identity.roster import canonical

    roster = [{"name": "Ab Cd"}, {"name": "Ef"}]
    assert canonical("ab  cd ", roster) == "Ab Cd"
    assert canonical("EF", roster) == "Ef"
    assert canonical(" New  one", roster) == "New one"  # not on the roster: as typed, trimmed


def test_rows_with_one_name_in_two_spellings_are_one_player(monkeypatch, tmp_path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from saha_ml.identity import evaluate, gallery
    from saha_ml.ingest import sampler

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(gallery, "suggest_names", lambda match_id: {})
    monkeypatch.setattr(sampler, "golden_matches", lambda: [])
    (tmp_path / "roster.json").write_text(json.dumps({"players": [{"name": "Pq"}]}))
    folder = tmp_path / "matches" / "m"
    (folder / "identity").mkdir(parents=True)
    (folder / "labels").mkdir()
    boxes = {"frame": [0, 1, 2, 3], "track_id": [1, 1, 2, 2], "piece": [0] * 4,
             "group": ["A1", "A1", "A2", "A2"]}  # fmt: skip
    pq.write_table(pa.table(boxes), folder / "identity" / "boxes.parquet")
    (folder / "identity" / "groups.json").write_text("{}")
    labels = {
        "ours": "A",
        "groups": [
            {"id": "A1", "team": "A", "name": "Pq", "pieces": [[1, 0]]},
            {"id": "A2", "team": "A", "name": "pq ", "pieces": [[2, 0]]},
        ],
    }
    (folder / "labels" / "identities.json").write_text(json.dumps(labels))
    out = evaluate.run_eval("m", log=lambda _: None)
    ours = json.loads((out / "results.json").read_text())["results"]["A"]
    assert ours["people"] == 1 and ours["groups"] == 2 and ours["identity_accuracy"] == 0.5


def test_name_batches_pair_crops_by_name() -> None:
    from saha_ml.identity.config import Head, HeadNames
    from saha_ml.identity.head import _named_batch

    cfg = Head(of=["x"], hidden=8, dim=8, steps=1, pieces_per_batch=4, crops_per_piece=2,
               learning_rate=1e-3, temperature=0.1, seed=0,
               names=HeadNames(share=0.5, names_per_batch=2, pieces_per_name=2))  # fmt: skip
    by_name = {
        "P": [(0, np.arange(0, 5)), (1, np.arange(0, 5))],  # one player on two matches
        "Q": [(0, np.arange(10, 15))],
        "R": [(1, np.arange(20, 25))],
    }
    parts, same, differ = _named_batch(by_name, cfg, np.random.default_rng(0))
    names = {n for n, ps in by_name.items() for m, r in ps for p in parts if p[0] == m
             and set(p[1]) <= set(r)}  # fmt: skip
    assert len(names) == 2  # names_per_batch players, crops_per_piece crops of each piece
    assert all(len(rows) == 2 for _, rows in parts)
    n = sum(len(rows) for _, rows in parts)
    assert same.shape == (n, n) and (differ == ~same).all() and same.diagonal().all()


def test_each_player_is_scored_against_the_names_suggested_for_their_rows() -> None:
    from saha_ml.identity.players import OPPONENT, tally

    # boxes: A in g1 (named A) x3, A in g2 (blank) x1; B in g1 x1 (named A: wrong); C in g3
    # (offered C or D) x2; an opponent in g1 x1; D left out (None)
    person = ["A", "A", "A", "A", "B", "C", "C", OPPONENT, None]
    group = ["g1", "g1", "g1", "g2", "g1", "g3", "g3", "g1", "g1"]
    suggested = {"g1": {"name": "A"}, "g3": {"options": ["C", "D"]}}
    reads = {0: "7", 1: "", 4: "7"}
    t = tally(person, group, suggested, 0.3, reads, {"A": "7", "B": "9"})
    assert set(t) == {"A", "B", "C"}  # opponents aren't players; D was left out
    a, b, c = t["A"], t["B"], t["C"]
    assert (a.boxes, a.right, a.blank, a.wrong) == (4, 3, 1, 0)
    assert (a.given, a.given_right) == (5, 3)  # g1 holds B and an opponent too
    assert a.mistaken_for_them == {"B": 1, OPPONENT: 1}
    assert (b.wrong, b.mistaken_for) == (1, {"A": 1})
    assert (c.offered, c.right) == (2, 0)
    assert a.rows == [1] and a.main_share == [0.75]  # g2 holds 25%, under the 30% bar
    assert (a.read, a.own_reads) == (2, 1) and (b.read, b.own_reads) == (1, 0)
    s = a.summary(fps=1 / 60)  # one box a minute
    assert s["named_right"] == 0.75 and s["right_when_named"] == 0.6 and s["minutes"] == 4.0


def test_teaching_answers_keep_the_latest_and_drop_a_piece_said_to_be_two_players(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.identity import teach

    monkeypatch.setattr(teach, "data_dir", lambda: tmp_path)
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    teach.save_answer("m", (1, 0), "A", "no")
    teach.save_answer("m", (1, 0), "A", "yes")  # changed their mind: yes
    teach.save_answer("m", (2, 0), "A", "yes")
    teach.save_answer("m", (2, 0), "B", "yes")  # one piece, two players: left out
    teach.save_answer("m", (3, 0), "B", "no")
    teach.save_answer("m", (4, 0), "B", "unsure")
    assert teach.answered("m", "yes") == {"A": [(1, 0)]}
    assert teach.answered("m", "no") == {"B": [(3, 0)]}
    with pytest.raises(ValueError):
        teach.save_answer("m", (5, 0), "A", "maybe")


def test_crops_removed_from_a_yes_are_kept_apart_and_dropped_with_their_nearest_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.identity import teach

    monkeypatch.setattr(teach, "data_dir", lambda: tmp_path)
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    teach.save_answer("m", (1, 0), "A", "yes", [30, 40])  # two crops show someone else
    teach.save_answer("m", (2, 0), "B", "yes", [100])
    teach.save_answer("m", (2, 0), "B", "no")  # then the whole piece: no
    teach.save_answer("m", (3, 0), "A", "yes")
    with pytest.raises(ValueError):
        teach.save_answer("m", (4, 0), "A", "no", [5])  # crops come off a yes only
    assert teach.removed_frames("m") == {(1, 0, "A"): {30, 40}}
    rows = {"1:0": [0, 1, 2, 3], "3:0": [4, 5]}
    frames = np.array([10, 20, 30, 40, 7, 8])
    assert teach.yes_crops("m", rows, frames) == {"A": [([0, 1], [2, 3]), ([4, 5], [])]}
    # boxes go with the crop nearest in time: 24 and 26 sit between kept 20 and removed 30
    keep = teach.near_kept(np.array([9, 24, 26, 35, 50]), np.array([10, 20, 30, 40]), {30, 40})
    assert keep.tolist() == [True, True, False, False, False]
    assert teach.near_kept(np.array([1, 2]), np.array([10]), set()).tolist() == [True, True]


def test_the_teaching_page_asks_about_players_under_the_bar_in_the_latest_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from saha_ml.identity import teach

    monkeypatch.setattr(teach, "data_dir", lambda: tmp_path)
    assert teach.focus_players(0.7) is None
    for stamp, a in (("20261201T000000Z", 0.1), ("20261202T000000Z", 0.65)):
        d = tmp_path / "reports" / "identity" / f"players_{stamp}"
        d.mkdir(parents=True)
        report = {"players": {"A": {"named_right": a}, "B": {"named_right": 0.9},
                              "C": {"named_right": None}}}  # fmt: skip
        (d / "results.json").write_text(json.dumps(report))
    assert teach.focus_players(0.7) == {"A": 0.65, "C": 0.0}  # the latest report


def test_a_piece_said_not_to_be_a_player_is_taught_apart_from_that_player_only() -> None:
    from saha_ml.identity.config import Head, HeadNames, load_identity_config
    from saha_ml.identity.head import NOT, _named_batch

    cfg = Head.model_validate({
        **load_identity_config().head.model_dump(),
        "crops_per_piece": 2,
        "names": HeadNames(share=1.0, names_per_batch=2, pieces_per_name=1).model_dump(),
    })  # fmt: skip
    by_name = {
        "A": [(0, np.array([0, 1]))],
        "B": [(0, np.array([2, 3]))],
        NOT + "A": [(0, np.array([4, 5]))],
    }
    parts, same, differ = _named_batch(by_name, cfg, np.random.default_rng(0))
    rows = np.concatenate([r for _, r in parts])
    who = {0: "A", 1: "A", 2: "B", 3: "B", 4: "notA", 5: "notA"}
    lab = [who[int(r)] for r in rows]
    for i, a in enumerate(lab):
        for j, b in enumerate(lab):
            assert same[i, j] == (a == b)
            # the "not A" piece is two people with A, and unknown against B
            want = ((a != b) and "notA" not in (a, b)) or {a, b} == {"A", "notA"}
            assert differ[i, j] == want, (a, b)


def test_the_gallery_holds_taught_pieces_without_removed_crops_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.identity import config as config_mod
    from saha_ml.identity import gallery, teach

    base = config_mod.load_identity_config()
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # crop 2 is someone else
    monkeypatch.setattr(gallery, "labelled_matches", lambda: [])
    monkeypatch.setattr(gallery, "_crop_index", lambda m, space=None: ({"1:0": [0, 1, 2]}, emb))
    monkeypatch.setattr(teach, "taught_matches", lambda: ["m"])
    monkeypatch.setattr(teach, "answered", lambda m, a: {"A": [(1, 0)]} if a == "yes" else {})
    monkeypatch.setattr(teach, "removed_frames", lambda m: {(1, 0, "A"): {30}})
    monkeypatch.setattr(teach, "crop_frames", lambda m: np.array([10, 20, 30]))
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    for taught in (True, False):
        cfg = base.model_copy(
            update={"gallery": base.gallery.model_copy(update={"taught": taught})}
        )
        monkeypatch.setattr(config_mod, "load_identity_config", lambda cfg=cfg: cfg)
        g = gallery.load_gallery()
        if taught:
            assert g["players"] == ["A"] and np.allclose(g["centroids"][0], [1.0, 0.0])
        else:
            assert g["players"] == []


def test_crops_and_pieces_taken_out_in_the_strip_fix_a_checked_matchs_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import pyarrow as pa

    from saha_ml.identity import gallery, teach
    from saha_ml.identity.head import NOT, named_pieces

    monkeypatch.setattr(teach, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(gallery, "data_dir", lambda: tmp_path)
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    labels = tmp_path / "matches" / "m" / "labels" / "identities.json"
    labels.parent.mkdir(parents=True)
    group = {"name": "P", "team": "A", "pieces": [[1, 0], [2, 0], [3, 0]]}
    labels.write_text(json.dumps({"ours": "A", "groups": [group]}))
    monkeypatch.setattr("saha_ml.review.identities.labels_path", lambda m: labels)
    crops = pa.table({"track_id": [1, 1, 1, 2, 2, 3, 3], "frame": [10, 20, 30, 40, 50, 60, 70]})
    monkeypatch.setattr("saha_ml.identity.crops.load_crops", lambda m: crops)
    monkeypatch.setattr("saha_ml.identity.split.crop_pieces", lambda m, c: np.zeros(7, int))
    teach.save_answer("m", (1, 0), "P", "yes", [30])  # one crop in the strip is someone else
    teach.save_answer("m", (2, 0), "P", "no")  # none of this piece is P
    got = [(n, r.tolist()) for n, r in named_pieces("m")]
    assert sorted(got) == sorted(
        [("P", [0, 1]), (NOT + "P", [2]), (NOT + "P", [3, 4]), ("P", [5, 6])]
    )
    # the gallery's look of P leaves them out too
    emb = np.array([[1.0, 0], [1, 0], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
    index = ({"1:0": [0, 1, 2], "2:0": [3, 4], "3:0": [5, 6]}, emb)
    monkeypatch.setattr(gallery, "labelled_matches", lambda: ["m"])
    monkeypatch.setattr(gallery, "_crop_index", lambda m, space=None: index)
    monkeypatch.setattr(teach, "crop_frames", lambda m: crops["frame"].to_numpy())
    g = gallery.load_gallery()
    assert g["players"] == ["P"] and np.allclose(g["centroids"][0], [1.0, 0.0])


def test_the_identity_video_calls_each_of_our_boxes_against_the_captains_saves() -> None:
    from saha_ml.render.identities import OTHER, box_call

    assert box_call(True, "A", "A", ()) == ("right", "A")
    assert box_call(True, "A", "B", ()) == ("wrong", "B is A")
    assert box_call(True, "A", None, ("A", "C")) == ("choice", "A / C ?")
    assert box_call(True, "A", None, ("B", "C")) == ("blank", "? is A")
    assert box_call(True, "A", None, ()) == ("blank", "? is A")
    assert box_call(False, "A", None, ()) == ("other_team", "opponent? is A")
    assert box_call(True, None, "A", ()) == ("unchecked", "A")  # no saved identity
    assert box_call(True, OTHER, "A", ())[0] == "wrong"  # an opponent named as one of ours


def test_quick_crops_keep_confident_players_clear_of_others_and_inside_the_picture() -> None:
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.quick import keep_boxes

    cfg = load_identity_config()
    boxes = np.array([
        [100, 100, 150, 250],  # a clear player
        [300, 100, 350, 250],  # covered by the next box
        [305, 110, 355, 260],
        [500, 100, 520, 130],  # too short
        [0, 100, 50, 250],  # cut by the picture's edge
        [700, 100, 750, 250],  # not sure enough
        [900, 100, 950, 250],  # the referee
    ], float)  # fmt: skip
    kinds = np.array(["player", "player", "goalkeeper", "player", "player", "player", "referee"])
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.3, 0.9])
    assert keep_boxes(boxes, kinds, scores, 1920, 1080, cfg).tolist() == [0]


def test_quick_answers_teach_a_yes_row_as_one_person_and_each_wrong_crop_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.identity import quick
    from saha_ml.identity.head import NOT

    monkeypatch.setattr(quick, "match_dir", lambda m: tmp_path / m)
    monkeypatch.setattr(quick, "created_at", lambda m: "made")
    monkeypatch.setattr("saha_ml.ingest.sampler.golden_matches", lambda: ["g"])
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    quick.save_answer("m", "A", [1, 2, 3, 4], "yes", [4])  # crop 4 is someone else
    quick.save_answer("m", "A", [5, 6], "no")
    quick.save_answer("m", "B", [7, 8], "yes")
    quick.save_answer("m", "A", [7, 9], "yes")  # crop 7 can't be both: left out
    with pytest.raises(ValueError):
        quick.save_answer("m", "A", [10], "no", [10])  # crops come off a yes only
    with pytest.raises(ValueError):
        quick.save_answer("g", "A", [1, 2], "yes")  # golden is never taught
    got = sorted((n, r.tolist()) for n, r in quick.quick_named("m"))
    assert got == [("A", [1, 2, 3]), (NOT + "A", [4]), (NOT + "A", [5]), (NOT + "A", [6])]
    assert quick.crop_answers("m")[(4, "A")] == "no"


def test_more_quick_crops_are_found_by_the_players_yes_crops_on_the_same_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.identity import quick
    from saha_ml.identity.config import load_identity_config

    monkeypatch.setattr(quick, "match_dir", lambda m: tmp_path / m)
    monkeypatch.setattr(quick, "created_at", lambda m: "made")
    monkeypatch.setattr("saha_ml.ingest.sampler.golden_matches", lambda: [])
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    base = load_identity_config()
    cfg = base.model_copy(update={
        "quick": base.quick.model_copy(update={"crops_per_row": 2, "min_gap_s": 1.0}),
        "teach": base.teach.model_copy(update={"min_similarity": 0.5}),
    })  # fmt: skip
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    near_a = np.array([0.9, 0.1]) / np.linalg.norm([0.9, 0.1])
    nearest_a = np.array([0.99, 0.01]) / np.linalg.norm([0.99, 0.01])
    emb = np.stack([a, b, near_a, near_a, near_a, b, nearest_a])
    # crops 2 and 3 within a second of each other (30 fps); crop 6, the most alike, within a
    # second of crop 0, kept as A: the same moment again, never shown (2026-12-25)
    frame = np.array([0, 100, 200, 210, 400, 500, 20])
    assert quick.more_like_yes("m", "A", emb, frame, 30.0, set(), cfg) is None  # no yes yet
    quick.save_answer("m", "A", [0, 1], "yes", [1])  # crop 0 is A, crop 1 isn't
    row = quick.more_like_yes("m", "A", emb, frame, 30.0, set(), cfg)
    assert row is not None and row["crops"] == [2, 4] and row["basis"] == "match"
    assert quick.more_like_yes("m", "A", emb, frame, 30.0, {2, 3, 4}, cfg) is None  # shown
    # a person picked among the match's people: the same new-moments rule
    group = quick.group_row("m", "A", [6, 0, 2, 3, 4], frame, 30.0, set(), cfg)
    assert group is not None and group["crops"] == [2, 4] and group["basis"] == "group"


def test_the_page_saves_a_quick_answer_to_its_own_file_and_refuses_matches_not_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.identity import quick, teach

    monkeypatch.setattr(quick, "match_dir", lambda m: tmp_path / m)
    monkeypatch.setattr(quick, "created_at", lambda m: "made")
    monkeypatch.setattr(teach, "data_dir", lambda: tmp_path)
    monkeypatch.setattr("saha_ml.ingest.sampler.golden_matches", lambda: [])
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    crops_of: dict[str, dict[int, bytes]] = {"m~quick": {1: b"", 2: b""}, "u": {}}
    body = {"match": "m", "piece": ["q", 1], "player": "A", "answer": "yes", "not_frames": [2],
            "kind": "quick", "crops": [1, 2]}  # fmt: skip
    teach.save_from_page(body, crops_of)  # was refused: "no questions on m" (2026-12-25)
    assert quick.crop_answers("m") == {(1, "A"): "yes", (2, "A"): "no"}
    teach.save_from_page({"match": "u", "piece": [5, 0], "player": "A", "answer": "no"}, crops_of)
    assert teach.latest(teach.load_answers("u")) == {(5, 0, "A"): "no"}
    for bad in ({**body, "match": "x"}, {"match": "x", "piece": [5, 0], "player": "A",
                                          "answer": "no"}):  # fmt: skip
        with pytest.raises(ValueError):
            teach.save_from_page(bad, crops_of)


def test_people_in_a_match_are_look_groups_biggest_first_most_central_first() -> None:
    from saha_ml.identity.quick import people

    rng = np.random.default_rng(0)
    a = np.array([1.0, 0, 0]) + rng.normal(0, 0.01, (30, 3))
    b = np.array([0, 1.0, 0]) + rng.normal(0, 0.01, (10, 3))
    emb = np.concatenate([a, b])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels, groups = people(emb, 2)
    assert [len(g) for g in groups] == [30, 10]
    assert set(groups[0]) == set(range(30)) and (labels[:30] == 0).all()
    centre = emb[groups[0]].mean(0)
    sims = emb[groups[0]] @ centre
    assert sims[0] == sims.max()


def test_quick_crops_kept_as_a_player_are_looks_but_never_on_their_own_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.identity import gallery, quick
    from saha_ml.identity.config import load_identity_config

    base = load_identity_config()
    cfg = base.model_copy(update={
        "gallery": base.gallery.model_copy(update={"taught": False, "quick": True}),
    })  # fmt: skip
    monkeypatch.setattr("saha_ml.identity.config.load_identity_config", lambda: cfg)
    monkeypatch.setattr(gallery, "labelled_matches", lambda: [])
    monkeypatch.setattr("saha_ml.identity.roster.load_roster", lambda: [])
    monkeypatch.setattr(quick, "quick_matches", lambda: ["q1", "q2"])
    answers = {"q1": {(0, "A"): "yes", (1, "A"): "yes", (2, "B"): "yes", (3, "B"): "no"},
               "q2": {(0, "B"): "yes"}}  # fmt: skip
    monkeypatch.setattr(quick, "crop_answers", lambda m: answers[m])
    monkeypatch.setattr(
        quick,
        "kept_as",
        lambda m, n: [c for (c, p), a in answers[m].items() if p == n and a == "yes"],
    )
    spaces = []

    def space(m: str, space: str | None = None) -> np.ndarray:
        spaces.append(space)
        return np.eye(4)

    monkeypatch.setattr(quick, "gallery_space", space)
    g = gallery.load_gallery(exclude="q2")  # naming q2: its own crops never suggest its names
    assert g["owners"] == ["A", "B"] and g["matches"] == ["q1~quick", "q1~quick"]
    assert spaces == ["q2"]  # compared in the space of the match being named
    assert np.allclose(g["centroids"][0], np.array([1, 1, 0, 0]) / np.sqrt(2))


def test_pieces_can_be_grouped_by_another_embedder_than_the_one_that_cuts_them() -> None:
    from saha_ml.identity.config import load_identity_config

    base = load_identity_config()
    assert base.model_validate({**base.model_dump(), "group_embedder": None}).group_embedder is None
    with pytest.raises(ValueError, match="group embedder"):
        base.model_validate({**base.model_dump(), "group_embedder": "no-such-embedder"})
