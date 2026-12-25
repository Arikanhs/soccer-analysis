"""Shirt numbers (Phase M4 step 3): reading windows, the vote per group, and names from numbers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from saha_ml.identity.gallery import suggest
from saha_ml.numbers.config import NumbersConfig, Vote
from saha_ml.numbers.parseq.model import CHARSET, Tokenizer
from saha_ml.numbers.read import INPUT, cut, is_number
from saha_ml.numbers.vote import group_number, votes

VOTE = Vote(min_votes=3, min_share=0.5)


def test_tokenizer_decodes_up_to_the_end_token() -> None:
    tok = Tokenizer()
    assert len(tok) == len(CHARSET) + 3
    ids = [tok.stoi["1"], tok.stoi["0"], tok.eos_id, tok.stoi["7"]]
    probs = torch.full((1, 4, len(tok) - 2), 0.01)
    for i, t in enumerate(ids):
        probs[0, i, t] = 0.9
    ((text, p),) = tok.decode(probs)
    assert text == "10" and len(p) == 3  # the end token's probability included


def test_numbers_are_one_or_two_digits() -> None:
    assert is_number("7") and is_number("10")
    assert not is_number("") and not is_number("100") and not is_number("1O")


def test_windows_are_cut_and_squeezed_to_the_input() -> None:
    image = np.zeros((224, 112, 3), np.uint8)
    image[56:120, 22:90] = 255
    out = cut(image, (0.25, 0.55, 0.2, 0.8))
    assert out.shape == (*INPUT, 3)
    assert out.mean() > 200  # the window is the white block


def test_windows_must_lie_inside_the_crop() -> None:
    base = {
        "model": {"url": "u", "folder": "f"},
        "batch_size": 8,
        "device": "cpu",
        "min_confidence": 0.9,
        "vote": {"min_votes": 3, "min_share": 0.5},
    }
    NumbersConfig.model_validate({**base, "windows": {"mid": [0.25, 0.55, 0.2, 0.8]}})
    with pytest.raises(ValueError, match="window"):
        NumbersConfig.model_validate({**base, "windows": {"bad": [0.6, 0.5, 0.2, 0.8]}})


def test_a_group_takes_its_most_read_number_only_when_clear() -> None:
    reads = [("7", 0.95), ("7", 0.92), ("7", 0.99), ("1", 0.93), ("7", 0.5), ("", 0.0)]
    counts = votes(reads, 0.9)
    assert counts == Counter({"7": 3, "1": 1})
    assert group_number(counts, VOTE) == ("7", 3, 0.75)
    assert group_number(Counter({"7": 2}), VOTE) is None  # too few votes
    assert group_number(Counter({"7": 3, "1": 3, "4": 1}), VOTE) is None  # not half of them
    assert group_number(Counter(), VOTE) is None


GALLERY = {
    "players": ["P", "Q", "R"],
    "owners": ["P", "Q", "R"],
    "matches": ["m1", "m1", "m1"],
    "centroids": np.eye(3),
}


def test_a_number_names_its_group_before_looks() -> None:
    groups = {"A1": np.array([0.68, 0.73, 0.0]), "A2": np.array([0.0, 0.9, 0.436])}
    # A1 looks a little more like Q, but reads number 7, which only P wears
    out = suggest(groups, GALLERY, min_margin=0.15, numbers={"A1": ("7", 6, ["P"])})
    assert out["A1"]["name"] == "P" and out["A1"]["source"] == "number"
    assert out["A1"]["number"] == "7" and out["A1"]["votes"] == 6
    assert out["A2"]["name"] == "Q" and out["A2"]["source"] == "look"


def test_a_number_gives_way_to_a_clearly_different_look() -> None:
    # A1 reads 7 (P's number) but clearly looks like R: a keeper's shirt with a number on it
    groups = {"A1": np.array([0.1, 0.0, 0.995])}
    out = suggest(groups, GALLERY, min_margin=0.15, numbers={"A1": ("7", 20, ["P"])})
    assert out["A1"]["name"] == "R" and out["A1"]["source"] == "look"
    # a wearer the gallery doesn't know: the number stands
    out = suggest(groups, GALLERY, min_margin=0.15, numbers={"A1": ("7", 20, ["S"])})
    assert out["A1"]["name"] == "S" and out["A1"]["source"] == "number"


def test_a_shared_number_is_named_by_look_only_when_one_wearer_stands_out() -> None:
    groups = {
        "A1": np.array([0.995, 0.1, 0.0]),  # clearly P's look
        "A2": np.array([0.7, 0.714, 0.0]),  # P or R by look: unclear
    }
    numbers = {"A1": ("10", 9, ["P", "Q"]), "A2": ("10", 5, ["P", "Q"])}
    out = suggest(groups, GALLERY, min_margin=0.15, numbers=numbers)
    assert out["A1"]["name"] == "P"
    assert out["A2"]["name"] is None and out["A2"]["options"] == ["P", "Q"]
    # one wearer stands out, but neither is much alike (another shirt): the captain chooses
    out = suggest({"A1": np.array([0.8, 0.0, 0.6])}, GALLERY, min_similarity=0.85,
                  min_margin=0.15, numbers={"A1": ("10", 9, ["P", "Q"])})  # fmt: skip
    assert out["A1"]["name"] is None and out["A1"]["options"] == ["P", "Q"]
    # a wearer missing from the gallery: the captain chooses
    out = suggest(groups, GALLERY, min_margin=0.15, numbers={"A1": ("10", 9, ["P", "S"])})
    assert out["A1"]["name"] is None and out["A1"]["options"] == ["P", "S"]


def test_numbers_name_groups_without_a_gallery() -> None:
    groups = {"A1": np.array([1.0, 0.0])}
    empty = {"players": [], "owners": [], "matches": [], "centroids": np.zeros((0, 0))}
    out = suggest(groups, empty, numbers={"A1": ("4", 5, ["D"])})
    assert out == {
        "A1": {"name": "D", "source": "number", "number": "4", "votes": 5, "similarity": None}
    }


def test_groups_vote_on_every_box_read_when_there_are_some(monkeypatch, tmp_path) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from saha_ml.identity.gallery import group_votes

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    folder = tmp_path / "matches" / "m"
    (folder / "identity").mkdir(parents=True)
    (folder / "teams").mkdir()
    (folder / "teams" / "teams.json").write_text(json.dumps({"created_at": "t1"}))
    # people rows 0-4; the identity stage's groups per row
    groups = {"frame": [0, 0, 1, 1, 2], "track_id": [1, 2, 1, 2, 1], "piece": [0] * 5,
              "group": ["A1", "A2", "A1", "A2", "A1"]}  # fmt: skip
    pq.write_table(pa.table(groups), folder / "identity" / "boxes.parquet")
    reads = {"row": [0, 2, 4, 1], "number": ["7", "7", "1", "9"],
             "confidence": [0.95, 0.92, 0.5, 0.99], "window": ["mid"] * 4}  # fmt: skip
    pq.write_table(pa.table(reads), folder / "identity" / "numbers_boxes.parquet")
    info = {"boxes": {"teams_created_at": "t1"}}
    (folder / "identity" / "numbers.json").write_text(json.dumps(info))
    out = group_votes("m", {"A1": [], "A2": []}, 0.9)
    assert out == {"A1": Counter({"7": 2}), "A2": Counter({"9": 1})}
    # a newer teams run: the box reads are stale, and there are no crop reads either
    (folder / "teams" / "teams.json").write_text(json.dumps({"created_at": "t2"}))
    assert group_votes("m", {"A1": []}, 0.9) is None


def test_target_permutations_are_parseqs_for_short_labels() -> None:
    from saha_ml.numbers.tune import target_perms

    rng = np.random.default_rng(0)
    assert target_perms(1, rng) == [[0, 1, 2]]  # one digit: left to right only
    # two digits: left to right, then right to left with the end first
    assert target_perms(2, rng) == [[0, 1, 2, 3], [0, 3, 2, 1]]
    three = target_perms(3, rng)
    assert len(three) == 6 and three[0] == [0, 1, 2, 3, 4] and three[1] == [0, 4, 3, 2, 1]
    for p, q in zip(three[2::2], three[3::2], strict=True):
        assert q[1:-1] == p[1:-1][::-1]  # each followed by its mirror
    assert all(sorted(p) == list(range(5)) for p in three)


def test_permutation_masks_see_only_what_comes_before() -> None:
    from saha_ml.numbers.tune import perm_masks

    content, query = perm_masks([0, 1, 2, 3], "cpu")
    # left to right: the content stream is causal, and the query for position i sees <bos>..i-1
    assert torch.equal(content, torch.triu(torch.ones(3, 3, dtype=torch.bool), 1))
    assert torch.equal(query, torch.triu(torch.ones(3, 3, dtype=torch.bool), 1))
    # right to left with the end first: <eos>, then the second digit, then the first
    _, query = perm_masks([0, 3, 2, 1], "cpu")
    assert query.tolist() == [
        [False, True, False],  # the first digit, predicted last, sees <bos> and the second
        [False, True, True],  # the second sees <bos> only
        [False, True, True],  # <eos>, predicted first, sees <bos> only
    ]


def test_the_training_loss_runs_on_a_batch_and_learns() -> None:
    from saha_ml.numbers.parseq.model import PARSeq
    from saha_ml.numbers.tune import plm_loss, text_probability

    torch.manual_seed(0)
    tok = Tokenizer()
    model = PARSeq(len(tok), embed_dim=32, enc_depth=1, enc_num_heads=2, dec_num_heads=2)
    images = torch.rand(4, 3, *INPUT) * 2 - 1
    labels = ["7", "10", "7", "10"]
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    first = plm_loss(model, tok, images, labels, rng).item()
    for _ in range(60):
        loss = plm_loss(model, tok, images, labels, rng)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first / 4
    model.eval()
    memory = model.encoder(images)
    p = text_probability(model, tok, memory, ["7", "10", "", "8"])
    assert p[0] > 0.5 and p[1] > 0.5 and p[2] == 0 and p[3] < 0.1


def test_labels_take_a_named_players_number_only_where_it_is_likely() -> None:
    from saha_ml.numbers.config import Tune
    from saha_ml.numbers.tune import MatchData, Scores, make_labels

    t = Tune(
        torso=0.7, zero_shot_min_confidence=0.9, min_label_probability=0.3, teacher_min_confidence=0.9, teacher_share=0.3,
        jitter=0.04, steps=1, batch_size=2, learning_rate=1e-5,
    )  # fmt: skip
    # boxes: number 5 likely on "upper"; 5 unlikely; 5 likely but 8 read confidently; a player
    # without a number reading text confidently; unnamed reading 3 confidently
    d = MatchData(
        "m",
        np.arange(5),
        [b""] * 5,
        ["A", "A", "A", "B", None],
        [None] * 5,
        ["5", "5", "5", "", ""],
    )
    d.scores = Scores(
        ["mid", "upper"],
        [["5", "", "8", "ab", "3"], ["5", "x", "5", "", ""]],
        np.array([[0.5, 0.1, 0.95, 0.95, 0.99], [0.8, 0.95, 0.6, 0.1, 0.1]]),
        np.array([[0.4, 0.01, 0.1, 0, 0], [0.8, 0.02, 0.6, 0, 0]]),
        np.array([[0.0, 0.5, 0, 0, 0], [0.0, 0.0, 0, 0, 0]]),
    )
    c = make_labels(d, t)
    assert d.positives == [(0, "upper", "5")]
    # the zero-shot reader's own confident text, not a number, on boxes not labelled
    assert d.teacher == [(1, "upper", "x"), (3, "mid", "ab")]
    assert c["decoy_labels"] == 1 and c["number_labels"] == 1


def test_a_taught_reader_reads_its_own_matches_with_the_copy_taught_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from saha_ml.numbers import tune

    run = tmp_path / "reader" / "2026-12-24_v1"
    run.mkdir(parents=True)
    (run / "train.json").write_text(json.dumps({"matches": ["a", "b"]}))
    (run / tune.held_out_name("a")).write_bytes(b"")
    monkeypatch.setattr(tune, "models_dir", lambda: tmp_path)
    assert tune.tuned_weights("reader/2026-12-24_v1", "a").name == "reader_without_a.pt"
    assert tune.tuned_weights("reader/2026-12-24_v1", "golden").name == "reader.pt"
    with pytest.raises(RuntimeError):
        tune.tuned_weights("reader/2026-12-24_v1", "b")


def test_windows_map_from_the_box_to_its_cached_torso() -> None:
    from saha_ml.numbers.tune import jittered, on_torso

    assert on_torso((0.35, 0.7, 0.2, 0.8), 0.7) == pytest.approx((0.5, 1.0, 0.2, 0.8))
    rng = np.random.default_rng(1)
    for _ in range(100):
        y0, y1, x0, x1 = jittered((0.0, 0.3, 0.9, 1.0), 0.05, rng)
        assert 0 <= y0 < y1 <= 1 and 0 <= x0 < x1 <= 1


def test_a_common_number_counts_only_where_the_look_backs_one_of_its_wearers() -> None:
    gallery = {
        "players": ["Ten1", "Ten2", "Other"],
        "owners": ["Ten1", "Ten2", "Other"],
        "centroids": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
    }
    looks_ten1 = np.array([0.95, 0.2, 0.2])  # clearly the first wearer
    looks_other = np.array([0.5, 0.3, 0.8])  # looks like someone who doesn't wear 10
    numbers = {"g1": ("10", 9, ["Ten1", "Ten2"]), "g2": ("10", 9, ["Ten1", "Ten2"])}
    kw = {"min_similarity": 0.85, "min_margin": 0.15, "numbers": numbers}
    out = suggest({"g1": looks_ten1, "g2": looks_other}, gallery, common=["10"], **kw)
    assert out["g1"]["name"] == "Ten1" and out["g1"]["source"] == "number"
    assert "g2" not in out  # the 10 doesn't count, and the look alone isn't sure enough
    plain = suggest({"g1": looks_ten1, "g2": looks_other}, gallery, **kw)
    assert plain["g2"].get("options") == ["Ten1", "Ten2"]  # without the rule: offered


def test_a_shirt_a_player_wears_sometimes_makes_them_a_wearer_but_not_their_own_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.numbers import vote

    roster = [
        {"name": "A", "number": 3, "also": [10]},  # a national team's 10, sometimes
        {"name": "B", "number": 10},
        {"name": "C"},
    ]
    monkeypatch.setattr(vote, "load_roster", lambda: roster)
    assert vote.roster_numbers() == {"3": ["A"], "10": ["A", "B"]}
    assert vote.own_numbers() == {"A": "3", "B": "10"}  # labels and "own number read"
