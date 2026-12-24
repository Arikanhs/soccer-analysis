"""Shirt numbers (Phase M4 step 3): reading windows, the vote per group, and names from numbers."""

from __future__ import annotations

from collections import Counter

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
    groups = {"A1": np.array([0.0, 1.0, 0.0]), "A2": np.array([0.0, 0.9, 0.436])}
    # A1 looks like Q, but reads number 7, which only P wears
    out = suggest(groups, GALLERY, min_margin=0.15, numbers={"A1": ("7", 6, ["P"])})
    assert out["A1"]["name"] == "P" and out["A1"]["source"] == "number"
    assert out["A1"]["number"] == "7" and out["A1"]["votes"] == 6
    assert out["A2"]["name"] == "Q" and out["A2"]["source"] == "look"


def test_a_shared_number_is_named_by_look_only_when_one_wearer_stands_out() -> None:
    groups = {
        "A1": np.array([0.995, 0.1, 0.0]),  # clearly P's look
        "A2": np.array([0.7, 0.714, 0.0]),  # P or R by look: unclear
    }
    numbers = {"A1": ("10", 9, ["P", "Q"]), "A2": ("10", 5, ["P", "Q"])}
    out = suggest(groups, GALLERY, min_margin=0.15, numbers=numbers)
    assert out["A1"]["name"] == "P"
    assert out["A2"]["name"] is None and out["A2"]["options"] == ["P", "Q"]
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
