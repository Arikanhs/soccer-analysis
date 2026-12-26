"""`group.apart`: pieces that clearly look like two different named players are never one group."""

from __future__ import annotations

import numpy as np

from saha_ml.identity.config import load_identity_config
from saha_ml.identity.gallery import apart_pairs, clear_players
from saha_ml.identity.group import group_team


def _unit(v: list[float]) -> np.ndarray:
    a = np.asarray(v, float)
    return a / np.linalg.norm(a)


def _gallery() -> dict:
    return {
        "players": ["Player A", "Player B"],
        "owners": ["Player A", "Player A", "Player B"],
        "centroids": np.stack([_unit([1, 0, 0]), _unit([1, 0.1, 0]), _unit([0, 1, 0])]),
    }


def test_clear_players_only_where_one_player_stands_out():
    looks = np.stack([
        _unit([1, 0.05, 0]),  # clearly A
        _unit([0.05, 1, 0]),  # clearly B
        _unit([1, 1, 0]),  # halfway: alike both
        _unit([0, 0, 1]),  # like no one
    ])  # fmt: skip
    assert clear_players(looks, _gallery(), 0.9, 0.05) == ["Player A", "Player B", None, None]
    assert clear_players(looks[:0], _gallery(), 0.9, 0.05) == []
    empty = {"players": [], "owners": [], "centroids": np.zeros((0, 3))}
    assert clear_players(looks, empty, 0.9, 0.05) == [None] * 4


def test_apart_pairs_only_between_two_known_players():
    got = apart_pairs(["Player A", "Player B", None, "Player A"])
    assert got[0, 1] and got[1, 0] and got[1, 3]
    assert not got[0, 3]  # the same player
    assert not got[2].any() and not got[:, 2].any()  # unclear: no constraint
    assert not got.diagonal().any()


def test_two_alike_pieces_of_two_named_players_stay_apart():
    cfg = load_identity_config().group
    # pieces 0 and 1 look alike (0.95); pieces 2 and 3 were seen together (the bar's evidence)
    emb = np.stack([_unit([1, 0.3, 0]), _unit([1, 0, 0.3]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    size = np.ones(4)
    seen = np.zeros((4, 4), bool)
    seen[2, 3] = seen[3, 2] = True
    neg = np.argwhere(np.triu(seen, 1))
    merged, bar = group_team(emb, size, seen, neg, cfg)
    assert merged[0] == merged[1]  # by look alone: one person
    cannot = seen | apart_pairs(["Player A", "Player B", None, None])
    label, bar2 = group_team(emb, size, cannot, neg, cfg)
    assert label[0] != label[1]  # each clearly a different player: kept apart
    assert bar2 == bar  # the bar still comes from the pieces seen together only
