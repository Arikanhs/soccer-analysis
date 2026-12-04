"""How counts derive from events, especially the duel engine's two sides."""

from __future__ import annotations

from typing import Any

from saha_ml.schemas import MatchEvent, Team
from saha_ml.stats.counts import count_events


def _ev(n: int, type_: str, **fields: Any) -> MatchEvent:
    base: dict[str, Any] = {
        "id": f"e{n}",
        "type": type_,
        "subtype": None,
        "outcome": None,
        "period": 1,
        "t": float(n),
        "t_end": None,
        "youtube_t": float(n),
        "frame": None,
        "team": "us",
        "player": "us:a",
        "recipient": None,
        "opponent": None,
        "x": None,
        "y": None,
        "end_x": None,
        "end_y": None,
        "via_wall": False,
        "xg": None,
        "related_event_ids": [],
        "confidence": 0.9,
        "source": "auto",
        "verified": False,
    }
    return MatchEvent.model_validate(base | fields)


def _duel(n: int, outcome: str) -> MatchEvent:
    return _ev(n, "duel", subtype="ground", outcome=outcome, opponent="opp:4")


def test_a_duel_counts_for_both_sides() -> None:
    players, teams = count_events(
        [
            _duel(1, "attacker_won"),
            _duel(2, "defender_won"),
            _duel(3, "contested"),
            _duel(4, "foul"),
        ]
    )
    carrier, defender = players["us:a"], players["opp:4"]
    assert (carrier["dribbles"], carrier["dribbles_won"]) == (4, 1)
    assert (defender["tackles"], defender["tackles_won"], defender["dribbled_past"]) == (4, 1, 1)
    assert teams[Team.US]["dribbles"] == 4
    assert teams[Team.OPPONENT]["tackles"] == 4


def test_passes_and_shots() -> None:
    players, _ = count_events(
        [
            # A kick-in pass counts as a pass.
            _ev(1, "pass", subtype="kick_in", outcome="complete"),
            _ev(2, "pass", subtype="open_play", outcome="intercepted"),
            _ev(3, "pass", subtype="open_play", outcome="out"),
            _ev(4, "shot", subtype="open_play", outcome="goal"),
            _ev(5, "shot", subtype="open_play", outcome="saved"),
            _ev(6, "shot", subtype="open_play", outcome="woodwork"),
        ]
    )
    a = players["us:a"]
    assert (a["passes"], a["passes_completed"]) == (3, 1)
    assert (a["shots"], a["shots_on_target"], a["goals"]) == (3, 2, 1)


def test_unidentified_player_counts_for_the_team_only() -> None:
    players, teams = count_events([_ev(1, "touch", player=None)])
    assert players == {}
    assert teams[Team.US]["touches"] == 1
