"""Single-document rules of the contract."""

from __future__ import annotations

from typing import Any, get_args

import pytest
from pydantic import ValidationError

from saha_ml.schemas import (
    SCHEMA_VERSION,
    CountStats,
    EventsDoc,
    MatchDoc,
    MatchEvent,
    Participant,
    PositionTrack,
    RateStats,
    RosterDoc,
)
from saha_ml.schemas.common import SchemaVersion


def _event(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "e00001",
        "type": "pass",
        "subtype": "open_play",
        "outcome": "complete",
        "period": 1,
        "t": 10.0,
        "t_end": 11.2,
        "youtube_t": 25.0,
        "frame": 750,
        "team": "us",
        "player": "us:pl03",
        "recipient": "us:pl06",
        "opponent": None,
        "x": 12.0,
        "y": 8.0,
        "end_x": 20.0,
        "end_y": 10.0,
        "via_wall": False,
        "xg": None,
        "related_event_ids": [],
        "confidence": 0.8,
        "source": "auto",
        "verified": False,
    }
    return base | changes


def test_schema_version_literal_matches_constant() -> None:
    assert get_args(SchemaVersion) == (SCHEMA_VERSION,)


def test_rate_stats_mirror_count_stats() -> None:
    assert list(RateStats.model_fields) == list(CountStats.model_fields)


def test_valid_event() -> None:
    MatchEvent.model_validate(_event())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"outcome": None}, "needs an outcome"),
        ({"type": "touch", "subtype": None, "recipient": None}, "have no outcome"),
        ({"subtype": "yellow"}, "needs a subtype"),
        ({"xg": 0.2}, "xg is only for shots"),
        ({"type": "duel", "subtype": "ground", "outcome": "attacker_won"}, "recipient is only"),
        ({"opponent": "opp:4"}, "opponent is only"),
        ({"t_end": 9.0}, "t_end is before t"),
        ({"end_y": None}, "both set or both null"),
        ({"source": "human"}, "verified by definition"),
        ({"player": "Ahmet"}, "pattern"),
        ({"extra_field": 1}, "Extra inputs"),
        ({"x": float("nan")}, "finite"),
    ],
)
def test_invalid_events(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        MatchEvent.model_validate(_event(**changes))


def test_events_must_be_ordered_and_unique() -> None:
    first, second = _event(id="e1", t=5.0), _event(id="e2", t=4.0)
    with pytest.raises(ValidationError, match="ordered"):
        EventsDoc.model_validate({"match_id": "m-001", "events": [first, second]})
    with pytest.raises(ValidationError, match="unique"):
        EventsDoc.model_validate({"match_id": "m-001", "events": [first, _event(id="e1", t=6.0)]})


def test_participant_ref_must_match_team() -> None:
    with pytest.raises(ValidationError, match="must start with"):
        Participant(ref="us:7", team="opponent", player_id=None, shirt_number=7, role="outfield")
    with pytest.raises(ValidationError, match="no roster player_id"):
        Participant(ref="opp:7", team="opponent", player_id="pl07", shirt_number=7, role="outfield")


def test_position_track_nulls_must_pair() -> None:
    with pytest.raises(ValidationError, match="same samples"):
        PositionTrack(ref="ball", start=0, x=[1.0, None], y=[1.0, 2.0])


def test_coverage_must_cover_each_period(fixture_bundle) -> None:
    data = fixture_bundle.match.model_dump(mode="json")
    data["coverage"]["segments"].pop(1)  # leaves a gap
    with pytest.raises(ValidationError, match="gap or overlap"):
        MatchDoc.model_validate(data)


def test_roster_rejects_duplicate_active_shirts(fixture_bundle) -> None:
    data = fixture_bundle.roster.model_dump(mode="json")
    data["players"][1]["shirt_number"] = data["players"][0]["shirt_number"]
    with pytest.raises(ValidationError, match="shirt numbers"):
        RosterDoc.model_validate(data)
