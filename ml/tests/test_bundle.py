"""Cross-file rules (saha contract validate)."""

from __future__ import annotations

from dataclasses import replace

from saha_ml.fixtures import FixtureBundle
from saha_ml.schemas import EventsDoc, SegmentStatus, Source
from saha_ml.schemas.bundle import Bundle, check_bundle, load_bundle


def _bundle(fx: FixtureBundle) -> Bundle:
    return Bundle(match=fx.match, events=fx.events, stats=fx.stats, positions=fx.positions)


def _with_event_changes(fx: FixtureBundle, index: int, **changes) -> Bundle:
    events = list(fx.events.events)
    events[index] = events[index].model_copy(update=changes)
    return replace(_bundle(fx), events=EventsDoc(match_id=fx.events.match_id, events=events))


def test_committed_fixture_passes(fixture_dir) -> None:
    report = check_bundle(load_bundle(fixture_dir))
    assert report.errors == []
    assert report.warnings == []


def test_unknown_participant_is_reported(fixture_bundle) -> None:
    report = check_bundle(_with_event_changes(fixture_bundle, 0, player="us:nobody"))
    assert any("not a participant" in e for e in report.errors)


def test_youtube_time_must_follow_period_offset(fixture_bundle) -> None:
    event = fixture_bundle.events.events[0]
    report = check_bundle(_with_event_changes(fixture_bundle, 0, youtube_t=event.youtube_t + 5))
    assert any("youtube_t" in e for e in report.errors)


def test_automatic_event_in_bad_footage_is_an_error(fixture_bundle) -> None:
    bad = next(s for s in fixture_bundle.match.coverage.segments if s.status != SegmentStatus.GOOD)
    events = fixture_bundle.events.events
    index = max(i for i, e in enumerate(events) if e.period == bad.period and e.t < bad.t_start)
    middle = (bad.t_start + bad.t_end) / 2
    if index + 1 < len(events) and events[index + 1].period == bad.period:
        middle = min(middle, events[index + 1].t)  # keep events in time order
    offset = fixture_bundle.match.periods[bad.period - 1].youtube_offset_s
    bundle = _with_event_changes(
        fixture_bundle, index, t=middle, t_end=None, youtube_t=offset + middle, source=Source.AUTO
    )
    assert any("automatic event in" in e for e in check_bundle(bundle).errors)


def test_off_pitch_point_is_reported(fixture_bundle) -> None:
    index = next(i for i, e in enumerate(fixture_bundle.events.events) if e.x is not None)
    report = check_bundle(_with_event_changes(fixture_bundle, index, x=-5.0))
    assert any("off the pitch" in e for e in report.errors)


def test_too_many_players_on_the_pitch(fixture_bundle) -> None:
    report = check_bundle(_bundle(fixture_bundle), max_players_per_team=5)
    assert any("players on the pitch" in e for e in report.errors)
