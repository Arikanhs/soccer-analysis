"""The synthetic fixture looks like a real 6v6 match and never pretends to be one."""

from __future__ import annotations

import pytest

from saha_ml.config import load_rules
from saha_ml.fixtures.generator import YOUTUBE_ID
from saha_ml.schemas import EventType, Outcome, SegmentStatus, Source, Team
from saha_ml.stats.counts import count_events


def test_marked_synthetic_with_a_real_video(fixture_bundle) -> None:
    match = fixture_bundle.match
    assert match.synthetic is True
    assert {p.youtube_id for p in match.periods} == {YOUTUBE_ID}
    assert [p.duration_s for p in match.periods] == [22 * 60.0, 22 * 60.0]
    assert match.pitch.measured is False


def test_six_a_side_with_rolling_subs(fixture_bundle) -> None:
    rules = load_rules()
    per_team = {Team.US: 0, Team.OPPONENT: 0}
    for p in fixture_bundle.match.participants:
        per_team[p.team] += 1
    assert per_team[Team.US] > rules.players_per_team  # subs were used
    for period in fixture_bundle.positions.periods:
        for team in Team:
            on = [0] * period.n_samples
            for track in period.tracks:
                if track.ref.startswith("us:" if team == Team.US else "opp:"):
                    for i in range(track.start, track.start + len(track.x)):
                        on[i] += 1
            assert max(on) == rules.players_per_team


def test_priority_stat_events_are_present(fixture_bundle) -> None:
    types = {e.type for e in fixture_bundle.events.events}
    assert {EventType.TOUCH, EventType.PASS, EventType.SHOT, EventType.DUEL} <= types
    outcomes = {e.outcome for e in fixture_bundle.events.events if e.type == EventType.DUEL}
    assert {Outcome.ATTACKER_WON, Outcome.DEFENDER_WON} <= outcomes


def test_lost_footage_is_honest(fixture_bundle) -> None:
    match = fixture_bundle.match
    assert 0 < match.coverage.coverage_pct < 100
    human_goals = [
        e
        for e in fixture_bundle.events.events
        if e.source == Source.HUMAN and e.type == EventType.SHOT
    ]
    assert human_goals, "seed should include a goal the camera missed"
    for goal in human_goals:
        segment = match.segment_at(goal.period, goal.t)
        assert segment is not None and segment.status != SegmentStatus.GOOD
        assert goal.x is None and goal.xg is None  # no invented location


def test_stats_agree_with_events_and_score(fixture_bundle) -> None:
    players, teams = count_events(fixture_bundle.events.events)
    for p in fixture_bundle.stats.players:
        assert p.counts.model_dump() == players.get(p.ref, p.counts.model_dump())
    by_team = {t.team: t for t in fixture_bundle.stats.teams}
    assert by_team[Team.US].goals == fixture_bundle.match.score.us
    assert by_team[Team.OPPONENT].goals == fixture_bundle.match.score.opponent
    for team, counts in teams.items():
        assert by_team[team].counts.model_dump() == counts
    pcts = [t.possession_pct for t in fixture_bundle.stats.teams]
    assert sum(pcts) == pytest.approx(100.0)


def test_rates_and_distance_respect_their_thresholds(fixture_bundle) -> None:
    settings = fixture_bundle.stats.settings
    for p in fixture_bundle.stats.players:
        if p.observed_min < settings.rate_min_observed_min:
            assert all(v is None for v in p.per44.model_dump().values())
        d = p.distance
        assert d.scale == "estimated"  # the pitch is not measured yet
        if d.estimated_m is not None:
            assert d.visibility_pct >= settings.distance_estimate_min_visibility_pct
            assert d.estimated_m >= d.minimum_m >= d.visible_m
    assert any(p.per44.passes is None for p in fixture_bundle.stats.players)
    assert any(p.distance.estimated_m is None for p in fixture_bundle.stats.players)
