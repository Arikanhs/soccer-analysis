"""Load one match folder and check that its files agree with each other.

Each file is validated against its own schema on load; `check_bundle` then checks the
cross-file rules a single schema cannot express (refs exist, times line up, automatic
events only come from good footage, goals add up, at most N players per team on the pitch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .common import Source, Team, other_team
from .events import EventsDoc, EventType, Outcome
from .match import MatchDoc, SegmentStatus
from .positions import PositionsDoc
from .stats import StatsDoc


class BundleError(ValueError):
    """A file in the match folder is missing or does not match its schema."""


@dataclass
class Bundle:
    match: MatchDoc
    events: EventsDoc
    stats: StatsDoc
    positions: PositionsDoc | None


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _load[M: BaseModel](path: Path, model: type[M]) -> M:
    if not path.exists():
        raise BundleError(f"{path.name}: missing")
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise BundleError(f"{path.name}: {exc}") from exc


def load_bundle(match_dir: Path) -> Bundle:
    positions_path = match_dir / "positions.json"
    return Bundle(
        match=_load(match_dir / "match.json", MatchDoc),
        events=_load(match_dir / "events.json", EventsDoc),
        stats=_load(match_dir / "stats.json", StatsDoc),
        positions=_load(positions_path, PositionsDoc) if positions_path.exists() else None,
    )


def check_bundle(
    bundle: Bundle,
    *,
    max_players_per_team: int = 6,
    coord_tolerance_m: float = 1.0,
    time_tolerance_s: float = 0.05,
) -> Report:
    report = Report()
    match = bundle.match
    for name, doc in (
        ("events", bundle.events),
        ("stats", bundle.stats),
        ("positions", bundle.positions),
    ):
        if doc is not None and doc.match_id != match.match_id:
            report.errors.append(
                f"{name}.json is for match {doc.match_id!r}, not {match.match_id!r}"
            )
    _check_events(bundle, report, coord_tolerance_m, time_tolerance_s)
    _check_stats(bundle, report)
    if bundle.positions is not None:
        _check_positions(bundle, report, max_players_per_team)
    return report


def _check_events(bundle: Bundle, report: Report, tol_m: float, tol_s: float) -> None:
    match = bundle.match
    teams = {p.ref: p.team for p in match.participants}
    length, width = match.pitch.length_m, match.pitch.width_m
    ids = {e.id for e in bundle.events.events}
    goals = {Team.US: 0, Team.OPPONENT: 0}
    for ev in bundle.events.events:
        where = f"event {ev.id}"
        period = match.period_info(ev.period)
        if period is None:
            report.errors.append(f"{where}: period {ev.period} is not in match.json")
            continue
        if ev.t > period.duration_s + tol_s:
            report.errors.append(f"{where}: t={ev.t} is after the end of period {ev.period}")
        if abs(ev.youtube_t - (period.youtube_offset_s + ev.t)) > tol_s:
            report.errors.append(f"{where}: youtube_t does not equal youtube_offset_s + t")
        for role, ref in (
            ("player", ev.player),
            ("recipient", ev.recipient),
            ("opponent", ev.opponent),
        ):
            if ref is not None and ref not in teams:
                report.errors.append(f"{where}: {role} {ref!r} is not a participant")
        if ev.player in teams and teams[ev.player] != ev.team:
            report.errors.append(f"{where}: player {ev.player} is not on team {ev.team.value}")
        if ev.recipient in teams and teams[ev.recipient] != ev.team:
            report.errors.append(f"{where}: recipient {ev.recipient} is not a teammate")
        if ev.opponent in teams and teams[ev.opponent] == ev.team:
            report.errors.append(f"{where}: opponent {ev.opponent} is on the same team")
        for x, y in ((ev.x, ev.y), (ev.end_x, ev.end_y)):
            if (
                x is not None
                and y is not None
                and not (-tol_m <= x <= length + tol_m and -tol_m <= y <= width + tol_m)
            ):
                report.errors.append(f"{where}: point ({x}, {y}) is off the pitch")
        missing = [r for r in ev.related_event_ids if r not in ids]
        if missing:
            report.errors.append(f"{where}: related events {missing} do not exist")
        if ev.source == Source.AUTO:
            segment = match.segment_at(ev.period, ev.t)
            if segment is None or segment.status != SegmentStatus.GOOD:
                status = segment.status.value if segment else "no"
                report.errors.append(f"{where}: automatic event in {status} footage")
        if ev.type == EventType.SHOT and ev.outcome == Outcome.GOAL:
            goals[ev.team] += 1
        elif ev.type == EventType.OWN_GOAL:
            goals[other_team(ev.team)] += 1
    if (goals[Team.US], goals[Team.OPPONENT]) != (match.score.us, match.score.opponent):
        report.warnings.append(
            f"goal events ({goals[Team.US]}-{goals[Team.OPPONENT]}) do not add up to the score "
            f"({match.score.us}-{match.score.opponent}); add the missing goals via the match sheet"
        )


def _check_stats(bundle: Bundle, report: Report) -> None:
    match = bundle.match
    teams = {p.ref: p.team for p in match.participants}
    for player in bundle.stats.players:
        if player.ref not in teams:
            report.errors.append(f"stats: {player.ref} is not a participant")
        elif teams[player.ref] != player.team:
            report.errors.append(f"stats: {player.ref} has the wrong team")
    score = {Team.US: match.score.us, Team.OPPONENT: match.score.opponent}
    for team in bundle.stats.teams:
        if team.goals != score[team.team]:
            report.errors.append(
                f"stats: {team.team.value} goals {team.goals} != score {score[team.team]}"
            )


def _check_positions(bundle: Bundle, report: Report, max_per_team: int) -> None:
    match = bundle.match
    teams = {p.ref: p.team for p in match.participants}
    assert bundle.positions is not None
    for period in bundle.positions.periods:
        if match.period_info(period.period) is None:
            report.errors.append(f"positions: period {period.period} is not in match.json")
            continue
        on_pitch = {Team.US: [0] * period.n_samples, Team.OPPONENT: [0] * period.n_samples}
        for track in period.tracks:
            if track.ref == "ball":
                continue
            if track.ref not in teams:
                report.errors.append(f"positions: {track.ref} is not a participant")
                continue
            counts = on_pitch[teams[track.ref]]
            for i in range(track.start, track.start + len(track.x)):
                counts[i] += 1
        for team, counts in on_pitch.items():
            busiest = max(counts, default=0)
            if busiest > max_per_team:
                report.errors.append(
                    f"positions: period {period.period} has {busiest} {team.value} players on the pitch"
                )
