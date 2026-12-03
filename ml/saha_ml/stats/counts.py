"""How event counts are derived from events: the executable version of docs/data-contract.md.

A duel is one event seen from two sides: the carrier gets a dribble (won if
`attacker_won`), the defender gets a tackle (won if `defender_won`) and, when the carrier
wins, a "dribbled past". Contested duels and fouls are attempts that nobody won.
"""

from __future__ import annotations

from collections.abc import Iterable

from saha_ml.schemas import ON_TARGET, CountStats, EventType, MatchEvent, Outcome, Team, other_team

COUNT_FIELDS: tuple[str, ...] = tuple(CountStats.model_fields)


def zero_counts() -> dict[str, int]:
    return dict.fromkeys(COUNT_FIELDS, 0)


def count_events(
    events: Iterable[MatchEvent],
) -> tuple[dict[str, dict[str, int]], dict[Team, dict[str, int]]]:
    """Counts per participant ref and per team. Team totals include unidentified players."""
    players: dict[str, dict[str, int]] = {}
    teams = {Team.US: zero_counts(), Team.OPPONENT: zero_counts()}

    def bump(team: Team, ref: str | None, key: str) -> None:
        teams[team][key] += 1
        if ref is not None:
            players.setdefault(ref, zero_counts())[key] += 1

    for ev in events:
        if ev.type == EventType.TOUCH:
            bump(ev.team, ev.player, "touches")
        elif ev.type == EventType.PASS:
            bump(ev.team, ev.player, "passes")
            if ev.outcome == Outcome.COMPLETE:
                bump(ev.team, ev.player, "passes_completed")
        elif ev.type == EventType.SHOT:
            bump(ev.team, ev.player, "shots")
            if ev.outcome in ON_TARGET:
                bump(ev.team, ev.player, "shots_on_target")
            if ev.outcome == Outcome.GOAL:
                bump(ev.team, ev.player, "goals")
        elif ev.type == EventType.DUEL:
            defenders = other_team(ev.team)
            bump(ev.team, ev.player, "dribbles")
            bump(defenders, ev.opponent, "tackles")
            if ev.outcome == Outcome.ATTACKER_WON:
                bump(ev.team, ev.player, "dribbles_won")
                bump(defenders, ev.opponent, "dribbled_past")
            elif ev.outcome == Outcome.DEFENDER_WON:
                bump(defenders, ev.opponent, "tackles_won")
        elif ev.type == EventType.SAVE:
            bump(ev.team, ev.player, "saves")
    return players, teams
