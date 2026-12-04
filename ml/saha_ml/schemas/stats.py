"""stats.json: per-player and per-team numbers for one match.

Null always means "not measured or not reliable for this match", never zero and never a guess.
"""

from typing import Literal

from pydantic import Field, model_validator

from .common import (
    ContractModel,
    Count,
    MatchId,
    NonNegative,
    ParticipantRef,
    Percent,
    PlayerId,
    SchemaVersion,
    Team,
)


class CountStats(ContractModel):
    """Raw counts for the match. Duels give dribbles (carrier side) and tackles (defender side)."""

    touches: Count | None
    passes: Count | None
    """Pass attempts, all outcomes."""
    passes_completed: Count | None
    shots: Count | None
    shots_on_target: Count | None
    """Shots with outcome goal or saved."""
    goals: Count | None
    dribbles: Count | None
    """Duels as the ball carrier."""
    dribbles_won: Count | None
    tackles: Count | None
    """Duels as the defender."""
    tackles_won: Count | None
    dribbled_past: Count | None
    """Duels as the defender that the carrier won."""
    saves: Count | None


class RateStats(ContractModel):
    """The same stats per 44 observed minutes (one full match). Null below the minimum observed time."""

    touches: NonNegative | None
    passes: NonNegative | None
    passes_completed: NonNegative | None
    shots: NonNegative | None
    shots_on_target: NonNegative | None
    goals: NonNegative | None
    dribbles: NonNegative | None
    dribbles_won: NonNegative | None
    tackles: NonNegative | None
    tackles_won: NonNegative | None
    dribbled_past: NonNegative | None
    saves: NonNegative | None


class DistanceStats(ContractModel):
    """Running from one ball-following camera: a lower bound, plus an estimate only when visibility allows."""

    scale: Literal["measured", "estimated"]
    """`estimated` while the pitch dimensions are not measured: every meter here scales with them."""
    visibility_pct: Percent | None
    """Share of this player's time on the pitch that they were in view."""
    visible_m: NonNegative | None
    """Distance covered while in view."""
    minimum_m: NonNegative | None
    """visible_m plus straight lines across the gaps: they ran at least this far."""
    estimated_m: NonNegative | None
    """Observed pace x time on the pitch; null when visibility is below the threshold."""
    sprints: Count | None
    top_speed_mps: NonNegative | None


class PlayerStats(ContractModel):
    ref: ParticipantRef
    team: Team
    player_id: PlayerId | None
    observed_min: NonNegative
    """Minutes on the pitch while the footage was good: the basis for per-44 rates."""
    counts: CountStats
    per44: RateStats
    distance: DistanceStats


class TeamStats(ContractModel):
    team: Team
    goals: Count
    possession_pct: Percent | None
    """Share of in-play time with the ball, over good footage only."""
    counts: CountStats
    """Team totals, including events whose player could not be identified."""


class StatsSettings(ContractModel):
    """Thresholds the numbers were computed with, so the site can explain them."""

    rate_basis_min: float = Field(gt=0)
    """Rates are per this many observed minutes (44 = one full match)."""
    rate_min_observed_min: NonNegative
    """Below this many observed minutes, per-44 rates are null."""
    distance_estimate_min_visibility_pct: Percent
    sprint_speed_mps: float = Field(gt=0)
    sprint_min_duration_s: float = Field(gt=0)


class StatsDoc(ContractModel):
    """stats.json: one per processed match."""

    schema_version: SchemaVersion = "0.1.0"
    match_id: MatchId
    settings: StatsSettings
    players: list[PlayerStats]
    teams: list[TeamStats]

    @model_validator(mode="after")
    def _consistent(self) -> "StatsDoc":
        refs = [p.ref for p in self.players]
        if len(set(refs)) != len(refs):
            raise ValueError("player refs must be unique")
        if sorted(t.team.value for t in self.teams) != sorted(t.value for t in Team):
            raise ValueError("teams must hold exactly one entry per side")
        return self
