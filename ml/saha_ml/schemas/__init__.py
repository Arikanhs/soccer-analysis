"""The data contract (docs/data-contract.md). Source of truth for packages/contract.

Published files: roster.json, and per match match.json, events.json, stats.json,
positions.json. Change a model, then run `make contract` and `make fixtures`.
"""

from .common import (
    SCHEMA_VERSION,
    ContractModel,
    Source,
    Team,
    other_team,
)
from .events import (
    ON_TARGET,
    OUTCOMES,
    SUBTYPES,
    EventsDoc,
    EventSubtype,
    EventType,
    MatchEvent,
    Outcome,
)
from .match import (
    AttackDirection,
    Coverage,
    CoverageSegment,
    MatchDoc,
    Opponent,
    Participant,
    PenaltyArea,
    Period,
    PipelineInfo,
    PitchGeometry,
    Role,
    Score,
    SegmentStatus,
    SourceVideo,
)
from .positions import PeriodPositions, PositionsDoc, PositionTrack
from .roster import PlayingPosition, RosterDoc, RosterPlayer
from .stats import (
    CountStats,
    DistanceStats,
    PlayerStats,
    RateStats,
    StatsDoc,
    StatsSettings,
    TeamStats,
)

# Published documents: file stem -> model. The order is the order of the generated files.
DOCUMENTS: dict[str, type[ContractModel]] = {
    "roster": RosterDoc,
    "match": MatchDoc,
    "events": EventsDoc,
    "stats": StatsDoc,
    "positions": PositionsDoc,
}

__all__ = [
    "DOCUMENTS",
    "ON_TARGET",
    "OUTCOMES",
    "SCHEMA_VERSION",
    "SUBTYPES",
    "AttackDirection",
    "ContractModel",
    "CountStats",
    "Coverage",
    "CoverageSegment",
    "DistanceStats",
    "EventSubtype",
    "EventType",
    "EventsDoc",
    "MatchDoc",
    "MatchEvent",
    "Opponent",
    "Outcome",
    "Participant",
    "PenaltyArea",
    "Period",
    "PeriodPositions",
    "PipelineInfo",
    "PitchGeometry",
    "PlayerStats",
    "PlayingPosition",
    "PositionTrack",
    "PositionsDoc",
    "RateStats",
    "Role",
    "RosterDoc",
    "RosterPlayer",
    "Score",
    "SegmentStatus",
    "Source",
    "SourceVideo",
    "StatsDoc",
    "StatsSettings",
    "Team",
    "TeamStats",
    "other_team",
]
