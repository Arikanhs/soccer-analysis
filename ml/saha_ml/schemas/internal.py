"""Row schemas of the pipeline's internal Parquet files. These are never published.

Times here are video time: seconds since the start of the processed source video. The
mapping to match time (period + t) is known only after kickoffs are found.
"""

from enum import StrEnum

from pydantic import Field

from .common import ContractModel, ParticipantRef, Probability, Seconds, ShirtNumber, Team
from .match import SegmentStatus


class DetectionRole(StrEnum):
    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    OTHER = "other"


class QualityRow(ContractModel):
    """quality.parquet: one row per footage segment."""

    t_start: Seconds
    t_end: Seconds
    status: SegmentStatus
    confidence: Probability


class TrackRow(ContractModel):
    """tracks.parquet: one row per detection per frame."""

    frame: int = Field(ge=0)
    t: Seconds
    track_id: int = Field(ge=0)
    team: Team | None
    role: DetectionRole
    player_ref: ParticipantRef | None
    shirt_number: ShirtNumber | None
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    pitch_x: float | None
    pitch_y: float | None
    conf: Probability
    id_conf: Probability | None


class BallRow(ContractModel):
    """ball.parquet: one row per frame."""

    frame: int = Field(ge=0)
    t: Seconds
    img_x: float | None
    img_y: float | None
    pitch_x: float | None
    pitch_y: float | None
    conf: Probability | None
    interpolated: bool
    """Filled in across a short gap (up to the configured limit)."""
    in_gap: bool
    """Inside a gap too long to interpolate: position unknown."""
