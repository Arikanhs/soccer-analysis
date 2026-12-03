"""match.json: what was played, where to watch it, and how much footage was usable."""

import datetime as dt
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from .common import (
    ContractModel,
    Count,
    MatchId,
    Meters,
    ParticipantRef,
    Percent,
    PeriodNumber,
    PlayerId,
    PositiveMeters,
    Probability,
    SchemaVersion,
    Seconds,
    ShirtNumber,
    Team,
    YouTubeId,
)

_TIME_TOLERANCE_S = 0.05


class AttackDirection(StrEnum):
    """Direction our team attacks in the venue's raw pitch coordinates."""

    POSITIVE_X = "+x"
    NEGATIVE_X = "-x"


class SegmentStatus(StrEnum):
    """Footage quality of a stretch of the match. Only `good` footage produces automatic events."""

    GOOD = "good"
    BALL_LOST = "ball_lost"
    OFF_PITCH = "off_pitch"
    BLURRY = "blurry"
    REPLAY_OR_CUT = "replay_or_cut"


class Role(StrEnum):
    """A participant's main role in this match."""

    OUTFIELD = "outfield"
    GOALKEEPER = "goalkeeper"


class Opponent(ContractModel):
    name: str = Field(min_length=1, max_length=80)
    """Opponent team name as shown on the site."""


class Score(ContractModel):
    us: Count
    opponent: Count
    verified: bool
    """True once confirmed in the post-match match sheet."""


class Period(ContractModel):
    """One half (or extra-time period) and where it is on YouTube."""

    period: PeriodNumber
    duration_s: float = Field(gt=0)
    """Played length from kickoff to the end of the period."""
    our_direction: AttackDirection
    """Which way we attack in raw pitch coordinates (captures the halftime side switch)."""
    youtube_id: YouTubeId
    youtube_offset_s: Seconds
    """YouTube time at this period's kickoff, so youtube_t = youtube_offset_s + t."""


class SourceVideo(ContractModel):
    """The video file the pipeline processed."""

    origin: Literal["youtube", "camera_original"]
    """Original camera files are sharper than YouTube's compression and preferred when they exist."""
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class PenaltyArea(ContractModel):
    depth_m: PositiveMeters
    """Distance from the goal line into the pitch."""
    width_m: PositiveMeters


class PitchGeometry(ContractModel):
    """Pitch the website draws (<Pitch>), copied from the pipeline's pitch config."""

    config_id: str
    measured: bool
    """False while dimensions are estimates: meter-based stats are then labeled 'estimated scale'."""
    length_m: PositiveMeters
    width_m: PositiveMeters
    goal_width_m: PositiveMeters
    goal_height_m: PositiveMeters
    center_circle_radius_m: Meters
    corner_radius_m: Meters
    """0 for square corners."""
    penalty_area: PenaltyArea | None
    """Null if the pitch has no marked penalty area."""
    full_width_line_offset_m: PositiveMeters | None
    """Distance from each goal line to the full-width line in that half."""
    boundary_inset_m: Meters | None
    """Distance of the yellow line from the boards."""


class Participant(ContractModel):
    """Someone who played in this match. Events and stats point at participants by `ref`."""

    ref: ParticipantRef
    """`us:<player_id>` for our players; `opp:<shirt number>` (or `opp:u<n>` if unreadable) for opponents."""
    team: Team
    player_id: PlayerId | None
    """Roster id for our identified players; null for opponents."""
    shirt_number: ShirtNumber | None
    role: Role

    @model_validator(mode="after")
    def _ref_matches_team(self) -> "Participant":
        prefix = "us:" if self.team == Team.US else "opp:"
        if not self.ref.startswith(prefix):
            raise ValueError(
                f"ref {self.ref!r} must start with {prefix!r} for team {self.team.value}"
            )
        if self.team == Team.OPPONENT and self.player_id is not None:
            raise ValueError("opponents have no roster player_id")
        return self


class CoverageSegment(ContractModel):
    """A stretch of one period with a single footage status."""

    period: PeriodNumber
    t_start: Seconds
    t_end: Seconds
    status: SegmentStatus
    confidence: Probability

    @model_validator(mode="after")
    def _ordered(self) -> "CoverageSegment":
        if self.t_end <= self.t_start:
            raise ValueError(f"segment ends ({self.t_end}) before it starts ({self.t_start})")
        return self


class Coverage(ContractModel):
    """How much of the match the camera actually captured. Rate stats use observed time only."""

    coverage_pct: Percent
    """Share of played time with status `good`."""
    segments: list[CoverageSegment]
    """Back-to-back segments covering every period from kickoff to its end."""


class PipelineInfo(ContractModel):
    """What produced these files, for traceability."""

    name: str
    version: str
    git_commit: str | None
    processed_at: AwareDatetime


class MatchDoc(ContractModel):
    """match.json: one per processed match."""

    schema_version: SchemaVersion = "0.1.0"
    match_id: MatchId
    synthetic: bool
    """True for fixtures and demo data: never mix into real stats."""
    date: dt.date
    """Local date of the match."""
    competition: str | None
    venue_id: str
    opponent: Opponent
    score: Score
    periods: list[Period] = Field(min_length=1)
    source_video: SourceVideo
    pitch: PitchGeometry
    participants: list[Participant] = Field(min_length=1)
    coverage: Coverage
    pipeline: PipelineInfo

    def period_info(self, number: int) -> Period | None:
        return next((p for p in self.periods if p.period == number), None)

    def segment_at(self, period: int, t: float) -> CoverageSegment | None:
        """The coverage segment containing time `t` of `period` (boundaries count as inside)."""
        for seg in self.coverage.segments:
            if seg.period == period and seg.t_start <= t <= seg.t_end:
                return seg
        return None

    @model_validator(mode="after")
    def _consistent(self) -> "MatchDoc":
        numbers = [p.period for p in self.periods]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"periods must be numbered 1..n in order, got {numbers}")
        refs = [p.ref for p in self.participants]
        if len(set(refs)) != len(refs):
            raise ValueError("participant refs must be unique")
        self._check_coverage()
        return self

    def _check_coverage(self) -> None:
        total = good = 0.0
        for period in self.periods:
            segs = sorted(
                (s for s in self.coverage.segments if s.period == period.period),
                key=lambda s: s.t_start,
            )
            if not segs:
                raise ValueError(f"coverage has no segments for period {period.period}")
            cursor = 0.0
            for seg in segs:
                if abs(seg.t_start - cursor) > _TIME_TOLERANCE_S:
                    raise ValueError(
                        f"coverage of period {period.period} has a gap or overlap at {cursor:.2f}s"
                    )
                cursor = seg.t_end
                if seg.status == SegmentStatus.GOOD:
                    good += seg.t_end - seg.t_start
            if abs(cursor - period.duration_s) > _TIME_TOLERANCE_S:
                raise ValueError(
                    f"coverage of period {period.period} ends at {cursor:.2f}s, "
                    f"period lasts {period.duration_s:.2f}s"
                )
            total += period.duration_s
        known = {p.period for p in self.periods}
        if any(s.period not in known for s in self.coverage.segments):
            raise ValueError("coverage has segments for a period that does not exist")
        if abs(100 * good / total - self.coverage.coverage_pct) > 0.15:
            raise ValueError(
                f"coverage_pct {self.coverage.coverage_pct} does not match the segments "
                f"({100 * good / total:.2f})"
            )
