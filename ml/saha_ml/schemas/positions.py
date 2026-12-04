"""positions.json: downsampled positions for heatmaps and the minimap replay.

Same frame as events (we attack toward +x in every period). Values are null while the
player or ball was not in view; a track only spans the samples its player was on the pitch.
"""

from typing import Literal

from pydantic import Field, model_validator

from .common import ContractModel, MatchId, ParticipantRef, PeriodNumber, SchemaVersion, Seconds


class PositionTrack(ContractModel):
    """One participant (or the ball) over a run of consecutive samples."""

    ref: ParticipantRef | Literal["ball"]
    start: int = Field(ge=0)
    """Index of the first sample: sample i is at t0 + i / fps."""
    x: list[float | None]
    y: list[float | None]

    @model_validator(mode="after")
    def _paired(self) -> "PositionTrack":
        if len(self.x) != len(self.y) or not self.x:
            raise ValueError("x and y must be non-empty and the same length")
        if any((a is None) != (b is None) for a, b in zip(self.x, self.y, strict=True)):
            raise ValueError("x and y must be null at the same samples")
        return self


class PeriodPositions(ContractModel):
    period: PeriodNumber
    t0: Seconds
    """Period time of sample 0."""
    n_samples: int = Field(ge=1)
    tracks: list[PositionTrack]

    @model_validator(mode="after")
    def _within(self) -> "PeriodPositions":
        for track in self.tracks:
            if track.start + len(track.x) > self.n_samples:
                raise ValueError(f"track {track.ref} runs past n_samples")
        return self


class PositionsDoc(ContractModel):
    """positions.json: one per processed match."""

    schema_version: SchemaVersion = "0.1.0"
    match_id: MatchId
    fps: float = Field(gt=0, le=30)
    periods: list[PeriodPositions]
