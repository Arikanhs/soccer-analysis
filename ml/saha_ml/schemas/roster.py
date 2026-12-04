"""roster.json: our team. Real names live in the website database, never in git."""

from enum import StrEnum

from pydantic import Field, model_validator

from .common import ContractModel, PlayerId, SchemaVersion, ShirtNumber


class PlayingPosition(StrEnum):
    """Usual positions a player plays."""

    GOALKEEPER = "goalkeeper"
    DEFENDER = "defender"
    MIDFIELDER = "midfielder"
    FORWARD = "forward"


class RosterPlayer(ContractModel):
    player_id: PlayerId
    """Stable id; never reuse one for a different person."""
    display_name: str = Field(min_length=1, max_length=60)
    shirt_number: ShirtNumber | None
    positions: list[PlayingPosition]
    active: bool


class RosterDoc(ContractModel):
    schema_version: SchemaVersion = "0.1.0"
    team_name: str = Field(min_length=1, max_length=80)
    players: list[RosterPlayer]

    @model_validator(mode="after")
    def _unique(self) -> "RosterDoc":
        ids = [p.player_id for p in self.players]
        if len(set(ids)) != len(ids):
            raise ValueError("player ids must be unique")
        shirts = [p.shirt_number for p in self.players if p.active and p.shirt_number is not None]
        if len(set(shirts)) != len(shirts):
            raise ValueError("active players must have different shirt numbers")
        return self
