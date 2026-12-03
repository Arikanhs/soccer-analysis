"""Building blocks shared by every document of the data contract (docs/data-contract.md)."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SCHEMA_VERSION = "0.1.0"
SchemaVersion = Literal["0.1.0"]  # keep equal to SCHEMA_VERSION (a test checks)


class ContractModel(BaseModel):
    """Base for contract models: unknown keys rejected, numbers finite, docs from docstrings."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        use_attribute_docstrings=True,
        # Every field is always written, so TS types have no optional keys (only `| null`).
        json_schema_serialization_defaults_required=True,
    )


MatchId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")]
PlayerId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
ParticipantRef = Annotated[str, StringConstraints(pattern=r"^(us|opp):[a-z0-9][a-z0-9_-]{0,63}$")]
EventId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
YouTubeId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{11}$")]

Seconds = Annotated[float, Field(ge=0)]
Meters = Annotated[float, Field(ge=0)]
PositiveMeters = Annotated[float, Field(gt=0)]
Probability = Annotated[float, Field(ge=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]
NonNegative = Annotated[float, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
PeriodNumber = Annotated[int, Field(ge=1, le=5)]
ShirtNumber = Annotated[int, Field(ge=0, le=99)]


class Team(StrEnum):
    """Side of the match: `us` is always our team, whoever plays at home."""

    US = "us"
    OPPONENT = "opponent"


class Source(StrEnum):
    """Who produced a record. Human corrections always win and become training data."""

    AUTO = "auto"
    HUMAN = "human"


def other_team(team: Team) -> Team:
    return Team.OPPONENT if team == Team.US else Team.US
