"""YAML configs validated by Pydantic: pitch geometry and match rules.

Thresholds and dimensions live in ml/configs/*.yaml, never in code.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from saha_ml.paths import config_dir
from saha_ml.schemas.match import PenaltyArea, PitchGeometry


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provenance(StrEnum):
    """Where a dimension comes from. Only `measured` values make a pitch `measured: true`."""

    MEASURED = "measured"
    REPORTED = "reported"  # a figure from the venue, passed on by the captain
    PACED = "paced"  # walked heel to toe by the captain: counts x shoe length, a few % off
    PHOTO_ESTIMATE = "photo_estimate"
    PLACEHOLDER = "placeholder"


class Dimension(ConfigModel):
    value: float = Field(ge=0)
    source: Provenance
    range: tuple[float, float] | None = None
    """Plausible range for an estimate."""
    note: str | None = None

    @model_validator(mode="after")
    def _within_range(self) -> Dimension:
        if self.range is not None and not self.range[0] <= self.value <= self.range[1]:
            raise ValueError(f"value {self.value} is outside its plausible range {self.range}")
        return self


class PitchDimensions(ConfigModel):
    length_m: Dimension
    width_m: Dimension
    goal_width_m: Dimension
    goal_height_m: Dimension
    center_circle_radius_m: Dimension
    corner_radius_m: Dimension
    penalty_area_depth_m: Dimension | None = None
    penalty_area_width_m: Dimension | None = None
    full_width_line_offset_m: Dimension | None = None
    boundary_inset_m: Dimension | None = None

    def present(self) -> dict[str, Dimension]:
        return {name: dim for name, dim in self if dim is not None}


class Boundary(ConfigModel):
    kind: str
    net_above: bool
    notes: str | None = None


class Keypoint(ConfigModel):
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    x: str | float
    """Arithmetic on dimension names, e.g. `length_m / 2 - center_circle_radius_m`."""
    y: str | float


class PitchConfig(ConfigModel):
    config_id: str
    venue_id: str
    description: str
    measured: bool
    origin: str
    boundary: Boundary
    dimensions: PitchDimensions
    keypoints: list[Keypoint]

    @model_validator(mode="after")
    def _consistent(self) -> PitchConfig:
        all_measured = all(
            dim.source == Provenance.MEASURED for dim in self.dimensions.present().values()
        )
        if self.measured != all_measured:
            raise ValueError("`measured` must be true exactly when every dimension is measured")
        names = [kp.name for kp in self.keypoints]
        if len(set(names)) != len(names):
            raise ValueError("keypoint names must be unique")
        self.keypoint_coords()  # raises on a bad expression or a point off the pitch
        return self

    @property
    def length_m(self) -> float:
        return self.dimensions.length_m.value

    @property
    def width_m(self) -> float:
        return self.dimensions.width_m.value

    def keypoint_coords(self) -> dict[str, tuple[float, float]]:
        """Pitch coordinates (meters) of every keypoint."""
        names = {name: dim.value for name, dim in self.dimensions.present().items()}
        coords: dict[str, tuple[float, float]] = {}
        for kp in self.keypoints:
            x, y = eval_expr(kp.x, names), eval_expr(kp.y, names)
            if not (0 <= x <= self.length_m and 0 <= y <= self.width_m):
                raise ValueError(f"keypoint {kp.name} at ({x:.2f}, {y:.2f}) is off the pitch")
            coords[kp.name] = (x, y)
        return coords

    def geometry(self) -> PitchGeometry:
        """The published subset (match.json `pitch`), which the website draws."""
        d = self.dimensions
        penalty = None
        if d.penalty_area_depth_m is not None and d.penalty_area_width_m is not None:
            penalty = PenaltyArea(
                depth_m=d.penalty_area_depth_m.value, width_m=d.penalty_area_width_m.value
            )
        return PitchGeometry(
            config_id=self.config_id,
            measured=self.measured,
            length_m=d.length_m.value,
            width_m=d.width_m.value,
            goal_width_m=d.goal_width_m.value,
            goal_height_m=d.goal_height_m.value,
            center_circle_radius_m=d.center_circle_radius_m.value,
            corner_radius_m=d.corner_radius_m.value,
            penalty_area=penalty,
            full_width_line_offset_m=(
                d.full_width_line_offset_m.value if d.full_width_line_offset_m else None
            ),
            boundary_inset_m=d.boundary_inset_m.value if d.boundary_inset_m else None,
        )


class Restarts(ConfigModel):
    kick_in: bool
    throw_in: bool
    corner: bool | None


class RulesConfig(ConfigModel):
    """Match rules. `null` = unknown: ask before the phase that needs it."""

    config_id: str
    players_per_team: int = Field(ge=1)
    extra_player_behind_by: int | None = Field(ge=1)  # goals behind; None: no extra player
    blue_card_min: float | None = Field(gt=0)  # None: no blue cards
    goalkeepers_per_team: int = Field(ge=0)
    periods: int = Field(ge=1)
    period_length_min: float = Field(gt=0)
    restarts: Restarts
    offside: bool | None
    ball_off_wall_in_play: bool | None
    rolling_substitutions: bool | None
    knockout_extra_time: bool | None
    penalty_shootout: bool | None

    @property
    def max_players_on_pitch(self) -> int:
        """Per team: the usual number, plus the extra player of a team far enough behind."""
        return self.players_per_team + (self.extra_player_behind_by is not None)

    @property
    def rate_basis_min(self) -> float:
        """Rate stats are per one full match: periods x period length (44 min)."""
        return self.periods * self.period_length_min


_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def eval_expr(expr: str | float, names: dict[str, float]) -> float:
    """Evaluate config arithmetic: numbers, known names, + - * /, parentheses. Nothing else."""
    if isinstance(expr, int | float):
        return float(expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ValueError(f"cannot parse expression {expr!r}") from None

    def ev(node: ast.AST) -> float:
        match node:
            case ast.Expression(body=body):
                return ev(body)
            case ast.Constant(value=value) if isinstance(value, int | float) and not isinstance(
                value, bool
            ):
                return float(value)
            case ast.Name(id=name):
                if name not in names:
                    known = ", ".join(sorted(names))
                    raise ValueError(f"unknown name {name!r} in {expr!r} (known: {known})")
                return names[name]
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
                return _BINARY[type(op)](ev(left), ev(right))
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
                return _UNARY[type(op)](ev(operand))
        raise ValueError(f"unsupported syntax in {expr!r}")

    return ev(tree)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_pitch(venue_id: str = "home_arena") -> PitchConfig:
    return PitchConfig.model_validate(load_yaml(config_dir() / "pitch" / f"{venue_id}.yaml"))


def load_rules(name: str = "halisaha_6v6") -> RulesConfig:
    return RulesConfig.model_validate(load_yaml(config_dir() / "rules" / f"{name}.yaml"))


def load_config[M: BaseModel](name: str, model: type[M]) -> M:
    """A stage config, ml/configs/<name>.yaml (ingest, quality, sampler, ...)."""
    return model.model_validate(load_yaml(config_dir() / f"{name}.yaml"))
