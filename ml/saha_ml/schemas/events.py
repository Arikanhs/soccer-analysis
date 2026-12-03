"""events.json: everything that happened on the ball, plus match-sheet entries."""

from enum import StrEnum

from pydantic import model_validator

from .common import (
    ContractModel,
    Count,
    EventId,
    MatchId,
    ParticipantRef,
    PeriodNumber,
    Probability,
    SchemaVersion,
    Seconds,
    Source,
    Team,
)


class EventType(StrEnum):
    """What happened. A restart (kick-in, goal kick, ...) is the subtype of the pass or shot that restarts play."""

    TOUCH = "touch"
    PASS = "pass"
    CARRY = "carry"
    SHOT = "shot"
    OWN_GOAL = "own_goal"
    SAVE = "save"
    DUEL = "duel"
    INTERCEPTION = "interception"
    RECOVERY = "recovery"
    BLOCK = "block"
    CLEARANCE = "clearance"
    FOUL = "foul"
    CARD = "card"


class EventSubtype(StrEnum):
    """Refines the type: how play (re)started for pass/shot/carry, ground or aerial for duels, card colour."""

    OPEN_PLAY = "open_play"
    KICK_OFF = "kick_off"
    KICK_IN = "kick_in"
    CORNER = "corner"
    GOAL_KICK = "goal_kick"
    FREE_KICK = "free_kick"
    PENALTY = "penalty"
    GROUND = "ground"
    AERIAL = "aerial"
    YELLOW = "yellow"
    RED = "red"


class Outcome(StrEnum):
    """Result of a pass (complete/intercepted/out), shot (goal/saved/off_target/blocked/woodwork) or duel."""

    COMPLETE = "complete"
    INTERCEPTED = "intercepted"
    OUT = "out"
    GOAL = "goal"
    SAVED = "saved"
    OFF_TARGET = "off_target"
    BLOCKED = "blocked"
    WOODWORK = "woodwork"
    ATTACKER_WON = "attacker_won"
    DEFENDER_WON = "defender_won"
    CONTESTED = "contested"
    FOUL = "foul"


_PLAY_SUBTYPES = frozenset(
    {
        EventSubtype.OPEN_PLAY,
        EventSubtype.KICK_OFF,
        EventSubtype.KICK_IN,
        EventSubtype.CORNER,
        EventSubtype.GOAL_KICK,
        EventSubtype.FREE_KICK,
        EventSubtype.PENALTY,
    }
)

# Types listed here require a subtype from the set; every other type has subtype null.
SUBTYPES: dict[EventType, frozenset[EventSubtype]] = {
    EventType.PASS: _PLAY_SUBTYPES,
    EventType.SHOT: _PLAY_SUBTYPES,
    EventType.CARRY: _PLAY_SUBTYPES,
    EventType.DUEL: frozenset({EventSubtype.GROUND, EventSubtype.AERIAL}),
    EventType.CARD: frozenset({EventSubtype.YELLOW, EventSubtype.RED}),
}

# Types listed here require an outcome from the set; every other type has outcome null.
OUTCOMES: dict[EventType, frozenset[Outcome]] = {
    EventType.PASS: frozenset({Outcome.COMPLETE, Outcome.INTERCEPTED, Outcome.OUT}),
    EventType.SHOT: frozenset(
        {Outcome.GOAL, Outcome.SAVED, Outcome.OFF_TARGET, Outcome.BLOCKED, Outcome.WOODWORK}
    ),
    EventType.DUEL: frozenset(
        {Outcome.ATTACKER_WON, Outcome.DEFENDER_WON, Outcome.CONTESTED, Outcome.FOUL}
    ),
}

ON_TARGET = frozenset({Outcome.GOAL, Outcome.SAVED})
_RECIPIENT_TYPES = frozenset({EventType.PASS})
_OPPONENT_TYPES = frozenset({EventType.DUEL, EventType.FOUL})


class MatchEvent(ContractModel):
    """One event. Coordinates are meters in the our-attack frame: we always attack toward +x."""

    id: EventId
    """Unique within the match."""
    type: EventType
    subtype: EventSubtype | None
    """Required for pass/shot/carry (open_play or the restart), duel (ground/aerial) and card (colour)."""
    outcome: Outcome | None
    """Required for pass, shot and duel; null for every other type."""
    period: PeriodNumber
    t: Seconds
    """Seconds since this period's kickoff."""
    t_end: Seconds | None
    """End of the action (pass arrival, end of a carry or duel), when it has a duration."""
    youtube_t: Seconds
    """Seconds into the period's YouTube video: period.youtube_offset_s + t."""
    frame: Count | None
    """Frame index in the processed source video, for tracing back to the pipeline."""
    team: Team
    """Team that performed the action. Duels: the ball carrier's team."""
    player: ParticipantRef | None
    """Who did it (duels: the ball carrier). Null when the player could not be identified."""
    recipient: ParticipantRef | None
    """Passes only: the intended teammate, when known."""
    opponent: ParticipantRef | None
    """Duels: the defender. Fouls: the player who was fouled."""
    x: float | None
    """Meters along the length; 0 = our goal line, pitch length = the opponent's goal line."""
    y: float | None
    """Meters across the width."""
    end_x: float | None
    """Where the ball ended up (passes, carries, shots)."""
    end_y: float | None
    via_wall: bool
    """The ball was played off the boards."""
    xg: Probability | None
    """Shots only: expected goals."""
    related_event_ids: list[EventId]
    """Linked events, e.g. pass -> its touch, save -> the shot."""
    confidence: Probability
    source: Source
    verified: bool
    """A human checked this event. Human-entered events are always verified."""

    @model_validator(mode="after")
    def _consistent(self) -> "MatchEvent":
        allowed_subtypes = SUBTYPES.get(self.type)
        if allowed_subtypes is None:
            if self.subtype is not None:
                raise ValueError(f"{self.type.value} events have no subtype")
        elif self.subtype not in allowed_subtypes:
            raise ValueError(
                f"{self.type.value} needs a subtype in {sorted(s.value for s in allowed_subtypes)}"
            )
        allowed_outcomes = OUTCOMES.get(self.type)
        if allowed_outcomes is None:
            if self.outcome is not None:
                raise ValueError(f"{self.type.value} events have no outcome")
        elif self.outcome not in allowed_outcomes:
            raise ValueError(
                f"{self.type.value} needs an outcome in {sorted(o.value for o in allowed_outcomes)}"
            )
        if self.t_end is not None and self.t_end < self.t:
            raise ValueError("t_end is before t")
        if (self.x is None) != (self.y is None) or (self.end_x is None) != (self.end_y is None):
            raise ValueError("x/y and end_x/end_y must be both set or both null")
        if self.xg is not None and self.type != EventType.SHOT:
            raise ValueError("xg is only for shots")
        if self.recipient is not None and self.type not in _RECIPIENT_TYPES:
            raise ValueError("recipient is only for passes")
        if self.opponent is not None and self.type not in _OPPONENT_TYPES:
            raise ValueError("opponent is only for duels and fouls")
        if self.source == Source.HUMAN and not self.verified:
            raise ValueError("human-entered events are verified by definition")
        return self


class EventsDoc(ContractModel):
    """events.json: all events of one match, ordered by period then time."""

    schema_version: SchemaVersion = "0.1.0"
    match_id: MatchId
    events: list[MatchEvent]

    @model_validator(mode="after")
    def _ordered_and_unique(self) -> "EventsDoc":
        ids = [e.id for e in self.events]
        if len(set(ids)) != len(ids):
            raise ValueError("event ids must be unique")
        keys = [(e.period, e.t) for e in self.events]
        if keys != sorted(keys):
            raise ValueError("events must be ordered by (period, t)")
        return self
