"""Scoring ball positions per frame against the captain's labels on clips.

Each frame has at most one labeled ball (or none, where it isn't visible) and at most one
predicted ball with a score. With a score threshold, a frame is:
- found (true positive): both, within `match_px` of each other;
- wrong (false positive): a prediction with no labeled ball, or too far from it;
- missed (false negative): a labeled ball with no prediction near it.
A prediction too far from the ball counts as both wrong and missed, as in TrackNet's and
WASB's evaluation. Distances are in pixels of the 1080p video.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Point = tuple[float, float]
Scored = tuple[float, float, float]  # x, y, score


@dataclass(frozen=True)
class Score:
    found: int
    wrong: int
    missed: int
    frames: int
    labeled: int  # frames with a visible ball
    error_px: float | None  # mean distance of the found balls

    @property
    def precision(self) -> float | None:
        n = self.found + self.wrong
        return self.found / n if n else None

    @property
    def recall(self) -> float | None:
        return self.found / self.labeled if self.labeled else None

    @property
    def f1(self) -> float:
        n = 2 * self.found + self.wrong + self.missed
        return 2 * self.found / n if n else 0.0

    def as_dict(self) -> dict[str, float | int | None]:
        def r(v: float | None) -> float | None:
            return None if v is None else round(v, 4)

        return {
            "frames": self.frames,
            "labeled": self.labeled,
            "found": self.found,
            "wrong": self.wrong,
            "missed": self.missed,
            "precision": r(self.precision),
            "recall": r(self.recall),
            "f1": r(self.f1),
            "error_px": r(self.error_px),
        }


def score(
    pairs: Sequence[tuple[Point | None, Scored | None]], threshold: float, match_px: float
) -> Score:
    """`pairs`: (labeled ball, predicted ball) per frame."""
    found = wrong = missed = labeled = 0
    errors: list[float] = []
    for label, pred in pairs:
        labeled += label is not None
        if pred is not None and pred[2] < threshold:
            pred = None
        if pred is None:
            missed += label is not None
            continue
        if label is None:
            wrong += 1
            continue
        d = math.hypot(pred[0] - label[0], pred[1] - label[1])
        if d <= match_px:
            found += 1
            errors.append(d)
        else:
            wrong += 1
            missed += 1
    return Score(
        found, wrong, missed, len(pairs), labeled, sum(errors) / len(errors) if errors else None
    )


THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 ... 0.95


def best_threshold(
    pairs: Sequence[tuple[Point | None, Scored | None]],
    match_px: float,
    thresholds: Sequence[float] = THRESHOLDS,
) -> tuple[float, Score]:
    """The threshold with the best F1 (the lowest such one on a tie), and its score."""
    best = max(thresholds, key=lambda t: (score(pairs, t, match_px).f1, -t))
    return best, score(pairs, best, match_px)
