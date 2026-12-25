"""A group's shirt number from its crops' reads, and the roster's players who wear it.

Each of a group's crops with a confident read (configs/numbers.yaml `min_confidence`) is a vote.
The group takes its most read number if it has `vote.min_votes` votes or more and `vote.min_share`
or more of the group's votes. The roster (data/roster.json, never in git) says who wears it:
numbers are worn only sometimes, and two players can share one, so a number gives candidates,
and the look chooses among several (saha_ml/identity/gallery.py).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from saha_ml.identity.roster import load_roster
from saha_ml.numbers.config import Vote


def votes(reads: Iterable[tuple[str, float]], min_confidence: float) -> Counter[str]:
    """Confident reads of a group's crops: (number, confidence) each, '' for none."""
    return Counter(n for n, c in reads if n and c >= min_confidence)


def group_number(counts: Counter[str], cfg: Vote) -> tuple[str, int, float] | None:
    """The group's number, its votes and their share of the group's votes; None if unclear."""
    if not counts:
        return None
    number, n = counts.most_common(1)[0]
    share = n / sum(counts.values())
    if n < cfg.min_votes or share < cfg.min_share:
        return None
    return number, n, share


def roster_numbers() -> dict[str, list[str]]:
    """Shirt number -> the roster's players who wear it (empty without data/roster.json): each
    player's `number`, and the numbers in their `also` (other shirts they sometimes wear, like a
    national team's 10 that two of ours own)."""
    out: dict[str, list[str]] = {}
    for p in load_roster():
        for n in (p.get("number"), *p.get("also", [])):
            if n is not None and p["name"] not in out.get(str(n), []):
                out.setdefault(str(n), []).append(p["name"])
    return out


def own_numbers() -> dict[str, str]:
    """Player -> the number they usually wear (the roster's `number`; not their `also`)."""
    return {p["name"]: str(p["number"]) for p in load_roster() if p.get("number") is not None}
