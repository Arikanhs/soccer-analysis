"""A group's shirt number from its crops' reads, and the roster's players who wear it.

Each of a group's crops with a confident read (configs/numbers.yaml `min_confidence`) is a vote.
The group takes its most read number if it has `vote.min_votes` votes or more and `vote.min_share`
or more of the group's votes. The roster (data/roster.json, never in git) says who wears it:
numbers are worn only sometimes, and two players can share one, so a number gives candidates,
and the look chooses among several (saha_ml/identity/gallery.py).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable

from saha_ml.numbers.config import Vote
from saha_ml.paths import data_dir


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
    """Shirt number -> the roster's players who wear it (empty without data/roster.json)."""
    path = data_dir() / "roster.json"
    if not path.exists():
        return {}
    out: dict[str, list[str]] = {}
    for p in json.loads(path.read_text()).get("players", []):
        if p.get("number") is not None:
            out.setdefault(str(p["number"]), []).append(p["name"])
    return out
