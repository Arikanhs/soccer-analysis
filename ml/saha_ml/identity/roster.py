"""Our team's roster (data/roster.json, never in git): players, shirt numbers where worn, looks.

Names typed on the review page are matched to the roster's spelling (case and spaces ignored),
so a name typed in lower case on one match and capitalised on another is one player.
"""

from __future__ import annotations

import json
from typing import Any

from saha_ml.paths import data_dir


def load_roster() -> list[dict[str, Any]]:
    """The roster's players; empty without data/roster.json."""
    path = data_dir() / "roster.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text()).get("players", []))


def canonical(name: str, roster: list[dict[str, Any]] | None = None) -> str:
    """A typed name in the roster's spelling, or as typed (trimmed) if the roster lacks it."""
    key = " ".join(name.split()).lower()
    for p in load_roster() if roster is None else roster:
        if " ".join(str(p.get("name", "")).split()).lower() == key:
            return str(p["name"])
    return " ".join(name.split())
