"""The teams stage against the captain's answers on its crop sheets.

The captain looks at `review/teams_kits.jpg`, says which kits are ours and which crops are wrong,
and Claude saves the answers per box in `data/matches/<id>/labels/teams.json` (never in git):

    {"boxes": [{"crop": 16, "frame": 20730, "track_id": 412, "team": "theirs", "keeper": null,
                "source": "captain"}, ...]}

- `team`: ours, theirs, referee or null (not said); `keeper`: true, false or null;
  `not_referee`: true where the captain said only "not the referee";
- `source`: `captain` (a crop the captain flagged), `shown to the captain, not flagged` (a crop
  in a row whose team the captain named, left as it was), or `by eye, to confirm` (Claude's
  reading of a crop the captain passed, waiting for the captain).

Labels are per box, (frame, track_id), because pieces and the letters A and B change between
runs. Our letter in a run is the one most unflagged "ours" boxes carry. The flagged crops are the
hard ones by construction, so they are scored apart from the rest.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.quality.run import match_dir

LABELS = Path("labels") / "teams.json"
FLAGGED = "captain"
SHOWN = "shown to the captain, not flagged"
BY_EYE = "by eye, to confirm"


def labels_path(match_id: str) -> Path:
    return match_dir(match_id) / LABELS


def load_labels(match_id: str) -> dict[str, Any] | None:
    """The captain's labels of a match's teams, if they hold boxes (golden's say only which
    team is ours)."""
    path = labels_path(match_id)
    if not path.exists():
        return None
    labels = json.loads(path.read_text())
    return labels if labels.get("boxes") else None


def _share(right: int, total: int) -> float | None:
    return right / total if total else None


def check_labels(
    labels: Mapping[str, Any],
    frame: np.ndarray,
    track: np.ndarray,
    team: Sequence[str | None],
    role: Sequence[str | None],
) -> dict[str, Any]:
    """The stage's per-box team and role (the people table's rows) on the labelled boxes: right
    and total per measure, and the crops still wrong."""
    at = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(frame, track, strict=True))}
    boxes = [(b, at.get((int(b["frame"]), int(b["track_id"])))) for b in labels["boxes"]]
    missing = sum(i is None for _, i in boxes)
    boxes = [(b, i) for b, i in boxes if i is not None]
    votes = {"A": 0, "B": 0}
    for b, i in boxes:
        if b.get("team") == "ours" and b.get("source") == SHOWN and team[i] in votes:
            votes[team[i]] += 1
    ours = max(votes, key=lambda k: votes[k])
    name = {ours: "ours", ("B" if ours == "A" else "A"): "theirs", "referee": "referee"}
    counts: dict[str, list[int]] = {}
    wrong = []

    def score(key: str, ok: bool, b: Mapping[str, Any], said: Any, now: Any) -> None:
        right_total = counts.setdefault(key, [0, 0])
        right_total[0] += ok
        right_total[1] += 1
        if not ok:
            wrong.append({"crop": b.get("crop"), "measure": key, "label": said, "now": now})

    for b, i in boxes:
        now, keeper = name.get(team[i]), role[i] == "goalkeeper"
        group = {FLAGGED: "flagged", SHOWN: "shown", BY_EYE: "by_eye"}.get(b.get("source"), "other")
        if b.get("team"):
            score(f"team_{group}", now == b["team"], b, b["team"], now)
        if b.get("keeper") is not None:
            score(f"keeper_{group}", keeper == b["keeper"], b, b["keeper"], role[i])
        if b.get("not_referee"):
            score(f"not_referee_{group}", now != "referee", b, "not referee", now)
    team_all = [sum(v[k] for m, v in counts.items() if m.startswith("team_")) for k in (0, 1)]
    keeper_all = [sum(v[k] for m, v in counts.items() if m.startswith("keeper_")) for k in (0, 1)]
    return {
        "labels": str(LABELS),
        "said_on": labels.get("said_on"),
        "our_letter": ours,
        "boxes": len(boxes),
        "boxes_missing": missing,
        "team_right_share": _share(*team_all),
        "team_boxes": team_all[1],
        "keeper_right_share": _share(*keeper_all),
        "keeper_boxes": keeper_all[1],
        "measures": {k: {"right": r, "total": n} for k, (r, n) in sorted(counts.items())},
        "wrong": wrong,
    }
