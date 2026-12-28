"""The captain's touches in a few windows of a match (`saha review events`), the answer key of
`saha events eval`.

    data/matches/<id>/labels/events.json
      windows: [{start_s, end_s, done}]     spread evenly over the match by time only
      items:   [{id, t, kind, team, player, action, source}]
        kind    "touch" (someone touched the ball), "out" (the ball left play) or "goal" (it
                went into a goal)
        team    "ours", "theirs" or "" (not sure): who touched it, or who scored; player: one of
                ours by name (touches only), else null
        action  for a touch: "pass", "shot" or "other" (control, dribble, clearance, block...)
        source  "auto" (pre-filled from the events stage), "human" (added on the page) or
                "claude" (added in Claude's first pass)
        by      who last checked it: "claude" (a first pass from still frames, for the captain
                to check) or "captain"; note: why, in a few words (optional)
      removed: [{..., by, note}]            pre-filled items deleted, kept to be restored
      windows[].by: who marked a window done

A window opens pre-filled from the events stage's touches (each marked pass or shot where the
stage made one) and its "out" ends, as every labelling task is. Times are seconds of the video.
A pass's outcome follows from the next labelled item: a teammate's touch (complete), an
opponent's (intercepted) or an "out" or a goal (out). A goal's shot is the last labelled touch
before it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from saha_ml.events.config import EventsConfig
from saha_ml.quality.run import match_dir

TOUCH, OUT, GOAL = "touch", "out", "goal"
ACTIONS = ("pass", "shot", "other")
TEAMS = ("ours", "theirs", "")
CHECKERS = ("claude", "captain")


def labels_path(match_id: str) -> Path:
    return match_dir(match_id) / "labels" / "events.json"


def pick_windows(duration_s: float, halftime_s: float | None, cfg: EventsConfig,
                 match_id: str) -> list[dict[str, Any]]:  # fmt: skip
    """`review.windows` windows of `review.window_s`, centred evenly over where they may go: the
    match's range in `review.ranges_min` (else all of it), `edge_s` clear of the start, the end
    and halftime."""
    r = cfg.review
    lo, hi = r.ranges_min.get(match_id, (0.0, duration_s / 60))
    lo_s, hi_s = max(lo * 60, r.edge_s), min(hi * 60, duration_s - r.edge_s)
    allowed = [(lo_s, hi_s)]
    if halftime_s is not None and lo_s < halftime_s < hi_s:
        allowed = [(lo_s, halftime_s - r.edge_s), (halftime_s + r.edge_s, hi_s)]
    allowed = [(a, b) for a, b in allowed if b - a >= r.window_s]
    total = sum(b - a - r.window_s for a, b in allowed)
    out = []
    for k in range(r.windows):
        pos = total * (k + 0.5) / r.windows  # along the allowed time, minus a window each
        for a, b in allowed:
            span = b - a - r.window_s
            if pos <= span:
                start = round(a + pos, 1)
                out.append({"start_s": start, "end_s": round(start + r.window_s, 1), "done": False})
                break
            pos -= span
    return out


def prefill(match_id: str, windows: list[dict[str, Any]], ours: str,
            roster: set[str]) -> list[dict[str, Any]]:  # fmt: skip
    """The events stage's touches and "out" ends inside the windows, as items to check."""
    from saha_ml.events.run import EVENTS, TOUCHES, events_dir

    folder = events_dir(match_id)
    touches = pq.read_table(folder / TOUCHES).to_pylist()
    events = pq.read_table(folder / EVENTS).to_pylist()
    starts = {}
    for e in events:
        starts[e["frame"]] = e["type"]  # the kick of a pass or a shot
    inside = lambda t: any(w["start_s"] <= t < w["end_s"] for w in windows)  # noqa: E731
    items: list[dict[str, Any]] = []
    for t in touches:
        if not inside(t["t"]):
            continue
        team = "ours" if t["team"] == ours else "theirs" if t["team"] in ("A", "B") else ""
        items.append({
            "t": round(t["t"], 2), "kind": TOUCH, "team": team,
            "player": t["person"] if team == "ours" and t["person"] in roster else None,
            "action": starts.get(t["frame"], "other"), "source": "auto",
        })  # fmt: skip
    from saha_ml.ingest.pipeline import load_ingested

    fps = load_ingested(match_id).video.fps_value
    for e in events:
        if e["type"] == "pass" and e["outcome"] == "out" and e["frame_end"] is not None:
            t = e["frame_end"] / fps
            if inside(t):
                items.append({"t": round(t, 2), "kind": OUT, "team": "", "player": None,
                              "action": None, "source": "auto"})  # fmt: skip
    items.sort(key=lambda i: i["t"])
    for k, it in enumerate(items):
        it["id"] = f"a{k}"
    return items


def load_labels(match_id: str) -> dict[str, Any] | None:
    path = labels_path(match_id)
    return json.loads(path.read_text()) if path.exists() else None


def check_items(items: list[dict[str, Any]], roster: set[str]) -> list[dict[str, Any]]:
    """Items as saved: known kinds, teams, actions and players only."""
    out = []
    for it in items:
        kind = it.get("kind")
        if kind not in (TOUCH, OUT, GOAL):
            raise ValueError(f"unknown kind: {kind}")
        team = it.get("team") or ""
        if team not in TEAMS:
            raise ValueError(f"unknown team: {team}")
        player = it.get("player")
        if player is not None and (team != "ours" or player not in roster):
            raise ValueError(f"not one of ours: {player}")
        action = it.get("action") if kind == TOUCH else None
        if kind == TOUCH and action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")
        source = it.get("source") if it.get("source") in ("human", "claude") else "auto"
        row = {
            "id": str(it["id"]), "t": round(float(it["t"]), 2), "kind": kind,
            "team": team if kind in (TOUCH, GOAL) else "",
            "player": player if kind == TOUCH else None,
            "action": action, "source": source,
        }  # fmt: skip
        if it.get("by") in CHECKERS:
            row["by"] = it["by"]
        if it.get("note"):
            row["note"] = str(it["note"])[:200]
        out.append(row)
    return sorted(out, key=lambda i: i["t"])


def save_labels(match_id: str, doc: dict[str, Any]) -> str:
    doc = {**doc, "saved_at": datetime.now(UTC).isoformat(timespec="seconds")}
    path = labels_path(match_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return doc["saved_at"]
