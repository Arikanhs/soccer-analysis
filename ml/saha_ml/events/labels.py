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

The captain's passes alone (`saha review passes`), checked without placing every touch:

    data/matches/<id>/labels/passes.json
      windows: as above (the touch windows where there are some)
      items:   [{id, t, team, player, outcome, source, by, note}]
        t       the kick; team: the passer's ("ours", "theirs", "" not sure); player: ours
        outcome "complete" (a teammate got it), "intercepted" (an opponent did), "out", or ""
        source  "auto" (the stage's passes), "touches" (from the captain's checked touches in
                labels/events.json), "human" (added on the page) or "claude" (added in Claude's
                first pass); by, note: as above
      windows[].claude: Claude went through the minute (a first pass from still frames); only
                the captain's "done" is scored
      removed: pre-filled passes deleted, kept to be restored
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
OUTCOMES = ("complete", "intercepted", "out", "")


def labels_path(match_id: str) -> Path:
    return match_dir(match_id) / "labels" / "events.json"


def passes_path(match_id: str) -> Path:
    return match_dir(match_id) / "labels" / "passes.json"


def outcomes(items: list[dict[str, Any]]) -> dict[int, str | None]:
    """Per labelled pass (index into `items`, each with its `window`), its outcome from the next
    item in the window: complete, intercepted or out; None where it can't be told."""
    out: dict[int, str | None] = {}
    for k, it in enumerate(items):
        if it["kind"] != TOUCH or it["action"] != "pass":
            continue
        nxt = next((n for n in items[k + 1 :] if n["window"] == it["window"]), None)
        if nxt is None:
            out[k] = None
        elif nxt["kind"] != TOUCH:  # an out, or the ball went into a goal
            out[k] = "out"
        elif not nxt["team"] or not it["team"]:
            out[k] = None
        else:
            out[k] = "complete" if nxt["team"] == it["team"] else "intercepted"
    return out


def in_window(windows: list[dict[str, Any]], t: float) -> int | None:
    return next((k for k, w in enumerate(windows) if w["start_s"] <= t < w["end_s"]), None)


def passes_from_touches(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The passes in the captain's touch labels (touches marked pass, the outcome from the next
    item), as pass items to check."""
    items = [dict(it, window=in_window(doc["windows"], it["t"])) for it in doc["items"]]
    items = sorted((it for it in items if it["window"] is not None), key=lambda i: i["t"])
    outs = outcomes(items)
    return [
        {"id": f"l{n}", "t": items[k]["t"], "team": items[k]["team"],
         "player": items[k]["player"], "outcome": outs[k] or "", "source": "touches"}
        for n, k in enumerate(sorted(outs))
    ]  # fmt: skip


def prefill_passes(match_id: str, windows: list[dict[str, Any]], ours: str,
                   roster: set[str]) -> list[dict[str, Any]]:  # fmt: skip
    """The events stage's passes inside the windows, as pass items to check."""
    from saha_ml.events.run import EVENTS, events_dir

    out = []
    for e in pq.read_table(events_dir(match_id) / EVENTS).to_pylist():
        if e["type"] != "pass" or in_window(windows, e["t"]) is None:
            continue
        team = "ours" if e["team"] == ours else "theirs" if e["team"] in ("A", "B") else ""
        out.append({
            "t": round(e["t"], 2), "team": team,
            "player": e["person"] if team == "ours" and e["person"] in roster else None,
            "outcome": e["outcome"], "source": "auto",
        })  # fmt: skip
    out.sort(key=lambda i: i["t"])
    for k, it in enumerate(out):
        it["id"] = f"a{k}"
    return out


def load_passes(match_id: str) -> dict[str, Any] | None:
    path = passes_path(match_id)
    return json.loads(path.read_text()) if path.exists() else None


def check_passes(items: list[dict[str, Any]], roster: set[str]) -> list[dict[str, Any]]:
    """Pass items as saved: known teams, outcomes and players only."""
    out = []
    for it in items:
        team = it.get("team") or ""
        if team not in TEAMS:
            raise ValueError(f"unknown team: {team}")
        player = it.get("player")
        if player is not None and (team != "ours" or player not in roster):
            raise ValueError(f"not one of ours: {player}")
        outcome = it.get("outcome") or ""
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome: {outcome}")
        source = it.get("source") if it.get("source") in ("human", "touches", "claude") else "auto"
        row = {"id": str(it["id"]), "t": round(float(it["t"]), 2), "team": team,
               "player": player, "outcome": outcome, "source": source}  # fmt: skip
        if it.get("by") in CHECKERS:
            row["by"] = it["by"]
        if it.get("note"):
            row["note"] = str(it["note"])[:200]
        out.append(row)
    return sorted(out, key=lambda i: i["t"])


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


def save_labels(match_id: str, doc: dict[str, Any], path: Path | None = None) -> str:
    """Saves `doc` (to labels/events.json unless `path` is given); returns its saved_at."""
    doc = {**doc, "saved_at": datetime.now(UTC).isoformat(timespec="seconds")}
    path = path or labels_path(match_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return doc["saved_at"]
