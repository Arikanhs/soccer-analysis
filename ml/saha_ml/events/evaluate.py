"""`saha events eval <match>`: the events stage against the captain's touches (labels/events.json).

Only windows the captain marked done count. Predicted and labelled touches are matched one to one
within `eval.touch_tolerance_s` (closest first); passes and shots by the kick's time within
`eval.event_tolerance_s`. Reported: precision, recall and F1 of touches, passes and shots; on
matched touches, the team and (for our named players) the player; on matched passes, the outcome
(complete, intercepted, out: from the next labelled item); goals by their kick (the last labelled
touch before a labelled goal, against the stage's shots called a goal); possession (from each touch to the
next, capped, the same way on both sides); per-player count error. The labels start from the
stage's own touches (pre-filled), which favours it a little.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from saha_ml.events.config import EventsConfig, load_events_config
from saha_ml.events.labels import GOAL, TOUCH, load_labels
from saha_ml.paths import data_dir, git_commit


def match_times(pred: list[float], truth: list[float], tol: float) -> list[tuple[int, int]]:
    """One-to-one pairs (pred index, truth index) within `tol` seconds, closest first."""
    pairs = sorted(
        (abs(p - t), i, j)
        for i, p in enumerate(pred)
        for j, t in enumerate(truth)
        if abs(p - t) <= tol
    )
    used_p, used_t, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j))
    return out


def prf(n_pred: int, n_truth: int, matched: int) -> dict[str, float | None]:
    p = matched / n_pred if n_pred else None
    r = matched / n_truth if n_truth else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {
        "precision": p,
        "recall": r,
        "f1": f,
        "predicted": n_pred,
        "labelled": n_truth,
        "matched": matched,
    }


def outcomes(items: list[dict[str, Any]]) -> dict[int, str | None]:
    """Per labelled pass (index into `items`), its outcome from the next item in the window."""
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


def goal_kicks(items: list[dict[str, Any]]) -> list[float]:
    """Per labelled goal, the time of its kick: the last labelled touch before it in its window
    (whoever touched it: a deflection is the kick)."""
    out = []
    for k, it in enumerate(items):
        if it["kind"] != GOAL:
            continue
        kick = next((p for p in reversed(items[:k])
                     if p["kind"] == TOUCH and p["window"] == it["window"]), None)  # fmt: skip
        if kick is not None:
            out.append(kick["t"])
    return out


def held(
    seq: list[tuple[float, str]], windows: list[tuple[float, float]], cap: float
) -> dict[str, float]:
    """Seconds per team ("ours", "theirs") from each touch to the next item, capped, within its
    window. `seq`: (time, team or "out") in time order."""
    out = {"ours": 0.0, "theirs": 0.0}
    for a, b in windows:
        inside = [s for s in seq if a <= s[0] < b]
        for k, (t, team) in enumerate(inside):
            if team not in out:
                continue
            end = inside[k + 1][0] if k + 1 < len(inside) else b
            out[team] += max(0.0, min(end, t + cap) - t)
    return out


def score(match_id: str, cfg: EventsConfig | None = None) -> dict[str, Any]:
    from saha_ml.events.run import EVENTS, TOUCHES, events_dir
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.team.check import our_letter

    cfg = cfg or load_events_config()
    labels = load_labels(match_id)
    if not labels:
        raise RuntimeError(
            f"{match_id}: no labels; check its touches with `saha review events {match_id}`"
        )
    done = [w for w in labels["windows"] if w.get("done")]
    windows = [(w["start_s"], w["end_s"]) for w in done]
    by_captain = [(w.get("by") or "captain") == "captain" for w in done]
    if not windows:
        raise RuntimeError(f"{match_id}: no window is marked done on `saha review events`")
    win_of = lambda t: next((k for k, (a, b) in enumerate(windows) if a <= t < b), None)  # noqa: E731
    items = [dict(it, window=win_of(it["t"])) for it in labels["items"]]
    items = [it for it in items if it["window"] is not None]
    ours = our_letter(match_id)
    side = lambda team: "ours" if team == ours else "theirs" if team in ("A", "B") else ""  # noqa: E731
    folder = events_dir(match_id)
    p_touch = [t for t in pq.read_table(folder / TOUCHES).to_pylist() if win_of(t["t"]) is not None]
    p_events = [e for e in pq.read_table(folder / EVENTS).to_pylist() if win_of(e["t"]) is not None]
    l_touch = [it for it in items if it["kind"] == TOUCH]

    # touches
    pairs = match_times(
        [t["t"] for t in p_touch], [t["t"] for t in l_touch], cfg.eval.touch_tolerance_s
    )
    team_ok = [
        side(p_touch[i]["team"]) == l_touch[j]["team"] for i, j in pairs if l_touch[j]["team"]
    ]
    player_ok = [  # names only where the captain checked the row or its minute (Claude's pass
        # doesn't check names)
        p_touch[i]["person"] == l_touch[j]["player"]
        for i, j in pairs
        if l_touch[j]["player"]
        and (l_touch[j].get("by") == "captain" or by_captain[l_touch[j]["window"]])
    ]
    result: dict[str, Any] = {
        "touches": {
            **prf(len(p_touch), len(l_touch), len(pairs)),
            "team_right": sum(team_ok) / len(team_ok) if team_ok else None,
            "player_right": sum(player_ok) / len(player_ok) if player_ok else None,
            "team_checked": len(team_ok),
            "player_checked": len(player_ok),
        },
    }
    # passes and shots
    outs = outcomes(items)
    for kind in ("pass", "shot"):
        pe = [e for e in p_events if e["type"] == kind]
        idx = [k for k, it in enumerate(items) if it["kind"] == TOUCH and it["action"] == kind]
        pp = match_times(
            [e["t"] for e in pe], [items[k]["t"] for k in idx], cfg.eval.event_tolerance_s
        )
        entry = prf(len(pe), len(idx), len(pp))
        if kind == "pass":
            ok = [pe[i]["outcome"] == outs[idx[j]] for i, j in pp if outs.get(idx[j])]
            entry |= {"outcome_right": sum(ok) / len(ok) if ok else None, "outcome_checked": len(ok),
                      "labelled_outcomes": dict(Counter(v for v in outs.values() if v))}  # fmt: skip
        result[f"{kind}es" if kind == "pass" else f"{kind}s"] = entry
    # goals, by the kick
    p_goals = [e["t"] for e in p_events if e["type"] == "shot" and e["outcome"] == "goal"]
    l_goals = goal_kicks(items)
    result["goals"] = prf(
        len(p_goals), len(l_goals),
        len(match_times(p_goals, l_goals, cfg.eval.event_tolerance_s)),
    )  # fmt: skip
    # possession, the same way on both sides
    cap = cfg.possession.max_hold_s
    seq_l = [(it["t"], it["team"] if it["kind"] == TOUCH else "out") for it in items]
    fps = load_ingested(match_id).video.fps_value
    p_outs = [(e["frame_end"] / fps, "out") for e in p_events
              if e["type"] == "pass" and e["outcome"] == "out" and e["frame_end"] is not None]  # fmt: skip
    seq_p = sorted([(t["t"], side(t["team"])) for t in p_touch] + p_outs)
    hl, hp = held(seq_l, windows, cap), held(seq_p, windows, cap)
    share = lambda h: h["ours"] / (h["ours"] + h["theirs"]) if h["ours"] + h["theirs"] else None  # noqa: E731
    result["possession"] = {"ours_labelled": share(hl), "ours_predicted": share(hp),
                            "error": abs(share(hl) - share(hp)) if share(hl) is not None and share(hp) is not None else None}  # fmt: skip
    # per player counts in the windows
    players = sorted({it["player"] for it in l_touch if it["player"]})
    counts = {}
    for name in players:
        lt = sum(1 for it in l_touch if it["player"] == name)
        pt = sum(1 for t in p_touch if t["person"] == name)
        lp = sum(1 for it in l_touch if it["player"] == name and it["action"] == "pass")
        pp_ = sum(1 for e in p_events if e["type"] == "pass" and e["person"] == name)
        counts[name] = {"touches": [lt, pt], "passes": [lp, pp_]}
    result["players"] = counts
    if counts:
        result["player_touch_count_error"] = sum(
            abs(a - b) for a, b in (c["touches"] for c in counts.values())
        ) / len(counts)
        result["player_pass_count_error"] = sum(
            abs(a - b) for a, b in (c["passes"] for c in counts.values())
        ) / len(counts)
    result["checked_by"] = dict(
        Counter(w.get("by") or "captain" for w in labels["windows"] if w.get("done"))
    )
    result["windows"] = len(windows)
    result["seconds"] = sum(b - a for a, b in windows)
    return result


def run_eval(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    from saha_ml.events.run import SUMMARY, events_dir
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_events_config()
    result = score(match_id, cfg)
    labels = load_labels(match_id) or {}
    stage = json.loads((events_dir(match_id) / SUMMARY).read_text())
    stamp = datetime.now(UTC)
    out = data_dir() / "reports" / "events" / f"eval_{match_id}_{stamp:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "match_id": match_id,
        "golden": match_id in set(golden_matches()),
        "labels": {"saved_at": labels.get("saved_at"), "items": len(labels.get("items", []))},
        "stage": {"created_at": stage.get("created_at"), "git_commit": stage.get("git_commit")},
        "tolerance_s": {"touch": cfg.eval.touch_tolerance_s, "event": cfg.eval.event_tolerance_s},
        "results": result,
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    t, p, s, g = result["touches"], result["passes"], result["shots"], result["goals"]
    log(
        f"{match_id} ({result['windows']} windows, {result['seconds']:.0f} s): touches precision "
        f"{pct(t['precision'])}, recall {pct(t['recall'])} ({t['matched']} of {t['labelled']}); team "
        f"right {pct(t['team_right'])}, player right {pct(t['player_right'])}; passes precision "
        f"{pct(p['precision'])}, recall {pct(p['recall'])}, outcome right {pct(p.get('outcome_right'))}; "
        f"shots precision {pct(s['precision'])}, recall {pct(s['recall'])} ({s['labelled']} labelled); "
        f"goals found {g['matched']} of {g['labelled']} ({g['predicted']} called); "
        f"possession ours {pct(result['possession']['ours_labelled'])} labelled vs "
        f"{pct(result['possession']['ours_predicted'])}"
    )
    log(f"report {out / 'results.json'}")
    from saha_ml.progress import sync

    sync(log)
    return out
