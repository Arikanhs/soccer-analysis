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
from saha_ml.events.labels import GOAL, TOUCH, load_labels, load_passes, outcomes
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


def pass_scores(pe: list[dict[str, Any]], labelled: list[tuple[float, str]],
                tol: float) -> dict[str, Any]:  # fmt: skip
    """The stage's passes `pe` against labelled (kick time, outcome) ones: found and right,
    the outcome right on those matched, and passes to a teammate on their own (a labelled pass
    of unknown outcome matched to one is left out of both)."""
    pairs = match_times([e["t"] for e in pe], [t for t, _ in labelled], tol)
    entry: dict[str, Any] = prf(len(pe), len(labelled), len(pairs))
    ok = [pe[i]["outcome"] == labelled[j][1] for i, j in pairs if labelled[j][1]]
    entry |= {"outcome_right": sum(ok) / len(ok) if ok else None, "outcome_checked": len(ok),
              "labelled_outcomes": dict(Counter(o for _, o in labelled if o))}  # fmt: skip
    pc = [e for e in pe if e["outcome"] == "complete"]
    cp = match_times([e["t"] for e in pc], [t for t, _ in labelled], tol)
    right = sum(1 for _, j in cp if labelled[j][1] == "complete")
    unknown = sum(1 for _, j in cp if not labelled[j][1])
    n_pred = len(pc) - unknown
    n_lab = sum(1 for _, o in labelled if o == "complete")
    entry["completed"] = prf(n_pred, n_lab, right)
    return entry


def score(match_id: str, cfg: EventsConfig | None = None) -> dict[str, Any]:
    """Touches, shots, goals and possession on the captain's touches (labels/events.json), where
    some minute is done and the touches were searched for misses (some added or deleted: a check
    that changed neither measures only team and name); passes on the captain's passes
    (labels/passes.json) where some minute is done, else on the touches."""
    from saha_ml.events.run import EVENTS, TOUCHES, events_dir
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.team.check import our_letter

    cfg = cfg or load_events_config()
    labels, plabels = load_labels(match_id), load_passes(match_id)
    done = [w for w in (labels or {}).get("windows", []) if w.get("done")]
    pdone = [w for w in (plabels or {}).get("windows", []) if w.get("done")]
    if not done and not pdone:
        raise RuntimeError(
            f"{match_id}: no minute is marked done on `saha review events` or `saha review passes`"
        )
    windows = [(w["start_s"], w["end_s"]) for w in done]
    pwindows = [(w["start_s"], w["end_s"]) for w in pdone]
    by_captain = [(w.get("by") or "captain") == "captain" for w in done]
    win_of = lambda t, ws=windows: next((k for k, (a, b) in enumerate(ws) if a <= t < b), None)  # noqa: E731
    items = [dict(it, window=win_of(it["t"])) for it in (labels or {}).get("items", [])]
    items = [it for it in items if it["window"] is not None]
    removed = [r for r in (labels or {}).get("removed", []) if win_of(r["t"]) is not None]
    searched = bool(removed) or any(it.get("source") in ("human", "claude") for it in items)
    ours = our_letter(match_id)
    side = lambda team: "ours" if team == ours else "theirs" if team in ("A", "B") else ""  # noqa: E731
    folder = events_dir(match_id)
    all_touch = pq.read_table(folder / TOUCHES).to_pylist()
    all_events = pq.read_table(folder / EVENTS).to_pylist()
    p_touch = [t for t in all_touch if win_of(t["t"]) is not None]
    p_events = [e for e in all_events if win_of(e["t"]) is not None]
    l_touch = [it for it in items if it["kind"] == TOUCH]
    result: dict[str, Any] = {}

    if done:
        pairs = match_times(
            [t["t"] for t in p_touch], [t["t"] for t in l_touch], cfg.eval.touch_tolerance_s
        )
        team_ok = [
            side(p_touch[i]["team"]) == l_touch[j]["team"] for i, j in pairs if l_touch[j]["team"]
        ]
        player_ok = [  # names only where the captain checked the row or its minute (Claude's
            # pass doesn't check names)
            p_touch[i]["person"] == l_touch[j]["player"]
            for i, j in pairs
            if l_touch[j]["player"]
            and (l_touch[j].get("by") == "captain" or by_captain[l_touch[j]["window"]])
        ]
        found = prf(len(p_touch), len(l_touch), len(pairs))
        if not searched:
            found |= {"precision": None, "recall": None, "f1": None}
        result["touches"] = {
            **found,
            "searched": searched,
            "team_right": sum(team_ok) / len(team_ok) if team_ok else None,
            "player_right": sum(player_ok) / len(player_ok) if player_ok else None,
            "team_checked": len(team_ok),
            "player_checked": len(player_ok),
        }
    # passes: on the captain's passes where checked, else on the touches marked pass
    if pdone:
        p_items = [it for it in plabels["items"] if win_of(it["t"], pwindows) is not None]
        labelled = [(it["t"], it["outcome"]) for it in p_items]
        pe = [e for e in all_events if e["type"] == "pass" and win_of(e["t"], pwindows) is not None]
        l_pass_players = [it["player"] for it in p_items if it["player"]]
    else:
        outs = outcomes(items)
        labelled = [(items[k]["t"], outs[k] or "") for k in sorted(outs)]
        pe = [e for e in p_events if e["type"] == "pass"]
        l_pass_players = [items[k]["player"] for k in sorted(outs) if items[k]["player"]]
    result["passes"] = pass_scores(pe, labelled, cfg.eval.event_tolerance_s) | {
        "labels": "passes" if pdone else "touches",
        "windows": len(pwindows or windows),
        "seconds": sum(b - a for a, b in (pwindows or windows)),
    }
    # who passed: our labelled passes with a name, found, credited to that player (the site's
    # per-player pass counts rest on it)
    l_items = p_items if pdone else [items[k] for k in sorted(outs)]
    named = [it for it in l_items if it["team"] == "ours" and it.get("player")]
    pp = match_times([e["t"] for e in pe], [it["t"] for it in named], cfg.eval.event_tolerance_s)
    ok = [pe[i]["person"] == named[j]["player"] for i, j in pp]
    result["passes"] |= {
        "player_right": sum(ok) / len(ok) if ok else None,
        "player_checked": len(ok),
        "ours_named": len(named),
    }
    if done and searched:
        # shots, by the kick
        pe = [e for e in p_events if e["type"] == "shot"]
        idx = [k for k, it in enumerate(items) if it["kind"] == TOUCH and it["action"] == "shot"]
        pp = match_times(
            [e["t"] for e in pe], [items[k]["t"] for k in idx], cfg.eval.event_tolerance_s
        )
        result["shots"] = prf(len(pe), len(idx), len(pp))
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
    # per player counts in the minutes checked
    counts: dict[str, dict[str, list[int]]] = {}
    for name in sorted({it["player"] for it in l_touch if it["player"]} | set(l_pass_players)):
        pp_ = sum(1 for e in pe_all(all_events, pwindows or windows) if e["person"] == name)
        counts[name] = {"passes": [l_pass_players.count(name), pp_]}
        if done and searched:
            lt = sum(1 for it in l_touch if it["player"] == name)
            counts[name]["touches"] = [lt, sum(1 for t in p_touch if t["person"] == name)]
    result["players"] = counts
    if counts:
        errs = [abs(a - b) for a, b in (c["passes"] for c in counts.values())]
        result["player_pass_count_error"] = sum(errs) / len(errs)
        if done and searched:
            errs = [abs(a - b) for a, b in (c["touches"] for c in counts.values())]
            result["player_touch_count_error"] = sum(errs) / len(errs)
    result["checked_by"] = dict(Counter(w.get("by") or "captain" for w in (done or pdone)))
    if pdone:
        result["passes_checked_by"] = dict(Counter(w.get("by") or "captain" for w in pdone))
    result["windows"] = len(windows or pwindows)
    result["seconds"] = sum(b - a for a, b in (windows or pwindows))
    return result


def pe_all(
    events: list[dict[str, Any]], windows: list[tuple[float, float]]
) -> list[dict[str, Any]]:
    """The stage's passes inside the windows."""
    return [e for e in events if e["type"] == "pass" and any(a <= e["t"] < b for a, b in windows)]


def run_eval(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    from saha_ml.events.run import SUMMARY, events_dir
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_events_config()
    result = score(match_id, cfg)
    labels, plabels = load_labels(match_id) or {}, load_passes(match_id) or {}
    stage = json.loads((events_dir(match_id) / SUMMARY).read_text())
    stamp = datetime.now(UTC)
    out = data_dir() / "reports" / "events" / f"eval_{match_id}_{stamp:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "match_id": match_id,
        "golden": match_id in set(golden_matches()),
        "labels": {
            "saved_at": labels.get("saved_at"),
            "items": len(labels.get("items", [])),
            "passes_saved_at": plabels.get("saved_at"),
            "passes": len(plabels.get("items", [])),
        },
        "stage": {
            "created_at": stage.get("created_at"),
            "git_commit": stage.get("git_commit"),
            # "checked": the captain's names, so player right measures the rules alone
            "names": stage.get("names", "suggested"),
        },
        "tolerance_s": {"touch": cfg.eval.touch_tolerance_s, "event": cfg.eval.event_tolerance_s},
        "results": result,
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    p = result["passes"]
    parts = [f"{match_id}: passes ({p['labels']}, {p['windows']} windows) right {pct(p['precision'])}, "
             f"found {pct(p['recall'])} ({p['matched']} of {p['labelled']}), outcome right "
             f"{pct(p.get('outcome_right'))}; to a teammate right {pct(p['completed']['precision'])}, "
             f"found {pct(p['completed']['recall'])} ({p['completed']['matched']} of "
             f"{p['completed']['labelled']}); our passes found credited to the right player "
             f"{pct(p.get('player_right'))} ({p.get('player_checked')})"]  # fmt: skip
    if "touches" in result:
        t = result["touches"]
        parts.append(
            f"touches right {pct(t['precision'])}, found {pct(t['recall'])}"
            + ("" if t["searched"] else " (not searched for misses: not scored)")
            + f"; team right {pct(t['team_right'])}, player right {pct(t['player_right'])}"
        )
    if "shots" in result:
        s, g = result["shots"], result["goals"]
        parts.append(
            f"shots right {pct(s['precision'])}, found {pct(s['recall'])} ({s['labelled']} "
            f"labelled); goals found {g['matched']} of {g['labelled']} ({g['predicted']} called); "
            f"possession ours {pct(result['possession']['ours_labelled'])} labelled vs "
            f"{pct(result['possession']['ours_predicted'])}"
        )
    log("; ".join(parts))
    log(f"report {out / 'results.json'}")
    from saha_ml.progress import sync

    sync(log)
    return out
