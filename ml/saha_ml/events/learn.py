"""`saha events learn`: passes and passers learned from the captain's labels (M5, 2026-12-28).

Option A of "what would a learned model use" (the captain): instead of the rules' two bars (a pass
travels 3+ m at 3+ m/s) and "the nearest player kicked it", two small models on the positions
stage's tracks, with the events stage's touches as they are:

- **passes**: every pair of consecutive touches the rules link (one passage of play) by two
  players of one team, before the rules' bars, described by the ball's travel between them
  (distance, time, speed, fastest, seen on the turf or in the air) and the two touches (velocity
  change, kick or control, distance to the feet, the next nearest player). It is a pass where
  the captain marked a pass that reached a teammate at its kick (within
  `eval.event_tolerance_s`), not where they marked none or a pass that went elsewhere; a pass
  whose end can't be seen is left out. A logistic regression (L2) says which pairs are passes.
- **kicker**: every player within `learn.reach_m` of the ball at a touch, described by their
  distance (and to the nearest), how it changes just before and after, whether they are behind
  the ball as it moves away, and their speed. The one the captain named is the kicker (our
  players: the captain names ours). A conditional logit (a softmax over the players near each
  touch) picks one.

Trained on the development matches' checked minutes (`learn.train`), checked there leaving each
minute out in turn, then trained on all of them and scored once on golden's (never trained or
tuned on) against the rules, the same way `saha events eval` scores them. Settings are fixed in
configs/events.yaml before golden is scored. Report in
data/reports/events/learn_<time>/results.json, into the accuracy history.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from saha_ml.events.config import EventsConfig, load_events_config
from saha_ml.paths import data_dir, git_commit

PASS_FEATURES = (
    "travel_m", "dt_s", "speed_mps", "fastest_mps", "seen_share", "air_share", "change_a",
    "change_b", "kick_a", "kick_b", "dist_a", "dist_b", "margin_a", "dribbled_before",
)  # fmt: skip
KICKER_FEATURES = (
    "dist_m", "past_nearest_m", "nearest", "away_after_m", "closer_before_m", "behind", "speed",
)  # fmt: skip


@dataclass
class Stage:
    """One match as the events stage sees it, plus the captain's labels."""

    match_id: str
    fps: float
    m: dict[str, Any]
    touches: list[Any]
    events: list[Any]
    windows: list[tuple[float, float]]  # the minutes the passes were checked in
    passes: list[tuple[float, str]]  # (kick time, outcome: complete, intercepted, out or "")
    named: list[tuple[float, str]]  # our labelled passes with a name: (kick time, player)
    touch_windows: list[tuple[float, float]]
    touch_names: list[tuple[float, str]]  # touches the captain named: (time, player)

    def window(self, t: float, touch: bool = False) -> int | None:
        ws = self.touch_windows if touch else self.windows
        return next((k for k, (a, b) in enumerate(ws) if a <= t < b), None)


def load_stage(match_id: str, cfg: EventsConfig) -> Stage:
    from saha_ml.events.chains import build_events
    from saha_ml.events.detect import detect_touches
    from saha_ml.events.labels import load_labels, load_passes, outcomes
    from saha_ml.events.run import load_match

    m = load_match(match_id, cfg)
    fps, pitch = m["fps"], m["pitch"]

    def near_boards(x: float, y: float, margin: float) -> bool:
        return bool(pitch.past_boards(x, y) > -margin)

    touches, rebounds = detect_touches(m["ball"], m["people"], cfg, fps, near_boards)
    events = build_events(touches, rebounds, m["ball"], m["sides"], m["geo"], cfg, fps, near_boards)
    labels, plabels = load_labels(match_id) or {}, load_passes(match_id) or {}
    done = [w for w in labels.get("windows", []) if w.get("done")]
    pdone = [w for w in plabels.get("windows", []) if w.get("done")]
    twin = [(w["start_s"], w["end_s"]) for w in done]
    win = lambda t, ws: next((k for k, (a, b) in enumerate(ws) if a <= t < b), None)  # noqa: E731
    items = [dict(it, window=win(it["t"], twin)) for it in labels.get("items", [])]
    items = [it for it in items if it["window"] is not None]
    if pdone:  # the pass check, as `saha events eval` scores it
        pwin = [(w["start_s"], w["end_s"]) for w in pdone]
        p_items = [it for it in plabels["items"] if win(it["t"], pwin) is not None]
        passes = [(it["t"], it["outcome"]) for it in p_items]
    else:  # the touches marked pass, the outcome from the next touch
        pwin = twin
        outs = outcomes(items)
        p_items = [items[k] for k in sorted(outs)]
        passes = [(items[k]["t"], outs[k] or "") for k in sorted(outs)]
    named = [(it["t"], it["player"]) for it in p_items if it["team"] == "ours" and it.get("player")]
    by_captain = [(w.get("by") or "captain") == "captain" for w in done]
    touch_names = [
        (it["t"], it["player"])
        for it in items
        if it["kind"] == "touch" and it.get("player") and it["team"] == "ours"
        and (it.get("by") == "captain" or by_captain[it["window"]])
    ]  # fmt: skip
    return Stage(match_id, fps, m, touches, events, pwin, passes, named, twin, touch_names)


# --- features -------------------------------------------------------------------------------


def pass_candidates(s: Stage, cfg: EventsConfig) -> list[dict[str, Any]]:
    """Consecutive linked touches by two players of one team, with the features above."""
    from saha_ml.events.chains import linked
    from saha_ml.events.detect import velocity

    ball, fps = s.m["ball"], s.fps
    vx, vy = velocity(ball, cfg.ball.velocity_half_window, fps)
    speed = np.hypot(vx, vy)
    out = []
    for i, (a, b) in enumerate(zip(s.touches, s.touches[1:], strict=False)):
        if a.team not in ("A", "B") or b.team != a.team or a.person == b.person:
            continue
        if not linked(ball, a, b, cfg, fps):
            continue
        dt = max((b.frame - a.frame) / fps, 1 / fps)
        travel = float(np.hypot(b.x - a.x, b.y - a.y))
        seg = slice(a.frame, b.frame + 1)
        fast = speed[seg]
        out.append({
            "i": i, "t": a.frame / fps, "team": a.team, "person": a.person, "to": b.person,
            "x": [travel, dt, travel / dt, float(np.nanmax(fast)) if np.isfinite(fast).any() else 0.0,
                  float(ball.valid[seg].mean()), float((ball.known[seg] & ~ball.valid[seg]).mean()),
                  a.change, b.change, float(a.kind == "kick"), float(b.kind == "kick"), a.dist, b.dist,
                  min(a.second - a.dist, 3.0),
                  float(i > 0 and s.touches[i - 1].person == a.person)],
        })  # fmt: skip
    return out


def kicker_candidates(s: Stage, cfg: EventsConfig, touch: Any) -> list[dict[str, Any]]:
    """The players within reach of the ball at a touch (the rules' toucher always among them)."""
    ball, pe, fps = s.m["ball"], s.m["people"], s.fps
    f = touch.frame
    k = max(1, round(cfg.learn.look_s * fps))
    n = len(ball.x)

    def ball_at(g: int) -> tuple[float, float]:
        g = min(max(g, 0), n - 1)
        return (ball.x[g], ball.y[g]) if np.isfinite(ball.x[g]) else (np.nan, np.nan)

    def where(person: str, g: int) -> tuple[float, float]:
        sl = pe.at(g)
        hit = np.flatnonzero(pe.person[sl] == person)
        return (pe.x[sl][hit[0]], pe.y[sl][hit[0]]) if len(hit) else (np.nan, np.nan)

    bx, by = ball_at(f)
    if not np.isfinite(bx):
        bx, by = touch.x, touch.y
    sl = pe.at(f)
    rows = [r for r in range(sl.start, sl.stop) if pe.team[r] in ("A", "B")]
    dist = {r: float(np.hypot(pe.x[r] - bx, pe.y[r] - by)) for r in rows}
    near = [r for r in rows if dist[r] <= cfg.learn.reach_m or pe.person[r] == touch.person]
    if not near:
        return []
    dmin = min(dist[r] for r in near)
    ax, ay = ball_at(f + k)
    move = np.array([ax - bx, ay - by])
    move = (
        move / np.linalg.norm(move)
        if np.all(np.isfinite(move)) and np.linalg.norm(move) > 0.2
        else None
    )
    out = []
    for r in near:
        p = str(pe.person[r])
        d0 = dist[r]
        px1, py1 = where(p, f + k)
        px0, py0 = where(p, f - k)
        bx0, by0 = ball_at(f - k)
        after = float(np.hypot(px1 - ax, py1 - ay) - d0)
        before = float(d0 - np.hypot(px0 - bx0, py0 - by0))
        rel = np.array([bx - pe.x[r], by - pe.y[r]])
        behind = (
            float(rel @ move / np.linalg.norm(rel))
            if move is not None and np.linalg.norm(rel) > 0.05
            else np.nan
        )
        spd = float(pe.speed[r]) if pe.speed is not None else np.nan
        out.append({"person": p, "team": str(pe.team[r]),
                    "x": [d0, d0 - dmin, float(d0 == dmin), after, before, behind, spd]})  # fmt: skip
    return out


# --- models ---------------------------------------------------------------------------------


@dataclass
class Scaler:
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        mu = np.nanmean(x, 0)
        sd = np.nanstd(x, 0)
        return cls(np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)  # unknown: the average


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float) -> tuple[Scaler, np.ndarray]:
    sc = Scaler.fit(x)
    z = np.c_[np.ones(len(x)), sc(x)]

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        s = z @ w
        reg = np.r_[0.0, w[1:]]
        return (float(np.sum(np.logaddexp(0, s) - y * s) + 0.5 * l2 * reg @ reg),
                z.T @ (expit(s) - y) + l2 * reg)  # fmt: skip

    w = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    return sc, w


def predict_logistic(model: tuple[Scaler, np.ndarray], x: np.ndarray) -> np.ndarray:
    sc, w = model
    return expit(np.c_[np.ones(len(x)), sc(x)] @ w)


def fit_choice(groups: list[np.ndarray], picks: list[int], l2: float) -> tuple[Scaler, np.ndarray]:
    """A conditional logit: one score per candidate, a softmax within each group."""
    sc = Scaler.fit(np.vstack(groups))
    zs = [sc(g) for g in groups]

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        total, grad = 0.5 * l2 * w @ w, l2 * w
        for z, j in zip(zs, picks, strict=True):
            s = z @ w
            p = np.exp(s - logsumexp(s))
            total += float(logsumexp(s) - s[j])
            grad = grad + z.T @ p - z[j]
        return total, grad

    w = minimize(loss, np.zeros(zs[0].shape[1]), jac=True, method="L-BFGS-B").x
    return sc, w


def pick(model: tuple[Scaler, np.ndarray], group: np.ndarray) -> int:
    sc, w = model
    return int(np.argmax(sc(group) @ w))


# --- training data and scores ---------------------------------------------------------------


def pass_rows(s: Stage, cfg: EventsConfig) -> list[dict[str, Any]]:
    """Candidates in the checked minutes, each with y: 1 a pass to a teammate, 0 not, None (left
    out) where the labelled pass's end can't be seen."""
    from saha_ml.events.evaluate import match_times

    cands = [c for c in pass_candidates(s, cfg) if s.window(c["t"]) is not None]
    pairs = dict(match_times([c["t"] for c in cands], [t for t, _ in s.passes],
                             cfg.eval.event_tolerance_s))  # fmt: skip
    for k, c in enumerate(cands):
        c["window"] = s.window(c["t"])
        out = s.passes[pairs[k]][1] if k in pairs else "none"
        c["y"] = None if out == "" else float(out == "complete")
    return cands


def kicker_rows(s: Stage, cfg: EventsConfig) -> list[dict[str, Any]]:
    """Labelled named touches matched to the stage's: the players near it and the one named."""
    from saha_ml.events.evaluate import match_times

    ts = [t for t in s.touches if s.window(t.frame / s.fps, touch=True) is not None]
    pairs = match_times([t.frame / s.fps for t in ts], [t for t, _ in s.touch_names],
                        cfg.eval.touch_tolerance_s)  # fmt: skip
    rows = []
    for i, j in pairs:
        cands = kicker_candidates(s, cfg, ts[i])
        if not cands:
            continue
        label = s.touch_names[j][1]
        names = [c["person"] for c in cands]
        rows.append({
            "t": ts[i].frame / s.fps, "window": s.window(ts[i].frame / s.fps, touch=True),
            "label": label, "rules": ts[i].person, "names": names,
            "x": np.array([c["x"] for c in cands], float),
            "pick": names.index(label) if label in names else None,
        })  # fmt: skip
    return rows


def completed(pred_t: list[float], s: Stage, cfg: EventsConfig) -> dict[str, Any]:
    """Passes to a teammate found and right, as `saha events eval` scores them."""
    from saha_ml.events.evaluate import pass_scores

    pe = [{"t": t, "outcome": "complete"} for t in pred_t]
    return pass_scores(pe, s.passes, cfg.eval.event_tolerance_s)["completed"]


def rules_passes(s: Stage) -> list[float]:
    return [e.frame / s.fps for e in s.events
            if e.type == "pass" and e.outcome == "complete" and s.window(e.frame / s.fps) is not None]  # fmt: skip


def kicker_right(rows: list[dict[str, Any]], chosen: list[str]) -> dict[str, Any]:
    ok = [c == r["label"] for r, c in zip(rows, chosen, strict=True)]
    return {"right": sum(ok) / len(ok) if ok else None, "checked": len(ok)}


def run_learn(*, golden: bool = True, log: Callable[[str], None] = print) -> Path:
    """`golden`: False while building it (development only, golden not scored)."""
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_events_config()
    lc = cfg.learn
    if lc is None:
        raise RuntimeError("no `learn` settings in configs/events.yaml")
    test_ids = [g for g in golden_matches() if g not in lc.train] if golden else []
    train = {m: load_stage(m, cfg) for m in lc.train}
    tests = {}
    for g in test_ids:
        try:
            tests[g] = load_stage(g, cfg)
        except FileNotFoundError:
            continue
    report: dict[str, Any] = {"settings": lc.model_dump(), "features": {
        "passes": list(PASS_FEATURES), "kicker": list(KICKER_FEATURES)}}  # fmt: skip

    # passes: leave each checked minute out on the development matches, then golden once
    rows = {m: pass_rows(s, cfg) for m, s in train.items()}
    dev: dict[str, Any] = {}
    for m, s in train.items():
        pred: list[float] = []
        for w in range(len(s.windows)):
            fit = [r for mm, rr in rows.items() for r in rr
                   if r["y"] is not None and not (mm == m and r["window"] == w)]  # fmt: skip
            model = fit_logistic(np.array([r["x"] for r in fit]), np.array([r["y"] for r in fit]),
                                 lc.l2)  # fmt: skip
            held = [r for r in rows[m] if r["window"] == w]
            if held:
                p = predict_logistic(model, np.array([r["x"] for r in held]))
                pred += [r["t"] for r, q in zip(held, p, strict=True) if q >= lc.threshold]
        dev[m] = {"rules": completed(rules_passes(s), s, cfg), "learned": completed(pred, s, cfg),
                  "candidates": len(rows[m]),
                  "positives": sum(1 for r in rows[m] if r["y"] == 1)}  # fmt: skip
    fit = [r for rr in rows.values() for r in rr if r["y"] is not None]
    pmodel = fit_logistic(np.array([r["x"] for r in fit]), np.array([r["y"] for r in fit]), lc.l2)
    report["passes"] = {"development": dev, "trained_on": len(fit),
                        "trained_positives": int(sum(r["y"] for r in fit)),
                        "weights": dict(zip(("bias", *PASS_FEATURES), map(float, pmodel[1]), strict=True))}  # fmt: skip

    # kicker
    krows = {m: kicker_rows(s, cfg) for m, s in train.items()}
    kdev: dict[str, Any] = {}
    for m, s in train.items():
        chosen: list[str] = []
        for w in range(len(s.touch_windows)):
            fit_k = [r for mm, rr in krows.items() for r in rr
                     if r["pick"] is not None and not (mm == m and r["window"] == w)]  # fmt: skip
            held = [r for r in krows[m] if r["window"] == w]
            if not held:
                continue
            km = fit_choice([r["x"] for r in fit_k], [r["pick"] for r in fit_k], lc.l2)
            chosen += [r["names"][pick(km, r["x"])] for r in held]
        ordered = [r for w in range(len(s.touch_windows)) for r in krows[m] if r["window"] == w]
        kdev[m] = {"rules": kicker_right(ordered, [r["rules"] for r in ordered]),
                   "learned": kicker_right(ordered, chosen),
                   "label_not_near": sum(1 for r in ordered if r["pick"] is None)}  # fmt: skip
    fit_k = [r for rr in krows.values() for r in rr if r["pick"] is not None]
    kmodel = fit_choice([r["x"] for r in fit_k], [r["pick"] for r in fit_k], lc.l2)
    report["kicker"] = {"development": kdev, "trained_on": len(fit_k),
                        "weights": dict(zip(KICKER_FEATURES, map(float, kmodel[1]), strict=True))}  # fmt: skip

    # golden, once: passes, the kicker, and the passer of our named passes
    test: dict[str, Any] = {}
    for g, s in tests.items():
        cands = [c for c in pass_candidates(s, cfg) if s.window(c["t"]) is not None]
        p = predict_logistic(pmodel, np.array([c["x"] for c in cands])) if cands else np.zeros(0)
        learned = [c for c, q in zip(cands, p, strict=True) if q >= lc.threshold]
        kr = kicker_rows(s, cfg)
        test[g] = {
            "passes": {"rules": completed(rules_passes(s), s, cfg),
                       "learned": completed([c["t"] for c in learned], s, cfg)},
            "kicker": {"rules": kicker_right(kr, [r["rules"] for r in kr]),
                       "learned": kicker_right(kr, [r["names"][pick(kmodel, r["x"])] for r in kr]),
                       "label_not_near": sum(1 for r in kr if r["pick"] is None)},
        }  # fmt: skip
    report["golden"] = test
    stamp = datetime.now(UTC)
    report |= {"train": list(lc.train), "created_at": stamp.isoformat(timespec="seconds"),
               "git_commit": git_commit()}  # fmt: skip
    out = (
        data_dir()
        / "reports"
        / "events"
        / f"learn{'' if golden else '_dev'}_{stamp:%Y%m%dT%H%M%SZ}"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    for where, block in [("development (each minute left out)", dev), ("golden", {
            g: v["passes"] for g, v in test.items()})]:  # fmt: skip
        for m, v in block.items():
            r, lr = v["rules"], v["learned"]
            log(
                f"{m} {where}: passes to a teammate: rules right {pct(r['precision'])} found "
                f"{pct(r['recall'])}; learned right {pct(lr['precision'])} found {pct(lr['recall'])}"
            )
    for where, block in [
        ("development", kdev),
        ("golden", {g: v["kicker"] for g, v in test.items()}),
    ]:
        for m, v in block.items():
            log(
                f"{m} {where}: who touched it: rules (nearest) {pct(v['rules']['right'])}, learned "
                f"{pct(v['learned']['right'])} ({v['rules']['checked']} named touches)"
            )
    log(f"report {out / 'results.json'}")
    from saha_ml.progress import sync

    sync(log)
    return out
