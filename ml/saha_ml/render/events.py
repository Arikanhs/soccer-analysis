"""`saha render events <match>`: the events stage's view beside the real footage (M5).

The captain asked to see the model's predictions next to the footage, to spot what to improve.
Left, the match video with the people the events stage uses (boxes in their team's colour, our
named players' names) and the ball where the track stage saw it. Right, the pitch from above as
the stage sees it: everyone kept, the ball (and its last second), each touch as a flash at the
toucher and each pass as an arrow from the kick to the teammate's touch. Below, the events as
they come, newest on top.

Where the captain checked the minute (`saha review events`, labels/events.json; passes from
labels/passes.json where checked there), each event is coloured against their labels, matched
the way `saha events eval` matches them: green right, red extra (the captain has none), cyan the
right moment given to the wrong player of ours, and orange the captain's that the stage missed
(shown at their time, at the player's spot where they named one). Elsewhere events are white.

With no time range, the captain's checked minutes one after another
(data/matches/<id>/review/events_checked.mp4), else that range (events_<start>s.mp4). Never in
git: names and frames.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.media import MediaError, tool
from saha_ml.quality.run import match_dir
from saha_ml.render.minimap import BALL, BALL_LOST, MARKINGS, Minimap, _dashed, _dot
from saha_ml.render.tracks import _clock

PANEL_W = 960  # each half of the frame
LOG_H = 150  # the events list under both halves
RIGHT, EXTRA, MISSED, WRONG, UNCHECKED = "right", "extra", "missed", "wrong player", ""
COLOURS = {  # BGR
    RIGHT: (90, 205, 90), EXTRA: (70, 70, 235), MISSED: (0, 150, 255), WRONG: (230, 210, 0),
    UNCHECKED: (235, 235, 235),
}  # fmt: skip
TOUCH_S, PASS_AFTER_S, BANNER_S = 0.7, 1.0, 1.6


def ascii_text(text: str) -> str:
    """OpenCV draws ASCII only: Turkish letters without their marks."""
    text = text.replace("ı", "i").replace("İ", "I")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if ord(c) < 128)


@dataclass
class Shown:
    """One event on screen: the stage's or a missed label."""

    kind: str  # touch, pass, shot, goal
    t: float
    status: str
    text: str
    frame: int
    until: int
    xy: tuple[float, float] | None = None
    end: tuple[float, float] | None = None
    person: str | None = None  # whose box to ring on the video


def _label_events(match_id: str) -> tuple[list[tuple[float, float]], dict[str, list[dict]]]:
    """The captain's checked minutes and their touches, passes and shots (as `saha events eval`
    reads them)."""
    from saha_ml.events.labels import GOAL, TOUCH, load_labels, load_passes, outcomes

    labels, plabels = load_labels(match_id) or {}, load_passes(match_id) or {}
    done = [w for w in labels.get("windows", []) if w.get("done")]
    pdone = [w for w in plabels.get("windows", []) if w.get("done")]
    windows = [(w["start_s"], w["end_s"]) for w in done]
    win = lambda t, ws: next((k for k, (a, b) in enumerate(ws) if a <= t < b), None)  # noqa: E731
    items = [dict(it, window=win(it["t"], windows)) for it in labels.get("items", [])]
    items = [it for it in items if it["window"] is not None]
    out: dict[str, list[dict]] = {
        "touch": [it for it in items if it["kind"] == TOUCH],
        "shot": [it for it in items if it["kind"] == TOUCH and it.get("action") == "shot"],
        "goal": [it for it in items if it["kind"] == GOAL],
    }
    if pdone:
        pw = [(w["start_s"], w["end_s"]) for w in pdone]
        out["pass"] = [it for it in plabels["items"] if win(it["t"], pw) is not None]
        windows = sorted(set(windows) | set(pw))
    else:
        outs = outcomes(items)
        out["pass"] = [dict(items[k], outcome=o or "") for k, o in sorted(outs.items())]
    return windows, out


def _events(match_id: str, fps: float, named: set[str], windows: list[tuple[float, float]],
            labels: dict[str, list[dict]], tol_touch: float, tol_event: float,
            where: Callable[[str, int], tuple[float, float] | None]) -> list[Shown]:  # fmt: skip
    """The stage's touches, passes and shots with their status against the labels, and the
    labels it missed."""
    from saha_ml.events.evaluate import match_times
    from saha_ml.events.run import EVENTS, TOUCHES, events_dir

    folder = events_dir(match_id)
    touches = pq.read_table(folder / TOUCHES).to_pylist()
    evs = pq.read_table(folder / EVENTS).to_pylist()
    checked = lambda t: any(a <= t < b for a, b in windows)  # noqa: E731
    who = lambda p: ascii_text(p) if p in named else "(ours, no name)" if p else "?"  # noqa: E731
    shown: list[Shown] = []

    def compare(pred: list[dict], lab: list[dict], tol: float, ok: Callable[[dict], bool | None]
                ) -> tuple[dict[int, str], list[dict]]:  # fmt: skip
        """Each checked prediction's status, and the labels none matched (`ok`: None where the
        label can't say, as a pass whose end wasn't seen)."""
        idx = [i for i, e in enumerate(pred) if checked(e["t"])]
        pairs = match_times([pred[i]["t"] for i in idx], [it["t"] for it in lab], tol)
        status = {i: EXTRA for i in idx}
        for a, j in pairs:
            verdict = ok(lab[j])
            status[idx[a]] = UNCHECKED if verdict is None else RIGHT if verdict else EXTRA
            player = lab[j].get("player")
            if status[idx[a]] == RIGHT and player and pred[idx[a]].get("person") != player:
                status[idx[a]] = WRONG
        got = {j for _, j in pairs}
        return status, [it for j, it in enumerate(lab) if j not in got]

    for t in touches:
        t["t"] = t["frame"] / fps
    st, missed = compare(touches, labels.get("touch", []), tol_touch, lambda it: True)
    for i, t in enumerate(touches):
        shown.append(Shown("touch", t["t"], st.get(i, UNCHECKED), f"touch  {who(t['person'])}",
                           t["frame"], t["frame"] + round(TOUCH_S * fps), (t["x_m"], t["y_m"]),
                           person=t["person"]))  # fmt: skip
    for it in missed:
        shown.append(_missed("touch", it, fps, where))

    passes = [e for e in evs if e["type"] == "pass" and e["outcome"] == "complete"]
    lab_p = labels.get("pass", [])
    st, _ = compare(
        passes,
        lab_p,
        tol_event,
        lambda it: None if not it.get("outcome") else it["outcome"] == "complete",
    )
    for i, e in enumerate(passes):
        end = e["frame_end"] if e["frame_end"] is not None else e["frame"]
        shown.append(Shown(
            "pass", e["t"], st.get(i, UNCHECKED),
            f"PASS  {who(e['person'])} -> {who(e['recipient'])}", e["frame"],
            end + round(PASS_AFTER_S * fps), (e["x_m"], e["y_m"]),
            (e["end_x_m"], e["end_y_m"]) if e["end_x_m"] is not None else None, e["person"],
        ))  # fmt: skip
    # the captain's passes to a teammate the stage didn't give as one
    idx = [i for i, e in enumerate(passes) if checked(e["t"])]
    got = {j for _, j in match_times([passes[i]["t"] for i in idx], [it["t"] for it in lab_p],
                                     tol_event)}  # fmt: skip
    for j, it in enumerate(lab_p):
        if j not in got and it.get("outcome") == "complete":
            shown.append(_missed("pass", it, fps, where))

    shots = [e for e in evs if e["type"] == "shot"]
    st, missed = compare(shots, labels.get("shot", []), tol_event, lambda it: True)
    for i, e in enumerate(shots):
        goal = e["outcome"] == "goal"
        shown.append(Shown("goal" if goal else "shot", e["t"], st.get(i, UNCHECKED),
                           f"{'GOAL' if goal else 'SHOT'}  {who(e['person'])}", e["frame"],
                           e["frame"] + round(BANNER_S * fps), (e["x_m"], e["y_m"]),
                           person=e["person"]))  # fmt: skip
    for it in missed:
        shown.append(_missed("shot", it, fps, where))
    for it in labels.get("goal", []):
        shown.append(_missed("goal", it, fps, where, said="goal (the captain's)"))
    return sorted(shown, key=lambda s: s.t)


def _missed(kind: str, it: dict, fps: float, where: Callable, said: str | None = None) -> Shown:
    f = round(it["t"] * fps)
    player = it.get("player")
    team = {"ours": "ours", "theirs": "theirs"}.get(it.get("team") or "", "")
    text = said or f"MISSED {kind}  " + (ascii_text(player) if player else team or "?")
    return Shown(kind, it["t"], MISSED, text, f, f + round(BANNER_S * fps),
                 where(player, f) if player else None)  # fmt: skip


def render_events(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.events.config import load_events_config
    from saha_ml.events.run import load_match
    from saha_ml.ingest.sampler import read_frame
    from saha_ml.pitch.positions import BALL as BALL_FILE
    from saha_ml.pitch.positions import positions_dir
    from saha_ml.team.assign import load_teams, team_colours
    from saha_ml.track.tracking import track_dir

    cfg = load_events_config()
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    size = (meta.video.width, meta.video.height)
    m = load_match(match_id, cfg)
    pe, pitch = m["people"], m["pitch"]
    named = set(m["named"])
    boxes = pq.read_table(track_dir(match_id) / "tracks.parquet",
                          columns=["x1", "y1", "x2", "y2"]).to_pydict()  # fmt: skip
    teams = load_teams(match_id)
    team_bgr = {k: v[::-1] for k, v in team_colours(teams[1]).items()} if teams else {}

    def where(person: str, frame: int) -> tuple[float, float] | None:
        sl = pe.at(frame)
        hit = np.flatnonzero(pe.person[sl] == person)
        return (float(pe.x[sl][hit[0]]), float(pe.y[sl][hit[0]])) if len(hit) else None

    windows, labels = _label_events(match_id)
    if start_s is None:
        if not windows:
            raise RuntimeError(f"{match_id}: no checked minutes; give --start and --duration")
        ranges = [(round(a * fps), round(b * fps)) for a, b in windows]
        name = "events_checked.mp4"
    else:
        first = round(start_s * fps)
        ranges = [(first, first + round((duration_s or 60.0) * fps))]
        name = f"events_{round(start_s)}s.mp4"
    shown = _events(match_id, fps, named, windows, labels, cfg.eval.touch_tolerance_s,
                    cfg.eval.event_tolerance_s, where)  # fmt: skip
    tb = pq.read_table(track_dir(match_id) / "ball.parquet",
                       columns=["frame", "img_x", "img_y", "interpolated", "in_gap"]).to_pydict()  # fmt: skip
    img_ball = {f: (x, y, interp) for f, x, y, interp, gap in zip(
        tb["frame"], tb["img_x"], tb["img_y"], tb["interpolated"], tb["in_gap"], strict=True)
        if not gap and x is not None and np.isfinite(x)}  # fmt: skip
    b = pq.read_table(positions_dir(match_id) / BALL_FILE).to_pydict()
    ball = {f: (x, y, up, not s) for f, x, y, up, s in zip(
        b["frame"], b["x_m"], b["y_m"], b["in_air"], b["seen"], strict=True)
        if x is not None and np.isfinite(x)}  # fmt: skip
    sights = {f: line for f, *line in zip(
        b["frame"], b["sight_x0_m"], b["sight_y0_m"], b["sight_x1_m"], b["sight_y1_m"], strict=True)
        if line[0] is not None and np.isfinite(line[0])}  # fmt: skip

    scale = PANEL_W / size[0]
    vid_h = round(size[1] * scale / 2) * 2
    mini = Minimap(pitch, PANEL_W)
    mini.base[-mini.legend_px :] = mini.base[0, 0]  # its own key is under both halves
    body_h = max(vid_h, mini.height)
    out_w, out_h = 2 * PANEL_W, body_h + LOG_H
    out_dir = match_dir(match_id) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path, tmp_path = out_dir / name, out_dir / f"{name}.tmp.mp4"
    cmd = [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", meta.video.fps,
        "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(tmp_path),
    ]  # fmt: skip
    font = cv2.FONT_HERSHEY_SIMPLEX
    trail = max(1, round(fps))
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    started = time.monotonic()
    counts = {s: sum(1 for e in shown if e.status == s and e.kind in ("touch", "pass"))
              for s in (RIGHT, EXTRA, MISSED, WRONG)}  # fmt: skip
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        assert proc.stdin is not None
        try:
            for part, (first, last) in enumerate(ranges):
                image = read_frame(capture, first)
                last_rows = slice(0, 0)
                for frame in range(first, last):
                    if frame > first:
                        ok, image = capture.read()
                        if not ok:
                            break
                    canvas = np.zeros((out_h, out_w, 3), np.uint8)
                    video = cv2.resize(image, (PANEL_W, vid_h), interpolation=cv2.INTER_AREA)
                    board = mini.base.copy()
                    for line in mini.lines:
                        cv2.polylines(board, [line], False, MARKINGS, 1, cv2.LINE_AA)
                    rows = pe.at(frame)
                    if rows.stop > rows.start:
                        last_rows = rows
                    active = [e for e in shown if e.frame <= frame <= e.until]
                    flash = round(TOUCH_S * fps)
                    ringed = {
                        e.person: COLOURS[e.status]
                        for e in active  # the kicker, briefly
                        if e.person and (e.kind != "pass" or frame <= e.frame + flash)
                    }
                    for r in range(last_rows.start, last_rows.stop):
                        colour = team_bgr.get(str(pe.team[r]), (200, 200, 200))
                        person = str(pe.person[r])
                        x1, y1, x2, y2 = (round(boxes[k][int(pe.row[r])] * scale)
                                          for k in ("x1", "y1", "x2", "y2"))  # fmt: skip
                        cv2.rectangle(video, (x1, y1), (x2, y2), colour, 2)
                        if person in ringed:
                            cv2.rectangle(
                                video, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), ringed[person], 3
                            )
                        label = ascii_text(person) if person in named else ""
                        if label:
                            cv2.putText(video, label, (x1, max(12, y1 - 6)), font, 0.45,
                                        (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
                            cv2.putText(video, label, (x1, max(12, y1 - 6)), font, 0.45, colour,
                                        1, cv2.LINE_AA)  # fmt: skip
                        c = mini.px((float(pe.x[r]), float(pe.y[r])))
                        _dot(board, c, colour, True)
                        if label:
                            cv2.putText(board, label, (c[0] + 8, c[1] - 6), font, 0.4,
                                        (235, 235, 235), 1, cv2.LINE_AA)  # fmt: skip
                    if frame in img_ball:
                        x, y, interp = img_ball[frame]
                        cv2.circle(video, (round(x * scale), round(y * scale)), 9, BALL,
                                   1 if interp else 2, cv2.LINE_AA)  # fmt: skip
                    path = [ball[f][:2] for f in range(frame - trail, frame + 1) if f in ball]
                    if len(path) > 1:
                        cv2.polylines(board, [mini.px(np.array(path))], False, BALL, 1, cv2.LINE_AA)
                    if frame in sights:
                        x0, y0, x1, y1 = sights[frame]
                        _dashed(board, mini.px((x0, y0)), mini.px((x1, y1)), BALL)
                    if frame in ball:
                        x, y, up, lost = ball[frame]
                        cv2.circle(board, mini.px((x, y)), 8 if up or lost else 5,
                                   BALL_LOST if lost else BALL, 2 if up or lost else -1, cv2.LINE_AA)  # fmt: skip
                    for e in active:
                        colour = COLOURS[e.status]
                        if e.kind == "pass" and e.xy and e.end:
                            cv2.arrowedLine(board, mini.px(e.xy), mini.px(e.end), colour, 3,
                                            cv2.LINE_AA, tipLength=0.08)  # fmt: skip
                        elif e.xy:
                            c = mini.px(e.xy)
                            if e.status == MISSED:
                                cv2.drawMarker(board, c, colour, cv2.MARKER_TILTED_CROSS, 18, 3)
                            else:
                                cv2.circle(board, c, 13, colour, 2, cv2.LINE_AA)
                    banners = [e for e in active if e.kind != "touch" or e.status == MISSED]
                    for k, e in enumerate(banners[-3:]):
                        text = e.text + (f"   [{e.status}]" if e.status else "")
                        (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
                        y = 30 + 34 * k
                        cv2.rectangle(video, (8, y - th - 8), (16 + tw, y + 8), (20, 20, 20), -1)
                        cv2.putText(
                            video, text, (12, y), font, 0.7, COLOURS[e.status], 2, cv2.LINE_AA
                        )
                    inside = any(a * fps <= frame < b_ * fps for a, b_ in windows)
                    head = f"{_clock(frame / fps)}   " + (
                        f"checked minute {part + 1} of {len(ranges)}"
                        if start_s is None
                        else "checked by the captain"
                        if inside
                        else "not checked: events in white"
                    )
                    cv2.putText(board, head, (6, 17), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    canvas[:vid_h, :PANEL_W] = video
                    canvas[: mini.height, PANEL_W:] = board
                    # the events list, newest on top, and the key
                    t_now = frame / fps
                    past = [e for e in shown if first <= e.frame <= frame and t_now - e.t < 20][-6:]
                    for k, e in enumerate(reversed(past)):
                        text = f"{_clock(e.t)}  {e.text}" + (f"   [{e.status}]" if e.status else "")
                        cv2.putText(canvas, text, (12, body_h + 22 + 20 * k), font, 0.5,
                                    COLOURS[e.status], 1, cv2.LINE_AA)  # fmt: skip
                    key = [(RIGHT, "right"), (EXTRA, "extra: the captain has none"),
                           (WRONG, "right moment, wrong player"), (MISSED, "missed: the captain's")]  # fmt: skip
                    for k, (s, text) in enumerate(key):
                        y = body_h + 22 + 22 * k
                        cv2.rectangle(canvas, (PANEL_W + 12, y - 11), (PANEL_W + 26, y + 3),
                                      COLOURS[s], -1)  # fmt: skip
                        cv2.putText(canvas, text, (PANEL_W + 34, y), font, 0.5, (220, 220, 220),
                                    1, cv2.LINE_AA)  # fmt: skip
                    cv2.putText(canvas, "touches: a ring on the player   passes: an arrow   "
                                "ball: yellow (hollow ring: in the air, grey: not seen)",
                                (PANEL_W + 12, body_h + 22 + 22 * 4 + 6), font, 0.45,
                                (180, 180, 180), 1, cv2.LINE_AA)  # fmt: skip
                    proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
        finally:
            capture.release()
            proc.stdin.close()
            code = proc.wait()
        if code != 0:
            errors.seek(0)
            raise MediaError(f"ffmpeg failed: {errors.read().decode(errors='replace')[-800:]}")
    tmp_path.replace(out_path)
    seconds = sum(b_ - a for a, b_ in ranges) / fps
    log(f"{match_id}: touches and passes {counts}; rendered {seconds:.0f} s in "
        f"{time.monotonic() - started:.0f} s: {out_path}")  # fmt: skip
    return out_path
