"""`saha render identities <match>`: review video of who is who, as a new match gets it.

Each person on the turf is boxed with the name suggested for their identity-stage group (looks
and shirt numbers from the other matches only, with the models taught without this match, before
any fixing: what the review page opens with). Where the captain saved identities, the box is
coloured by whether that name is right: green right, yellow a choice of players that includes
the right one, red wrong (or one of ours filed under the other team), grey no name yet; the
right name follows "is" where the suggestion isn't it. Opponents are thin blue, the referee thin
pink, pieces the captain binned as two people white. The top bar keeps the tally of our players'
boxes so far. Player names: written to data/matches/<id>/review/identities_<start>s.mp4 only
(never in git)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.media import MediaError, tool
from saha_ml.quality.run import match_dir
from saha_ml.track.config import load_track_config
from saha_ml.track.tracking import track_dir

RIGHT, CHOICE, WRONG, BLANK = (60, 200, 60), (0, 210, 255), (40, 40, 235), (170, 170, 170)
OPPONENT, REFEREE = (230, 140, 40), (230, 90, 230)
MIXED_COLOUR = UNCHECKED = (255, 255, 255)
OTHER, OURS_UNNAMED = "other", "ours?"


def _clock(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def _label(canvas: np.ndarray, text: str, x: int, y: int, colour: tuple[int, int, int]) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    y = max(th + 4, y)
    cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 4, y + base - 2), (0, 0, 0), -1)
    cv2.putText(canvas, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)


def box_call(
    team_is_ours: bool, truth: str | None, name: str | None, options: tuple[str, ...]
) -> tuple[str, str]:
    """(kind, text) for one of our team's boxes, or one the captain says is ours. kind: right,
    choice, wrong (another player's name), other_team (one of ours filed under the other team),
    blank, or unchecked (no saved identity); truth: the captain's name, OTHER, OURS_UNNAMED, or
    None."""
    ours_truth = truth not in (None, OTHER, OURS_UNNAMED)
    if not team_is_ours:
        return "other_team", f"opponent? is {truth}"
    shown = name or (" / ".join(options) + " ?" if options else "?")
    if truth is None or truth == OURS_UNNAMED:
        return "unchecked", shown
    if not ours_truth:  # an opponent or the referee filed under our team
        return ("wrong", f"{shown} is not ours") if name else ("blank", f"{shown} not ours")
    if name == truth:
        return "right", shown
    if name:
        return "wrong", f"{shown} is {truth}"
    if truth in options:
        return "choice", shown
    return "blank", f"? is {truth}"


KINDS = ("right", "choice", "wrong", "other_team", "blank")


def identity_boxes(
    match_id: str, first: int, last: int
) -> tuple[dict[int, list[dict]], Counter[str]]:
    """Per frame in [first, last), the boxes on the turf with their kind and label, and the
    tally of KINDS over our named players' boxes (the captain's saves)."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.evaluate import MIXED
    from saha_ml.identity.gallery import suggest_names
    from saha_ml.identity.group import BOXES, PIECES
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.review.identities import labels_path
    from saha_ml.team.check import our_letter

    ours = our_letter(match_id)
    if ours is None:
        raise RuntimeError(f"{match_id}: no teams run with our team known")
    roster = load_roster()
    truth_of: dict[tuple[int, int], str] = {}
    labels_ours = None
    if labels_path(match_id).exists():
        labels = json.loads(labels_path(match_id).read_text())
        labels_ours = labels.get("ours")
        for g in labels["groups"]:
            team = g.get("team")
            if team == MIXED:
                who = MIXED
            elif team == labels_ours:
                who = canonical(g["name"], roster) if g.get("name") else OURS_UNNAMED
            else:
                who = OTHER
            for t, q in g["pieces"]:
                truth_of[(int(t), int(q))] = who
    pieces = pq.read_table(identity_dir(match_id) / PIECES, columns=["track_id", "piece", "team"])
    team_of = {
        (int(t), int(q)): team
        for t, q, team in zip(*(pieces[c].to_pylist() for c in pieces.column_names), strict=True)
    }
    suggested = suggest_names(match_id)
    ident = pq.read_table(
        identity_dir(match_id) / BOXES, columns=["frame", "track_id", "piece", "group"]
    )
    tracks = pq.read_table(
        track_dir(match_id) / "tracks.parquet",
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
    )
    kept = pq.read_table(match_dir(match_id) / "positions" / "people.parquet", columns=["kept"])[
        "kept"
    ].to_numpy(zero_copy_only=False)
    frames = tracks["frame"].to_numpy()
    if not (
        np.array_equal(frames, ident["frame"].to_numpy())
        and np.array_equal(tracks["track_id"].to_numpy(), ident["track_id"].to_numpy())
    ):
        raise RuntimeError(f"{match_id}: identity boxes and tracks are out of step; rerun stages")
    rows = np.flatnonzero((frames >= first) & (frames < last) & kept)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    tally: Counter[str] = Counter()
    track, piece, group = (ident[c].to_pylist() for c in ("track_id", "piece", "group"))
    box = {c: tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")}
    for r in rows:
        key = (int(track[r]), int(piece[r]))
        team, truth = team_of.get(key), truth_of.get(key)
        s = suggested.get(group[r], {}) if group[r] else {}
        name, options = s.get("name"), tuple(s.get("options") or ())
        is_ours = team == ours
        counted = False
        if truth == MIXED:
            kind, text = "mixed", "two people"
        elif is_ours or truth not in (None, OTHER, OURS_UNNAMED):
            kind, text = box_call(is_ours, truth, name, options)
            if truth not in (None, OTHER, OURS_UNNAMED):
                tally[kind] += 1
                counted = True
        else:
            kind, text = ("referee", "ref") if team == "referee" else ("opponent", "opp")
        by_frame[int(frames[r])].append(
            {"kind": kind, "text": text, "counted": counted, **{c: float(box[c][r]) for c in box}}
        )
    return by_frame, tally


def render_identities(
    match_id: str,
    *,
    start_s: float,
    duration_s: float = 60.0,
    log: Callable[[str], None] = print,
) -> tuple[Path, Counter[str]]:
    from saha_ml.ingest.sampler import read_frame

    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    first = round(start_s * fps)
    last = first + round(duration_s * fps)
    by_frame, tally = identity_boxes(match_id, first, last)
    colours = {
        "right": RIGHT, "choice": CHOICE, "wrong": WRONG, "other_team": WRONG, "blank": BLANK,
        "unchecked": UNCHECKED,
        "mixed": MIXED_COLOUR, "opponent": OPPONENT, "referee": REFEREE,
    }  # fmt: skip

    w = load_track_config().render.width
    scale = w / meta.video.width
    h = round(meta.video.height * scale / 2) * 2
    bar = 44
    out_dir = match_dir(match_id) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"identities_{round(first / fps)}s.mp4"
    tmp_path = out_dir / f"identities_{round(first / fps)}s.tmp.mp4"
    cmd = [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h + bar}", "-r", meta.video.fps,
        "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_path),
    ]  # fmt: skip
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    started = time.monotonic()
    running: Counter[str] = Counter()
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        assert proc.stdin is not None
        try:
            image = read_frame(capture, first)
            for frame in range(first, last):
                if frame > first:
                    ok, image = capture.read()
                    if not ok:
                        break
                canvas = np.zeros((h + bar, w, 3), np.uint8)
                canvas[bar:] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                for b in by_frame.get(frame, []):
                    x1, y1, x2, y2 = (round(b[k] * scale) for k in ("x1", "y1", "x2", "y2"))
                    y1, y2 = y1 + bar, y2 + bar
                    colour = colours[b["kind"]]
                    thin = b["kind"] in ("opponent", "referee")
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 1 if thin else 2)
                    _label(canvas, b["text"], x1, y1 - 2, colour)
                    if b["counted"]:
                        running[b["kind"]] += 1
                n = sum(running.values())
                pct = {k: (100 * running[k] / n if n else 0.0) for k in KINDS}
                cv2.putText(
                    canvas,
                    f"{match_id}  {_clock(frame / fps)}   names from the other matches only, "
                    "before any fixing.  White: not in your saves (unchecked)",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                )  # fmt: skip
                x = 6
                for k, text in (
                    ("right", f"right {pct['right']:.0f}%"),
                    ("choice", f"choice incl. right {pct['choice']:.0f}%"),
                    ("wrong", f"wrong name {pct['wrong']:.0f}%"),
                    ("other_team", f"put on other team {pct['other_team']:.0f}%"),
                    ("blank", f"no name {pct['blank']:.0f}%"),
                ):
                    cv2.putText(canvas, text, (x, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colours[k], 1)
                    x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 18
                cv2.putText(
                    canvas, "(our players, this clip so far)",
                    (x, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                )  # fmt: skip
                proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
        finally:
            capture.release()
            proc.stdin.close()
            code = proc.wait()
        if code != 0:
            errors.seek(0)
            raise MediaError(f"ffmpeg failed: {errors.read().decode(errors='replace')[-800:]}")
    tmp_path.replace(out_path)
    log(f"rendered {(last - first) / fps:.0f} s in {time.monotonic() - started:.0f} s: {out_path}")
    return out_path, tally
