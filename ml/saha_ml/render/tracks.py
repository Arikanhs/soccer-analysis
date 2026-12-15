"""`saha render tracks <match>`: review video of the detect and track stages.

Each person's box is coloured by its tracklet's role (player green, goalkeeper orange, referee
pink) and labeled with its track number. The ball from the ball step is circled: yellow where
it was seen, thin white where it was filled in across a short gap. Ball candidates the ball
step rejected (stray, or a second ball) get a small grey circle, so its choices can be
checked. Written to data/matches/<id>/review/tracks[_<start>s].mp4, at `render.width` pixels
wide (configs/track.yaml)."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.media import MediaError, tool
from saha_ml.quality.run import match_dir
from saha_ml.track.config import load_track_config
from saha_ml.track.detections import load_detections
from saha_ml.track.tracking import track_dir

ROLE_COLOURS = {"player": (80, 220, 80), "goalkeeper": (0, 160, 255), "referee": (255, 80, 255)}
BALL = (0, 230, 255)
FILLED = (255, 255, 255)
REJECTED = (150, 150, 150)


def _clock(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def render_tracks(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    cfg = load_track_config()
    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    dets = load_detections(match_id)
    if not dets.frames:
        raise RuntimeError(f"{match_id}: no detected frames")
    folder = track_dir(match_id)
    if not (folder / "tracks.parquet").exists():
        raise RuntimeError(f"{match_id}: run `saha run-match {match_id} --stage track` first")

    first = dets.frames[0] if start_s is None else round(start_s * fps)
    last = dets.frames[-1] + 1 if duration_s is None else first + round(duration_s * fps)
    first, last = max(first, dets.frames[0]), min(last, dets.frames[-1] + 1)
    if last <= first:
        raise RuntimeError("nothing detected in that time range")

    roles = {
        r["track_id"]: r["role"] for r in pq.read_table(folder / "tracklets.parquet").to_pylist()
    }
    people: dict[int, list[dict]] = defaultdict(list)
    for r in pq.read_table(folder / "tracks.parquet").to_pylist():
        if first <= r["frame"] < last:
            people[r["frame"]].append(r)
    balls: dict[int, dict] = {}
    for r in pq.read_table(folder / "ball.parquet").to_pylist():
        if first <= r["frame"] < last and r["img_x"] is not None:
            balls[r["frame"]] = r
    rejected: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for frame in range(first, last):
        chosen = balls.get(frame)
        for d in dets.by_frame.get(frame, []):
            if d.kind != "ball" or d.score < cfg.ball.start_score:
                continue
            if chosen is None or abs(d.box.cx - chosen["img_x"]) + abs(
                d.box.cy - chosen["img_y"]
            ) > max(d.box.w, d.box.h):
                rejected[frame].append((d.box.cx, d.box.cy))
    processed = set(dets.frames)

    w = cfg.render.width
    scale = w / meta.video.width
    h = round(meta.video.height * scale / 2) * 2
    out_dir = match_dir(match_id) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if start_s is None and duration_s is None else f"_{round(first / fps)}s"
    out_path = out_dir / f"tracks{suffix}.mp4"
    tmp_path = out_dir / f"tracks{suffix}.tmp.mp4"
    cmd = [
        tool("ffmpeg"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        meta.video.fps,
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "23",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    from saha_ml.ingest.sampler import read_frame

    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    started = time.monotonic()
    shown_people: list[dict] = []
    shown_ball: dict | None = None
    shown_rejected: list[tuple[float, float]] = []
    radius = max(6, round(12 * scale * meta.video.height / 1080))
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
                if frame in processed:  # between processed frames, keep the last boxes
                    shown_people, shown_ball = people.get(frame, []), balls.get(frame)
                    shown_rejected = rejected.get(frame, [])
                canvas = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                for r in shown_people:
                    colour = ROLE_COLOURS.get(roles.get(r["track_id"], ""), (255, 255, 255))
                    x1, y1, x2, y2 = (round(r[k] * scale) for k in ("x1", "y1", "x2", "y2"))
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
                    cv2.putText(
                        canvas,
                        str(r["track_id"]),
                        (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        colour,
                        2,
                    )
                for x, y in shown_rejected:
                    cv2.circle(
                        canvas, (round(x * scale), round(y * scale)), radius // 2, REJECTED, 1
                    )
                status = "-"
                if shown_ball is not None:
                    filled = shown_ball["interpolated"]
                    status = "filled" if filled else "seen"
                    centre = (
                        round(shown_ball["img_x"] * scale),
                        round(shown_ball["img_y"] * scale),
                    )
                    cv2.circle(
                        canvas, centre, radius, FILLED if filled else BALL, 1 if filled else 2
                    )
                cv2.rectangle(canvas, (0, 0), (w, 22), (0, 0, 0), -1)
                cv2.putText(
                    canvas,
                    f"{_clock(frame / fps)}  frame {frame}  people {len(shown_people)}  "
                    f"ball {status}",
                    (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )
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
    return out_path
