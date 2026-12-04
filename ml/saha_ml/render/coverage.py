"""The coverage review video: the proxy with each segment's status colour-coded, a timeline
of the whole match underneath, and the measures behind each decision.

Output: data/matches/<match_id>/review/coverage.mp4 (stays on the Mac; never uploaded).
"""

from __future__ import annotations

import bisect
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.media import MediaError, tool
from saha_ml.quality.run import load_samples, load_segments, match_dir

# BGR colours and on-screen names per status.
STYLE: dict[str, tuple[tuple[int, int, int], str]] = {
    "good": ((80, 175, 60), "GOOD"),
    "ball_lost": ((0, 150, 255), "BALL LOST"),
    "off_pitch": ((60, 60, 225), "OFF PITCH"),
    "blurry": ((220, 140, 30), "BLURRY"),
    "replay_or_cut": ((200, 80, 200), "CUT / DARK"),
}
BAR_H = 56
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def timeline(
    segments: Sequence[dict[str, Any]], duration_s: float, width: int, height: int
) -> np.ndarray:
    strip = np.zeros((height, width, 3), np.uint8)
    for seg in segments:
        x0 = int(seg["t_start"] / duration_s * width)
        x1 = max(x0 + 1, int(seg["t_end"] / duration_s * width))
        strip[:, x0:x1] = STYLE[seg["status"]][0]
    return strip


def legend(width: int, height: int, statuses: Sequence[str]) -> np.ndarray:
    img = np.zeros((height, width, 3), np.uint8)
    x = 6
    for colour, name in (STYLE[s] for s in STYLE if s in statuses):
        short = name.split(" (")[0]
        cv2.rectangle(img, (x, 4), (x + 10, 14), colour, -1)
        cv2.putText(img, short, (x + 14, 13), FONT, 0.33, (230, 230, 230), 1, cv2.LINE_AA)
        x += 22 + int(len(short) * 6.2)
    return img


def render_coverage(match_id: str, *, log=print) -> Path:
    meta = load_ingested(match_id)
    segments = load_segments(match_id)
    samples = load_samples(match_id)
    sample_t = [s["t"] for s in samples]
    seg_start = [s["t_start"] for s in segments]
    duration = meta.video.duration_s
    fps = meta.proxy.fps_value
    w, h = meta.proxy.width, meta.proxy.height
    out_dir = match_dir(match_id) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "coverage.mp4"
    tmp_path = out_dir / "coverage.tmp.mp4"

    strip = timeline(segments, duration, w, 22)
    # M1 can't produce ball_lost (no ball detector), so only list what this pass can say.
    shown = [s for s in STYLE if s != "ball_lost" or any(g["status"] == s for g in segments)]
    key = legend(w, 18, shown)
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
        f"{w}x{h + BAR_H}",
        "-r",
        meta.proxy.fps,
        "-i",
        "-",
        "-i",
        str(video_dir(match_id) / meta.video.path),
        "-map",
        "0:v",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-crf",
        "24",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.proxy.path))
    started = time.monotonic()
    next_report = 0.1
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        assert proc.stdin is not None
        canvas = np.zeros((h + BAR_H, w, 3), np.uint8)
        frame = 0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                t = frame / fps
                seg = segments[max(0, bisect.bisect_right(seg_start, t) - 1)]
                sample = samples[max(0, bisect.bisect_right(sample_t, t) - 1)]
                colour, name = STYLE[seg["status"]]
                canvas[:h] = image
                cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), colour, 5)
                cv2.rectangle(canvas, (0, 0), (w, 24), (0, 0, 0), -1)
                cv2.putText(
                    canvas, f"{_clock(t)}  {name}", (8, 17), FONT, 0.5, colour, 1, cv2.LINE_AA
                )
                info = (
                    f"turf {sample['turf_fraction']:.0%}   sharpness x{sample['relative_sharpness']:.2f}"
                    f"   blobs {sample['player_blobs']}   |   coverage pass (M1, rule-based)  {match_id}"
                )
                canvas[h : h + 22] = strip
                x = int(t / duration * w)
                cv2.line(canvas, (x, h), (x, h + 21), (255, 255, 255), 2)
                canvas[h + 22 : h + 40] = key
                canvas[h + 40 :] = 0
                cv2.putText(canvas, info, (8, h + 52), FONT, 0.33, (190, 190, 190), 1, cv2.LINE_AA)
                proc.stdin.write(canvas.tobytes())
                frame += 1
                if frame / meta.proxy.n_frames >= next_report:
                    print(
                        f"  render: {frame / meta.proxy.n_frames:4.0%} ({time.monotonic() - started:.0f} s)",
                        file=sys.stderr,
                    )
                    next_report += 0.1
        finally:
            capture.release()
            proc.stdin.close()
        code = proc.wait()
        errors.seek(0)
        message = errors.read().decode(errors="replace").strip()
    if code != 0:
        raise MediaError(f"rendering coverage.mp4 failed: {message[-2000:]}")
    tmp_path.replace(out_path)
    log(f"{match_id}: wrote {out_path} ({frame} frames, {out_path.stat().st_size / 1e6:.0f} MB)")
    return out_path
