"""ffmpeg and ffprobe, run as separate programs.

Install on the Mac with `brew install ffmpeg`; Colab already has them.
"""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class MediaError(RuntimeError):
    """ffmpeg/ffprobe is missing, failed, or a file isn't the video we expected."""


def tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise MediaError(f"{name} not found. Install FFmpeg (macOS: `brew install ffmpeg`).")
    return path


def tool_version(name: str) -> str:
    out = subprocess.run([tool(name), "-version"], capture_output=True, text=True, check=True)
    first = out.stdout.splitlines()[0] if out.stdout else ""
    parts = first.split()
    return parts[2] if len(parts) > 2 else first


@dataclass(frozen=True)
class StreamInfo:
    """The first video stream of a file, plus whether the file has audio."""

    codec: str
    width: int
    height: int
    fps: Fraction
    """Nominal frame rate (r_frame_rate)."""
    duration_s: float
    n_frames: int | None
    """Frame count from the container header, when it has one."""
    pix_fmt: str
    has_audio: bool
    size_bytes: int


def _fraction(text: str | None) -> Fraction | None:
    if not text or text in {"0/0", "N/A"}:
        return None
    value = Fraction(text)
    return value if value > 0 else None


def probe(path: Path) -> StreamInfo:
    out = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise MediaError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    data = json.loads(out.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"{path} has no video stream")
    fps = _fraction(video.get("r_frame_rate")) or _fraction(video.get("avg_frame_rate"))
    if fps is None:
        raise MediaError(f"{path}: frame rate unknown")
    duration = video.get("duration") or data.get("format", {}).get("duration")
    if duration is None:
        raise MediaError(f"{path}: duration unknown")
    n_frames = video.get("nb_frames")
    return StreamInfo(
        codec=video["codec_name"],
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        duration_s=float(duration),
        n_frames=int(n_frames) if n_frames and n_frames.isdigit() else None,
        pix_fmt=video.get("pix_fmt", ""),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        size_bytes=path.stat().st_size,
    )


def frame_times(path: Path) -> list[float]:
    """Presentation time of every video frame, in order. Reads packets only (no decoding)."""
    out = subprocess.run(
        [
            tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        raise MediaError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    times = [float(line.strip().rstrip(",")) for line in out.stdout.splitlines() if line.strip()]
    return sorted(times)


def max_interval_error(times: list[float], fps: Fraction) -> float:
    """Largest deviation (seconds) of a frame interval from 1/fps. 0 for fewer than 2 frames."""
    if len(times) < 2:
        return 0.0
    step = 1.0 / float(fps)
    return max(abs((b - a) - step) for a, b in itertools.pairwise(times))


def run_ffmpeg(args: list[str], *, duration_s: float | None, label: str) -> None:
    """Run ffmpeg, printing progress about every 10% (long jobs show progress)."""
    cmd = [
        tool("ffmpeg"),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-nostats",
        "-progress",
        "pipe:1",
        *args,
    ]
    started = time.monotonic()
    next_report = 0.1
    with tempfile.TemporaryFile(mode="w+") as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            if not duration_s or not line.startswith("out_time_us="):
                continue
            value = line.split("=", 1)[1].strip()
            if not value.isdigit():
                continue
            done = int(value) / 1e6 / duration_s
            if done >= next_report:
                elapsed = time.monotonic() - started
                print(f"  {label}: {min(done, 1.0):4.0%} ({elapsed:.0f} s)", file=sys.stderr)
                next_report = (int(done * 10) + 1) / 10
        code = proc.wait()
        errors.seek(0)
        message = errors.read().strip()
    if code != 0:
        raise MediaError(f"{label} failed (ffmpeg exit {code}): {message[-2000:]}")
