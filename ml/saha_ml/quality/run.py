"""The coverage pass over a match's proxy.mp4.

data/matches/<match_id>/
    quality.parquet          segments (QualityRow), video time
    quality_samples.parquet  every analysed sample with its measures and statuses (for tuning)
    quality.json             summary: coverage %, seconds per status, cuts, settings used
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.paths import data_dir
from saha_ml.quality.measure import FrameMeasures, histogram_change, measure_frame
from saha_ml.quality.segments import (
    Sample,
    classify,
    coverage_summary,
    cut_times,
    majority_filter,
    merge_short,
    relative_sharpness,
    segments,
)
from saha_ml.quality.settings import QualityConfig, load_quality_config


def match_dir(match_id: str) -> Path:
    return data_dir() / "matches" / match_id


def read_samples(
    proxy: Path, *, fps: float, n_frames: int, config: QualityConfig, label: str = "quality"
) -> list[Sample]:
    """Decode every frame (cheap at 360p), measure every `step`-th one."""
    capture = cv2.VideoCapture(str(proxy))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {proxy}")
    step = max(1, round(fps / config.sample_fps))
    samples: list[Sample] = []
    previous = None
    started = time.monotonic()
    next_report = 0.1
    frame = 0
    try:
        while frame < n_frames and capture.grab():
            if frame % step == 0:
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"{proxy}: cannot decode frame {frame}")
                measures, histogram = measure_frame(image, config.turf, config.players)
                samples.append(
                    Sample(frame, frame / fps, measures, histogram_change(previous, histogram))
                )
                previous = histogram
            frame += 1
            if frame / n_frames >= next_report:
                print(
                    f"  {label}: {frame / n_frames:4.0%} ({time.monotonic() - started:.0f} s)",
                    file=sys.stderr,
                )
                next_report += 0.1
    finally:
        capture.release()
    if frame != n_frames:
        raise RuntimeError(f"{proxy}: decoded {frame} frames, expected {n_frames}")
    return samples


def run_quality(
    match_id: str,
    *,
    config: QualityConfig | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the coverage pass for one ingested match. Returns the summary (quality.json)."""
    cfg = config or load_quality_config()
    meta = load_ingested(match_id)
    out = match_dir(match_id)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "quality.json"
    if summary_path.exists() and not force:
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            previous.get("config_fingerprint") == cfg.fingerprint()
            and previous.get("video_frames") == meta.video.n_frames
        ):
            log(
                f"{match_id}: quality is up to date (coverage {previous['coverage']['coverage_pct']}%)."
            )
            return previous

    fps = meta.proxy.fps_value
    started = time.monotonic()
    samples = None if force else _cached_samples(match_id, cfg, meta.video.n_frames)
    if samples is None:
        samples = read_samples(
            video_dir(match_id) / meta.proxy.path, fps=fps, n_frames=meta.proxy.n_frames, config=cfg
        )
    else:
        log(f"{match_id}: measuring settings unchanged, reusing {len(samples)} cached samples")
    sample_fps = fps / max(1, round(fps / cfg.sample_fps))
    raw = classify(samples, cfg)
    window = max(1, round(cfg.smoothing.window_s * sample_fps)) | 1  # odd, centred
    smoothed = merge_short(
        majority_filter(raw, window), max(1, round(cfg.smoothing.min_segment_s * sample_fps))
    )
    rows = segments(samples, raw, smoothed, meta.video.duration_s)

    pq.write_table(
        pa.Table.from_pylist([r.model_dump(mode="json") for r in rows]),
        out / "quality.parquet",
    )
    rel = relative_sharpness(samples, cfg)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "frame": s.frame,
                    "t": round(s.t, 3),
                    **asdict(s.measures),
                    "relative_sharpness": round(float(rel[i]), 4),
                    "histogram_change": round(s.histogram_change, 4),
                    "raw_status": raw[i].value,
                    "status": smoothed[i].value,
                }
                for i, s in enumerate(samples)
            ]
        ),
        out / "quality_samples.parquet",
    )
    summary = {
        "match_id": match_id,
        "stage": "quality",
        "method": "rule-based M1: pitch in view and clear; ball visibility comes with M2",
        "config_fingerprint": cfg.fingerprint(),
        "measure_fingerprint": cfg.measure_fingerprint(),
        "config": cfg.model_dump(mode="json"),
        "video_frames": meta.video.n_frames,
        "duration_s": meta.video.duration_s,
        "sample_fps": round(sample_fps, 3),
        "n_samples": len(samples),
        "n_segments": len(rows),
        "cuts_s": [round(t, 1) for t in cut_times(samples, cfg)],
        "coverage": coverage_summary(rows),
        "runtime_s": round(time.monotonic() - started, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    c = summary["coverage"]
    log(
        f"{match_id}: coverage {c['coverage_pct']}% good over {meta.video.duration_s / 60:.1f} min, "
        f"{len(rows)} segments, {len(summary['cuts_s'])} cuts ({summary['runtime_s']} s)"
    )
    return summary


def _cached_samples(match_id: str, cfg: QualityConfig, n_frames: int) -> list[Sample] | None:
    out = match_dir(match_id)
    summary_path, samples_path = out / "quality.json", out / "quality_samples.parquet"
    if not summary_path.exists() or not samples_path.exists():
        return None
    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    if previous.get("measure_fingerprint") != cfg.measure_fingerprint():
        return None
    if previous.get("video_frames") != n_frames:
        return None
    rows = pq.read_table(samples_path).to_pylist()
    return [
        Sample(
            r["frame"],
            r["t"],
            FrameMeasures(r["turf_fraction"], r["sharpness"], r["mean_value"], r["player_blobs"]),
            r["histogram_change"],
        )
        for r in rows
    ]


def load_segments(match_id: str) -> list[dict[str, Any]]:
    return pq.read_table(match_dir(match_id) / "quality.parquet").to_pylist()


def load_samples(match_id: str) -> list[dict[str, Any]]:
    return pq.read_table(match_dir(match_id) / "quality_samples.parquet").to_pylist()
