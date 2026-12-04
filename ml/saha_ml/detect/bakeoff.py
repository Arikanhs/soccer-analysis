"""`saha detect bakeoff`: score pretrained detectors on our labeled frames, side by side.

Writes data/reports/detect/bakeoff_<dataset>_<time>/: report.md (the table), results.json
(the same numbers plus provenance), predictions.json (every detection, for later analysis) and,
for the best candidate of each backend, full-resolution overlays to look at."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config
from saha_ml.detect.backends import build_detector, pick_device
from saha_ml.detect.base import Box, Detection, Detector
from saha_ml.detect.dataset import LabeledFrame, load_labeled_frames
from saha_ml.detect.metrics import (
    ClassScore,
    EvalConfig,
    ball_quality,
    person_quality,
    score_kind,
)
from saha_ml.detect.tiling import TiledDetector
from saha_ml.detect.wasb import WASBBallDetector, WASBConfig, fetch_wasb
from saha_ml.paths import data_dir, git_commit


class Candidate(ConfigModel):
    name: str
    backend: Literal["ultralytics", "rfdetr", "wasb"]
    model: str | None = None
    input: int | None = None
    # wasb: the three frames fed for a labeled frame t. past = t-2, t-1, t; centered = t-1, t,
    # t+1 (offline, the next frame is available too).
    clip: Literal["past", "centered"] = "centered"
    tiles: tuple[int, int] | None = None
    tile_kinds: list[str] | None = None  # kinds taken from the tiles; default all


class BakeoffConfig(ConfigModel):
    dataset: str
    device: str = "auto"
    warmup_frames: int = Field(ge=0)
    tile_overlap: float = Field(ge=0, lt=1)
    tile_nms_iou: float = Field(gt=0, le=1)
    candidates: list[Candidate]


class DropOutside(ConfigModel):
    outside_px: float = Field(ge=0)
    max_turf: float = Field(ge=0, le=1)
    hull_width: int = Field(gt=0)


class PrefillConfig(ConfigModel):
    candidate: str  # a bakeoff candidate, by name
    min_score: dict[str, float]  # per detector kind
    labels: dict[str, str]  # CVAT label per detector kind
    drop_outside: DropOutside | None = None

    @model_validator(mode="after")
    def _same_kinds(self) -> PrefillConfig:
        if set(self.min_score) != set(self.labels):
            raise ValueError("prefill: min_score and labels must list the same kinds")
        if len(set(self.labels.values())) != len(self.labels):
            raise ValueError("prefill: each kind needs its own CVAT label")
        return self


class DetectConfig(ConfigModel):
    eval: EvalConfig
    bakeoff: BakeoffConfig
    wasb: WASBConfig
    prefill: PrefillConfig

    @model_validator(mode="after")
    def _prefill_candidate(self) -> DetectConfig:
        if self.prefill.candidate not in {c.name for c in self.bakeoff.candidates}:
            raise ValueError(f"prefill.candidate {self.prefill.candidate!r} is not a candidate")
        return self


def load_detect_config() -> DetectConfig:
    return load_config("detect", DetectConfig)


@dataclass(frozen=True)
class CandidateResult:
    name: str
    person: ClassScore | None  # None for ball-only models
    ball: ClassScore
    ms_per_frame: float


def evaluate(
    frames: list[LabeledFrame], predictions: list[list[Detection]], cfg: EvalConfig
) -> tuple[ClassScore, ClassScore]:
    """(person, ball) scores of one candidate's detections. A COCO model has one person class,
    so players, goalkeepers and referees are all labeled "person" here."""
    people = set(cfg.person_labels)
    per_kind: dict[str, list[tuple[list[Detection], list[Box]]]] = {"person": [], "ball": []}
    for frame, preds in zip(frames, predictions, strict=True):
        for kind in per_kind:
            gts = [
                b.box
                for b in frame.boxes
                if (b.label in people if kind == "person" else b.label == kind)
            ]
            per_kind[kind].append(([p for p in preds if p.kind == kind], gts))
    return (
        score_kind("person", per_kind["person"], person_quality(cfg), cfg),
        score_kind("ball", per_kind["ball"], ball_quality(cfg), cfg),
    )


def _detector(cand: Candidate, cfg: DetectConfig, device: str) -> Detector:
    inner = build_detector(cand.backend, cand.model, cand.input, device, cfg.eval.min_score)
    if cand.tiles is None:
        return inner
    cols, rows = cand.tiles
    kinds = frozenset(cand.tile_kinds) if cand.tile_kinds is not None else None
    return TiledDetector(
        inner, cols, rows, cfg.bakeoff.tile_overlap, cfg.bakeoff.tile_nms_iou, tile_kinds=kinds
    )


CLIP_OFFSETS = {"past": (-2, -1, 0), "centered": (-1, 0, 1)}


def read_clip(video: Path, start: int, count: int) -> list[np.ndarray]:
    """`count` consecutive frames from `start` (one seek, then sequential reads)."""
    from saha_ml.ingest.sampler import read_frame

    if start < 0:
        raise ValueError(f"clip starts before the first frame of {video}")
    capture = cv2.VideoCapture(str(video))
    try:
        clip = [read_frame(capture, start)]
        for i in range(1, count):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"cannot read frame {start + i} of {video}")
            clip.append(image)
    finally:
        capture.release()
    return clip


def _clips(frames: list[LabeledFrame], offsets: tuple[int, ...]) -> list[list[np.ndarray]]:
    clips = []
    for f in frames:
        if f.frame is None:
            raise ValueError(f"{f.image.name}: the manifest has no frame number")
        video = data_dir() / "videos" / f.match_id / "video.mp4"
        clips.append(read_clip(video, f.frame + offsets[0], len(offsets)))
    return clips


def _predict_all(
    cand: Candidate,
    cfg: DetectConfig,
    device: str,
    frames: list[LabeledFrame],
    images: list[np.ndarray],
    log: Callable[[str], None],
) -> tuple[list[list[Detection]], float]:
    """Detections per labeled frame, and inference milliseconds per frame (decoding excluded)."""
    warmup = cfg.bakeoff.warmup_frames
    preds: list[list[Detection]] = []
    elapsed = 0.0
    if cand.backend == "wasb":
        fetch_wasb(cfg.wasb, log)
        offsets = CLIP_OFFSETS[cand.clip]
        target = offsets.index(0)
        clips = _clips(frames, offsets)
        drift = max(
            float(np.abs(c[target].astype(np.int16) - img.astype(np.int16)).mean())
            for c, img in zip(clips, images, strict=True)
        )
        log(
            f"{cand.name}: clips read; largest mean pixel difference to the labeled JPEGs {drift:.1f}"
        )
        ball = WASBBallDetector(cfg.wasb, cand.input or 512, device, cfg.eval.min_score)
        for clip in clips[:warmup]:
            ball.predict_clip(clip)
        for clip in clips:
            start = time.perf_counter()
            preds.append(ball.predict_clip(clip)[target])
            _sync(device)
            elapsed += time.perf_counter() - start
        return preds, 1000 * elapsed / len(clips)
    detector = _detector(cand, cfg, device)
    for image in images[:warmup]:
        detector.predict(image)
    for image in images:
        start = time.perf_counter()
        preds.append(detector.predict(image))
        _sync(device)
        elapsed += time.perf_counter() - start
    return preds, 1000 * elapsed / len(images)


def _sync(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in ("ultralytics", "rfdetr", "torch"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


@dataclass(frozen=True)
class RunInfo:
    dataset: str
    device: str
    git_commit: str | None
    created_at: str
    versions: dict[str, str | None]


def render_report(
    results: list[CandidateResult], frames: list[LabeledFrame], info: RunInfo, cfg: EvalConfig
) -> str:
    op = cfg.operating_score
    persons = next((r.person.labeled for r in results if r.person), 0)
    balls = results[0].ball.labeled if results else 0
    lines = [
        f"# Detector bake-off: {info.dataset}",
        "",
        f"{len(frames)} labeled frames from {', '.join(sorted({f.match_id for f in frames}))}: "
        f"{persons} people (players, goalkeepers, referees) and {balls} balls. "
        f"Pretrained COCO weights, no fine-tuning. Device `{info.device}`, "
        f"commit `{info.git_commit}`, {info.created_at}.",
        "",
        f"AP is all-point average precision. Recall and precision are at confidence {op}; "
        '"ball recall (any)" counts every detection above the floor '
        f"({cfg.min_score}), so it shows what the model can see at all. People match at "
        f"IoU ≥ {cfg.person_iou}; a ball matches when its centre is within "
        f"max({cfg.ball_center_px:g} px, {cfg.ball_center_rel:g} × the labeled box's size).",
        "",
        "| Candidate | Person AP | Person recall | Person precision | Ball AP | Ball recall (any) "
        "| Ball recall | Ball precision | ms / frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        p = r.person
        lines.append(
            f"| {r.name} | {_pct(p and p.ap)} | {_pct(p and p.recall)} | "
            f"{_pct(p and p.precision)} | {_pct(r.ball.ap)} | {_pct(r.ball.recall_any)} | "
            f"{_pct(r.ball.recall)} | {_pct(r.ball.precision)} | {r.ms_per_frame:.0f} |"
        )
    lines += [
        "",
        "Caveats:",
        "",
        "- People outside the boards (bench, spectators) are not labeled (docs/labeling.md), but "
        "a COCO model detects them, so person precision is understated for every candidate alike.",
        f"- With {balls} labeled balls, one ball is {_pct(1 / balls) if balls else '–'} points of "
        "ball recall. Differences of one or two balls are noise.",
        "- Timings are plain PyTorch on this machine, one frame at a time, tiles included. "
        "Full-match speed is measured in Colab.",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in info.versions.items() if v) + ".",
        "",
    ]
    return "\n".join(lines)


COLORS = {
    "person": (80, 220, 80),
    "ball": (0, 220, 255),
    "label": (255, 255, 255),
    "miss": (0, 0, 255),
}


def draw_overlay(
    image: np.ndarray, frame: LabeledFrame, preds: list[Detection], cfg: EvalConfig
) -> np.ndarray:
    """Labeled boxes in white; detections at the operating confidence in colour; labeled balls
    that no such detection matches circled in red."""
    out = image.copy()
    for b in frame.boxes:
        x1, y1, x2, y2 = (round(v) for v in (b.box.x1, b.box.y1, b.box.x2, b.box.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS["label"], 1)
    shown = [p for p in preds if p.score >= cfg.operating_score]
    quality = ball_quality(cfg)
    for b in frame.boxes:
        if b.label == "ball" and not any(
            p.kind == "ball" and quality(p.box, b.box) is not None for p in shown
        ):
            cv2.circle(out, (round(b.box.cx), round(b.box.cy)), 28, COLORS["miss"], 2)
    for p in shown:
        x1, y1, x2, y2 = (round(v) for v in (p.box.x1, p.box.y1, p.box.x2, p.box.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[p.kind], 2)
        cv2.putText(
            out,
            f"{p.score:.2f}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLORS[p.kind],
            1,
        )
    return out


def run_bakeoff(only: list[str] | None = None, log: Callable[[str], None] = print) -> Path:
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_detect_config()
    frames = load_labeled_frames(cfg.bakeoff.dataset, forbidden_matches=set(golden_matches()))
    images = [cv2.imread(str(f.image)) for f in frames]
    device = pick_device(cfg.bakeoff.device)
    candidates = [c for c in cfg.bakeoff.candidates if not only or c.name in only]
    if not candidates:
        raise ValueError(f"no candidate named {only}")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = data_dir() / "reports" / "detect" / f"bakeoff_{cfg.bakeoff.dataset}_{stamp}"
    out_dir.mkdir(parents=True)

    results: list[CandidateResult] = []
    all_preds: dict[str, list[list[Detection]]] = {}
    for cand in candidates:
        log(f"{cand.name}: loading")
        preds, ms = _predict_all(cand, cfg, device, frames, images, log)
        person, ball = evaluate(frames, preds, cfg.eval)
        result = CandidateResult(cand.name, None if cand.backend == "wasb" else person, ball, ms)
        results.append(result)
        all_preds[cand.name] = preds
        log(
            f"{cand.name}: person AP {_pct(result.person.ap if result.person else None)}, "
            f"ball AP {_pct(ball.ap)}, ball recall (any) {_pct(ball.recall_any)}, {ms:.0f} ms/frame"
        )

    info = RunInfo(
        dataset=cfg.bakeoff.dataset,
        device=device,
        git_commit=git_commit(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        versions=_versions(),
    )
    (out_dir / "report.md").write_text(
        render_report(results, frames, info, cfg.eval), encoding="utf-8"
    )
    summary = {
        **asdict(info),
        "eval": cfg.eval.model_dump(),
        "candidates": [c.model_dump() for c in candidates],
        "results": [asdict(r) for r in results],
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "predictions.json").write_text(
        json.dumps(
            {
                name: {
                    f.image.name: [
                        {
                            "kind": d.kind,
                            "score": round(d.score, 4),
                            "box": [round(v, 1) for v in asdict(d.box).values()],
                        }
                        for d in preds
                    ]
                    for f, preds in zip(frames, per_frame, strict=True)
                }
                for name, per_frame in all_preds.items()
            }
        ),
        encoding="utf-8",
    )

    # Overlays for the best candidate of each backend (by ball AP, then person AP).
    by_name = {c.name: c for c in candidates}

    def rank(r: CandidateResult) -> tuple[float, float]:
        return (r.ball.ap or 0.0, (r.person.ap if r.person else None) or 0.0)

    best: dict[str, CandidateResult] = {}
    for r in results:
        backend = by_name[r.name].backend
        if backend not in best or rank(r) > rank(best[backend]):
            best[backend] = r
    for r in best.values():
        folder = out_dir / "overlays" / r.name
        folder.mkdir(parents=True)
        for frame, image, preds in zip(frames, images, all_preds[r.name], strict=True):
            cv2.imwrite(
                str(folder / frame.image.name),
                draw_overlay(image, frame, preds, cfg.eval),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
    log(f"report: {out_dir / 'report.md'}")
    return out_dir
