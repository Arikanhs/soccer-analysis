"""`saha detect bakeoff`: score detectors on our labeled frames, side by side: pretrained ones
(round 1) and the ones fine-tuned by `saha detect train` (round 2, also scored per role).

Writes data/reports/detect/bakeoff_<time>/: report.md (the tables), results.json (the same
numbers plus provenance), predictions.json (every detection, for later analysis) and, for the
best candidate of each backend, pretrained and fine-tuned, full-resolution overlays."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.detect.backends import build_detector, pick_device
from saha_ml.detect.base import Box, Detection, Detector
from saha_ml.detect.config import Candidate, DetectConfig, load_detect_config
from saha_ml.detect.dataset import LabeledFrame, load_labeled_frames
from saha_ml.detect.metrics import (
    ClassScore,
    EvalConfig,
    ball_quality,
    merge_roles,
    person_quality,
    score_kind,
)
from saha_ml.detect.tiling import TiledDetector
from saha_ml.detect.wasb import WASBBallDetector, fetch_wasb
from saha_ml.paths import data_dir, git_commit, models_dir

Trained = tuple[Path, dict[str, Any]]  # a training output folder and its train.json


@dataclass(frozen=True)
class CandidateResult:
    name: str
    person: ClassScore | None  # None for ball-only models
    ball: ClassScore
    ms_per_frame: float
    roles: tuple[ClassScore, ...] = ()  # fine-tuned models: one per person label
    # Per scoring dataset: (person, ball), when there is more than one dataset.
    by_dataset: dict[str, tuple[ClassScore | None, ClassScore]] = field(default_factory=dict)


def evaluate(
    frames: list[LabeledFrame],
    predictions: list[list[Detection]],
    cfg: EvalConfig,
    roles: bool = False,
) -> tuple[ClassScore, ClassScore, tuple[ClassScore, ...]]:
    """(person, ball, per-role) scores of one candidate's detections.

    A COCO model has one person class, so players, goalkeepers and referees all count as
    "person". A fine-tuned model (`roles`) detects them separately: each person keeps its most
    confident role (`role_merge_iou`), then counts as "person" too, so the two kinds of model
    compare on the same terms. Its per-role scores need the right role."""
    people = set(cfg.person_labels)
    if roles:
        predictions = [merge_roles(p, people, cfg.role_merge_iou) for p in predictions]
    per_kind: dict[str, list[tuple[list[Detection], list[Box]]]] = {"person": [], "ball": []}
    per_role: dict[str, list[tuple[list[Detection], list[Box]]]] = {
        r: [] for r in cfg.person_labels
    }
    for frame, preds in zip(frames, predictions, strict=True):
        found_people = [p for p in preds if p.kind == "person" or (roles and p.kind in people)]
        per_kind["person"].append((found_people, [b.box for b in frame.boxes if b.label in people]))
        per_kind["ball"].append(
            (
                [p for p in preds if p.kind == "ball"],
                [b.box for b in frame.boxes if b.label == "ball"],
            )
        )
        for role, pairs in per_role.items():
            pairs.append(
                (
                    [p for p in preds if p.kind == role],
                    [b.box for b in frame.boxes if b.label == role],
                )
            )
    role_scores = (
        tuple(score_kind(r, pairs, person_quality(cfg), cfg) for r, pairs in per_role.items())
        if roles
        else ()
    )
    return (
        score_kind("person", per_kind["person"], person_quality(cfg), cfg),
        score_kind("ball", per_kind["ball"], ball_quality(cfg), cfg),
        role_scores,
    )


def _detector(
    cand: Candidate, cfg: DetectConfig, device: str, trained: Trained | None = None
) -> Detector:
    if cand.trained is not None:
        from saha_ml.detect.train import find_trained

        folder, info = trained or find_trained(cand.trained)
        run = info["run"]
        if run["backend"] != cand.backend:
            raise ValueError(f"{cand.name}: {folder} was trained with {run['backend']}")
        inner = build_detector(
            cand.backend,
            run["model"],
            cand.input or run["input"],
            device,
            cfg.eval.min_score,
            weights=folder / info["weights"],
            kinds={c: c for c in info["classes"]},
        )
    else:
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
    trained: Trained | None = None,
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
    detector = _detector(cand, cfg, device, trained)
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
    datasets: list[str]
    device: str
    git_commit: str | None
    created_at: str
    versions: dict[str, str | None]
    trained: dict[str, str] = field(default_factory=dict)  # candidate -> folder under models/


def _role_table(results: list[CandidateResult], cfg: EvalConfig) -> list[str]:
    scored = [r for r in results if r.roles]
    if not scored:
        return []
    counts = ", ".join(f"{s.labeled} {s.kind}s" for s in scored[0].roles)
    head = " | ".join(
        f"{k.capitalize()} AP | {k.capitalize()} recall | {k.capitalize()} precision"
        for k in cfg.person_labels
    )
    lines = [
        "## Per role, fine-tuned models",
        "",
        f"{counts}. A detection counts only with the right role. Where one person gets two "
        f"roles (boxes overlapping at IoU ≥ {cfg.role_merge_iou}), the most confident is kept, "
        "as in the pipeline.",
        "",
        f"| Candidate | {head} |",
        "|---|" + "---:|" * (3 * len(cfg.person_labels)),
    ]
    for r in scored:
        cells = " | ".join(
            f"{_pct(s.ap)} | {_pct(s.recall)} | {_pct(s.precision)}" for s in r.roles
        )
        lines.append(f"| {r.name} | {cells} |")
    return [*lines, ""]


def _dataset_table(results: list[CandidateResult], datasets: list[str]) -> list[str]:
    if not results or not results[0].by_dataset:
        return []
    first = results[0].by_dataset
    sizes = "; ".join(
        f"`{d}`: {(first[d][0].labeled if first[d][0] else '–')} people, {first[d][1].labeled} balls"
        for d in datasets
    )
    head = " | ".join(f"{d} person AP | {d} ball AP | {d} ball recall (any)" for d in datasets)
    lines = [
        "## By test set",
        "",
        f"{sizes}.",
        "",
        f"| Candidate | {head} |",
        "|---|" + "---:|" * (3 * len(datasets)),
    ]
    for r in results:
        cells = " | ".join(
            f"{_pct(r.by_dataset[d][0].ap if r.by_dataset[d][0] else None)} | "
            f"{_pct(r.by_dataset[d][1].ap)} | {_pct(r.by_dataset[d][1].recall_any)}"
            for d in datasets
        )
        lines.append(f"| {r.name} | {cells} |")
    return [*lines, ""]


def render_report(
    results: list[CandidateResult], frames: list[LabeledFrame], info: RunInfo, cfg: EvalConfig
) -> str:
    op = cfg.operating_score
    persons = next((r.person.labeled for r in results if r.person), 0)
    balls = results[0].ball.labeled if results else 0
    if info.trained:
        models = (
            "Fine-tuned on our labels (`saha detect train`): "
            + ", ".join(f"{name} from `models/{folder}`" for name, folder in info.trained.items())
            + ". The rest are pretrained COCO weights."
        )
    else:
        models = "Pretrained COCO weights, no fine-tuning."
    lines = [
        f"# Detector bake-off: {', '.join(info.datasets)}",
        "",
        f"{len(frames)} labeled frames from {', '.join(sorted({f.match_id for f in frames}))}: "
        f"{persons} people (players, goalkeepers, referees) and {balls} balls. {models} "
        f"Device `{info.device}`, commit `{info.git_commit}`, {info.created_at}.",
        "",
        f"AP is all-point average precision. Recall and precision are at confidence {op}; "
        '"ball recall (any)" counts every detection above the floor '
        f"({cfg.min_score}), so it shows what the model can see at all. People match at "
        f"IoU ≥ {cfg.person_iou}; a ball matches when its centre is within "
        f"max({cfg.ball_center_px:g} px, {cfg.ball_center_rel:g} × the labeled box's size). "
        "Here every person counts whatever their role.",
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
    lines += ["", *_role_table(results, cfg), *_dataset_table(results, info.datasets)]
    smallest_role = min(
        (s for r in results for s in r.roles if s.labeled), key=lambda s: s.labeled, default=None
    )
    lines += [
        "Caveats:",
        "",
        "- People outside the boards (bench, spectators) are not labeled (docs/labeling.md), but "
        "a COCO model detects them, so person precision is understated for pretrained models.",
        f"- With {balls} labeled balls, one ball is {_pct(1 / balls) if balls else '–'} points of "
        "ball recall. Differences of one or two balls are noise.",
    ]
    if smallest_role:
        lines.append(
            f"- With {smallest_role.labeled} {smallest_role.kind}s, one {smallest_role.kind} is "
            f"{_pct(1 / smallest_role.labeled)} points of {smallest_role.kind} recall."
        )
    lines += [
        "- Timings are plain PyTorch on this machine, one frame at a time, tiles included. "
        "Full-match speed is measured in Colab.",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in info.versions.items() if v) + ".",
        "",
    ]
    return "\n".join(lines)


COLORS = {
    "person": (80, 220, 80),
    "player": (80, 220, 80),
    "goalkeeper": (0, 160, 255),
    "referee": (255, 80, 255),
    "ball": (0, 220, 255),
    "label": (255, 255, 255),
    "miss": (0, 0, 255),
}


def draw_overlay(
    image: np.ndarray, frame: LabeledFrame, preds: list[Detection], cfg: EvalConfig
) -> np.ndarray:
    """Labeled boxes in white; detections at the operating confidence in colour (player green,
    goalkeeper orange, referee pink, ball yellow); labeled balls that no such detection
    matches circled in red."""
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
        color = COLORS.get(p.kind, COLORS["label"])
        x1, y1, x2, y2 = (round(v) for v in (p.box.x1, p.box.y1, p.box.x2, p.box.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out, f"{p.score:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )
    return out


def check_unseen(
    name: str, trained: Trained, scoring: list[str], frames: list[LabeledFrame]
) -> None:
    """Refuse to score a fine-tuned model on a dataset or frame it was trained on."""
    folder, info = trained
    reused = sorted(set(info["datasets"]) & set(scoring))
    if reused:
        raise RuntimeError(f"{name}: {folder} was trained on {reused}, a scoring dataset")
    seen = set(info["train_frames"]) | set(info["valid_frames"])
    both = sorted(seen & {f.image.name for f in frames})
    if both:
        raise RuntimeError(
            f"{name}: {folder} was trained on {len(both)} scoring frames, e.g. {both[0]}"
        )


def run_bakeoff(only: list[str] | None = None, log: Callable[[str], None] = print) -> Path:
    from saha_ml.detect.train import find_trained
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_detect_config()
    datasets = cfg.bakeoff.datasets
    golden = set(golden_matches())
    frames: list[LabeledFrame] = []
    sets: list[str] = []  # each frame's dataset
    for name in datasets:
        found = load_labeled_frames(name, forbidden_matches=golden)
        frames += found
        sets += [name] * len(found)
    images = [cv2.imread(str(f.image)) for f in frames]
    device = pick_device(cfg.bakeoff.device)
    candidates = [c for c in cfg.bakeoff.candidates if not only or c.name in only]
    if not candidates:
        raise ValueError(f"no candidate named {only}")
    # Fine-tuned models are found and checked first, so a missing one fails before any work.
    trained: dict[str, Trained] = {}
    for c in candidates:
        if c.trained is not None:
            trained[c.name] = find_trained(c.trained)
            check_unseen(c.name, trained[c.name], datasets, frames)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = data_dir() / "reports" / "detect" / f"bakeoff_{stamp}"
    out_dir.mkdir(parents=True)

    results: list[CandidateResult] = []
    all_preds: dict[str, list[list[Detection]]] = {}
    for cand in candidates:
        log(f"{cand.name}: loading")
        preds, ms = _predict_all(cand, cfg, device, frames, images, log, trained.get(cand.name))
        roles = cand.trained is not None
        person, ball, role_scores = evaluate(frames, preds, cfg.eval, roles)
        ball_only = cand.backend == "wasb"
        by_dataset: dict[str, tuple[ClassScore | None, ClassScore]] = {}
        if len(datasets) > 1:
            for name in datasets:
                idx = [i for i, s in enumerate(sets) if s == name]
                p, b, _ = evaluate(
                    [frames[i] for i in idx], [preds[i] for i in idx], cfg.eval, roles
                )
                by_dataset[name] = (None if ball_only else p, b)
        result = CandidateResult(
            cand.name, None if ball_only else person, ball, ms, role_scores, by_dataset
        )
        results.append(result)
        all_preds[cand.name] = preds
        log(
            f"{cand.name}: person AP {_pct(result.person.ap if result.person else None)}, "
            f"ball AP {_pct(ball.ap)}, ball recall (any) {_pct(ball.recall_any)}, {ms:.0f} ms/frame"
        )

    info = RunInfo(
        datasets=datasets,
        device=device,
        git_commit=git_commit(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        versions=_versions(),
        trained={
            name: str(folder.relative_to(models_dir())) for name, (folder, _) in trained.items()
        },
    )
    (out_dir / "report.md").write_text(
        render_report(results, frames, info, cfg.eval), encoding="utf-8"
    )
    summary = {
        **asdict(info),
        "eval": cfg.eval.model_dump(),
        "candidates": [c.model_dump() for c in candidates],
        "training": {
            name: {k: v for k, v in t.items() if k not in ("train_frames", "valid_frames")}
            for name, (_, t) in trained.items()
        },
        "results": [asdict(r) for r in results],
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "predictions.json").write_text(
        json.dumps(
            {
                name: {
                    f"{s}/{f.image.name}": [
                        {
                            "kind": d.kind,
                            "score": round(d.score, 4),
                            "box": [round(v, 1) for v in asdict(d.box).values()],
                        }
                        for d in preds
                    ]
                    for f, s, preds in zip(frames, sets, per_frame, strict=True)
                }
                for name, per_frame in all_preds.items()
            }
        ),
        encoding="utf-8",
    )

    # Overlays for the best candidate of each backend, pretrained and fine-tuned (by ball AP,
    # then person AP).
    by_name = {c.name: c for c in candidates}

    def rank(r: CandidateResult) -> tuple[float, float]:
        return (r.ball.ap or 0.0, (r.person.ap if r.person else None) or 0.0)

    def group(name: str) -> str:
        c = by_name[name]
        return f"{c.backend}{'-ft' if c.trained else ''}"

    best: dict[str, CandidateResult] = {}
    for r in results:
        if group(r.name) not in best or rank(r) > rank(best[group(r.name)]):
            best[group(r.name)] = r
    for r in best.values():
        for frame, s, image, preds in zip(frames, sets, images, all_preds[r.name], strict=True):
            folder = out_dir / "overlays" / r.name / s
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(folder / frame.image.name),
                draw_overlay(image, frame, preds, cfg.eval),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
    log(f"report: {out_dir / 'report.md'}")
    return out_dir
