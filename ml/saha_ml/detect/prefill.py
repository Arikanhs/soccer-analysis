"""`saha detect prefill <dataset>`: boxes from a detector, for the captain to correct in CVAT
(`saha cvat push --prefill`) instead of drawing every box. A fine-tuned detector gives each
person one role (its most confident, `role_merge_iou`).

Writes <dataset>/prefill.json: the model, its cut-offs, versions and git commit, and per image
the boxes with their CVAT label and score. Kept next to the frames, so we can later measure how
much the captain changed.

The detector boxes everyone it sees, but people and balls outside the boards aren't labeled
(docs/labeling.md). Boxes clearly outside the visible pitch are dropped (`drop_outside` in
configs/detect.yaml) and kept under "dropped" in prefill.json. `saha detect drop-outside`
does the same for a batch already in CVAT.

Held-out datasets are refused: they are labeled from scratch, so testing models on them isn't
tilted towards the one that pre-filled (ADR 0007). Golden datasets need `allow_golden`: the
captain chose (2026-12-06) to correct pre-filled golden boxes rather than draw them all, and
prefill.json records it so evaluation reports can say so (docs/evaluation.md).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.detect.bakeoff import _detector, _versions
from saha_ml.detect.base import Box, Detector
from saha_ml.detect.config import DropOutside, PrefillConfig, load_detect_config
from saha_ml.detect.metrics import merge_roles
from saha_ml.labeling.cvat import PREFILL_FILE, dataset_images
from saha_ml.paths import git_commit
from saha_ml.quality.measure import pitch_hull, turf_mask
from saha_ml.quality.settings import QualityConfig, load_quality_config


@dataclass(frozen=True)
class Placement:
    turf: float  # share of turf around the feet (around a ball)
    outside_px: float | None  # feet (ball centre) outside the visible pitch; None: no pitch seen
    pitch_below: bool  # visible pitch straight below the point in the picture


def placements(
    frame_bgr: np.ndarray, items: list[tuple[str, Box]], quality: QualityConfig, hull_width: int
) -> list[Placement]:
    """Where each (kind, box) stands relative to the visible pitch."""
    h, w = frame_bgr.shape[:2]
    mask = turf_mask(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV), quality.turf)
    scale = hull_width / w
    small = cv2.resize(mask, (hull_width, round(h * scale)), interpolation=cv2.INTER_NEAREST)
    hull = pitch_hull(small, quality.players)
    pitch = np.zeros_like(small)
    if hull is not None:
        cv2.fillConvexPoly(pitch, hull, 255)
    out = []
    for kind, b in items:
        if kind == "ball":  # a ring one ball wide around it
            band, point = (b.x1 - b.w, b.y1 - b.h, b.x2 + b.w, b.y2 + b.h), (b.cx, b.cy)
        else:  # a strip at the feet, a bit wider than the person
            band = (b.x1 - 0.3 * b.w, b.y2 - 0.08 * b.h, b.x2 + 0.3 * b.w, b.y2 + 0.05 * b.h)
            point = (b.cx, b.y2)
        x1, y1 = max(int(band[0]), 0), max(int(band[1]), 0)
        x2, y2 = min(int(band[2]), w), min(int(band[3]), h)
        region = mask[y1:y2, x1:x2]
        turf = float(np.count_nonzero(region)) / region.size if region.size else 0.0
        outside, below = None, False
        if hull is not None:
            px, py = point[0] * scale, point[1] * scale
            outside = -float(cv2.pointPolygonTest(hull, (px, py), True)) / scale
            column = int(min(max(px, 0), pitch.shape[1] - 1))
            below = bool(pitch[max(int(py), 0) :, column].any())
        out.append(Placement(turf, outside, below))
    return out


def is_outside(kind: str, p: Placement, rule: DropOutside) -> bool:
    """Clearly outside the boards. A ball with pitch below it may be in the air or in someone's
    hands above the pitch, so only a ball beside or below the pitch can be outside."""
    if p.outside_px is None or p.outside_px <= rule.outside_px or p.turf >= rule.max_turf:
        return False
    return not (kind == "ball" and p.pitch_below)


def split_outside(
    frame_bgr: np.ndarray,
    boxes: list[dict[str, Any]],
    pf: PrefillConfig,
    quality: QualityConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(kept, dropped) prefill boxes; dropped ones carry their turf share and distance."""
    rule = pf.drop_outside
    if rule is None or not boxes:
        return boxes, []
    kind_of = {label: kind for kind, label in pf.labels.items()}
    kinds = [kind_of[b["label"]] for b in boxes]
    found = placements(
        frame_bgr,
        [(k, Box(*b["box"])) for k, b in zip(kinds, boxes, strict=True)],
        quality,
        rule.hull_width,
    )
    kept, dropped = [], []
    for b, k, p in zip(boxes, kinds, found, strict=True):
        if is_outside(k, p, rule):
            assert p.outside_px is not None
            dropped.append({**b, "turf": round(p.turf, 3), "outside_px": round(p.outside_px, 1)})
        else:
            kept.append(b)
    return kept, dropped


def check_prefillable(dataset: Path, allow_golden: bool = False) -> bool:
    """Refuse held-out datasets, and golden ones unless allowed. Returns whether it's golden."""
    info_path = dataset / "dataset.json"
    info: dict[str, Any] = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("holdout_of"):
        raise RuntimeError(
            f"{dataset.name} is held out from {info['holdout_of']}: it is labeled from scratch, "
            "never pre-filled"
        )
    golden = bool(info.get("golden"))
    if golden and not allow_golden:
        raise RuntimeError(
            f"{dataset.name} has golden-match frames: pre-fill them only on purpose "
            "(--allow-golden), see docs/evaluation.md"
        )
    return golden


def prefill(
    dataset: Path,
    *,
    detector: Detector | None = None,
    allow_golden: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Run the configured detector on every frame of `dataset` and write its prefill.json."""
    golden = check_prefillable(dataset, allow_golden)
    out = dataset / PREFILL_FILE
    if out.exists():
        raise RuntimeError(f"{out} already exists: delete it to pre-fill again")
    cfg = load_detect_config()
    pf = cfg.prefill
    cand = next(c for c in cfg.bakeoff.candidates if c.name == pf.candidate)
    if cand.backend == "wasb":
        raise RuntimeError("prefill needs a single-frame detector, not wasb")
    images = dataset_images(dataset)
    device = "given"
    if detector is None:
        from saha_ml.detect.backends import pick_device

        device = pick_device(cfg.bakeoff.device)
        log(f"pre-filling {len(images)} frames with {cand.name} on {device}")
        detector = _detector(cand, cfg, device)

    quality = load_quality_config()
    roles = set(cfg.eval.person_labels)
    boxes: dict[str, list[dict[str, Any]]] = {}
    dropped: dict[str, list[dict[str, Any]]] = {}
    counts: Counter[str] = Counter()
    for i, path in enumerate(images, 1):
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"cannot read {path}")
        h, w = frame.shape[:2]
        kept = []
        found = merge_roles(detector.predict(frame), roles, cfg.eval.role_merge_iou)
        for d in sorted(found, key=lambda d: -d.score):
            if d.kind not in pf.labels or d.score < pf.min_score[d.kind]:
                continue
            b = d.box
            x1, x2 = (min(max(v, 0.0), w) for v in (b.x1, b.x2))
            y1, y2 = (min(max(v, 0.0), h) for v in (b.y1, b.y2))
            if x2 <= x1 or y2 <= y1:
                continue
            label = pf.labels[d.kind]
            kept.append(
                {
                    "label": label,
                    "box": [round(v, 1) for v in (x1, y1, x2, y2)],
                    "score": round(d.score, 4),
                }
            )
        boxes[path.name], dropped[path.name] = split_outside(frame, kept, pf, quality)
        counts.update(b["label"] for b in boxes[path.name])
        if i % 25 == 0:
            log(f"{i}/{len(images)} frames")

    record = {
        "dataset": dataset.name,
        "golden": golden,
        "candidate": cand.model_dump(mode="json"),
        "min_score": pf.min_score,
        "labels": pf.labels,
        "device": device,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": _versions(),
        "drop_outside": pf.drop_outside.model_dump() if pf.drop_outside else None,
        "images": boxes,
        "dropped": {name: bs for name, bs in dropped.items() if bs},
    }
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    n_dropped = sum(len(bs) for bs in dropped.values())
    log(f"pre-filled {len(images)} frames: {dict(counts)} boxes ({n_dropped} outside dropped)")
    log(f"saved to {out}")
    return out


def drop_outside(
    dataset: Path, *, dry_run: bool = False, log: Callable[[str], None] = print
) -> dict[str, list[dict[str, Any]]]:
    """Apply `drop_outside` to a batch whose boxes are already in CVAT: delete the boxes it
    drops from the task (only those still exactly as pre-filled) and move them to "dropped"
    in prefill.json. Returns the dropped boxes per image."""
    from saha_ml.labeling.cvat import remove_prefilled

    path = dataset / PREFILL_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    if "dropped" in record:
        raise RuntimeError(f"{path} already has dropped boxes: the rule was applied")
    pf = load_detect_config().prefill
    if pf.drop_outside is None:
        raise RuntimeError("no drop_outside rule in configs/detect.yaml")
    quality = load_quality_config()
    planned: dict[str, list[dict[str, Any]]] = {}
    for name, boxes in record["images"].items():
        frame = cv2.imread(str(dataset / "images" / name))
        if frame is None:
            raise RuntimeError(f"cannot read {name}")
        _, dropped = split_outside(frame, boxes, pf, quality)
        if dropped:
            planned[name] = dropped
    total = sum(len(record["images"][n]) for n in record["images"])
    n_planned = sum(len(bs) for bs in planned.values())
    by_label = Counter(b["label"] for bs in planned.values() for b in bs)
    log(f"outside the boards: {n_planned} of {total} boxes ({dict(by_label)})")
    if dry_run:
        return planned

    removed = remove_prefilled(dataset, planned, log=log)
    for name, bs in removed.items():
        gone = [b["box"] for b in bs]
        record["images"][name] = [b for b in record["images"][name] if b["box"] not in gone]
    record["drop_outside"] = pf.drop_outside.model_dump()
    record["dropped"] = removed
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    log(f"updated {path}")
    return removed
