"""`saha detect prefill <dataset>`: boxes from a pretrained detector, for the captain to correct
in CVAT (`saha cvat push --prefill`) instead of drawing every box.

Writes <dataset>/prefill.json: the model, its cut-offs, versions and git commit, and per image
the boxes with their CVAT label and score. Kept next to the frames, so we can later measure how
much the captain changed. Held-out and golden datasets are refused: they are labeled from
scratch, so testing the models on them isn't tilted towards the one that pre-filled (ADR 0007).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from saha_ml.detect.bakeoff import _detector, _versions, load_detect_config
from saha_ml.detect.base import Detector
from saha_ml.labeling.cvat import PREFILL_FILE, dataset_images
from saha_ml.paths import git_commit


def check_prefillable(dataset: Path) -> None:
    info_path = dataset / "dataset.json"
    info: dict[str, Any] = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("holdout_of"):
        raise RuntimeError(
            f"{dataset.name} is held out from {info['holdout_of']}: it is labeled from scratch, "
            "never pre-filled"
        )
    if info.get("golden"):
        raise RuntimeError(f"{dataset.name} has golden-match frames: they are labeled from scratch")


def prefill(
    dataset: Path, *, detector: Detector | None = None, log: Callable[[str], None] = print
) -> Path:
    """Run the configured detector on every frame of `dataset` and write its prefill.json."""
    check_prefillable(dataset)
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

    boxes: dict[str, list[dict[str, Any]]] = {}
    counts: Counter[str] = Counter()
    for i, path in enumerate(images, 1):
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"cannot read {path}")
        h, w = frame.shape[:2]
        kept = []
        for d in sorted(detector.predict(frame), key=lambda d: -d.score):
            if d.kind not in pf.labels or d.score < pf.min_score[d.kind]:
                continue
            b = d.box
            x1, x2 = (min(max(v, 0.0), w) for v in (b.x1, b.x2))
            y1, y2 = (min(max(v, 0.0), h) for v in (b.y1, b.y2))
            if x2 <= x1 or y2 <= y1:
                continue
            label = pf.labels[d.kind]
            kept.append(
                {"label": label, "box": [round(v, 1) for v in (x1, y1, x2, y2)], "score": d.score}
            )
            counts[label] += 1
        boxes[path.name] = kept
        if i % 25 == 0:
            log(f"{i}/{len(images)} frames")

    record = {
        "dataset": dataset.name,
        "candidate": cand.model_dump(mode="json"),
        "min_score": pf.min_score,
        "labels": pf.labels,
        "device": device,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": _versions(),
        "images": {
            name: [{**b, "score": round(b["score"], 4)} for b in bs] for name, bs in boxes.items()
        },
    }
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    log(f"pre-filled {len(images)} frames: {dict(counts)} boxes, in {out}")
    return out
