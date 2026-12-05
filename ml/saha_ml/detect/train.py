"""`saha detect train <run>`: fine-tune a detector on our labeled frames (round 2, ADR 0007).

The labeled datasets in `train.datasets` (configs/detect.yaml) are split per match into
frames to learn from and frames to watch training on (`val_share`, seeded). They are written
in the YOLO layout, which both Ultralytics and RF-DETR read:

    <work>/data.yaml
    <work>/train/images/*.jpg   <work>/train/labels/*.txt   (class cx cy w h, 0-1)
    <work>/valid/images/*.jpg   <work>/valid/labels/*.txt

Held-out, golden and scoring datasets are refused: they test the models, so a model must
never see them. The result goes to models/<run>/<YYYY-MM-DD>_<tag>/ with train.json."""

from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Collection
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import cv2
import yaml

from saha_ml.detect.config import TrainConfig, TrainRun, load_detect_config
from saha_ml.detect.dataset import LabeledFrame, latest_export, load_labeled_frames
from saha_ml.ingest.sampler import golden_matches
from saha_ml.paths import data_dir, git_commit, models_dir


def check_trainable(name: str, scoring: Collection[str]) -> None:
    """Refuse datasets that are used to test models."""
    if name in scoring:
        raise RuntimeError(f"{name} is a scoring dataset of the detector comparison")
    info_path = data_dir() / "datasets" / name / "dataset.json"
    info: dict[str, Any] = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("holdout_of"):
        raise RuntimeError(f"{name} is held out from {info['holdout_of']}: never trained on")
    if info.get("golden"):
        raise RuntimeError(f"{name} has golden-match frames: never trained on")


TRAIN_INFO = "train.json"


def is_full_training(info: dict[str, Any]) -> bool:
    """Trained for the configured epochs on every frame: not a quick check."""
    return info.get("limit") is None and info["epochs"] == info["run"]["epochs"]


def find_trained(ref: str) -> tuple[Path, dict[str, Any]]:
    """A training output and its train.json. `ref` is "<run>/<folder>" under models/, or
    "<run>" for the run's newest full training (folder names start with the date); quick
    checks (`--epochs`, `--limit`) are only used when named."""
    run_dir = models_dir() / ref
    if (run_dir / TRAIN_INFO).exists():
        folder = run_dir
    else:
        done = sorted(
            p.parent
            for p in run_dir.glob(f"*/{TRAIN_INFO}")
            if is_full_training(json.loads(p.read_text()))
        )
        if not done:
            raise FileNotFoundError(
                f"no full training in {run_dir}: run `saha detect train {ref}` first"
            )
        folder = done[-1]
    info: dict[str, Any] = json.loads((folder / TRAIN_INFO).read_text())
    if not (folder / info["weights"]).exists():
        raise FileNotFoundError(f"{folder / info['weights']} is missing")
    return folder, info


def split_frames(
    frames: list[LabeledFrame], val_share: float, seed: int
) -> tuple[list[LabeledFrame], list[LabeledFrame]]:
    """(train, valid): `val_share` of each match's frames, at random, set aside (at least one
    per match that has two or more)."""
    rng = random.Random(seed)
    train: list[LabeledFrame] = []
    valid: list[LabeledFrame] = []
    for match in sorted({f.match_id for f in frames}):
        fs = sorted((f for f in frames if f.match_id == match), key=lambda f: f.image.name)
        rng.shuffle(fs)
        n = max(1, round(val_share * len(fs))) if len(fs) >= 2 else 0
        valid += fs[:n]
        train += fs[n:]
    return train, valid


def yolo_lines(frame: LabeledFrame, classes: list[str], width: int, height: int) -> list[str]:
    """One `class cx cy w h` line (0-1, clipped to the image) per box with a trained label."""
    lines = []
    for b in frame.boxes:
        if b.label not in classes:
            continue
        x1, x2 = (min(max(v, 0.0), width) for v in (b.box.x1, b.box.x2))
        y1, y2 = (min(max(v, 0.0), height) for v in (b.box.y1, b.box.y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{classes.index(b.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def write_yolo_dataset(
    train: list[LabeledFrame], valid: list[LabeledFrame], classes: list[str], out: Path
) -> Path:
    """Copy the frames and write their labels in the YOLO layout; returns data.yaml."""
    for part, frames in (("train", train), ("valid", valid)):
        images, labels = out / part / "images", out / part / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for f in frames:
            image = cv2.imread(str(f.image))
            if image is None:
                raise RuntimeError(f"cannot read {f.image}")
            h, w = image.shape[:2]
            shutil.copy2(f.image, images / f.image.name)
            text = "\n".join(yolo_lines(f, classes, w, h))
            (labels / f"{f.image.stem}.txt").write_text(text + ("\n" if text else ""))
    data = {
        "path": str(out),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(classes),
        "names": dict(enumerate(classes)),
    }
    path = out / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _train_ultralytics(
    run: TrainRun, data_yaml: Path, out: Path, device: str, epochs: int, seed: int
) -> Path:
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics.utils import SETTINGS

    SETTINGS.update({"sync": False})
    from ultralytics import YOLO

    weights = models_dir() / "pretrained" / f"{run.model}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    model.train(
        data=str(data_yaml),
        imgsz=run.input,
        epochs=epochs,
        batch=run.batch,
        device=0 if device == "cuda" else device,
        project=str(out),
        name="ultralytics",
        exist_ok=True,
        seed=seed,
        plots=False,  # plotting fetches a font from Ultralytics' servers
        verbose=False,
    )
    best = out / "ultralytics" / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"training finished without {best}")
    return best


def _train_rfdetr(
    run: TrainRun, dataset_dir: Path, out: Path, device: str, epochs: int, seed: int
) -> Path:
    os.environ.setdefault("RF_HOME", str(models_dir() / "pretrained" / "rfdetr"))
    import rfdetr

    model = getattr(rfdetr, f"RFDETR{run.model.capitalize()}")(resolution=run.input, device=device)
    work = out / "rfdetr"
    model.train(
        dataset_dir=str(dataset_dir),
        epochs=epochs,
        batch_size=run.batch,
        grad_accum_steps=run.grad_accum,
        output_dir=str(work),
        seed=seed,
        tensorboard=False,
        wandb=False,
    )
    for name in (
        "checkpoint_best_total.pth",
        "checkpoint_best_ema.pth",
        "checkpoint_best_regular.pth",
    ):
        if (work / name).exists():
            return work / name
    raise RuntimeError(f"training finished without a best checkpoint in {work}")


def train(
    run_name: str,
    *,
    tag: str = "v1",
    epochs: int | None = None,
    input_size: int | None = None,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Fine-tune one configured run. `epochs`, `input_size` and `limit` (frames) override the
    config for quick checks and are recorded in train.json."""
    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.bakeoff import _versions

    cfg = load_detect_config()
    tc: TrainConfig = cfg.train
    run = next((r for r in tc.runs if r.name == run_name), None)
    if run is None:
        raise RuntimeError(f"unknown run {run_name!r}; configured: {[r.name for r in tc.runs]}")
    if input_size is not None:
        run = run.model_copy(update={"input": input_size})
    out = models_dir() / run.name / f"{date.today().isoformat()}_{tag}"
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already exists: pick another --tag")

    frames: list[LabeledFrame] = []
    sources = {}
    for name in tc.datasets:
        check_trainable(name, cfg.bakeoff.datasets)
        frames += load_labeled_frames(name, forbidden_matches=golden_matches())
        sources[name] = latest_export(data_dir() / "datasets" / name).name
    frames.sort(key=lambda f: f.image.name)
    if limit:
        frames = frames[:limit]
    train_f, valid_f = split_frames(frames, tc.val_share, tc.seed)
    device = pick_device(tc.device)
    n_epochs = epochs or run.epochs
    log(
        f"{run.name}: {len(train_f)} frames to learn from, {len(valid_f)} to watch; "
        f"{n_epochs} epochs at {run.input} px on {device}"
    )

    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="saha-train-") as work:
            data_yaml = write_yolo_dataset(train_f, valid_f, tc.classes, Path(work))
            if run.backend == "ultralytics":
                best = _train_ultralytics(run, data_yaml, out, device, n_epochs, tc.seed)
            else:
                best = _train_rfdetr(run, data_yaml.parent, out, device, n_epochs, tc.seed)
    except BaseException:
        if not any(out.iterdir()):  # failed before writing anything: free the tag
            out.rmdir()
        raise
    minutes = (time.time() - started) / 60
    info = {
        "run": run.model_dump(mode="json"),
        "epochs": n_epochs,
        "limit": limit,
        "classes": tc.classes,
        "datasets": sources,  # dataset -> the CVAT export it was trained from
        "val_share": tc.val_share,
        "seed": tc.seed,
        "train_frames": [f.image.name for f in train_f],
        "valid_frames": [f.image.name for f in valid_f],
        "weights": str(best.relative_to(out)),
        "device": device,
        "minutes": round(minutes, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": _versions(),
    }
    (out / TRAIN_INFO).write_text(json.dumps(info, indent=1) + "\n")
    log(f"done in {minutes:.1f} min: {best}")
    return out
