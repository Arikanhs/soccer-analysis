"""`saha pitch train <run>`: train the pitch keypoint model on the captain's labels (Phase M3).

The frames of `train.datasets` (configs/keypoints.yaml) are split per match into frames to learn
from and frames to watch training on (`val_share`, seeded): after each epoch the model finds the
keypoints in those, and the epoch with the best F1 is kept, with its score threshold. Each
training sample is a frame zoomed in at a random place, slightly turned, sometimes mirrored,
recoloured or blurred, and cropped (`crop`, mostly around a labeled keypoint) to fit
a GPU's memory; the frames watched are seen whole (pitch/model.py). Golden, held-out and test-match frames are refused:
they test the model, so it must never see them.

The result goes to models/<run>/<YYYY-MM-DD>_<tag>/: best.pt (the weights of the best epoch),
last.pt (everything needed to go on after the latest epoch, should the run be cut off:
`--resume`) and, at the end, train.json.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.ball.metrics import Point, Scored, best_threshold
from saha_ml.paths import data_dir, git_commit, models_dir
from saha_ml.pitch.config import KeypointRun, KeypointTrainConfig, load_keypoints_config
from saha_ml.pitch.labels import Labels, latest_export, load_keypoint_labels
from saha_ml.pitch.model import (
    View,
    build_network,
    full_view,
    loss_fn,
    make_target,
    mirror_map,
    random_view,
    read_frame,
    read_output,
    to_planes,
)

TASK = "pitch-keypoints"  # train.json "task": how `saha progress` tells these runs apart
TRAIN_INFO = "train.json"
WEIGHTS = "best.pt"
CHECKPOINT = "last.pt"  # the latest epoch's full state, to continue a stopped run
PRETRAINED_DIR = "pretrained/torchvision"  # under models/


@dataclass(frozen=True)
class LabeledFrame:
    dataset: str
    match_id: str
    image: Path
    labels: Labels


def keypoint_names() -> list[str]:
    from saha_ml.config import load_pitch

    return [k.name for k in load_pitch().keypoints]


def check_trainable(dataset: Path) -> dict[str, Any]:
    """The dataset's info, if it may be trained on: a pitch-keypoints dataset that isn't
    golden, held out or from a test match."""
    from saha_ml.ingest.sampler import held_out_from
    from saha_ml.labeling.cvat import PITCH_KIND, dataset_info

    info = dataset_info(dataset)
    if info.get("kind") != PITCH_KIND:
        raise RuntimeError(f"{dataset.name} is not a pitch-keypoints dataset")
    if why := held_out_from(info):
        raise RuntimeError(f"{dataset.name} is {why}: never trained on")
    if info.get("golden"):
        raise RuntimeError(f"{dataset.name} has golden-match frames: never trained on")
    return info


def load_frames(
    dataset: Path, names: Sequence[str], forbidden_matches: Sequence[str] = ()
) -> list[LabeledFrame]:
    """Every frame of the dataset (manifest.csv) with its labels; a frame missing from the
    labels, or from a golden or test match, is an error."""
    labels = load_keypoint_labels(dataset, names)
    out = []
    with (dataset / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            image = dataset / row["image"]
            if row["match_id"] in forbidden_matches:
                raise RuntimeError(f"{dataset.name}: {image.name} is from a golden or test match")
            if image.name not in labels:
                raise RuntimeError(f"{dataset.name}: {image.name} is not in the labels")
            out.append(LabeledFrame(dataset.name, row["match_id"], image, labels[image.name]))
    return out


def split_frames(
    frames: list[LabeledFrame], val_share: float, seed: int
) -> tuple[list[LabeledFrame], list[LabeledFrame]]:
    """(train, valid): `val_share` of each match's frames set aside at random (at least one per
    match that has two or more, when `val_share` > 0)."""
    rng = random.Random(seed)
    train: list[LabeledFrame] = []
    valid: list[LabeledFrame] = []
    for match in sorted({f.match_id for f in frames}):
        fs = sorted((f for f in frames if f.match_id == match), key=lambda f: f.image.name)
        rng.shuffle(fs)
        n = max(1, round(val_share * len(fs))) if val_share > 0 and len(fs) >= 2 else 0
        valid += fs[:n]
        train += fs[n:]
    return train, valid


def frame_id(f: LabeledFrame) -> str:
    return f"{f.dataset}/{f.image.name}"


def view_points(
    labels: Labels, view: View, names: Sequence[str], mirror: dict[str, str], occluded: bool
) -> dict[int, Point]:
    """The labeled points in input pixels, by keypoint index (renamed when the view mirrors)."""
    index = {n: i for i, n in enumerate(names)}
    out = {}
    for name, lab in labels.items():
        if lab.occluded and not occluded:
            continue
        k = index[mirror[name] if view.flip else name]
        out[k] = view.to_input((lab.x, lab.y))
    return out


def jitter(rgb: np.ndarray, cfg: KeypointTrainConfig, rng: random.Random) -> np.ndarray:
    """Brightness, contrast and saturation changes, and a motion blur, each sometimes."""
    x = rgb
    cj = cfg.color_jitter
    if rng.random() < cj.p:
        b = rng.uniform(1 - cj.brightness, 1 + cj.brightness)
        c = rng.uniform(1 - cj.contrast, 1 + cj.contrast)
        s = rng.uniform(1 - cj.saturation, 1 + cj.saturation)
        f = x.astype(np.float32) * b
        f = (f - f.mean()) * c + f.mean()
        gray = f.mean(axis=2, keepdims=True)
        x = np.clip((f - gray) * s + gray, 0, 255).astype(np.uint8)
    if rng.random() < cfg.blur.p:
        n = rng.randint(2, cfg.blur.max_px)
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2, :] = 1.0 / n
        m = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, m, (n, n))
        x = cv2.filter2D(x, -1, kernel / max(kernel.sum(), 1e-6))
    return x


class Samples:
    """The training frames as a torch Dataset: each read through a new random view."""

    def __init__(
        self,
        frames: list[LabeledFrame],
        run: KeypointRun,
        cfg: KeypointTrainConfig,
        names: Sequence[str],
        seed: int,
    ):
        self.frames = frames
        self.run = run
        self.cfg = cfg
        self.names = list(names)
        self.mirror = mirror_map(names)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> tuple[np.ndarray, ...]:
        f = self.frames[i]
        rng = random.Random(f"{self.seed}/{self.epoch}/{i}")
        cfg = self.cfg
        around = None
        if f.labels and rng.random() < cfg.keypoint_crop_share:
            lab = f.labels[rng.choice(sorted(f.labels))]
            around = (lab.x, lab.y)
        view = random_view(
            rng, self.run.input, self.run.crop, cfg.max_zoom, cfg.max_rotate_deg, cfg.hflip, around
        )
        rgb = cv2.cvtColor(view.warp(read_frame(f.image)), cv2.COLOR_BGR2RGB)
        points = view_points(f.labels, view, self.names, self.mirror, cfg.occluded)
        t = make_target(points, len(self.names), self.run.crop, cfg.sigma)
        return to_planes(jitter(rgb, cfg, rng)), t.heat, t.offset, t.cell, t.mask


def predict_frames(
    model: Any, frames: Sequence[np.ndarray], view: View, device: str
) -> list[list[Scored]]:
    """Each keypoint's best place in each frame (BGR, as read from the video), in video pixels,
    with its score: one forward pass."""
    import torch

    x = np.stack([to_planes(cv2.cvtColor(view.warp(f), cv2.COLOR_BGR2RGB)) for f in frames])
    model.eval()
    with torch.no_grad():
        heat, off = model(torch.from_numpy(x).to(device))
    return [
        [(*view.to_video(x_, y_), s) for x_, y_, s in read_output(h, o)]
        for h, o in zip(heat.float().cpu().numpy(), off.float().cpu().numpy(), strict=True)
    ]


def predict(
    model: Any, images: Sequence[Path], size: tuple[int, int], device: str, batch: int
) -> list[list[Scored]]:
    """Each keypoint's best place in each frame, in video pixels, with its score."""
    view = full_view(size)
    out: list[list[Scored]] = []
    for b in range(0, len(images), batch):
        out += predict_frames(model, [read_frame(p) for p in images[b : b + batch]], view, device)
    return out


def validate(
    model: Any,
    frames: list[LabeledFrame],
    run: KeypointRun,
    cfg: KeypointTrainConfig,
    names: Sequence[str],
    device: str,
) -> dict[str, Any]:
    """Found, wrong and missed keypoints over the frames at the threshold with the best F1;
    per keypoint, the share of its labels found."""
    preds = predict(model, [f.image for f in frames], run.size, device, run.batch)
    pairs: list[tuple[Point | None, Scored | None]] = []
    for f, ps in zip(frames, preds, strict=True):
        for name, p in zip(names, ps, strict=True):
            lab = f.labels.get(name)
            pairs.append((None if lab is None else (lab.x, lab.y), p))
    threshold, s = best_threshold(pairs, cfg.match_px)
    errors, per_kp = [], {}
    for k, name in enumerate(names):
        mine = pairs[k :: len(names)]
        hits = [
            math.hypot(p[0] - lab[0], p[1] - lab[1])
            for lab, p in mine
            if lab is not None and p is not None and p[2] >= threshold
        ]
        hits = [d for d in hits if d <= cfg.match_px]
        errors += hits
        n = sum(lab is not None for lab, _ in mine)
        per_kp[name] = round(len(hits) / n, 4) if n else None
    d = s.as_dict()
    return {
        "threshold": threshold,
        **d,
        "frames": len(frames),
        "error_px_median": round(statistics.median(errors), 2) if errors else None,
        "recall_per_keypoint": per_kp,
    }


def find_run_folder(ref: str) -> Path:
    """A training output folder: "<run>/<folder>" under models/, or a path."""
    folder = Path(ref) if Path(ref).is_absolute() else models_dir() / ref
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder}: no such training folder")
    return folder


def _save(obj: Any, path: Path) -> None:
    """torch.save through a temporary file, so a run cut off mid-write keeps the old file."""
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    try:
        tmp.replace(path)
    except OSError:  # a mounted drive that can't rename over a file: save it in place
        torch.save(obj, path)
        tmp.unlink(missing_ok=True)


def lr_factor(run: KeypointRun, n_epochs: int) -> Callable[[int], float]:
    """The learning rate's share of `run.lr` in each epoch (0-based): a linear warmup, then a
    cosine decay to 1/100."""

    def f(e: int) -> float:
        if e < run.warmup_epochs:
            return (e + 1) / (run.warmup_epochs + 1)
        rest = max(n_epochs - run.warmup_epochs, 1)
        t = min((e - run.warmup_epochs) / rest, 1.0)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))

    return f


def train(
    run_name: str,
    *,
    tag: str = "v1",
    epochs: int | None = None,
    limit: int | None = None,
    device: str | None = None,
    datasets: Sequence[str] | None = None,
    resume: str | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train one configured run. `epochs` and `limit` (frames) override the config for quick
    checks and are recorded in train.json; `device` overrides `train.device`, and `datasets`
    `train.datasets`. `resume` continues a stopped run ("<run>/<folder>") from its last.pt, in
    its own folder, with the same frames, optimizer and schedule."""
    import torch
    from torch.utils.data import DataLoader

    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.bakeoff import _versions
    from saha_ml.ingest.sampler import untrainable_matches

    tc = load_keypoints_config().train
    run = next((r for r in tc.runs if r.name == run_name), None)
    if run is None:
        raise RuntimeError(f"unknown run {run_name!r}; configured: {[r.name for r in tc.runs]}")
    state: dict[str, Any] | None = None
    if resume:
        out = find_run_folder(resume)
        if out.parent.name != run.name:
            raise RuntimeError(f"{out} is not a {run.name} run")
        if (out / TRAIN_INFO).exists():
            raise RuntimeError(f"{out} finished: nothing to continue")
        if not (out / CHECKPOINT).exists():
            raise RuntimeError(f"{out} has no {CHECKPOINT} to go on from")
        state = torch.load(out / CHECKPOINT, map_location="cpu", weights_only=True)
        limit = state["limit"] if limit is None else limit
    else:
        out = models_dir() / run.name / f"{date.today().isoformat()}_{tag}"
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"{out} already exists: pick another --tag")

    names = keypoint_names()
    frames: list[LabeledFrame] = []
    sources = {}
    for name in datasets or tc.datasets:
        dataset = data_dir() / "datasets" / name
        check_trainable(dataset)
        frames += load_frames(dataset, names, forbidden_matches=untrainable_matches())
        sources[name] = latest_export(dataset).name
    frames.sort(key=frame_id)
    if limit:
        frames = frames[:limit]
    train_f, valid_f = split_frames(frames, tc.val_share, tc.seed)
    frame_ids = {
        "train_frames": [frame_id(f) for f in train_f],
        "valid_frames": [frame_id(f) for f in valid_f],
    }
    if state is not None and any(state[k] != v for k, v in frame_ids.items()):
        raise RuntimeError(f"{out} was trained on other frames: the datasets or the split changed")
    device = pick_device(device or tc.device)
    amp = run.amp and device == "cuda"
    n_epochs = epochs or (state["planned_epochs"] if state else run.epochs)
    first = int(state["epoch"]) + 1 if state else 1
    if first > n_epochs:
        raise RuntimeError(f"nothing to do: epoch {first} is past the run's {n_epochs}")

    torch.manual_seed(tc.seed)
    pretrained = models_dir() / PRETRAINED_DIR if run.pretrained and state is None else None
    model = build_network(run.backbone, len(names), run.channels, pretrained_dir=pretrained)
    if state is not None:
        model.load_state_dict(state["model_state_dict"])
    model = model.to(device)
    data = Samples(train_f, run, tc, names, tc.seed)
    loader_args: dict[str, Any] = {
        "batch_size": min(run.batch, len(data)),
        "shuffle": True,
        "drop_last": True,
    }
    if tc.workers:
        loader_args |= {"num_workers": tc.workers, "persistent_workers": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=run.weight_decay)
    factor = lr_factor(run, n_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if state is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if amp and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
    labeled = sum(len(f.labels) for f in train_f)
    log(
        f"{run.name}: {len(train_f)} frames ({labeled} keypoints) to learn from, {len(valid_f)} "
        f"to watch; {n_epochs} epochs at {run.size[0]}x{run.size[1]} (crops {run.crop[0]}x"
        f"{run.crop[1]}) on {device}"
        + (" (half precision)" if amp else "")
        + (
            f", {run.backbone} from ImageNet"
            if run.pretrained
            else f", {run.backbone} from scratch"
        )
    )

    history: list[dict[str, Any]] = list(state["history"]) if state else []
    best = next((r for r in history if r["epoch"] == state["best_epoch"]), None) if state else None
    resumed_at: list[int] = [*state["resumed_at"], first] if state else []
    minutes_before = float(state["minutes"]) if state else 0.0
    if state is not None:
        log(f"going on in {out} at epoch {first} (best so far: epoch {best and best['epoch']})")

    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        for epoch in range(first, n_epochs + 1):
            t0 = time.time()
            for g in optimizer.param_groups:
                g["lr"] = run.lr * factor(epoch - 1)
            data.epoch = epoch
            gen = torch.Generator().manual_seed(tc.seed * 1000 + epoch)
            loader = DataLoader(data, generator=gen, **loader_args)  # type: ignore[arg-type]
            model.train()
            totals, steps = [0.0, 0.0], 0
            for x, heat, offset, cell, mask in loader:
                x, heat, offset = x.to(device), heat.to(device), offset.to(device)
                cell, mask = cell.to(device), mask.to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    h, o = model(x)
                lh, lo = loss_fn(h, o, heat, offset, cell, mask)
                optimizer.zero_grad()
                scaler.scale(lh + lo).backward()
                scaler.step(optimizer)
                scaler.update()
                totals[0] += lh.item()
                totals[1] += lo.item()
                steps += 1
            row: dict[str, Any] = {
                "epoch": epoch,
                "loss": round(totals[0] / max(steps, 1), 6),
                "offset_loss": round(totals[1] / max(steps, 1), 6),
                "lr": run.lr * factor(epoch - 1),
            }
            if valid_f:
                row["valid"] = validate(model, valid_f, run, tc, names, device)
            row["minutes"] = round((time.time() - t0) / 60, 2)
            history.append(row)
            v = row.get("valid")
            log(
                f"  epoch {epoch}/{n_epochs}: loss {row['loss']:.4f} + {row['offset_loss']:.4f}"
                + (
                    f", valid F1 {v['f1']:.3f} (recall {v['recall']}, precision "
                    f"{v['precision']}, {v['error_px']} px, at {v['threshold']})"
                    if v
                    else ""
                )
                + f", {row['minutes']:.1f} min"
            )
            better = best is None or not valid_f
            if not better:
                b = best["valid"]  # type: ignore[index]
                better = (v["f1"], -(v["error_px"] or 1e9)) > (b["f1"], -(b["error_px"] or 1e9))
            if better:
                best = row
                _save({"model_state_dict": model.state_dict(), "epoch": epoch}, out / WEIGHTS)
            _save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if amp else None,
                    "epoch": epoch,
                    "planned_epochs": n_epochs,
                    "limit": limit,
                    **frame_ids,
                    "history": history,
                    "best_epoch": best["epoch"],  # type: ignore[index]
                    "minutes": minutes_before + (time.time() - started) / 60,
                    "resumed_at": resumed_at,
                },
                out / CHECKPOINT,
            )
    except BaseException:
        if not any(out.iterdir()):  # failed before writing anything: free the tag
            out.rmdir()
        raise
    minutes = minutes_before + (time.time() - started) / 60
    assert best is not None
    weights = pretrained_url(run)
    info = {
        "task": TASK,
        "run": run.model_dump(mode="json"),
        "epochs": n_epochs,
        "limit": limit,
        "keypoints": names,
        "datasets": sources,  # dataset -> the CVAT export it was trained from
        "init_weights": weights,
        "settings": tc.model_dump(mode="json", exclude={"runs", "datasets"}),
        **frame_ids,
        "best_epoch": best["epoch"],
        "threshold": best.get("valid", {}).get("threshold"),
        "valid": best.get("valid"),
        "history": history,
        "weights": WEIGHTS,
        "device": device,
        "minutes": round(minutes, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "versions": _versions(),
    }
    if resumed_at:
        info["resumed_at"] = resumed_at
    (out / TRAIN_INFO).write_text(json.dumps(info, indent=1) + "\n")
    log(f"done in {minutes:.1f} min: best epoch {best['epoch']}, {out / WEIGHTS}")
    return out


def pretrained_url(run: KeypointRun) -> str | None:
    if not run.pretrained:
        return None
    from saha_ml.pitch.model import pretrained_weights

    return str(pretrained_weights(run.backbone).url)
