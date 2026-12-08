"""`saha ball train <run>`: train the multi-frame ball model on the labeled clips (ADR 0007).

The model is WASB's network (detect/wasb.py): three consecutive frames in, a heatmap of the
ball for each out. Training follows WASB's own setup: the target is a small disc at the ball
in each frame where it is visible (empty where it isn't), the loss is its weighted binary
cross-entropy, and Adam's learning rate drops tenfold at `lr_steps`. Each sample is three
consecutive frames of one clip, cropped (`crop`, mostly around the ball), sometimes zoomed in,
mirrored or recoloured, the same way for all three.

The labeled clips of `train.datasets` (configs/ball.yaml) are split per match into clips to
learn from and whole clips to watch training on (`val_share`, seeded): after each epoch the
model finds the ball in every frame of those, and the epoch with the best F1 is kept.
Held-out and golden datasets are refused: they test the model, so it must never see them.

The result goes to models/<run>/<YYYY-MM-DD>_<tag>/: best.pt (WASB's checkpoint layout, so
WASBBallDetector loads it) and train.json.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.ball.clips import load_clips_info
from saha_ml.ball.config import BallTrainConfig, TrainRun, load_ball_config
from saha_ml.ball.labels import latest_clips_export, load_ball_labels
from saha_ml.ball.metrics import Point, Scored, best_threshold
from saha_ml.detect.wasb import (
    FRAMES_IN,
    WASBConfig,
    build_network,
    heatmap_peaks,
    input_size,
    to_planes,
)
from saha_ml.paths import data_dir, git_commit, models_dir

TRAIN_INFO = "train.json"
WEIGHTS = "best.pt"
VIDEO_WH = (1920, 1080)  # every ingested video so far; checked on each frame read
MIN_PEAK = 0.05  # heatmap peaks below this are not candidates at all


@dataclass(frozen=True)
class LabeledClip:
    dataset: str
    id: str
    match_id: str
    kind: str
    images: tuple[Path, ...]  # in frame order
    balls: tuple[Point | None, ...]  # the labeled ball per frame, None where not visible


def check_trainable(dataset: Path) -> dict[str, Any]:
    """The dataset's info, if it may be trained on; refuses held-out and golden ones."""
    info = load_clips_info(dataset)
    if info.get("holdout_of"):
        raise RuntimeError(
            f"{dataset.name} is held out from {info['holdout_of']}: never trained on"
        )
    if info.get("golden"):
        raise RuntimeError(f"{dataset.name} has golden-match frames: never trained on")
    return info


def load_labeled_clips(dataset: Path, forbidden_matches: Sequence[str] = ()) -> list[LabeledClip]:
    info = load_clips_info(dataset)
    labels = load_ball_labels(dataset)
    out = []
    for c in info["clips"]:
        if c["match_id"] in forbidden_matches:
            raise RuntimeError(f"{dataset.name}: clip {c['id']} is from a golden match")
        names = [f"{c['match_id']}_f{f:06d}.jpg" for f in range(c["start"], c["end"])]
        missing = [n for n in names if n not in labels]
        if missing:
            raise RuntimeError(f"{dataset.name}: {len(missing)} frames of {c['id']} unlabeled")
        out.append(
            LabeledClip(
                dataset=dataset.name,
                id=c["id"],
                match_id=c["match_id"],
                kind=c["kind"],
                images=tuple(dataset / "images" / n for n in names),
                balls=tuple(None if (p := labels[n]) is None else (p.x, p.y) for n in names),
            )
        )
    return out


def split_clips(
    clips: list[LabeledClip], val_share: float, seed: int
) -> tuple[list[LabeledClip], list[LabeledClip]]:
    """(train, valid): `val_share` of each match's clips, whole and at random, set aside (at
    least one per match that has two or more, when `val_share` > 0)."""
    rng = random.Random(seed)
    train: list[LabeledClip] = []
    valid: list[LabeledClip] = []
    for match in sorted({c.match_id for c in clips}):
        cs = sorted((c for c in clips if c.match_id == match), key=lambda c: c.id)
        rng.shuffle(cs)
        n = max(1, round(val_share * len(cs))) if val_share > 0 and len(cs) >= 2 else 0
        valid += cs[:n]
        train += cs[n:]
    return train, valid


def disc(wh: tuple[int, int], centre: Point, radius: float) -> np.ndarray:
    """A (h, w) map, 1 within `radius` of `centre` (pixel-index coordinates), else 0."""
    w, h = wh
    ys, xs = np.mgrid[0:h, 0:w]
    return (((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) <= radius**2).astype(np.float32)


@dataclass(frozen=True)
class Crop:
    """A region of the video frame (x0, y0, w, h in video pixels) shown at `out` size."""

    x0: int
    y0: int
    w: int
    h: int
    out: tuple[int, int]
    flip: bool = False

    def to_out(self, p: Point) -> Point:
        """A video point (continuous coordinates) in the output's pixel-index coordinates."""
        x = (p[0] - self.x0) * self.out[0] / self.w
        y = (p[1] - self.y0) * self.out[1] / self.h
        if self.flip:
            x = self.out[0] - x
        return x - 0.5, y - 0.5

    def to_video(self, px: float, py: float) -> Point:
        """An output pixel (index coordinates) in video coordinates."""
        x = px + 0.5
        if self.flip:
            x = self.out[0] - x
        return self.x0 + x * self.w / self.out[0], self.y0 + (py + 0.5) * self.h / self.out[1]


def pick_crop(
    balls: Sequence[Point | None],
    run: TrainRun,
    cfg: BallTrainConfig,
    rng: random.Random,
    video_wh: tuple[int, int] = VIDEO_WH,
) -> Crop:
    """A training crop: `run.crop` pixels at the input scale, zoomed in by up to `max_zoom`,
    placed around a visible ball `ball_crop_share` of the time, else anywhere."""
    vw, vh = video_wh
    in_w, in_h = input_size(run.input, video_wh)
    zoom = 1 + rng.uniform(0, cfg.max_zoom)
    w = min(vw, round(run.crop[0] * vw / in_w / zoom))
    h = min(vh, round(run.crop[1] * vh / in_h / zoom))
    visible = [b for b in balls if b is not None]
    if visible and rng.random() < cfg.ball_crop_share:
        bx, by = rng.choice(visible)
        margin = 0.1  # keep the ball off the crop's edge
        x0 = rng.uniform(bx - w * (1 - margin), bx - w * margin)
        y0 = rng.uniform(by - h * (1 - margin), by - h * margin)
    else:
        x0 = rng.uniform(0, vw - w)
        y0 = rng.uniform(0, vh - h)
    x0 = int(min(max(x0, 0), vw - w))
    y0 = int(min(max(y0, 0), vh - h))
    return Crop(x0, y0, w, h, run.crop, flip=rng.random() < cfg.hflip)


def full_frame(run: TrainRun, video_wh: tuple[int, int] = VIDEO_WH) -> Crop:
    return Crop(0, 0, video_wh[0], video_wh[1], input_size(run.input, video_wh))


def read_rgb(path: Path, crop: Crop) -> np.ndarray:
    """The crop of a frame as RGB at its output size, shrunk the way WASBBallDetector does."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    h, w = frame.shape[:2]
    if crop.x0 + crop.w > w or crop.y0 + crop.h > h:
        raise ValueError(f"{path.name} is {w}x{h}, smaller than the crop")
    region = frame[crop.y0 : crop.y0 + crop.h, crop.x0 : crop.x0 + crop.w]
    rgb = cv2.cvtColor(
        cv2.resize(region, crop.out, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
    )
    return rgb[:, ::-1] if crop.flip else rgb


def jitter(frames: list[np.ndarray], cfg: BallTrainConfig, rng: random.Random) -> list[np.ndarray]:
    """The same brightness, contrast and saturation change on each frame."""
    cj = cfg.color_jitter
    if rng.random() >= cj.p:
        return frames
    b = rng.uniform(1 - cj.brightness, 1 + cj.brightness)
    c = rng.uniform(1 - cj.contrast, 1 + cj.contrast)
    s = rng.uniform(1 - cj.saturation, 1 + cj.saturation)
    out = []
    for f in frames:
        x = f.astype(np.float32) * b
        x = (x - x.mean()) * c + x.mean()
        gray = x.mean(axis=2, keepdims=True)
        x = (x - gray) * s + gray
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out


def sample(
    clip: LabeledClip,
    start: int,
    crop: Crop,
    radius: float,
    frames: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(input, target) for frames start..start+2: (9, h, w) planes and (3, h, w) discs."""
    if frames is None:
        frames = [read_rgb(p, crop) for p in clip.images[start : start + FRAMES_IN]]
    x = np.concatenate([to_planes(f) for f in frames])
    targets = []
    for ball in clip.balls[start : start + FRAMES_IN]:
        if ball is None:
            targets.append(np.zeros((crop.out[1], crop.out[0]), np.float32))
        else:
            targets.append(disc(crop.out, crop.to_out(ball), radius))
    return x, np.stack(targets)


class ClipWindows:
    """Every run of three consecutive frames of the training clips, as a torch Dataset."""

    def __init__(self, clips: list[LabeledClip], run: TrainRun, cfg: BallTrainConfig, seed: int):
        self.clips = clips
        self.run = run
        self.cfg = cfg
        self.seed = seed
        self.epoch = 0
        self.index = [
            (ci, s) for ci, c in enumerate(clips) for s in range(len(c.images) - FRAMES_IN + 1)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        ci, start = self.index[i]
        clip = self.clips[ci]
        rng = random.Random(f"{self.seed}/{self.epoch}/{i}")
        crop = pick_crop(clip.balls[start : start + FRAMES_IN], self.run, self.cfg, rng)
        frames = jitter(
            [read_rgb(p, crop) for p in clip.images[start : start + FRAMES_IN]], self.cfg, rng
        )
        return sample(clip, start, crop, self.cfg.target_radius, frames)


def wbce(probs: Any, targets: Any) -> Any:
    """WASB's weighted binary cross-entropy (TrackNetV2's; focal loss with gamma 2)."""
    import torch

    p = probs.clamp(1e-4, 1 - 1e-4)
    loss = (1 - p) ** 2 * targets * torch.log(p) + p**2 * (1 - targets) * torch.log(1 - p)
    return -loss.mean()


def windows_of(n: int) -> list[int]:
    """Starts of the windows that cover frames 0..n-1 once each (the last may overlap)."""
    starts = list(range(0, n - FRAMES_IN + 1, FRAMES_IN))
    if starts and starts[-1] + FRAMES_IN < n:
        starts.append(n - FRAMES_IN)
    return starts


def predict_clip(
    model: Any, clip: LabeledClip, run: TrainRun, device: str, batch: int
) -> list[Scored | None]:
    """The model's ball in each frame of a clip: its best heatmap peak (or None)."""
    import torch

    crop = full_frame(run)
    frames = [read_rgb(p, crop) for p in clip.images]
    planes = [to_planes(f) for f in frames]
    out: list[Scored | None] = [None] * len(frames)
    starts = windows_of(len(frames))
    model.eval()
    with torch.no_grad():
        for b in range(0, len(starts), batch):
            chunk = starts[b : b + batch]
            x = np.stack([np.concatenate(planes[s : s + FRAMES_IN]) for s in chunk])
            heat = model(torch.from_numpy(x).to(device))[0].sigmoid().cpu().numpy()
            for s, maps in zip(chunk, heat, strict=True):
                for k, hm in enumerate(maps):
                    peaks = heatmap_peaks(hm, MIN_PEAK)
                    if peaks:
                        px, py, sc = max(peaks, key=lambda p: p[2])
                        out[s + k] = (*crop.to_video(px, py), sc)
    return out


def validate(
    model: Any, clips: list[LabeledClip], run: TrainRun, cfg: BallTrainConfig, device: str
) -> dict[str, Any]:
    pairs: list[tuple[Point | None, Scored | None]] = []
    for clip in clips:
        pairs += list(
            zip(clip.balls, predict_clip(model, clip, run, device, run.batch), strict=True)
        )
    threshold, s = best_threshold(pairs, cfg.match_px)
    return {"threshold": threshold, **s.as_dict()}


def train(
    run_name: str,
    *,
    tag: str = "v1",
    epochs: int | None = None,
    limit: int | None = None,
    device: str | None = None,
    datasets: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train one configured run. `epochs` and `limit` (clips) override the config for quick
    checks and are recorded in train.json; `device` overrides `train.device`, and `datasets`
    `train.datasets` (to compare with less data, say; train.json lists the ones used)."""
    import torch
    from torch.utils.data import DataLoader

    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.bakeoff import _versions
    from saha_ml.detect.config import load_detect_config
    from saha_ml.detect.wasb import _abs, _sha256, fetch_wasb
    from saha_ml.ingest.sampler import golden_matches

    tc = load_ball_config().train
    run = next((r for r in tc.runs if r.name == run_name), None)
    if run is None:
        raise RuntimeError(f"unknown run {run_name!r}; configured: {[r.name for r in tc.runs]}")
    out = models_dir() / run.name / f"{date.today().isoformat()}_{tag}"
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already exists: pick another --tag")

    clips: list[LabeledClip] = []
    sources = {}
    for name in datasets or tc.datasets:
        dataset = data_dir() / "datasets" / name
        check_trainable(dataset)
        clips += load_labeled_clips(dataset, forbidden_matches=golden_matches())
        sources[name] = latest_clips_export(dataset).name
    clips.sort(key=lambda c: c.id)
    if limit:
        clips = clips[:limit]
    train_c, valid_c = split_clips(clips, tc.val_share, tc.seed)
    device = pick_device(device or tc.device)
    n_epochs = epochs or run.epochs

    wasb_cfg: WASBConfig = load_detect_config().wasb
    init = None
    if run.init == "wasb-soccer":
        fetch_wasb(wasb_cfg, log=log)
        init = wasb_cfg.weights
    torch.manual_seed(tc.seed)
    model = build_network(wasb_cfg, init).to(device)
    data = ClipWindows(train_c, run, tc, tc.seed)
    loader_args: dict[str, Any] = {"batch_size": run.batch, "shuffle": True, "drop_last": True}
    if tc.workers:
        loader_args |= {"num_workers": tc.workers, "persistent_workers": False}
    optimizer = torch.optim.Adam(model.parameters(), lr=run.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, run.lr_steps, gamma=0.1)
    log(
        f"{run.name}: {len(train_c)} clips ({len(data)} windows) to learn from, "
        f"{len(valid_c)} to watch; {n_epochs} epochs at {run.input} px "
        f"(crops {run.crop[0]}x{run.crop[1]}) on {device}, from {run.init}"
    )

    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    try:
        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            data.epoch = epoch
            g = torch.Generator().manual_seed(tc.seed * 1000 + epoch)
            loader = DataLoader(data, generator=g, **loader_args)  # type: ignore[arg-type]
            model.train()
            total, steps = 0.0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = wbce(model(x)[0].sigmoid(), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
                steps += 1
            scheduler.step()
            row: dict[str, Any] = {"epoch": epoch, "loss": round(total / max(steps, 1), 6)}
            if valid_c:
                row["valid"] = validate(model, valid_c, run, tc, device)
            row["minutes"] = round((time.time() - t0) / 60, 2)
            history.append(row)
            v = row.get("valid")
            log(
                f"  epoch {epoch}/{n_epochs}: loss {row['loss']:.5f}"
                + (
                    f", valid F1 {v['f1']:.3f} (precision {v['precision']}, recall "
                    f"{v['recall']}, at {v['threshold']})"
                    if v
                    else ""
                )
                + f", {row['minutes']:.1f} min"
            )
            if best is None or not valid_c or v["f1"] > best["valid"]["f1"]:  # type: ignore[index]
                best = row
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, out / WEIGHTS)
    except BaseException:
        if not any(out.iterdir()):  # failed before writing anything: free the tag
            out.rmdir()
        raise
    minutes = (time.time() - started) / 60
    assert best is not None
    info = {
        "run": run.model_dump(mode="json"),
        "epochs": n_epochs,
        "limit": limit,
        "datasets": sources,  # dataset -> the CVAT export it was trained from
        "init_weights": (
            {"path": str(wasb_cfg.weights), "sha256": _sha256(_abs(wasb_cfg.weights))}
            if init
            else None
        ),
        "settings": tc.model_dump(mode="json", exclude={"runs", "datasets"}),
        "train_clips": [c.id for c in train_c],
        "valid_clips": [c.id for c in valid_c],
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
    (out / TRAIN_INFO).write_text(json.dumps(info, indent=1) + "\n")
    log(f"done in {minutes:.1f} min: best epoch {best['epoch']}, {out / WEIGHTS}")
    return out
