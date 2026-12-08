"""WASB ball detector (Tarashima et al., BMVC 2023): reads three consecutive frames and outputs,
for each, a heatmap of where the ball is. Seeing motion helps with a small, blurred or
half-hidden ball, which single-frame detectors miss (ADR 0007).

Code: github.com/nttcom/WASB-SBDT (MIT), cloned into models/third_party/ at a pinned commit; we
load only its network (src/models/hrnet.py) and do the pre- and post-processing here, matching
its test settings. Its own runner requires an NVIDIA GPU; this runs on MPS and CPU too.
Weights: the authors' soccer model, checked against a SHA-256."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.config import ConfigModel
from saha_ml.detect.base import Box, Detection
from saha_ml.paths import repo_root

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet, as in WASB's transforms
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FRAMES_IN = 3  # frames read at once, and heatmaps out
DRAW_SIZE_PX = 14.0  # WASB gives a point; this box size is only for drawing and NMS


class WASBConfig(ConfigModel):
    repo: Path
    repo_url: str
    commit: str
    weights: Path
    weights_url: str
    weights_sha256: str


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else repo_root() / path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_wasb(cfg: WASBConfig, log=print) -> None:
    """Clone the code at the pinned commit and download the weights, if missing."""
    repo = _abs(cfg.repo)
    if not repo.exists():
        log(f"cloning {cfg.repo_url} at {cfg.commit[:7]}")
        subprocess.run(["git", "clone", "-q", cfg.repo_url, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", cfg.commit], check=True)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != cfg.commit:
        raise RuntimeError(f"{repo} is at {head[:7]}, expected {cfg.commit[:7]}")
    weights = _abs(cfg.weights)
    if not weights.exists():
        log(f"downloading WASB weights to {weights}")
        weights.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cfg.weights_url, weights)
    if _sha256(weights) != cfg.weights_sha256:
        raise RuntimeError(f"{weights}: SHA-256 does not match the config")


class _AttrDict(dict):
    """WASB's network reads its config both as cfg["key"] and as cfg.KEY (it was written for
    Hydra/OmegaConf configs); a plain dict with attribute access covers both."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _attrdict(value: Any) -> Any:
    if isinstance(value, dict):
        return _AttrDict({k: _attrdict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_attrdict(v) for v in value]
    return value


def heatmap_peaks(heatmap: np.ndarray, threshold: float) -> list[tuple[float, float, float]]:
    """(x, y, score) per blob above `threshold`: the heat-weighted centre, scored by the blob's
    peak (a 0-1 confidence, comparable to other detectors' scores)."""
    mask = (heatmap > threshold).astype(np.uint8)
    n, labels = cv2.connectedComponents(mask)
    peaks = []
    for label in range(1, n):
        ys, xs = np.nonzero(labels == label)
        w = heatmap[ys, xs]
        peaks.append(
            (float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.max()))
        )
    return peaks


def build_network(cfg: WASBConfig, weights: Path | None) -> Any:
    """WASB's HRNet: 3 frames in (9 channels), a heatmap logit per frame out, as {0: tensor}.
    `weights`: a checkpoint with `model_state_dict` (the authors' or one of ours); None gives
    a freshly initialized network."""
    import torch
    import yaml

    repo = _abs(cfg.repo)
    spec = importlib.util.spec_from_file_location("wasb_hrnet", repo / "src/models/hrnet.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"WASB code not found in {repo}: run fetch_wasb first")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_cfg: dict[str, Any] = yaml.safe_load((repo / "src/configs/model/wasb.yaml").read_text())
    if model_cfg["frames_in"] != FRAMES_IN or model_cfg["frames_out"] != FRAMES_IN:
        raise ValueError("expected a 3-frames-in, 3-heatmaps-out WASB model")
    model = module.HRNet(_attrdict(model_cfg))
    if weights is not None:
        # weights_only: refuse anything but tensors and plain containers (no pickled code).
        checkpoint = torch.load(_abs(weights), map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in checkpoint["model_state_dict"].items()}
        model.load_state_dict(state)
    return model


def input_size(width: int, frame_wh: tuple[int, int]) -> tuple[int, int]:
    """(width, height) the frames are shrunk to: `width`, keeping the frame's shape."""
    w, h = frame_wh
    in_h = round(width * h / w)
    if in_h % 8 or width % 8:
        raise ValueError(f"input {width}x{in_h}: both sides must be multiples of 8")
    return width, in_h


def to_planes(frame_rgb: np.ndarray) -> np.ndarray:
    """One RGB frame (uint8, already at the input size) as WASB's normalized (3, H, W)."""
    return ((frame_rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


class WASBBallDetector:
    """Ball detections for each frame of a clip of three consecutive frames."""

    frames_in = FRAMES_IN

    def __init__(
        self,
        cfg: WASBConfig,
        input_width: int,
        device: str,
        min_score: float,
        weights: Path | None = None,
    ):
        """`weights`: one of our trained checkpoints; the authors' soccer weights if None."""
        import torch

        model = build_network(cfg, weights if weights is not None else cfg.weights)
        self._model = model.eval().to(device)
        self._torch = torch
        self._device = device
        self._input_width = input_width
        self._min_score = min_score

    def predict_clip(self, frames_bgr: list[np.ndarray]) -> list[list[Detection]]:
        torch = self._torch
        if len(frames_bgr) != self.frames_in:
            raise ValueError(f"WASB needs {self.frames_in} frames, got {len(frames_bgr)}")
        h, w = frames_bgr[0].shape[:2]
        in_w, in_h = input_size(self._input_width, (w, h))
        planes = [
            to_planes(
                cv2.cvtColor(
                    cv2.resize(frame, (in_w, in_h), interpolation=cv2.INTER_LINEAR),
                    cv2.COLOR_BGR2RGB,
                )
            )
            for frame in frames_bgr
        ]
        x = torch.from_numpy(np.concatenate(planes)[None]).to(self._device)
        with torch.no_grad():
            heatmaps = self._model(x)[0].sigmoid()[0].cpu().numpy()  # (3, in_h, in_w)
        sx, sy = w / in_w, h / in_h
        half = DRAW_SIZE_PX / 2
        out: list[list[Detection]] = []
        for hm in heatmaps:
            dets = []
            for px, py, score in heatmap_peaks(hm, self._min_score):
                cx, cy = (px + 0.5) * sx - 0.5, (py + 0.5) * sy - 0.5
                dets.append(
                    Detection(Box(cx - half, cy - half, cx + half, cy + half), "ball", score)
                )
            out.append(dets)
        return out
