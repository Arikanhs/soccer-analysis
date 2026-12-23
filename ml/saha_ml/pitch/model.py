"""The pitch keypoint model: what it sees, what it learns, and how its output is read.

A frame is shown to the network through a `View`, an affine map from video pixels to the
network's input (shrunk; for training also zoomed, turned and sometimes mirrored). The network
(`KeypointNet`) puts out, at 1/4 of its input size, one heatmap per keypoint and, per keypoint,
where in a heatmap cell it sits (x and y offsets). The target heatmap is a Gaussian at the point,
exactly 1 in its cell; the loss is CenterNet's focal loss on the heatmaps plus an L1 loss on the
offsets at the labeled cells. Reading the output takes each keypoint's highest cell, adds its
offsets and maps the result back to video pixels.

Coordinates are continuous: (0, 0) is the top-left corner of the top-left pixel, as in CVAT.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

STRIDE = 4  # heatmap cells per input pixel, each way
MEAN = (0.485, 0.456, 0.406)  # ImageNet, as the backbone was trained
STD = (0.229, 0.224, 0.225)
VIDEO_WH = (1920, 1080)  # every ingested video so far; checked on each frame read
OFFSET_WEIGHT = 1.0  # the offsets' share of the loss

Point = tuple[float, float]


# --- left and right ------------------------------------------------------------------------


def mirror_name(name: str) -> str:
    """The keypoint a point becomes in a mirrored frame: left and right swap (box_l_... is
    box_r_...); points on the halfway line stay themselves."""
    parts = name.split("_")
    swap = {"l": "r", "r": "l"}
    return "_".join(swap.get(p, p) for p in parts)


def mirror_map(names: Sequence[str]) -> dict[str, str]:
    out = {n: mirror_name(n) for n in names}
    missing = sorted(m for m in out.values() if m not in out)
    if missing:
        raise ValueError(f"no mirror image for {missing}: name left/right points alike")
    return out


# --- what the network sees -----------------------------------------------------------------


@dataclass(frozen=True)
class View:
    """Video -> input: input = A @ video + t, with `m` = (a11, a12, t1, a21, a22, t2). `flip`
    says the map mirrors the frame, so left and right keypoints swap names."""

    m: tuple[float, float, float, float, float, float]
    size: tuple[int, int]
    flip: bool = False

    @property
    def matrix(self) -> np.ndarray:
        return np.array(self.m, np.float64).reshape(2, 3)

    def to_input(self, p: Point) -> Point:
        a = self.matrix
        x, y = a[:, :2] @ np.array(p, np.float64) + a[:, 2]
        return float(x), float(y)

    def to_video(self, x: float, y: float) -> Point:
        a = self.matrix
        vx, vy = np.linalg.solve(a[:, :2], np.array([x, y], np.float64) - a[:, 2])
        return float(vx), float(vy)

    def warp(self, frame: np.ndarray) -> np.ndarray:
        """The frame as the network sees it. OpenCV counts pixels by their centres, so the
        map is shifted by half a pixel on both sides."""
        a = self.matrix
        t = a[:, 2] + a[:, :2] @ np.array([0.5, 0.5]) - 0.5
        cv_m = np.concatenate([a[:, :2], t[:, None]], axis=1)
        return cv2.warpAffine(
            frame, cv_m, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )


def _view(a: np.ndarray, size: tuple[int, int], flip: bool) -> View:
    m = tuple(float(v) for v in a.reshape(-1))
    return View(m, size, flip)  # type: ignore[arg-type]


def full_view(size: tuple[int, int], video_wh: tuple[int, int] = VIDEO_WH) -> View:
    """The whole frame, shrunk to `size`: what the network sees when it runs."""
    sx, sy = size[0] / video_wh[0], size[1] / video_wh[1]
    return _view(np.array([[sx, 0, 0], [0, sy, 0]]), size, False)


def random_view(
    rng: random.Random,
    input_w: int,
    crop: tuple[int, int],
    max_zoom: float,
    max_rotate_deg: float,
    hflip: float,
    around: Point | None = None,
    video_wh: tuple[int, int] = VIDEO_WH,
) -> View:
    """A training view: the frame shrunk to `input_w` wide and zoomed in by up to `max_zoom`,
    a `crop` of it, turned by up to `max_rotate_deg` and mirrored `hflip` of the time. The crop
    holds `around` (a video point) when given, else it is anywhere in the frame."""
    vw, vh = video_wh
    zoom = 1 + rng.uniform(0, max_zoom)
    k = input_w / vw * zoom  # input pixels per video pixel
    w, h = min(crop[0] / k, vw), min(crop[1] / k, vh)  # the crop, in video pixels
    lo_x, hi_x, lo_y, hi_y = w / 2, vw - w / 2, h / 2, vh - h / 2
    if around is not None:  # keep the point off the crop's edge
        lo_x, hi_x = max(lo_x, around[0] - 0.4 * w), min(hi_x, around[0] + 0.4 * w)
        lo_y, hi_y = max(lo_y, around[1] - 0.4 * h), min(hi_y, around[1] + 0.4 * h)
    cx = rng.uniform(lo_x, hi_x) if hi_x > lo_x else vw / 2
    cy = rng.uniform(lo_y, hi_y) if hi_y > lo_y else vh / 2
    angle = math.radians(rng.uniform(-max_rotate_deg, max_rotate_deg))
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]]) * k
    a = np.concatenate([rot, (np.array(crop) / 2 - rot @ np.array([cx, cy]))[:, None]], axis=1)
    flip = rng.random() < hflip
    if flip:
        a = np.array([[-1, 0], [0, 1]]) @ a + np.array([[0, 0, crop[0]], [0, 0, 0]])
    return _view(a, crop, flip)


def read_frame(path: Path, video_wh: tuple[int, int] = VIDEO_WH) -> np.ndarray:
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    if (frame.shape[1], frame.shape[0]) != video_wh:
        raise ValueError(f"{path.name} is {frame.shape[1]}x{frame.shape[0]}, not {video_wh}")
    return frame


def to_planes(rgb: np.ndarray) -> np.ndarray:
    """(h, w, 3) uint8 RGB -> (3, h, w) float32, normalised as the backbone expects."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


# --- targets and reading the output --------------------------------------------------------


@dataclass
class Target:
    heat: np.ndarray  # (K, h, w): a Gaussian per keypoint, exactly 1 at its cell
    offset: np.ndarray  # (K, 2): where in that cell, from its centre, in cells
    cell: np.ndarray  # (K,) int64: the cell's index in the flattened heatmap
    mask: np.ndarray  # (K,) float32: 1 for the keypoints in view


def heat_size(size: tuple[int, int]) -> tuple[int, int]:
    return size[0] // STRIDE, size[1] // STRIDE


def make_target(
    points: Mapping[int, Point], n_keypoints: int, size: tuple[int, int], sigma: float
) -> Target:
    """`points`: keypoint index -> its place in input pixels. Points whose cell falls outside
    the heatmap are left out."""
    w, h = heat_size(size)
    heat = np.zeros((n_keypoints, h, w), np.float32)
    offset = np.zeros((n_keypoints, 2), np.float32)
    cell = np.zeros(n_keypoints, np.int64)
    mask = np.zeros(n_keypoints, np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    for k, (x, y) in points.items():
        cx, cy = x / STRIDE - 0.5, y / STRIDE - 0.5  # in cell-index coordinates
        ix, iy = round(cx), round(cy)
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2))
        g[iy, ix] = 1.0
        heat[k] = np.maximum(heat[k], g)
        offset[k] = (cx - ix, cy - iy)
        cell[k] = iy * w + ix
        mask[k] = 1.0
    return Target(heat, offset, cell, mask)


def read_output(heat_logits: np.ndarray, offsets: np.ndarray) -> list[tuple[float, float, float]]:
    """One frame's output -> each keypoint's best place in input pixels, with its score (the
    sigmoid of its highest cell). `heat_logits` (K, h, w), `offsets` (2K, h, w): x offsets of
    every keypoint, then y."""
    k_, _, w = heat_logits.shape
    flat = heat_logits.reshape(k_, -1)
    best = flat.argmax(axis=1)
    out = []
    for k in range(k_):
        iy, ix = divmod(int(best[k]), w)
        dx, dy = float(offsets[k, iy, ix]), float(offsets[k_ + k, iy, ix])
        score = 1 / (1 + math.exp(-float(flat[k, best[k]])))
        out.append(((ix + dx + 0.5) * STRIDE, (iy + dy + 0.5) * STRIDE, score))
    return out


# --- the network ---------------------------------------------------------------------------

_CHANNELS = {"resnet18": (64, 128, 256, 512), "resnet34": (64, 128, 256, 512)}
_CHANNELS["resnet50"] = (256, 512, 1024, 2048)


def pretrained_weights(backbone: str) -> Any:
    """torchvision's ImageNet weights for the backbone (docs/licenses.md)."""
    import torchvision.models as tvm

    enum = {"resnet18": "ResNet18_Weights", "resnet34": "ResNet34_Weights"}
    enum["resnet50"] = "ResNet50_Weights"
    return getattr(tvm, enum[backbone]).DEFAULT


def build_network(
    backbone: str, n_keypoints: int, channels: int, *, pretrained_dir: Path | None = None
) -> Any:
    """A KeypointNet; with `pretrained_dir`, its backbone starts from ImageNet weights, cached
    there (checked against the hash in their file name)."""
    import torch
    import torch.nn.functional as F
    import torchvision.models as tvm
    from torch import nn

    def block(c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()
        )

    class KeypointNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            r = getattr(tvm, backbone)(weights=None)
            if pretrained_dir is not None:
                w = pretrained_weights(backbone)
                state = w.get_state_dict(
                    progress=False, model_dir=str(pretrained_dir), check_hash=True
                )
                r.load_state_dict(state)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
            self.lateral = nn.ModuleList(nn.Conv2d(c, channels, 1) for c in _CHANNELS[backbone])
            self.trunk = nn.Sequential(block(channels), block(channels))
            self.heat = nn.Conv2d(channels, n_keypoints, 1)
            self.offset = nn.Conv2d(channels, 2 * n_keypoints, 1)
            nn.init.constant_(self.heat.bias, -math.log((1 - 0.01) / 0.01))  # start near 0.01
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h, w = x.shape[-2:]
            ph, pw = -h % 32, -w % 32  # the backbone halves the size five times
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph))
            x = self.stem(x)
            feats = []
            for layer in self.layers:
                x = layer(x)
                feats.append(x)
            y = self.lateral[3](feats[3])
            for i in (2, 1, 0):
                y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
                y = y + self.lateral[i](feats[i])
            y = self.trunk(y)[..., : h // STRIDE, : w // STRIDE]
            return self.heat(y), self.offset(y)

    return KeypointNet()


def loss_fn(
    heat_logits: Any, offsets: Any, heat: Any, offset: Any, cell: Any, mask: Any
) -> tuple[Any, Any]:
    """(heatmap loss, offset loss): CenterNet's focal loss, and L1 at the labeled cells, both
    per labeled keypoint."""
    import torch
    import torch.nn.functional as F

    x = heat_logits.float()
    pos = heat.eq(1).float()
    log_p, log_q = F.logsigmoid(x), F.logsigmoid(-x)
    p = torch.sigmoid(x)
    focal = (1 - p) ** 2 * log_p * pos + p**2 * log_q * (1 - heat) ** 4 * (1 - pos)
    n = mask.sum().clamp(min=1)
    b, k_ = mask.shape
    o = offsets.float().view(b, 2, k_, -1)  # (b, xy, K, cells)
    at = torch.gather(o, 3, cell.view(b, 1, k_, 1).expand(b, 2, k_, 1)).squeeze(3)  # (b, 2, K)
    l1 = (at.transpose(1, 2) - offset).abs().sum(dim=2) * mask
    return -focal.sum() / n, OFFSET_WEIGHT * l1.sum() / n
