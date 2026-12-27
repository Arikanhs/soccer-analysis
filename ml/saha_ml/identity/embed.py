"""Appearance embeddings of the stored crops (Phase M4).

- `hf`: a Hugging Face vision model (DINOv2, SigLIP; weights cached in models/pretrained/
  huggingface, licences in docs/licenses.md). A crop is letterboxed to the model's `input` if
  the aspect differs, normalised as the model expects, and described by its pooled token and its
  mean patch token, each L2-normalised, then together.
- `colour`: a baseline without a model: Lab histograms of five horizontal bands of the crop
  (head, chest, belly, shorts, legs and shoes), turf masked, as Hellinger features.

Embeddings are float32 and L2-normalised, so a dot product is the cosine similarity. They are
saved per embedder in data/matches/<match_id>/identity/embeddings/<name>.npy (float16, one row
per crop of crops.parquet) with <name>.json saying which crops they belong to.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.identity.config import Embedder, IdentityConfig
from saha_ml.identity.crops import CROPS_INFO, decode, identity_dir
from saha_ml.paths import models_dir

HF_CACHE = Path("pretrained") / "huggingface"  # under models/
BANDS = ((0.0, 0.15), (0.15, 0.35), (0.35, 0.52), (0.52, 0.7), (0.7, 1.0))


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def colour_embedding(rgb: np.ndarray) -> np.ndarray:
    """Lab histograms of five horizontal bands, turf masked (configs/teams.yaml's turf)."""
    import cv2

    from saha_ml.team.config import load_teams_config

    turf = load_teams_config().turf
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    grass = (
        (hsv[..., 0] >= turf.hue[0])
        & (hsv[..., 0] <= turf.hue[1])
        & (hsv[..., 1] > turf.min_saturation)
        & (hsv[..., 2] > turf.min_value)
    )
    h = rgb.shape[0]
    feats = []
    for a, b in BANDS:
        band = lab[int(a * h) : int(b * h)]
        mask = ~grass[int(a * h) : int(b * h)]
        px = band[mask]
        hl = np.histogram(px[:, 0], bins=8, range=(0, 256))[0] if len(px) else np.zeros(8)
        hab = (
            np.histogram2d(px[:, 1], px[:, 2], bins=8, range=((64, 192), (64, 192)))[0].ravel()
            if len(px)
            else np.zeros(64)
        )
        hist = np.concatenate([hl, hab]).astype(float)
        feats.append(np.sqrt(hist / max(hist.sum(), 1.0)))
    return _normalise(np.concatenate(feats))


class HfEmbedder:
    """A Hugging Face vision backbone, frozen, on `device`."""

    def __init__(self, spec: Embedder, device: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        assert spec.model and spec.input
        cache = models_dir() / HF_CACHE
        model = AutoModel.from_pretrained(spec.model, cache_dir=str(cache))
        self.model = getattr(model, "vision_model", model).eval().to(device)
        processor = AutoImageProcessor.from_pretrained(spec.model, cache_dir=str(cache))
        self.mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
        self.cls_first = model.config.model_type == "dinov2"
        self.patch = int(self.model.config.patch_size)
        self.input = spec.input
        self.parts = spec.parts
        self.device = device

    def letterbox(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        th, tw = self.input
        h, w = rgb.shape[:2]
        scale = min(th / h, tw / w)
        nh, nw = round(h * scale), round(w * scale)
        out = np.full((th, tw, 3), 124, np.uint8)  # about the mean grey
        y, x = (th - nh) // 2, (tw - nw) // 2
        out[y : y + nh, x : x + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return out

    def __call__(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        batch = np.stack([self.letterbox(i) for i in images])
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.device)
        with torch.no_grad():
            out = self.model(pixel_values=x)
        tokens = out.last_hidden_state
        patches = tokens[:, 1:] if self.cls_first else tokens
        pooled = out.pooler_output if out.pooler_output is not None else tokens[:, 0]
        if self.parts:  # the patch grid's rows, averaged per band of the body
            rows = self.input[0] // self.patch
            grid = patches.reshape(len(patches), rows, -1, patches.shape[-1])
            means = [
                grid[:, int(a * rows) : max(int(b * rows), int(a * rows) + 1)].mean((1, 2))
                for a, b in BANDS
            ]
        else:
            means = [patches.mean(1)]
        parts = [torch.nn.functional.normalize(p.float(), dim=-1) for p in (pooled, *means)]
        return torch.nn.functional.normalize(torch.cat(parts, -1), dim=-1).cpu().numpy()


def embed_jpegs(
    jpegs: Sequence[bytes],
    spec: Embedder,
    cfg: IdentityConfig,
    log: Callable[[str], None] = print,
) -> np.ndarray:
    """Embeddings of stored crops, float32, L2-normalised, in order."""
    if spec.kind == "colour":
        return np.stack([colour_embedding(decode(j)) for j in jpegs]).astype(np.float32)
    from saha_ml.detect.backends import pick_device

    model = HfEmbedder(spec, pick_device(cfg.device))
    out = []
    for i in range(0, len(jpegs), cfg.batch_size):
        out.append(model([decode(j) for j in jpegs[i : i + cfg.batch_size]]))
        if i and i % (cfg.batch_size * 100) == 0:
            log(f"  {spec.model}: {i} of {len(jpegs)} crops")
    return np.concatenate(out).astype(np.float32)


def embeddings_path(match_id: str, name: str) -> Path:
    return identity_dir(match_id) / "embeddings" / f"{name}.npy"


def load_embeddings(match_id: str, name: str) -> np.ndarray | None:
    """A match's crop embeddings by `name`, or None if missing or made from other crops."""
    path = embeddings_path(match_id, name)
    meta = path.with_suffix(".json")
    info_path = identity_dir(match_id) / CROPS_INFO
    if not path.exists() or not meta.exists() or not info_path.exists():
        return None
    crops = json.loads(info_path.read_text())["created_at"]
    if json.loads(meta.read_text()).get("crops_created_at") != crops:
        return None
    return np.load(path).astype(np.float32)


def embed_match(
    match_id: str,
    name: str,
    cfg: IdentityConfig,
    *,
    log: Callable[[str], None] = print,
    held_out: bool | str = True,
) -> np.ndarray:
    """The match's crop embeddings by `name`: loaded if up to date, else computed and saved.

    A head trained on several matches embeds a training match with its copy trained without
    that match (`held_out=True`), as the free checks and the grouping need. Looks compared across
    matches (the gallery) need one space for all: `held_out=False` uses the head trained on all
    of them, and a match id the copy trained without that match (the head trained on all if it
    never saw it), so a training match is named from the others by a head that hasn't seen it."""
    import time

    from saha_ml.identity.crops import load_crops

    spec = cfg.embedders[name]
    if spec.kind == "concat":  # joined from the others' (cached) embeddings, not saved
        assert spec.of and spec.weights
        joined = [
            np.sqrt(w / sum(spec.weights))
            * embed_match(match_id, o, cfg, log=log, held_out=held_out)
            for o, w in zip(spec.of, spec.weights, strict=True)
        ]
        return np.concatenate(joined, 1).astype(np.float32)
    if spec.kind == "head":  # a trained head on the others' (cached) embeddings, not saved
        from saha_ml.detect.backends import pick_device
        from saha_ml.identity.head import apply, base_features, load_head

        assert spec.run
        device = pick_device(cfg.device)
        without = match_id if held_out is True else (held_out or None)
        head, meta = load_head(spec.run, device, without=without)
        return apply(head, base_features(match_id, cfg, meta["of"]), device)
    have = load_embeddings(match_id, name)
    if have is not None:
        return have
    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops, or older than the teams stage; run appearance")
    started = time.monotonic()
    emb = embed_jpegs(crops["jpeg"].to_pylist(), cfg.embedders[name], cfg, log)
    path = embeddings_path(match_id, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb.astype(np.float16))
    info = json.loads((identity_dir(match_id) / CROPS_INFO).read_text())
    meta: dict[str, Any] = {
        "embedder": name,
        "spec": cfg.embedders[name].model_dump(),
        "crops": len(emb),
        "dim": int(emb.shape[1]),
        "crops_created_at": info["created_at"],
        "seconds": round(time.monotonic() - started, 1),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    log(f"{match_id}: {name} embeddings of {len(emb)} crops, {meta['seconds']} s")
    return emb
