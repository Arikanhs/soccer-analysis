"""`saha run-match <id> --stage numbers`: shirt numbers read on the appearance stage's crops.

Each crop (a person's box, stretched to the crop size) is cut to the windows in
configs/numbers.yaml, each squeezed to PARSeq's 32 x 128 input as its training words were, and
read. Per crop the most confident read of one or two digits is kept, with its confidence (the
product of its tokens' probabilities, the end token's included) and window; a crop with none has
an empty read. Output: identity/numbers.parquet (one row per crop, in the crops' order) and
identity/numbers.json. Votes per group, and names from them, are in saha_ml/numbers/vote.py.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.numbers.config import NumbersConfig, load_numbers_config
from saha_ml.paths import models_dir

NUMBERS = "numbers.parquet"
NUMBERS_INFO = "numbers.json"
INPUT = (32, 128)  # the model's input, height and width


def is_number(text: str) -> bool:
    return text.isdigit() and 1 <= len(text) <= 2


def load_reader(cfg: NumbersConfig, device: str) -> tuple[Any, Any]:
    """PARSeq with its pretrained weights (downloaded once into models/, hash checked)."""
    import torch

    from saha_ml.numbers.parseq.model import PARSeq, Tokenizer

    folder = models_dir() / cfg.model.folder
    folder.mkdir(parents=True, exist_ok=True)
    state = torch.hub.load_state_dict_from_url(
        cfg.model.url, model_dir=str(folder), map_location="cpu", check_hash=True, progress=False
    )
    tokenizer = Tokenizer()
    model = PARSeq(len(tokenizer))
    model.load_state_dict(state)
    return model.eval().to(device), tokenizer


def cut(image: np.ndarray, window: tuple[float, float, float, float]) -> np.ndarray:
    """A window of an RGB crop, squeezed to the model's input size."""
    import cv2

    h, w = image.shape[:2]
    y0, y1, x0, x1 = window
    part = image[
        int(y0 * h) : max(int(y1 * h), int(y0 * h) + 1),
        int(x0 * w) : max(int(x1 * w), int(x0 * w) + 1),
    ]
    return cv2.resize(part, (INPUT[1], INPUT[0]), interpolation=cv2.INTER_CUBIC)


def read_images(
    images: list[np.ndarray], model: Any, tokenizer: Any, cfg: NumbersConfig, device: str
) -> tuple[list[str], np.ndarray, list[str]]:
    """Per RGB crop: its most confident read of 1-2 digits over the windows ('' if none), the
    read's confidence (0 if none) and its window."""
    import torch

    best_text = [""] * len(images)
    best_conf = np.zeros(len(images))
    best_window = [""] * len(images)
    for name, window in cfg.windows.items():
        x = np.stack([cut(im, window) for im in images])
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
        probs = model(tokenizer, t).softmax(-1).float().cpu()
        for i, (text, p) in enumerate(tokenizer.decode(probs)):
            conf = float(p.prod())
            if is_number(text) and conf > best_conf[i]:
                best_text[i], best_conf[i], best_window[i] = text, conf, name
    return best_text, best_conf, best_window


def run_numbers(
    match_id: str, *, config: NumbersConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    import cv2

    from saha_ml.detect.backends import pick_device
    from saha_ml.identity.crops import CROPS_INFO, identity_dir, load_crops

    cfg = config or load_numbers_config()
    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops, or older than the teams stage; run appearance")
    device = pick_device(cfg.device)
    model, tokenizer = load_reader(cfg, device)
    jpegs = crops["jpeg"].to_pylist()
    started = time.monotonic()
    texts: list[str] = []
    confs: list[np.ndarray] = []
    windows: list[str] = []
    for b in range(0, len(jpegs), cfg.batch_size):
        images = [
            cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            for j in jpegs[b : b + cfg.batch_size]
        ]
        t, c, w = read_images(images, model, tokenizer, cfg, device)
        texts += t
        confs.append(c)
        windows += w
    conf = np.concatenate(confs) if confs else np.zeros(0)
    folder = identity_dir(match_id)
    pq.write_table(
        pa.table({
            "row": crops["row"],
            "number": pa.array(texts, pa.string()),
            "confidence": pa.array(conf.astype(np.float32)),
            "window": pa.array(windows, pa.string()),
        }),
        folder / NUMBERS,
    )  # fmt: skip
    confident = int(((conf >= cfg.min_confidence) & np.array([bool(t) for t in texts])).sum())
    info = {
        "match_id": match_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "crops_created_at": json.loads((folder / CROPS_INFO).read_text())["created_at"],
        "model": cfg.model.url,
        "windows": {k: list(v) for k, v in cfg.windows.items()},
        "crops": len(texts),
        "reads": sum(bool(t) for t in texts),
        "confident_reads": confident,
        "min_confidence": cfg.min_confidence,
        "seconds": round(time.monotonic() - started, 1),
    }
    (folder / NUMBERS_INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(
        f"{match_id}: numbers read on {len(texts)} crops in {info['seconds']} s; {confident} "
        f"confident reads ({100 * confident / max(len(texts), 1):.1f}%)"
    )
    return folder / NUMBERS


def load_numbers(match_id: str) -> pa.Table | None:
    """The match's reads, row-aligned with its crops; None if missing or older than the crops."""
    from saha_ml.identity.crops import CROPS_INFO, identity_dir

    folder = identity_dir(match_id)
    if not (folder / NUMBERS).exists() or not (folder / NUMBERS_INFO).exists():
        return None
    crops_at = json.loads((folder / CROPS_INFO).read_text())["created_at"]
    if json.loads((folder / NUMBERS_INFO).read_text()).get("crops_created_at") != crops_at:
        return None
    return pq.read_table(folder / NUMBERS)
