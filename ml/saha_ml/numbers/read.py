"""`saha run-match <id> --stage numbers`: shirt numbers read on the appearance stage's crops.

Each crop (a person's box, stretched to the crop size) is cut to the windows in
configs/numbers.yaml, each squeezed to PARSeq's 32 x 128 input as its training words were, and
read. Per crop the most confident read of one or two digits is kept, with its confidence (the
product of its tokens' probabilities, the end token's included) and window; a crop with none has
an empty read. Output: identity/numbers.parquet (one row per crop, in the crops' order) and
identity/numbers.json.

With `boxes` set, every box of our team the appearance stage could crop (identity.yaml: every
few frames, the body in the picture, not overlapping another person) at least
`boxes.min_height_px` tall is read too, straight from the video: the windows are cut from the box
at full resolution. That is several times the crops' reads (a superset of their boxes), in
identity/numbers_boxes.parquet (one row per box: its row in the people table). Both teams are
read where the match doesn't say which is ours. Votes per group, and names from them, are in
saha_ml/numbers/vote.py and saha_ml/identity/gallery.py: the boxes' reads where there are some,
else the crops'.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.numbers.config import NumbersConfig, load_numbers_config
from saha_ml.paths import models_dir

NUMBERS = "numbers.parquet"
NUMBERS_BOXES = "numbers_boxes.parquet"
NUMBERS_INFO = "numbers.json"
INPUT = (32, 128)  # the model's input, height and width


def is_number(text: str) -> bool:
    return text.isdigit() and 1 <= len(text) <= 2


def load_reader(
    cfg: NumbersConfig, device: str, match_id: str | None = None, *, zero_shot: bool = False
) -> tuple[Any, Any]:
    """PARSeq with its pretrained weights (downloaded once into models/, hash checked); with
    `model.tuned` set (and not `zero_shot`), the weights taught our shirts instead: on a match
    they were taught on, the copy taught without it (saha_ml/numbers/tune.py)."""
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
    if cfg.model.tuned and not zero_shot:
        from saha_ml.numbers.tune import tuned_weights

        path = tuned_weights(cfg.model.tuned, match_id)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device), tokenizer


def reader_used(cfg: NumbersConfig, match_id: str) -> str:
    """Which weights read the match: the pretrained file, or the taught copy's path in models/."""
    if not cfg.model.tuned:
        return cfg.model.url
    from saha_ml.numbers.tune import tuned_weights

    return tuned_weights(cfg.model.tuned, match_id).relative_to(models_dir()).as_posix()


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
    images: list[np.ndarray],
    model: Any,
    tokenizer: Any,
    cfg: NumbersConfig,
    device: str,
    windows: dict[str, tuple[float, float, float, float]] | None = None,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Per RGB crop: its most confident read of 1-2 digits over the windows (numbers.yaml's,
    unless given; '' if none), the read's confidence (0 if none) and its window."""
    import torch

    best_text = [""] * len(images)
    best_conf = np.zeros(len(images))
    best_window = [""] * len(images)
    for name, window in (windows or cfg.windows).items():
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
    model, tokenizer = load_reader(cfg, device, match_id)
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
    crop_seconds = round(time.monotonic() - started, 1)
    folder = identity_dir(match_id)
    boxes_info = read_boxes(match_id, model, tokenizer, cfg, device, log) if cfg.boxes else None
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
        "reader": reader_used(cfg, match_id),
        "windows": {k: list(v) for k, v in cfg.windows.items()},
        "crops": len(texts),
        "reads": sum(bool(t) for t in texts),
        "confident_reads": confident,
        "min_confidence": cfg.min_confidence,
        "seconds": crop_seconds,
        "boxes": boxes_info,
    }
    (folder / NUMBERS_INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(
        f"{match_id}: numbers read on {len(texts)} crops in {info['seconds']} s; {confident} "
        f"confident reads ({100 * confident / max(len(texts), 1):.1f}%)"
    )
    return folder / NUMBERS


def box_rows(match_id: str, cfg: NumbersConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """The people-table rows to read (croppable boxes of our team, or of both teams if the match
    doesn't say, at least `boxes.min_height_px` tall), every row's frame and box, and which
    team was read (None: both)."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import candidates
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.pitch.positions import load_people
    from saha_ml.team.assign import BOXES, teams_dir
    from saha_ml.team.check import our_letter
    from saha_ml.track.tracking import track_dir

    assert cfg.boxes is not None
    meta = load_ingested(match_id)
    people = load_people(match_id)
    team = np.asarray(
        pq.read_table(teams_dir(match_id) / BOXES, columns=["team"])["team"].to_pylist(), object
    )
    tracks = pq.read_table(track_dir(match_id) / "tracks.parquet", columns=["x1", "y1", "x2", "y2"])
    if not (people.num_rows == len(team) == tracks.num_rows):
        raise RuntimeError(f"{match_id}: tracks, positions and teams differ; rerun them")
    frame = people["frame"].to_numpy().astype(np.int64)
    boxes = np.column_stack([tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]).astype(float)
    cand = candidates(
        frame,
        people["kept"].to_numpy(),
        np.asarray(people["status"].to_pylist(), object),
        boxes,
        meta.video.width,
        meta.video.height,
        load_identity_config(),
    )
    ours = our_letter(match_id)
    mine = team[cand] == ours if ours else np.isin(team[cand], ("A", "B"))
    tall = boxes[cand, 3] - boxes[cand, 1] >= cfg.boxes.min_height_px
    return cand[mine & tall], frame, boxes, ours  # fmt: skip


def box_images(
    match_id: str, rows: np.ndarray, frame: np.ndarray, boxes: np.ndarray
) -> Iterator[tuple[int, np.ndarray]]:
    """Each row's box cut from the video at full resolution (RGB), in frame order; rows whose box
    is empty are skipped."""
    import cv2

    from saha_ml.ingest.pipeline import load_ingested, video_dir

    order = rows[np.argsort(frame[rows], kind="stable")]
    targets = frame[order]
    meta = load_ingested(match_id)
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    if not capture.isOpened():
        raise RuntimeError(f"{match_id}: can't open the video")
    at, i = 0, 0
    try:
        while i < len(order):
            if not capture.grab():
                break
            if at == targets[i]:
                _, img = capture.retrieve()
                while i < len(order) and targets[i] == at:
                    x1, y1, x2, y2 = np.round(boxes[order[i]]).astype(int)
                    cut_box = img[max(y1, 0) : y2, max(x1, 0) : x2]
                    if cut_box.size:
                        yield int(order[i]), np.ascontiguousarray(cut_box[..., ::-1])
                    i += 1
            at += 1
    finally:
        capture.release()
    if i < len(order):
        raise RuntimeError(f"{match_id}: the video ended at frame {at}, before frame {targets[i]}")


def read_boxes(
    match_id: str,
    model: Any,
    tokenizer: Any,
    cfg: NumbersConfig,
    device: str,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every box of `box_rows` read straight from the video into identity/numbers_boxes.parquet;
    returns the counts for numbers.json."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.team.assign import INFO, teams_dir

    started = time.monotonic()
    rows, frame, boxes, ours = box_rows(match_id, cfg)
    log(f"{match_id}: reading numbers on {len(rows)} boxes from the video")
    done_rows: list[int] = []
    texts: list[str] = []
    confs: list[np.ndarray] = []
    windows: list[str] = []
    batch: list[np.ndarray] = []
    batch_rows: list[int] = []

    def flush() -> None:
        t, c, w = read_images(batch, model, tokenizer, cfg, device)
        texts.extend(t)
        confs.append(c)
        windows.extend(w)
        done_rows.extend(batch_rows)
        batch.clear()
        batch_rows.clear()

    for row, image in box_images(match_id, rows, frame, boxes):
        batch.append(image)
        batch_rows.append(row)
        if len(batch) >= cfg.batch_size:
            flush()
    if batch:
        flush()
    conf = np.concatenate(confs) if confs else np.zeros(0)
    pq.write_table(
        pa.table({
            "row": pa.array(np.asarray(done_rows, np.int64)),
            "number": pa.array(texts, pa.string()),
            "confidence": pa.array(conf.astype(np.float32)),
            "window": pa.array(windows, pa.string()),
        }),
        identity_dir(match_id) / NUMBERS_BOXES,
    )  # fmt: skip
    confident = int(((conf >= cfg.min_confidence) & np.array([bool(t) for t in texts])).sum())
    info = {
        "boxes": len(done_rows),
        "team": ours,
        "min_height_px": cfg.boxes.min_height_px if cfg.boxes else None,
        "confident_reads": confident,
        "teams_created_at": json.loads((teams_dir(match_id) / INFO).read_text()).get("created_at"),
        "seconds": round(time.monotonic() - started, 1),
    }
    log(
        f"{match_id}: numbers read on {len(done_rows)} boxes in {info['seconds']} s; {confident} "
        f"confident reads ({100 * confident / max(len(done_rows), 1):.1f}%)"
    )
    return info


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


def load_box_numbers(match_id: str) -> pa.Table | None:
    """The match's reads of every box (row: the people table's), or None if missing or older
    than the teams stage's run."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.team.assign import INFO, teams_dir

    folder = identity_dir(match_id)
    if not (folder / NUMBERS_BOXES).exists() or not (folder / NUMBERS_INFO).exists():
        return None
    boxes = json.loads((folder / NUMBERS_INFO).read_text()).get("boxes") or {}
    teams = json.loads((teams_dir(match_id) / INFO).read_text()).get("created_at")
    if boxes.get("teams_created_at") != teams:
        return None
    return pq.read_table(folder / NUMBERS_BOXES)
