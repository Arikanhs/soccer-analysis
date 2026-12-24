"""Crops of each teams-stage piece, from the full video (`--stage appearance`, Phase M4).

Players are small in the proxy (a median box of about 40 px), so crops come from the video
itself (1080p: a median box of 124 px). Per piece, up to `crops_per_piece` boxes spread over
its time; each is cut out, stretched to `crop_size` and stored as JPEG, so that embedders can be
compared on the same crops, and the review page can show them.

data/matches/<match_id>/identity/
    crops.parquet   one row per crop: row (in the positions stage's people table), frame,
                    track_id, piece (the teams stage's), team, role, the box (video pixels),
                    jpeg
    crops.json      counts, the settings, and when the inputs were made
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

from saha_ml.identity.config import IdentityConfig, load_identity_config
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.team.colours import overlap_shares

CROPS = "crops.parquet"
CROPS_INFO = "crops.json"
USABLE = ("on_turf", "near_boards")  # feet on the turf, or hidden by the near boards


def identity_dir(match_id: str) -> Path:
    return match_dir(match_id) / "identity"


def candidates(
    frame: np.ndarray,
    kept: np.ndarray,
    status: np.ndarray,
    boxes: np.ndarray,
    width: int,
    height: int,
    cfg: IdentityConfig,
) -> np.ndarray:
    """Rows whose box makes a good crop: kept with the body in the picture, tall enough, inside
    the picture, and not overlapping another person's box much (every box of the frame counts)."""
    h = boxes[:, 3] - boxes[:, 1]
    ok = (
        kept
        & np.isin(status, USABLE)
        & (frame % cfg.every_n_frames == 0)
        & (h >= cfg.min_height_px)
        & (boxes[:, 0] >= cfg.edge_px)
        & (boxes[:, 1] >= cfg.edge_px)
        & (boxes[:, 2] <= width - cfg.edge_px)
        & (boxes[:, 3] <= height - cfg.edge_px)
    )
    order = np.argsort(frame, kind="stable")
    sorted_frames = frame[order]
    for f in np.unique(frame[ok]):
        lo, hi = np.searchsorted(sorted_frames, [f, f + 1])
        here = order[lo:hi]
        if len(here) > 1:
            ok[here[overlap_shares(boxes[here]) > cfg.max_overlap]] = False
    return np.flatnonzero(ok)


def pick_crops(
    rows: np.ndarray,
    frame: np.ndarray,
    track: np.ndarray,
    piece: np.ndarray,
    boxes: np.ndarray,
    per_piece: int,
) -> np.ndarray:
    """Up to `per_piece` of the candidate `rows` per (track, piece), spread over its time: its
    candidates in time order are split into that many slices, and the tallest of each is kept."""
    h = boxes[:, 3] - boxes[:, 1]
    keys = np.column_stack([track[rows], piece[rows], frame[rows]])
    rows = rows[np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))]
    pair = np.column_stack([track[rows], piece[rows]])
    bounds = np.flatnonzero(np.any(np.diff(pair, axis=0) != 0, axis=1)) + 1
    out = []
    for seg in np.split(rows, bounds):
        for part in np.array_split(seg, min(per_piece, len(seg))):
            out.append(part[np.argmax(h[part])])
    return np.sort(np.asarray(out, np.int64))


def read_crops(
    video: Path, rows: np.ndarray, frame: np.ndarray, boxes: np.ndarray, cfg: IdentityConfig
) -> list[bytes]:
    """Each row's box cut from the video, stretched to `crop_size` and JPEG-encoded, in the
    order of `rows`."""
    import cv2

    out: dict[int, bytes] = {}
    order = rows[np.argsort(frame[rows], kind="stable")]
    targets = frame[order]
    ch, cw = cfg.crop_size
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"can't open {video}")
    at, i = 0, 0
    try:
        while i < len(order):
            if not capture.grab():
                break
            if at == targets[i]:
                _, img = capture.retrieve()
                while i < len(order) and targets[i] == at:
                    x1, y1, x2, y2 = np.round(boxes[order[i]]).astype(int)
                    cut = img[max(y1, 0) : y2, max(x1, 0) : x2]
                    tile = cv2.resize(cut, (cw, ch), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(
                        ".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
                    )
                    out[int(order[i])] = buf.tobytes() if ok else b""
                    i += 1
            at += 1
    finally:
        capture.release()
    if i < len(order):
        raise RuntimeError(f"{video}: ended at frame {at}, before frame {targets[i]}")
    return [out[int(r)] for r in rows]


def decode(jpeg: bytes) -> np.ndarray:
    """A stored crop as RGB uint8 (height, width, 3)."""
    import cv2

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_crops(match_id: str) -> pa.Table | None:
    """The match's crops, or None if missing or older than the teams stage's pieces."""
    from saha_ml.team.assign import BOXES, teams_dir

    path = identity_dir(match_id) / CROPS
    teams = teams_dir(match_id) / BOXES
    if not path.exists() or (teams.exists() and teams.stat().st_mtime > path.stat().st_mtime):
        return None
    return pq.read_table(path)


def run_crops(
    match_id: str, *, config: IdentityConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    from saha_ml.ingest.pipeline import load_ingested, video_dir
    from saha_ml.pitch.positions import load_people
    from saha_ml.team.assign import BOXES, INFO, teams_dir
    from saha_ml.track.tracking import track_dir

    started = time.monotonic()
    cfg = config or load_identity_config()
    meta = load_ingested(match_id)
    people = load_people(match_id)
    teams_path = teams_dir(match_id) / BOXES
    if not teams_path.exists():
        raise RuntimeError(f"{match_id}: no teams yet; run the teams stage")
    teams = pq.read_table(teams_path)
    tracks = pq.read_table(track_dir(match_id) / "tracks.parquet", columns=["x1", "y1", "x2", "y2"])
    if not (people.num_rows == teams.num_rows == tracks.num_rows):
        raise RuntimeError(f"{match_id}: tracks, positions and teams differ; rerun them")
    frame = people["frame"].to_numpy().astype(np.int64)
    track = people["track_id"].to_numpy()
    piece = teams["piece"].to_numpy().astype(np.int64)
    kept = people["kept"].to_numpy()
    status = np.asarray(people["status"].to_pylist(), object)
    boxes = np.column_stack([tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]).astype(float)
    cand = candidates(frame, kept, status, boxes, meta.video.width, meta.video.height, cfg)
    rows = pick_crops(cand, frame, track, piece, boxes, cfg.crops_per_piece)
    log(f"{match_id}: reading {len(rows)} crops from the video ({len(cand)} candidates)")
    jpegs = read_crops(video_dir(match_id) / meta.video.path, rows, frame, boxes, cfg)
    team = teams["team"].to_pylist()
    role = teams["role"].to_pylist()
    table = pa.table(
        {
            "row": pa.array(rows),
            "frame": pa.array(frame[rows]),
            "track_id": pa.array(track[rows]),
            "piece": pa.array(piece[rows].astype(np.int16)),
            "team": pa.array([team[r] for r in rows], pa.string()),
            "role": pa.array([role[r] for r in rows], pa.string()),
            **{c: pa.array(boxes[rows, i].astype(np.float32)) for i, c in enumerate(("x1", "y1", "x2", "y2"))},
            "jpeg": pa.array(jpegs, pa.binary()),
        }
    )  # fmt: skip
    folder = identity_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{CROPS}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(folder / CROPS)
    pieces = len({(int(t), int(p)) for t, p in zip(track[rows], piece[rows], strict=True)})
    teams_info = json.loads((teams_dir(match_id) / INFO).read_text())
    info: dict[str, Any] = {
        "match_id": match_id,
        "crops": len(rows),
        "candidates": len(cand),
        "pieces_with_crops": pieces,
        "megabytes": round(sum(len(j) for j in jpegs) / 1e6, 1),
        "settings": cfg.model_dump(exclude={"embedders", "bakeoff"}),
        "teams": {"created_at": teams_info.get("created_at")},
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / CROPS_INFO).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(
        f"{match_id}: {len(rows)} crops of {pieces} pieces, {info['megabytes']} MB; "
        f"{time.monotonic() - started:.0f} s"
    )
    return folder / CROPS
