"""Track stage: people linked frame to frame into tracklets (BoT-SORT with camera-motion
compensation, or ByteTrack: `track.tracker`), and the ball.

data/matches/<match_id>/track/
    tracks.parquet      one row per person per processed frame: frame, track_id, role (this
                        frame's), score, x1, y1, x2, y2
    tracklets.parquet   one row per tracklet: first and last frame, frames seen, its role (the
                        score-weighted vote of its frames) and the share of that vote
    ball.parquet        one row per processed frame: the ball's position, seen or filled in,
                        or in_gap (schemas.internal.BallRow; track/ball.py), from the
                        detector's balls and, with `ball_model.run`, that model's dots
                        (the ball-model stage, track/ball_model.py)
    track.json          settings, counts and tracklet lengths

`saha run-match <id> --stage track --ball-only` (run_ball_path) rebuilds only ball.parquet, for
new ball-model dots on a match already tracked: the people's tracks, and so the names and teams
saved on their track ids, stay as they are.

Camera-motion compensation (track/camera.py) keeps most tracks through a pan. Tracklets still
break when a player leaves the view or is hidden for over `lost_buffer_s`; putting them back
together is identity's job (brief 7.4, Phase M4). Where detection has a gap (a chunk not done yet), the
tracker starts over, so no track bridges it.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.detect.metrics import merge_roles
from saha_ml.detect.wasb import DRAW_SIZE_PX
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.track import ball
from saha_ml.track.camera import camera_motion
from saha_ml.track.config import BallStage, TrackConfig, TrackStage, load_track_config
from saha_ml.track.detections import MatchDetections, load_detections

if TYPE_CHECKING:
    from saha_ml.track.ball_model import SavedDots
    from saha_ml.track.camera import CameraMotion

BALL_SCHEMA = pa.schema(
    [
        ("frame", pa.int32()),
        ("t", pa.float64()),
        ("img_x", pa.float32()),
        ("img_y", pa.float32()),
        ("pitch_x", pa.float32()),
        ("pitch_y", pa.float32()),
        ("conf", pa.float32()),
        ("interpolated", pa.bool_()),
        ("in_gap", pa.bool_()),
    ]
)


def track_dir(match_id: str) -> Path:
    return match_dir(match_id) / "track"


@dataclass(frozen=True)
class TrackRow:
    frame: int
    track_id: int
    role: str
    score: float
    box: tuple[float, float, float, float]


def _tracker(stage: TrackStage, fps: float) -> Any:
    from trackers import BoTSORTTracker, ByteTrackTracker

    common = {
        "lost_track_buffer": max(1, round(stage.lost_buffer_s * fps)),
        "frame_rate": fps,
        "track_activation_threshold": stage.activation_score,
        "minimum_consecutive_frames": stage.min_consecutive_frames,
        "high_conf_det_threshold": stage.high_score,
    }
    if stage.tracker == "bytetrack":
        return ByteTrackTracker(minimum_iou_threshold=stage.min_iou, **common)
    return BoTSORTTracker(
        minimum_iou_threshold_first_assoc=stage.min_iou,
        minimum_iou_threshold_second_assoc=stage.min_iou,
        minimum_iou_threshold_unconfirmed_assoc=stage.min_iou,
        enable_cmc=False,  # the camera's movement comes measured (`camera`), not from frames
        instant_first_frame_activation=False,  # a first frame's people wait like any others
        **common,
    )


def runs(frames: list[int], every_n: int) -> list[list[int]]:
    """Processed frames split where detection has a gap."""
    out: list[list[int]] = []
    for frame in frames:
        if out and frame - out[-1][-1] == every_n:
            out[-1].append(frame)
        else:
            out.append([frame])
    return out


def track_people(
    dets: MatchDetections,
    roles: list[str],
    merge_iou: float,
    stage: TrackStage,
    camera: CameraMotion | None = None,
) -> list[TrackRow]:
    """The tracker over each gap-free run of processed frames, told how the camera moved since
    the last one when `camera` is given (BoT-SORT only). Track ids are unique over the whole
    match."""
    import supervision as sv

    fps = dets.fps / dets.every_n
    rows: list[TrackRow] = []
    next_id = 1
    for run in runs(dets.frames, dets.every_n):
        tracker = _tracker(stage, fps)
        ids: dict[int, int] = {}  # this run's tracker id -> match-wide id
        previous = None
        for frame in run:
            people = [
                d
                for d in merge_roles(dets.by_frame.get(frame, []), set(roles), merge_iou)
                if d.kind in roles
            ]
            if people:
                found = sv.Detections(
                    xyxy=np.array([[d.box.x1, d.box.y1, d.box.x2, d.box.y2] for d in people]),
                    confidence=np.array([d.score for d in people]),
                    class_id=np.array([roles.index(d.kind) for d in people]),
                )
            else:
                found = sv.Detections.empty()
            moved = None
            if camera is not None and previous is not None:
                moved = camera.between(previous, frame)
            previous = frame
            tracked = (
                tracker.update(found, cmc_transform=moved)
                if stage.tracker == "botsort"
                else tracker.update(found)
            )
            if tracked.tracker_id is None:
                continue
            for xyxy, score, cls, tid in zip(
                tracked.xyxy,
                tracked.confidence,
                tracked.class_id,
                tracked.tracker_id,
                strict=True,
            ):
                if tid < 0:
                    continue
                if tid not in ids:
                    ids[int(tid)] = next_id
                    next_id += 1
                box = tuple(float(v) for v in xyxy)
                rows.append(
                    TrackRow(frame, ids[int(tid)], roles[int(cls)], float(score), box)  # type: ignore[arg-type]
                )
    return rows


@dataclass(frozen=True)
class Tracklet:
    track_id: int
    first_frame: int
    last_frame: int
    n_frames: int
    role: str
    role_share: float  # share of the score-weighted vote won by `role`
    mean_score: float


def tracklets(rows: list[TrackRow]) -> list[Tracklet]:
    """One role per tracklet: its frames vote, weighted by score."""
    by_id: dict[int, list[TrackRow]] = defaultdict(list)
    for r in rows:
        by_id[r.track_id].append(r)
    out = []
    for tid, rs in sorted(by_id.items()):
        votes: dict[str, float] = defaultdict(float)
        for r in rs:
            votes[r.role] += r.score
        role = max(votes, key=lambda k: votes[k])
        out.append(
            Tracklet(
                track_id=tid,
                first_frame=min(r.frame for r in rs),
                last_frame=max(r.frame for r in rs),
                n_frames=len(rs),
                role=role,
                role_share=votes[role] / sum(votes.values()),
                mean_score=sum(r.score for r in rs) / len(rs),
            )
        )
    return out


def _box_table(frames: list[int], extra: dict[str, list[Any]], boxes: list[Any]) -> pa.Table:
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return pa.table(
        {
            "frame": pa.array(frames, pa.int32()),
            **extra,
            **{k: pa.array(arr[:, i]) for i, k in enumerate(("x1", "y1", "x2", "y2"))},
        }
    )


def model_dots(saved: SavedDots, stage: BallStage) -> ball.ModelDots:
    """A ball model's saved dots as ball candidates, with the ball step's settings."""
    start = math.inf
    if stage.model_starts_tracks:
        start = max(saved.threshold, stage.model_start_score)
    return ball.ModelDots(saved.by_frame, start, saved.threshold, DRAW_SIZE_PX)


def ball_path(
    dets: MatchDetections, stage: BallStage, dots: ball.ModelDots | None = None
) -> tuple[list[dict[str, Any]], list[ball.BallTrack], ball.Chosen]:
    """The ball step over a match: one row per processed frame, the ball tracks and the path
    chosen through them."""
    linked = ball.link(ball.candidates(dets, stage, dots), stage, dets.fps)
    chosen = ball.chain(linked, stage)
    within = dots is not None and not stage.model_fill_between_tracks
    return ball.ball_rows(chosen.tracks, dets.frames, dets.fps, stage, within), linked, chosen


def run_track(
    match_id: str, *, config: TrackConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    from saha_ml.detect.config import load_detect_config

    cfg = config or load_track_config()
    eval_cfg = load_detect_config().eval
    dets = load_detections(match_id)
    camera = camera_motion(match_id, cfg.camera, log=log)  # reported for either tracker
    rows = track_people(
        dets,
        eval_cfg.person_labels,
        eval_cfg.role_merge_iou,
        cfg.track,
        camera if cfg.track.camera_motion else None,
    )
    tls = tracklets(rows)
    by_camera = new_tracks_by_camera(tls, dets, camera, cfg.camera.report_bins_px)
    dots, model_name, model_frames = _ball_dots(match_id, cfg, dets, log)
    balls, linked, chosen = ball_path(dets, cfg.ball, dots)

    out = track_dir(match_id)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        _box_table(
            [r.frame for r in rows],
            {
                "track_id": pa.array([r.track_id for r in rows], pa.int32()),
                "role": pa.array([r.role for r in rows]).dictionary_encode(),
                "score": pa.array([r.score for r in rows], pa.float32()),
            },
            [r.box for r in rows],
        ),
        out / "tracks.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "track_id": pa.array([t.track_id for t in tls], pa.int32()),
                "first_frame": pa.array([t.first_frame for t in tls], pa.int32()),
                "last_frame": pa.array([t.last_frame for t in tls], pa.int32()),
                "n_frames": pa.array([t.n_frames for t in tls], pa.int32()),
                "role": pa.array([t.role for t in tls]).dictionary_encode(),
                "role_share": pa.array([t.role_share for t in tls], pa.float32()),
                "mean_score": pa.array([t.mean_score for t in tls], pa.float32()),
            }
        ),
        out / "tracklets.parquet",
    )
    pq.write_table(pa.Table.from_pylist(balls, schema=BALL_SCHEMA), out / "ball.parquet")
    seconds = [(t.last_frame - t.first_frame + dets.every_n) / dets.fps for t in tls]
    n_seen = sum(1 for r in balls if r["conf"] is not None)
    n_filled = sum(1 for r in balls if r["interpolated"])
    summary = {
        "match_id": match_id,
        "settings": cfg.model_dump(mode="json"),
        "processed_frames": len(dets.frames),
        "runs": len(runs(dets.frames, dets.every_n)),
        "tracklets": len(tls),
        "tracklets_by_role": {
            role: sum(1 for t in tls if t.role == role) for role in eval_cfg.person_labels
        },
        "tracklet_seconds": {
            "median": round(median(seconds), 1) if seconds else None,
            "longest": round(max(seconds), 1) if seconds else None,
        },
        "people_per_frame_median": median([len(v) for v in _per_frame(rows, dets.frames).values()])
        if dets.frames
        else None,
        "new_tracks_by_camera": by_camera,
        "ball": _ball_summary(balls, linked, chosen, model_name, model_frames),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out / "track.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(
        f"{match_id}: {len(tls)} tracklets over {len(dets.frames)} frames "
        f"(median {summary['tracklet_seconds']['median']} s); ball seen in {n_seen} frames, "
        f"filled in {n_filled}: {out}"
    )
    rates = ", ".join(f"{b['px_per_frame']}: {b['new_per_s']}" for b in by_camera)
    log(f"  new tracks a second, by camera speed (video px a frame): {rates}")
    return out


def _ball_dots(
    match_id: str, cfg: TrackConfig, dets: MatchDetections, log: Callable[[str], None]
) -> tuple[ball.ModelDots | None, str | None, int]:
    """The ball model's saved dots as candidates (None: the detector alone), its name and the
    processed frames they cover."""
    if cfg.ball_model.run is None:
        return None, None, 0
    from saha_ml.track.ball_model import load_ball_dots

    saved = load_ball_dots(match_id, cfg.ball_model.run)
    if saved is None:
        raise RuntimeError(
            f"{match_id}: no ball-model dots yet: run `saha run-match {match_id} --stage "
            "ball-model`, or set ball_model.run to null for the detector alone"
        )
    covered = saved.covered(dets.frames)
    if covered < len(dets.frames):
        log(
            f"  {saved.model}'s dots cover {covered} of {len(dets.frames)} frames; "
            "the rest have the detector's balls only"
        )
    return model_dots(saved, cfg.ball), saved.model, covered


def _ball_summary(
    balls: list[dict[str, Any]],
    linked: list[ball.BallTrack],
    chosen: ball.Chosen,
    model_name: str | None,
    model_frames: int,
) -> dict[str, Any]:
    n_seen = sum(1 for r in balls if r["conf"] is not None)
    n_filled = sum(1 for r in balls if r["interpolated"])
    return {
        "model": model_name,  # whose dots were candidates too; None: the detector alone
        "model_frames": model_frames,  # processed frames the model's dots cover
        "frames_seen": n_seen,
        "frames_filled": n_filled,
        "frames_in_gap": len(balls) - n_seen - n_filled,
        "tracks": len(linked),
        "tracks_kept": len(chosen.tracks),
        "tracks_dropped_short": chosen.dropped_short,
        "tracks_off_path": chosen.dropped_off_path,
    }


def run_ball_path(
    match_id: str, *, config: TrackConfig | None = None, log: Callable[[str], None] = print
) -> Path:
    """The ball step alone on the saved detections and the ball model's dots: rewrites
    ball.parquet and the ball's part of track.json, and leaves the people's tracks as they are,
    so the track ids (and the names and teams saved on them) stay valid. For new dots on a
    match already tracked."""
    cfg = config or load_track_config()
    out = track_dir(match_id)
    info_path = out / "track.json"
    if not info_path.exists() or not (out / "tracks.parquet").exists():
        raise RuntimeError(f"{match_id}: no tracks yet; run the track stage")
    dets = load_detections(match_id)
    dots, model_name, model_frames = _ball_dots(match_id, cfg, dets, log)
    balls, linked, chosen = ball_path(dets, cfg.ball, dots)
    tmp = out / "ball.parquet.tmp"
    pq.write_table(pa.Table.from_pylist(balls, schema=BALL_SCHEMA), tmp)
    tmp.replace(out / "ball.parquet")
    info = json.loads(info_path.read_text())
    settings = cfg.model_dump(mode="json")
    info["settings"] |= {"ball": settings["ball"], "ball_model": settings["ball_model"]}
    info["ball"] = _ball_summary(balls, linked, chosen, model_name, model_frames)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    info["people_tracked_at"] = info.get("people_tracked_at") or info["created_at"]
    info["ball_rebuilt"] = {"created_at": now, "git_commit": git_commit()}
    info["created_at"] = now
    info_path.write_text(json.dumps(info, indent=1) + "\n")
    b = info["ball"]
    log(
        f"{match_id}: ball path rebuilt (people's tracks kept): seen in {b['frames_seen']} of "
        f"{len(balls)} frames, filled in {b['frames_filled']}; {model_name or 'detector alone'}"
        f"{f' on {model_frames} frames' if model_name else ''}: {out / 'ball.parquet'}"
    )
    return out


def new_tracks_by_camera(
    tls: list[Tracklet], dets: MatchDetections, camera: CameraMotion, bins_px: list[float]
) -> list[dict[str, Any]]:
    """New tracks a second, by how fast the picture moved in that second (its frames' mean).
    Seconds where a run of processed frames starts are left out: every track starts there."""
    per_s = max(1, round(dets.fps))
    speed = camera.speed_px()
    starts_at = {r[0] // per_s for r in runs(dets.frames, dets.every_n)}
    seconds = {f // per_s for f in dets.frames} - starts_at
    new: dict[int, int] = defaultdict(int)
    for t in tls:
        new[t.first_frame // per_s] += 1
    edges = sorted(bins_px)
    labels = [f"below {edges[0]:g}"]
    labels += [f"{a:g}-{b:g}" for a, b in pairwise(edges)]
    labels.append(f"{edges[-1]:g} and over")
    counts = [[0, 0] for _ in labels]  # seconds, new tracks
    for s in seconds:
        part = speed[s * per_s : (s + 1) * per_s]
        if not len(part):
            continue
        i = int(np.searchsorted(edges, float(part.mean()), side="right"))
        counts[i][0] += 1
        counts[i][1] += new.get(s, 0)
    return [
        {"px_per_frame": label, "seconds": n, "new_per_s": round(k / n, 2) if n else None}
        for label, (n, k) in zip(labels, counts, strict=True)
    ]


def _per_frame(rows: list[TrackRow], frames: list[int]) -> dict[int, list[TrackRow]]:
    out: dict[int, list[TrackRow]] = {f: [] for f in frames}
    for r in rows:
        out[r.frame].append(r)
    return out
