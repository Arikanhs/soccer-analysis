"""Detect and track stages: chunk planning, a resumable detect run with a fake detector on a
tiny synthetic match, ByteTrack on synthetic moving people, and the review video."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from saha_ml.detect.base import Box, Detection
from saha_ml.ingest.pipeline import ingest
from saha_ml.track.config import load_track_config
from saha_ml.track.detections import (
    MatchDetections,
    chunk_bounds,
    processed_frames,
    run_detect,
    wanted_chunks,
)
from saha_ml.track.tracking import runs, track_people, tracklets

from .test_ingest import data_root, fake_downloader, make_clip, needs_ffmpeg  # noqa: F401

ROLES = ["player", "goalkeeper", "referee"]
STAGE = load_track_config().track


def test_chunks_are_aligned_so_excerpts_are_reused() -> None:
    bounds = chunk_bounds(n_frames=250, fps=30, chunk_s=2)  # 60-frame chunks
    assert bounds == [(0, 60), (60, 120), (120, 180), (180, 240), (240, 250)]
    assert wanted_chunks(bounds, 70, 130) == [(60, 120), (120, 180)]
    assert wanted_chunks(bounds, 0, 250) == bounds
    assert list(processed_frames(60, 70, 3)) == [60, 63, 66, 69]
    assert list(processed_frames(61, 70, 3)) == [63, 66, 69]  # counted from frame 0


def test_runs_split_where_detection_has_a_gap() -> None:
    assert runs([0, 2, 4, 10, 12], every_n=2) == [[0, 2, 4], [10, 12]]
    assert runs([], every_n=1) == []


def _walkers(n_frames: int, gap: tuple[int, int] | None = None) -> MatchDetections:
    """Two people walking right, one a goalkeeper the model calls 'player' now and then."""
    frames = [f for f in range(n_frames) if gap is None or not gap[0] <= f < gap[1]]
    by_frame = {}
    for f in frames:
        keeper_kind = "player" if f % 5 == 0 else "goalkeeper"
        by_frame[f] = [
            Detection(Box(10 + 2 * f, 100, 40 + 2 * f, 180), "player", 0.9),
            Detection(Box(300 + f, 120, 330 + f, 200), keeper_kind, 0.8),
            Detection(Box(500, 50, 513, 63), "ball", 0.6),
        ]
    return MatchDetections(frames, by_frame, every_n=1, fps=30.0)


def test_people_keep_their_track_and_tracklets_vote_on_the_role() -> None:
    rows = track_people(_walkers(60), ROLES, 0.7, STAGE)
    ids = {r.track_id for r in rows}
    assert len(ids) == 2  # one track per person, no switches
    tls = {t.track_id: t for t in tracklets(rows)}
    roles = sorted((t.role, round(t.role_share, 1)) for t in tls.values())
    assert roles == [("goalkeeper", 0.8), ("player", 1.0)]  # 4 in 5 frames said goalkeeper
    assert all(r.role in ROLES for r in rows)  # the ball is never tracked as a person


def test_a_detection_gap_starts_new_tracks() -> None:
    rows = track_people(_walkers(60, gap=(30, 40)), ROLES, 0.7, STAGE)
    before = {r.track_id for r in rows if r.frame < 30}
    after = {r.track_id for r in rows if r.frame >= 40}
    assert len(before) == 2 and len(after) == 2 and not before & after


class _OnePerson:
    """Fake detector: one person whose box follows the frame's mean brightness."""

    calls = 0

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        type(self).calls += 1
        return [
            Detection(Box(10, 10, 40, 90), "player", 0.9),
            Detection(Box(100, 50, 110, 60), "ball", 0.5),
        ]


@needs_ffmpeg
def test_detect_runs_by_chunk_resumes_and_tracks(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.render.tracks import render_tracks
    from saha_ml.track import detections, tracking

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=4))
    ingest("https://youtu.be/yTW5cxUMdMc", "m-one", downloader=downloader, log=lambda _: None)
    cfg = load_track_config()
    small = cfg.model_copy(
        update={"detect": cfg.detect.model_copy(update={"chunk_s": 1.0, "every_n_frames": 2})}
    )
    monkeypatch.setattr(detections, "load_track_config", lambda: small)

    out = run_detect(
        "m-one", start_s=1.0, duration_s=1.0, detector=_OnePerson(), log=lambda _: None
    )
    info = json.loads((out / "detect.json").read_text())
    assert sorted(info["chunks"], key=int) == ["30"]  # only the chunk of second 1
    assert _OnePerson.calls == 15  # every 2nd frame of 30
    table = pq.read_table(out / "part-0000030.parquet").to_pydict()
    assert set(table["kind"]) == {"player", "ball"} and min(table["frame"]) == 30

    run_detect("m-one", detector=_OnePerson(), log=lambda _: None)  # the rest, not second 1 again
    info = json.loads((out / "detect.json").read_text())
    assert sorted(info["chunks"], key=int) == ["0", "30", "60", "90"]
    assert _OnePerson.calls == 60

    changed = small.model_copy(
        update={"detect": small.detect.model_copy(update={"min_score": 0.2})}
    )
    monkeypatch.setattr(detections, "load_track_config", lambda: changed)
    with pytest.raises(RuntimeError, match="other settings"):
        run_detect("m-one", detector=_OnePerson(), log=lambda _: None)

    monkeypatch.setattr(tracking, "load_track_config", lambda: small)
    folder = tracking.run_track("m-one", config=small, log=lambda _: None)
    summary = json.loads((folder / "track.json").read_text())
    assert summary["tracklets"] == 1 and summary["runs"] == 1
    assert summary["ball"]["frames_seen"] == 60 and summary["ball"]["frames_in_gap"] == 0
    video = render_tracks("m-one", log=lambda _: None)
    assert video.exists() and video.stat().st_size > 0
