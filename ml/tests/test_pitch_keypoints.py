"""The pitch-keypoints stage: a keypoint model over a match's video by chunks, resumable, every
n-th frame, refusing another model's chunks."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from saha_ml.ingest.pipeline import ingest
from saha_ml.pitch import keypoints as pk
from saha_ml.pitch.config import load_keypoints_config
from saha_ml.track.config import load_track_config

from .test_ingest import data_root, fake_downloader, make_clip, needs_ffmpeg  # noqa: F401
from .test_pitch_train import NAMES, TC


@needs_ffmpeg
def test_keypoints_run_by_chunk_every_nth_frame_and_resume(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from saha_ml.pitch.model import build_network
    from saha_ml.track import detections

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=4))
    ingest("https://youtu.be/yTW5cxUMdMc", "m-kp", downloader=downloader, log=lambda _: None)
    track = load_track_config()
    small = track.model_copy(update={"detect": track.detect.model_copy(update={"chunk_s": 1.0})})
    monkeypatch.setattr(detections, "load_track_config", lambda: small)
    monkeypatch.setattr(pk, "load_track_config", lambda: small)
    cfg = load_keypoints_config()
    stage = cfg.run.model_copy(update={"every_n_frames": 3, "batch": 4, "device": "cpu"})  # type: ignore[union-attr]
    monkeypatch.setattr(
        "saha_ml.pitch.config.load_keypoints_config", lambda: cfg.model_copy(update={"run": stage})
    )
    run = TC.runs[0].model_copy(
        update={"backbone": "resnet18", "pretrained": False, "input": 256, "crop": (128, 96),
                "channels": 16}
    )  # fmt: skip
    net = build_network("resnet18", len(NAMES), 16)
    info = {"keypoints": NAMES, "threshold": 0.3, "run": run.model_dump(mode="json")}
    model = (net, info, "tiny")

    out = pk.run_pitch_keypoints(
        "m-kp", start_s=1.0, duration_s=1.0, model=model, log=lambda _: None
    )
    done = json.loads((out / pk.INFO).read_text())
    assert sorted(done["chunks"], key=int) == ["30"] and done["keypoints"] == NAMES
    t = pq.read_table(out / "part-0000030.parquet").to_pydict()
    assert sorted(set(t["frame"])) == list(range(30, 60, 3))  # every 3rd, counted from frame 0
    assert len(t["frame"]) == 10 * len(NAMES)  # every keypoint of every frame run
    assert all(0 <= x <= 320 and 0 <= y <= 180 for x, y in zip(t["x"], t["y"], strict=True))

    pk.run_pitch_keypoints("m-kp", model=model, log=lambda _: None)  # the rest
    done = json.loads((out / pk.INFO).read_text())
    assert sorted(done["chunks"], key=int) == ["0", "30", "60", "90"]
    with pytest.raises(RuntimeError, match="another model"):
        pk.run_pitch_keypoints(
            "m-kp", model=(net, {**info, "threshold": 0.5}, "tiny"), log=lambda _: None
        )
