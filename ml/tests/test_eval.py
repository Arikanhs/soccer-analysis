"""`saha eval`: scoring the pipeline on a golden match's labels, with no detector library."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saha_ml.detect.bakeoff import CandidateResult
from saha_ml.detect.base import Box, Detection
from saha_ml.detect.dataset import LabeledBox, LabeledFrame
from saha_ml.detect.metrics import ClassScore, EvalConfig
from saha_ml.evaluation import golden
from saha_ml.progress import from_golden, render
from saha_ml.track.tracking import BALL_SCHEMA

CFG = EvalConfig(
    person_labels=["player", "goalkeeper", "referee"],
    person_iou=0.5,
    ball_center_px=8,
    ball_center_rel=0.5,
    min_score=0.05,
    operating_score=0.3,
    role_merge_iou=0.7,
)
MATCH = "2026-10-21"  # the golden match in configs/golden.yaml
DATASET = "2026-12-06_golden-boxes"  # its labeled boxes there


def frame(n: int, *boxes: LabeledBox) -> LabeledFrame:
    return LabeledFrame(Path(f"f{n}.jpg"), MATCH, boxes, n)


def ball(x: float, y: float, in_play: bool | None = True) -> LabeledBox:
    return LabeledBox("ball", Box(x - 7, y - 7, x + 7, y + 7), False, in_play)


def person(x: float) -> LabeledBox:
    return LabeledBox("player", Box(x, 100, x + 40, 200), False)


def test_the_ball_is_scored_against_the_match_ball_only() -> None:
    frames = [
        frame(0, ball(100, 100)),
        frame(1, ball(100, 100)),
        frame(2, ball(500, 500, in_play=False)),  # a spare ball only: no match ball
        frame(3),
    ]
    positions = {0: (103.0, 104.0), 1: (140.0, 100.0), 2: (500.0, 500.0)}
    s = golden.score_ball("path", "", frames, positions, CFG)
    assert (s.labeled, s.placed, s.right) == (2, 3, 1)  # 1 is too far; 2 is on the spare
    assert s.recall == pytest.approx(0.5) and s.precision == pytest.approx(1 / 3)
    assert s.f1 == pytest.approx(0.4) and s.error_px == pytest.approx(5.0)


def test_people_kept_are_matched_by_iou() -> None:
    frames = [frame(0, person(0), person(100)), frame(1, person(0))]
    kept = {
        0: [Detection(Box(2, 102, 42, 202), "person", 0.9)],
        1: [
            Detection(Box(0, 100, 40, 200), "person", 0.2),
            Detection(Box(900, 0, 940, 99), "person", 0.8),
        ],
    }
    s = golden.score_people(frames, kept, CFG)
    assert (s.labeled, s.kept, s.right) == (3, 3, 2)
    assert s.recall == pytest.approx(2 / 3) and s.precision == pytest.approx(2 / 3)


def _jobs(export: Path, state: str) -> None:
    jobs = [{"id": 1, "stage": "annotation", "state": state, "updated": "2026-12-14"}]
    export.with_suffix(".jobs.json").write_text(json.dumps({"task": 4, "jobs": jobs}))


def test_labels_pulled_before_the_review_was_finished_are_refused(tmp_path: Path) -> None:
    export = tmp_path / "golden" / "labels" / "cvat-images-1.1_2026-12-14T000000Z.zip"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"")
    with pytest.raises(RuntimeError, match="no record of its CVAT jobs"):
        golden.check_finished(export)
    _jobs(export, "in progress")
    with pytest.raises(RuntimeError, match=r"job 1 \(annotation, in progress\)"):
        golden.check_finished(export)
    _jobs(export, "completed")
    assert golden.check_finished(export)["task"] == 4


XML = f"""<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <image id="0" name="{MATCH}_f000000.jpg" width="1920" height="1080">
    <box label="player" occluded="0" xtl="0" ytl="100" xbr="40" ybr="200" z_order="0"></box>
    <box label="ball" occluded="0" xtl="93" ytl="93" xbr="107" ybr="107" z_order="0">
      <attribute name="in_play">true</attribute>
    </box>
  </image>
  <image id="1" name="{MATCH}_f000300.jpg" width="1920" height="1080">
    <box label="player" occluded="0" xtl="500" ytl="100" xbr="540" ybr="200" z_order="0"></box>
  </image>
</annotations>"""


def _disk(root: Path) -> None:
    """A golden dataset with finished labels, and the track stage's output, detector alone."""
    ds = root / "datasets" / DATASET
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    export = ds / "labels" / "cvat-images-1.1_2026-12-14T000000Z.zip"
    with zipfile.ZipFile(export, "w") as z:
        z.writestr("annotations.xml", XML)
    _jobs(export, "completed")
    with (ds / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "match_id", "frame"])
        for n in (0, 300):
            name = f"images/{MATCH}_f{n:06d}.jpg"
            cv2.imwrite(str(ds / name), np.zeros((108, 192, 3), np.uint8))
            w.writerow([name, MATCH, n])
    (ds / "prefill.json").write_text(json.dumps({"candidate": {"name": "det-ft"}}))
    track = root / "matches" / MATCH / "track"
    track.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "frame": [0, 300, 300],
                "track_id": [1, 2, 3],
                "role": ["player", "player", "player"],
                "score": [0.9, 0.8, 0.4],
                "x1": [0.0, 500.0, 1500.0],
                "y1": [100.0, 100.0, 900.0],
                "x2": [40.0, 540.0, 1540.0],
                "y2": [200.0, 200.0, 1000.0],
            }
        ),
        track / "tracks.parquet",
    )
    rows = [
        {
            "frame": f,
            "t": f / 30,
            "img_x": x,
            "img_y": y,
            "pitch_x": None,
            "pitch_y": None,
            "conf": 0.9 if x is not None else None,
            "interpolated": False,
            "in_gap": x is None,
        }
        for f, x, y in ((0, 101.0, 99.0), (300, None, None))
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=BALL_SCHEMA), track / "ball.parquet")
    (track / "track.json").write_text(
        json.dumps({"match_id": MATCH, "processed_frames": 2, "ball": {"model": None}})
    )


def _score(labeled: int, ap: float, kind: str = "person") -> ClassScore:
    return ClassScore(kind, labeled, ap, ap, ap, ap, labeled)


def test_a_golden_match_is_scored_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    _disk(tmp_path)
    positions = tmp_path / "matches" / MATCH / "positions"
    positions.mkdir()
    pq.write_table(  # the third person is behind the boards
        pa.table({"frame": [0, 300, 300], "track_id": [1, 2, 3], "kept": [True, True, False]}),
        positions / "people.parquet",
    )
    settings = {"head_height_m": 1.75, "head_inside_m": 0.3}
    (positions / "positions.json").write_text(json.dumps({"settings": settings}))

    def detectors(names, dataset, frames, images, log):
        assert dataset == DATASET and len(frames) == len(images) == 2
        results = [
            CandidateResult(n, _score(2, ap), _score(1, ap, "ball"), 200.0)
            for n, ap in zip(names, (0.5, 0.9), strict=True)
        ]
        preds = {n: [[], []] for n in names}
        return golden.DetectorRun(results, preds, {}, "cpu", {"torch": "x"})

    monkeypatch.setattr(golden, "score_detectors", detectors)
    out = golden.run_eval(MATCH, out_root=tmp_path / "reports", record=False, log=lambda _: None)

    r = json.loads((out / "results.json").read_text())
    assert r["labeled"] == {"people": 2, "balls": 1, "match_ball_frames": 1}
    assert r["prefill"] == "det-ft" and r["jobs"]["task"] == 4
    assert r["people"]["recall"] == 1.0 and r["people"]["precision"] == pytest.approx(2 / 3)
    assert r["people_on_turf"]["recall"] == 1.0 and r["people_on_turf"]["precision"] == 1.0
    (path,) = r["ball"]  # tracked with the detector alone: one ball row
    assert path["name"] == "path" and path["recall"] == 1.0 and path["precision"] == 1.0
    report = (out / "report.md").read_text()
    assert "pre-filled by `det-ft`" in report and "IDF1" in report
    assert len(list((out / "overlays").rglob("*.jpg"))) == 2

    entries = from_golden(out / "results.json")
    benchmarks = {e["benchmark"] for e in entries}
    assert len(benchmarks) == 2  # detection, and the ball per frame
    page = render(entries)
    assert "Golden match, end to end" in page and "people kept by the track stage" in page
    assert "people kept on the turf (positions stage)" in page
    assert "**People on the turf** (the positions stage, M3)" in report


def test_unfinished_labels_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    _disk(tmp_path)
    export = next((tmp_path / "datasets" / DATASET / "labels").glob("*.zip"))
    _jobs(export, "in progress")
    with pytest.raises(RuntimeError, match="before the review was finished"):
        golden.run_eval(MATCH, out_root=tmp_path / "reports", record=False)


def test_a_run_on_unchecked_labels_says_so_and_stays_out_of_the_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    _disk(tmp_path)
    export = next((tmp_path / "datasets" / DATASET / "labels").glob("*.zip"))
    export.with_suffix(".jobs.json").unlink()

    def detectors(names, dataset, frames, images, log):
        results = [CandidateResult(n, _score(2, 0.5), _score(1, 0.5, "ball"), 1.0) for n in names]
        return golden.DetectorRun(results, {n: [[], []] for n in names}, {}, "cpu", {})

    monkeypatch.setattr(golden, "score_detectors", detectors)
    out = golden.run_eval(
        MATCH, out_root=tmp_path / "reports", record=False, require_finished=False, log=print
    )
    assert "job states not checked" in (out / "report.md").read_text()
    assert from_golden(out / "results.json") == []


def test_only_golden_matches_are_scored() -> None:
    with pytest.raises(RuntimeError, match="not a golden match"):
        golden.run_eval("2026-12-02", record=False)
