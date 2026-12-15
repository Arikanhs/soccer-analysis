"""Detection scoring, labeled-frame loading and tiling. No detector library needed."""

from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from saha_ml.detect.bakeoff import (
    CandidateResult,
    RunInfo,
    evaluate,
    load_detect_config,
    render_report,
)
from saha_ml.detect.base import Box, Detection, iou, nms
from saha_ml.detect.dataset import (
    LabeledBox,
    LabeledFrame,
    load_labeled_frames,
    parse_cvat_images_xml,
)
from saha_ml.detect.metrics import (
    EvalConfig,
    average_precision,
    ball_quality,
    match_frame,
    merge_roles,
    person_quality,
    score_kind,
)
from saha_ml.detect.tiling import TiledDetector, tile_grid

CFG = EvalConfig(
    person_labels=["player", "goalkeeper", "referee"],
    person_iou=0.5,
    ball_center_px=8,
    ball_center_rel=0.5,
    min_score=0.05,
    operating_score=0.3,
    role_merge_iou=0.7,
)


def det(
    x1: float, y1: float, x2: float, y2: float, score: float, kind: str = "person"
) -> Detection:
    return Detection(Box(x1, y1, x2, y2), kind, score)


def test_iou() -> None:
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == 1
    assert iou(a, Box(5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, Box(20, 20, 30, 30)) == 0


def test_ball_matches_by_centre_distance() -> None:
    quality = ball_quality(CFG)
    gt = Box(100, 100, 114, 114)  # 14 px ball: radius max(8, 7) = 8 px
    assert quality(Box(105, 105, 119, 119), gt) is not None  # 7.1 px off: IoU only 0.34
    assert quality(Box(109, 107, 123, 121), gt) is None  # 11.4 px off
    big = Box(100, 100, 140, 140)  # 40 px ball near the camera: radius 20 px
    assert quality(Box(112, 112, 152, 152), big) is not None  # 17 px off
    assert quality(Box(115, 115, 155, 155), big) is None  # 21.2 px off


def test_greedy_matching_highest_score_first() -> None:
    gts = [Box(0, 0, 10, 20)]
    preds = [det(0, 0, 10, 20, 0.4), det(1, 0, 11, 20, 0.9)]
    # The 0.9 detection takes the only box; the 0.4 duplicate is a false positive.
    assert match_frame(preds, gts, person_quality(CFG)) == [True, False]


def test_average_precision() -> None:
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert average_precision([0.9], [True], 2) == pytest.approx(0.5)  # half the boxes found
    # A false positive ranked first: precision 0.5 at full recall.
    assert average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)
    assert average_precision([], [], 3) == 0.0
    assert average_precision([0.5], [False], 0) is None


def test_score_kind_reports_recall_and_precision_at_operating_score() -> None:
    frames = [
        (
            [det(0, 0, 10, 20, 0.9), det(50, 0, 60, 20, 0.2)],
            [Box(0, 0, 10, 20), Box(50, 0, 60, 20)],
        ),
        ([det(0, 0, 10, 20, 0.6)], []),  # a detection with nothing labeled: false positive
    ]
    score = score_kind("person", frames, person_quality(CFG), CFG)
    assert score.labeled == 2
    assert score.recall_any == 1.0  # both found above min_score
    assert score.recall == 0.5  # only one at confidence >= 0.3
    assert score.precision == 0.5  # 0.9 hit, 0.6 miss
    assert score.detected == 2


def test_evaluate_merges_person_labels_and_skips_other_kinds() -> None:
    frame = LabeledFrame(
        Path("a.jpg"),
        "2026-12-02",
        (
            LabeledBox("goalkeeper", Box(0, 0, 10, 20), False),
            LabeledBox("referee", Box(100, 0, 110, 20), False),
            LabeledBox("ball", Box(200, 200, 214, 214), False),
        ),
    )
    preds = [det(0, 0, 10, 20, 0.9), det(201, 201, 215, 215, 0.5, "ball")]
    person, ball, roles = evaluate([frame], [preds], CFG)
    assert (person.labeled, person.recall) == (2, 0.5)
    assert (ball.labeled, ball.recall) == (1, 1.0)
    assert roles == ()


def test_merge_roles_keeps_the_most_confident_role_per_person() -> None:
    preds = [
        det(0, 0, 10, 20, 0.6, "player"),
        det(0, 0, 10, 20, 0.3, "goalkeeper"),  # same person, weaker role: dropped
        det(1, 0, 11, 20, 0.2, "player"),  # same role: left to the model's own suppression
        det(0, 0, 10, 20, 0.5, "ball"),  # not a role
        det(50, 0, 60, 20, 0.4, "referee"),
    ]
    kept = merge_roles(preds, {"player", "goalkeeper", "referee"}, 0.7)
    assert sorted((d.kind, d.score) for d in kept) == [
        ("ball", 0.5),
        ("player", 0.2),
        ("player", 0.6),
        ("referee", 0.4),
    ]


def test_evaluate_scores_fine_tuned_models_per_role() -> None:
    frame = LabeledFrame(
        Path("a.jpg"),
        "2026-12-02",
        (
            LabeledBox("player", Box(0, 0, 10, 20), False),
            LabeledBox("goalkeeper", Box(100, 0, 110, 20), False),
            LabeledBox("referee", Box(200, 0, 210, 20), False),
        ),
    )
    preds = [
        det(0, 0, 10, 20, 0.9, "player"),
        det(100, 0, 110, 20, 0.8, "player"),  # the keeper taken for a player
        det(100, 0, 110, 20, 0.4, "goalkeeper"),  # merged away: the player box is surer
        det(200, 0, 210, 20, 0.7, "referee"),
    ]
    person, _, roles = evaluate([frame], [preds], CFG, roles=True)
    assert (person.labeled, person.recall, person.precision) == (3, 1.0, 1.0)
    by_kind = {s.kind: s for s in roles}
    assert (by_kind["player"].recall, by_kind["player"].precision) == (1.0, 0.5)
    assert (by_kind["goalkeeper"].recall, by_kind["goalkeeper"].detected) == (0.0, 0)
    assert by_kind["referee"].ap == pytest.approx(1.0)


CVAT_XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <image id="0" name="m_f1.jpg" width="1920" height="1080">
    <box label="player" occluded="1" xtl="10" ytl="20" xbr="30" ybr="80" z_order="0"></box>
    <box label="ball" occluded="0" xtl="100.5" ytl="200" xbr="114" ybr="213.5" z_order="0">
      <attribute name="in_play">true</attribute>
    </box>
  </image>
  <image id="1" name="m_f2.jpg" width="1920" height="1080">
    <tag label="unusable" source="manual"></tag>
    <box label="player" occluded="0" xtl="1" ytl="2" xbr="3" ybr="4" z_order="0"></box>
  </image>
</annotations>"""


def test_parse_cvat_xml_skips_unusable_frames() -> None:
    labels = parse_cvat_images_xml(CVAT_XML)
    assert list(labels) == ["m_f1.jpg"]
    player, ball = labels["m_f1.jpg"]
    assert player == LabeledBox("player", Box(10, 20, 30, 80), True)
    assert ball.label == "ball" and ball.box.x1 == 100.5 and not ball.occluded
    assert ball.in_play is True and player.in_play is None


def _dataset(root: Path, match_id: str) -> None:
    ds = root / "datasets" / "trial"
    (ds / "labels").mkdir(parents=True)
    with zipfile.ZipFile(ds / "labels" / "cvat-images-1.1_2026-12-03.zip", "w") as z:
        z.writestr("annotations.xml", CVAT_XML)
    with (ds / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "match_id"])
        w.writerow(["images/m_f1.jpg", match_id])
        w.writerow(["images/m_f2.jpg", match_id])


def test_load_labeled_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    _dataset(tmp_path, "2026-12-02")
    frames = load_labeled_frames("trial")
    assert [f.image.name for f in frames] == ["m_f1.jpg"]  # m_f2 is tagged unusable
    assert frames[0].match_id == "2026-12-02" and len(frames[0].boxes) == 2


def test_load_labeled_frames_refuses_golden_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    _dataset(tmp_path, "2026-10-21")
    with pytest.raises(ValueError, match="golden"):
        load_labeled_frames("trial", forbidden_matches={"2026-10-21"})


def test_tile_grid_covers_the_frame_with_overlap() -> None:
    tiles = tile_grid(1920, 1080, 3, 2, 0.15)
    assert len(tiles) == 6
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1920
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1080
    w = tiles[0][2] - tiles[0][0]
    assert tiles[1][0] < tiles[0][2]  # neighbours overlap
    assert tiles[0][2] - tiles[1][0] == pytest.approx(0.15 * w, abs=2)
    assert tile_grid(100, 50, 1, 1, 0.2) == [(0, 0, 100, 50)]


class _BallAtTileCentre:
    """Fake detector: one ball at the centre of whatever image it gets."""

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        return [det(w / 2 - 5, h / 2 - 5, w / 2 + 5, h / 2 + 5, 0.5, "ball")]


def test_tiled_detector_maps_tiles_back_to_frame_pixels() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    tiled = TiledDetector(_BallAtTileCentre(), 3, 2, 0.15, nms_iou=0.5)
    found = tiled.predict(frame)
    centres = sorted((round(d.box.cx), round(d.box.cy)) for d in found)
    expected = sorted(
        (round((x1 + x2) / 2), round((y1 + y2) / 2))
        for x1, y1, x2, y2 in tile_grid(1920, 1080, 3, 2, 0.15)
    )
    assert (960, 540) in centres  # the whole-frame pass
    assert set(expected) <= set(centres)


def test_tiled_detector_can_take_only_some_kinds_from_tiles() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    only_people = TiledDetector(
        _BallAtTileCentre(), 3, 2, 0.15, 0.5, tile_kinds=frozenset({"person"})
    )
    assert [(round(d.box.cx), round(d.box.cy)) for d in only_people.predict(frame)] == [(960, 540)]


def test_nms_keeps_the_best_of_overlapping_boxes_per_kind() -> None:
    kept = nms(
        [det(0, 0, 10, 10, 0.5), det(1, 0, 11, 10, 0.9), det(0, 0, 10, 10, 0.4, "ball")], 0.5
    )
    assert sorted((d.kind, d.score) for d in kept) == [("ball", 0.4), ("person", 0.9)]


def test_report_and_config() -> None:
    cfg = load_detect_config()
    assert cfg.bakeoff.candidates and cfg.eval.person_iou == 0.5
    frame = LabeledFrame(
        Path("a.jpg"), "2026-12-02", (LabeledBox("ball", Box(0, 0, 14, 14), False),)
    )
    person, ball, _ = evaluate([frame], [[]], CFG)
    info = RunInfo(["trial"], "cpu", "abc1234", "2026-12-04T00:00:00+00:00", {"torch": "2.15.0"})
    report = render_report([CandidateResult("x", person, ball, 12.0)], [frame], info, CFG)
    assert "| x | – | – | – | 0.0 | 0.0 | 0.0 | – | 12 |" in report
    assert "one ball is 100.0 points" in report
    assert "Per role" not in report and "By test set" not in report

    person, ball, roles = evaluate([frame], [[det(0, 0, 14, 14, 0.9, "ball")]], CFG, roles=True)
    ft = CandidateResult("x-ft", person, ball, 20.0, roles, {"trial": (person, ball)})
    info = RunInfo(
        ["trial"], "cpu", None, "2026-12-06T00:00:00+00:00", {}, {"x-ft": "x/2026-12-06_v1"}
    )
    report = render_report([ft], [frame], info, CFG)
    assert "x-ft from `models/x/2026-12-06_v1`" in report
    assert "## Per role, fine-tuned models" in report
    assert "| x-ft | – | – | – | – | – | – | – | – | – |" in report  # no people labeled
    assert "| x-ft | – | 100.0 | 100.0 |" in report  # by test set


def test_candidate_config_for_fine_tuned_models() -> None:
    from saha_ml.detect.config import Candidate

    Candidate(name="a-ft", backend="rfdetr", trained="a")
    with pytest.raises(ValueError, match="wasb"):
        Candidate(name="w", backend="wasb", trained="a")
    cfg = load_detect_config()
    assert not set(cfg.bakeoff.datasets) & set(cfg.train.datasets)


def test_wasb_heatmap_peaks() -> None:
    from saha_ml.detect.wasb import heatmap_peaks

    yy, xx = np.mgrid[0:60, 0:100]
    hm = 0.9 * np.exp(-((xx - 20) ** 2 + (yy - 30) ** 2) / 8.0)
    hm += 0.6 * np.exp(-((xx - 70) ** 2 + (yy - 10) ** 2) / 8.0)
    peaks = sorted(heatmap_peaks(hm.astype(np.float32), 0.3), key=lambda p: -p[2])
    assert len(peaks) == 2
    (x1, y1, s1), (x2, y2, s2) = peaks
    assert (round(x1), round(y1)) == (20, 30) and s1 == pytest.approx(0.9, abs=0.01)
    assert (round(x2), round(y2)) == (70, 10) and s2 == pytest.approx(0.6, abs=0.01)
    assert heatmap_peaks(hm.astype(np.float32), 0.95) == []


def test_wasb_config_reads_attribute_style() -> None:
    from saha_ml.detect.wasb import _attrdict

    cfg = _attrdict({"MODEL": {"EXTRA": {"STAGES": [{"N": 1}]}}, "frames_in": 3})
    assert cfg.MODEL.EXTRA.STAGES[0].N == 1 and cfg["frames_in"] == 3
    with pytest.raises(AttributeError):
        _ = cfg.missing


def test_read_clip_reads_consecutive_frames(tmp_path: Path) -> None:
    import cv2

    from saha_ml.detect.bakeoff import read_clip

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), 20 * i, np.uint8))
    writer.release()
    clip = read_clip(video, 3, 3)
    assert [round(float(f.mean()) / 20) for f in clip] == [3, 4, 5]
    with pytest.raises(ValueError):
        read_clip(video, -1, 3)


class _FixedDetector:
    """Fake detector: the same detections on every frame."""

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        return [
            det(10, 10, 40, 90, 0.9, "player"),
            det(10, 10, 40, 90, 0.5, "goalkeeper"),  # same person, weaker role: merged away
            det(50, 10, 80, 90, 0.3, "player"),  # below the 0.35 cut-off
            det(100, 50, 113, 63, 0.4, "ball"),
            det(150, 50, 163, 63, 0.2, "ball"),  # below the cut-off
            det(-5, 100, 20, 150, 0.8, "referee"),  # past the left edge: clipped to the frame
        ]


def _frames_dataset(root: Path, info: dict) -> Path:
    import cv2

    (root / "images").mkdir(parents=True)
    for name in ("m_f1.jpg", "m_f2.jpg"):
        cv2.imwrite(str(root / "images" / name), np.zeros((180, 320, 3), np.uint8))
    (root / "dataset.json").write_text(json.dumps(info))
    return root


def test_prefill_keeps_boxes_above_the_cut_offs(tmp_path: Path) -> None:
    from saha_ml.detect.prefill import prefill

    ds = _frames_dataset(tmp_path / "batch", {"golden": False})
    record = json.loads(prefill(ds, detector=_FixedDetector(), log=lambda _: None).read_text())
    assert record["candidate"]["name"] == load_detect_config().prefill.candidate
    assert set(record["images"]) == {"m_f1.jpg", "m_f2.jpg"}
    boxes = record["images"]["m_f1.jpg"]
    assert [(b["label"], b["score"]) for b in boxes] == [
        ("player", 0.9),
        ("referee", 0.8),
        ("ball", 0.4),
    ]
    assert boxes[1]["box"] == [0.0, 100.0, 20.0, 150.0]
    with pytest.raises(RuntimeError, match="already exists"):
        prefill(ds, detector=_FixedDetector(), log=lambda _: None)


def test_prefill_refuses_holdout_and_golden_frames(tmp_path: Path) -> None:
    from saha_ml.detect.prefill import prefill

    held = _frames_dataset(tmp_path / "h", {"golden": False, "holdout_of": "batch"})
    with pytest.raises(RuntimeError, match="labeled from scratch"):
        prefill(held, detector=_FixedDetector(), log=lambda _: None)
    gold = _frames_dataset(tmp_path / "g", {"golden": True})
    with pytest.raises(RuntimeError, match="golden"):
        prefill(gold, detector=_FixedDetector(), log=lambda _: None)
    assert not (held / "prefill.json").exists() and not (gold / "prefill.json").exists()
    with pytest.raises(RuntimeError, match="labeled from scratch"):
        prefill(held, detector=_FixedDetector(), allow_golden=True, log=lambda _: None)
    # The captain's choice for the golden match (2026-12-06): allowed on purpose, and recorded.
    out = prefill(gold, detector=_FixedDetector(), allow_golden=True, log=lambda _: None)
    assert json.loads(out.read_text())["golden"] is True


def _pitch_frame() -> np.ndarray:
    """640 x 360 (proxy size): grey floor, a turf pitch, and a small turf patch outside it."""
    frame = np.full((360, 640, 3), 128, np.uint8)
    frame[150:300, 200:440] = (50, 140, 60)  # turf green in BGR
    frame[300:340, 560:600] = (50, 140, 60)  # too small to count as pitch
    return frame


def test_prefill_drops_boxes_clearly_outside_the_pitch() -> None:
    from saha_ml.detect.prefill import split_outside
    from saha_ml.quality.settings import load_quality_config

    pf = load_detect_config().prefill
    assert pf.drop_outside is not None
    boxes = [
        {"label": "player", "box": [300, 180, 330, 280], "score": 0.9},  # on the pitch
        {"label": "player", "box": [20, 200, 50, 340], "score": 0.9},  # on the floor outside
        {"label": "player", "box": [565, 230, 595, 330], "score": 0.9},  # outside, but on turf
        {"label": "ball", "box": [300, 200, 313, 213], "score": 0.5},  # on the pitch
        {"label": "ball", "box": [300, 20, 313, 33], "score": 0.5},  # in the air above it
        {"label": "ball", "box": [20, 20, 33, 33], "score": 0.5},  # in the corner
    ]
    kept, dropped = split_outside(_pitch_frame(), boxes, pf, load_quality_config())
    assert [b["box"] for b in dropped] == [boxes[1]["box"], boxes[5]["box"]]
    assert [b["box"] for b in kept] == [boxes[i]["box"] for i in (0, 2, 3, 4)]
    assert all(b["outside_px"] > 100 and b["turf"] < 0.2 for b in dropped)
    # No pitch in view (a black frame): nothing can be judged, so nothing is dropped.
    black = np.zeros((360, 640, 3), np.uint8)
    assert split_outside(black, boxes, pf, load_quality_config()) == (boxes, [])


def test_drop_outside_dry_run_plans_without_changing_anything(tmp_path: Path) -> None:
    import cv2

    from saha_ml.detect.prefill import drop_outside

    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "m_f1.png"), _pitch_frame())
    record = {
        "images": {
            "m_f1.png": [
                {"label": "player", "box": [300, 180, 330, 280], "score": 0.9},
                {"label": "player", "box": [20, 200, 50, 340], "score": 0.9},
            ]
        }
    }
    (tmp_path / "prefill.json").write_text(json.dumps(record))
    planned = drop_outside(tmp_path, dry_run=True, log=lambda _: None)
    assert [b["box"] for b in planned["m_f1.png"]] == [[20, 200, 50, 340]]
    assert json.loads((tmp_path / "prefill.json").read_text()) == record
    record["dropped"] = {}
    (tmp_path / "prefill.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="already"):
        drop_outside(tmp_path, dry_run=True, log=lambda _: None)


def _frame(name: str, match: str, boxes: tuple[LabeledBox, ...] = ()) -> LabeledFrame:
    return LabeledFrame(Path(name), match, boxes)


def test_split_frames_sets_aside_a_share_of_each_match() -> None:
    from saha_ml.detect.train import split_frames

    frames = [_frame(f"a_{i}.jpg", "a") for i in range(20)] + [
        _frame(f"b_{i}.jpg", "b") for i in range(10)
    ]
    train, valid = split_frames(frames, 0.15, seed=7)
    assert len(train) + len(valid) == 30 and not {f.image for f in train} & {f.image for f in valid}
    assert Counter(f.match_id for f in valid) == {"a": 3, "b": 2}
    assert split_frames(frames, 0.15, seed=7) == (train, valid)  # same seed, same split
    assert split_frames([_frame("c.jpg", "c")], 0.15, seed=7)[1] == []


def test_yolo_dataset_layout_and_labels(tmp_path: Path) -> None:
    import cv2
    import yaml

    from saha_ml.detect.train import write_yolo_dataset

    image = tmp_path / "m_f1.jpg"
    cv2.imwrite(str(image), np.zeros((100, 200, 3), np.uint8))
    frame = LabeledFrame(
        image,
        "m",
        (
            LabeledBox("goalkeeper", Box(20, 10, 60, 90), False),
            LabeledBox("ball", Box(190, 40, 210, 60), False),  # past the right edge: clipped
            LabeledBox("coach", Box(0, 0, 10, 10), False),  # not a trained class: left out
        ),
    )
    classes = ["player", "goalkeeper", "referee", "ball"]
    data = yaml.safe_load(write_yolo_dataset([frame], [], classes, tmp_path / "ds").read_text())
    assert data["names"] == dict(enumerate(classes)) and data["val"] == "valid/images"
    lines = (tmp_path / "ds" / "train" / "labels" / "m_f1.txt").read_text().splitlines()
    assert lines == [
        "1 0.200000 0.500000 0.200000 0.800000",
        "3 0.975000 0.500000 0.050000 0.200000",
    ]
    assert (tmp_path / "ds" / "train" / "images" / "m_f1.jpg").exists()
    assert (tmp_path / "ds" / "valid" / "images").is_dir()


def test_training_refuses_test_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from saha_ml.detect.train import check_trainable

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path))
    for name, info in (("h", {"holdout_of": "batch"}), ("g", {"golden": True}), ("ok", {})):
        (tmp_path / "datasets" / name).mkdir(parents=True)
        (tmp_path / "datasets" / name / "dataset.json").write_text(json.dumps(info))
    with pytest.raises(RuntimeError, match="held out"):
        check_trainable("h", ["trial"])
    with pytest.raises(RuntimeError, match="golden"):
        check_trainable("g", ["trial"])
    with pytest.raises(RuntimeError, match="scoring"):
        check_trainable("trial", ["other", "trial"])
    check_trainable("ok", ["trial"])


def _trained(models: Path, run: str, folder: str, frames: list[str], epochs: int = 100) -> Path:
    out = models / run / folder
    (out / "w").mkdir(parents=True)
    (out / "w" / "best.pt").write_bytes(b"")
    info = {
        "run": {"backend": "rfdetr", "model": "large", "input": 1280, "epochs": 100},
        "epochs": epochs,
        "limit": None,
        "classes": ["player", "goalkeeper", "referee", "ball"],
        "datasets": {"batch": "cvat.zip"},
        "train_frames": frames,
        "valid_frames": [],
        "weights": "w/best.pt",
    }
    (out / "train.json").write_text(json.dumps(info))
    return out


def test_find_trained_takes_the_newest_finished_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from saha_ml.detect.train import find_trained

    monkeypatch.setenv("SAHA_MODELS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="saha detect train"):
        find_trained("yolo")
    _trained(tmp_path, "yolo", "2026-12-05_v1", [])
    newest = _trained(tmp_path, "yolo", "2026-12-06_v1", [])
    (tmp_path / "yolo" / "2026-12-07_v1").mkdir()  # unfinished: no train.json
    _trained(tmp_path, "yolo", "2026-12-08_timing", [], epochs=2)  # a quick check
    assert find_trained("yolo")[0] == newest
    assert find_trained("yolo/2026-12-05_v1")[0].name == "2026-12-05_v1"
    assert find_trained("yolo/2026-12-08_timing")[0].name == "2026-12-08_timing"


def test_bakeoff_refuses_models_trained_on_scoring_frames(tmp_path: Path) -> None:
    from saha_ml.detect.bakeoff import check_unseen

    frame = LabeledFrame(tmp_path / "images" / "m_f1.jpg", "2026-12-02", ())
    folder = _trained(tmp_path, "yolo", "2026-12-06_v1", ["m_f1.jpg"])
    info = json.loads((folder / "train.json").read_text())
    with pytest.raises(RuntimeError, match="scoring frames"):
        check_unseen("y", (folder, info), ["trial"], [frame])
    with pytest.raises(RuntimeError, match="scoring dataset"):
        check_unseen("y", (folder, info), ["batch"], [])
    check_unseen("y", (folder, {**info, "train_frames": []}), ["trial"], [frame])
