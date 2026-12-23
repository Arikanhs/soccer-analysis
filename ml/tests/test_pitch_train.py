"""The pitch keypoint model's training: views, targets and reading the output, mirroring, labels,
splits, the refusals, and a tiny run end to end (on the CPU)."""

from __future__ import annotations

import csv
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from saha_ml.pitch import model as pm
from saha_ml.pitch import train as pt
from saha_ml.pitch.config import load_keypoints_config
from saha_ml.pitch.labels import KeypointLabel, parse_images_xml

TC = load_keypoints_config().train
NAMES = pt.keypoint_names()


def test_config_runs_are_valid_and_train_on_no_golden_dataset() -> None:
    assert TC.runs and all(not d.endswith("golden") for d in TC.datasets)
    for run in TC.runs:
        assert run.crop[0] <= run.size[0] and run.crop[1] <= run.size[1]


def test_mirroring_swaps_left_and_right_only() -> None:
    m = pm.mirror_map(NAMES)
    assert m["box_l_front_near"] == "box_r_front_near" and m["post_r_far"] == "post_l_far"
    assert m["fwline_l_far"] == "fwline_r_far" and m["center_spot"] == "center_spot"
    assert all(m[m[n]] == n for n in NAMES)
    with pytest.raises(ValueError, match="mirror"):
        pm.mirror_map(["box_l_goal_near"])


@pytest.mark.parametrize("seed", range(6))
def test_views_map_points_both_ways(seed: int) -> None:
    rng = random.Random(seed)
    view = pm.random_view(rng, 1280, (768, 432), 0.6, 3.0, 0.5, around=(900.0, 700.0))
    for p in [(900.0, 700.0), (10.0, 20.0), (1900.0, 1070.0)]:
        assert view.to_video(*view.to_input(p)) == pytest.approx(p, abs=1e-6)
    x, y = view.to_input((900.0, 700.0))  # the point asked for is in the crop
    assert 0 <= x <= 768 and 0 <= y <= 432
    full = pm.full_view((1280, 720))
    assert full.to_input((1920.0, 1080.0)) == pytest.approx((1280.0, 720.0))


@pytest.mark.parametrize("flip", [False, True])
def test_a_dot_in_the_frame_lands_where_its_point_maps(flip: bool) -> None:
    """The warped picture and the mapped point agree, mirrored or not (half-pixel conventions)."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    p = (1203.0, 655.0)
    cv2.circle(frame, (1203, 655), 6, (255, 255, 255), -1)  # centred on pixel (1203, 655)
    p = (p[0] + 0.5, p[1] + 0.5)  # that pixel's centre, in continuous coordinates
    for seed in range(4):
        view = pm.random_view(random.Random(seed), 1280, (768, 432), 0.6, 3.0, float(flip), p)
        assert view.flip == flip
        img = view.warp(frame)[..., 0].astype(float)
        ys, xs = np.nonzero(img > 128)
        cx, cy = xs.mean() + 0.5, ys.mean() + 0.5  # pixel centres, continuous
        assert (cx, cy) == pytest.approx(view.to_input(p), abs=0.6)


def test_targets_are_read_back_to_the_same_points() -> None:
    size = (768, 432)
    points = {0: (100.3, 50.9), 3: (400.0, 300.25), 7: (767.0, 431.0)}
    t = pm.make_target(points, 23, size, sigma=2.0)
    assert t.heat.shape == (23, 108, 192) and t.mask.sum() == 3
    assert t.heat[0].max() == 1.0 and t.heat[1].max() == 0.0
    # The network's ideal output: high logits at the labeled cells, the target offsets there.
    logits = np.where(t.heat == 1, 6.0, -6.0).astype(np.float32)
    offsets = np.zeros((46, 108, 192), np.float32)
    for k in points:
        iy, ix = divmod(int(t.cell[k]), 192)
        offsets[k, iy, ix], offsets[23 + k, iy, ix] = t.offset[k]
    out = pm.read_output(logits, offsets)
    for k, p in points.items():
        assert out[k][:2] == pytest.approx(p, abs=1e-4) and out[k][2] > 0.99
    assert out[1][2] < 0.01


def test_points_outside_the_view_are_left_out() -> None:
    t = pm.make_target({0: (-10.0, 5.0), 1: (5.0, 900.0), 2: (5.0, 5.0)}, 3, (64, 64), 2.0)
    assert t.mask.tolist() == [0.0, 0.0, 1.0]


def test_loss_prefers_the_right_heatmap_and_offsets() -> None:
    torch = pytest.importorskip("torch")
    t = pm.make_target({0: (30.0, 22.0)}, 2, (64, 64), 2.0)
    heat, off = torch.from_numpy(t.heat)[None], torch.from_numpy(t.offset)[None]
    cell, mask = torch.from_numpy(t.cell)[None], torch.from_numpy(t.mask)[None]
    right = torch.where(heat == 1, 8.0, -8.0)
    wrong = torch.roll(right, shifts=5, dims=3)
    offsets = torch.zeros(1, 4, 16, 16)
    lr, _ = pm.loss_fn(right, offsets, heat, off, cell, mask)
    lw, _ = pm.loss_fn(wrong, offsets, heat, off, cell, mask)
    assert lr < lw
    iy, ix = divmod(int(t.cell[0]), 16)
    good = offsets.clone()
    good[0, 0, iy, ix], good[0, 2, iy, ix] = float(t.offset[0, 0]), float(t.offset[0, 1])
    assert pm.loss_fn(right, good, heat, off, cell, mask)[1] < 1e-6


XML = b"""<annotations>
<image id="0" name="images/m1_f000010.jpg" width="1920" height="1080">
  <points label="center_spot" source="manual" occluded="0" points="960.5,600.25" z_order="0"/>
  <points label="post_l_far" source="auto" occluded="1" points="100,500" z_order="0"/>
</image>
<image id="1" name="images/m1_f000020.jpg" width="1920" height="1080"></image>
</annotations>"""


def test_labels_are_read_with_their_occlusion() -> None:
    labels = parse_images_xml(XML, NAMES)
    assert labels["m1_f000010.jpg"]["center_spot"] == KeypointLabel(960.5, 600.25, False)
    assert labels["m1_f000010.jpg"]["post_l_far"].occluded and labels["m1_f000020.jpg"] == {}
    with pytest.raises(ValueError, match="not a keypoint"):
        parse_images_xml(XML.replace(b"center_spot", b"circle_left"), NAMES)
    twice = XML.replace(b'label="post_l_far"', b'label="center_spot"')
    with pytest.raises(ValueError, match="twice"):
        parse_images_xml(twice, NAMES)


def _frame(match: str, i: int) -> pt.LabeledFrame:
    return pt.LabeledFrame("d", match, Path(f"{match}_f{i:06d}.jpg"), {})


def test_frames_are_set_aside_per_match() -> None:
    frames = [_frame("a", i) for i in range(20)] + [_frame("b", i) for i in range(6)]
    frames.append(_frame("c", 0))
    train, valid = pt.split_frames(frames, 0.15, seed=7)
    assert sorted(f.match_id for f in valid) == ["a", "a", "a", "b"]  # c has one frame: kept
    assert len(train) + len(valid) == len(frames)
    assert pt.split_frames(frames, 0.15, seed=7) == (train, valid)


def _dataset(root: Path, name: str, info: dict[str, object], match: str = "m1") -> Path:
    d = root / "datasets" / name
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    rows = []
    for i in range(6):
        frame = np.full((1080, 1920, 3), (40, 120, 40), np.uint8)
        spot = (500 + 150 * i, 400 + 60 * i)
        cv2.circle(frame, spot, 8, (255, 255, 255), -1)
        image = f"{match}_f{i:06d}.jpg"
        cv2.imwrite(str(d / "images" / image), frame)
        rows.append((image, spot))
    (d / "dataset.json").write_text(json.dumps({"name": name, "kind": "pitch-keypoints", **info}))
    with (d / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "match_id", "frame"])
        w.writerows([f"images/{img}", match, i] for i, (img, _) in enumerate(rows))
    xml = (
        "<annotations>"
        + "".join(
            f'<image id="{i}" name="{img}" width="1920" height="1080"><points label="center_spot" '
            f'occluded="0" points="{x + 0.5},{y + 0.5}"/></image>'
            for i, (img, (x, y)) in enumerate(rows)
        )
        + "</annotations>"
    )
    with zipfile.ZipFile(d / "labels" / "cvat-images-1.1_2026-12-21T000000Z.zip", "w") as z:
        z.writestr("annotations.xml", xml)
    return d


def test_golden_held_out_and_other_datasets_are_refused(tmp_path: Path) -> None:
    ok = _dataset(tmp_path, "ok", {"golden": False})
    assert pt.check_trainable(ok)["name"] == "ok"
    with pytest.raises(RuntimeError, match="golden"):
        pt.check_trainable(_dataset(tmp_path, "g", {"golden": True}))
    with pytest.raises(RuntimeError, match="held out"):
        pt.check_trainable(_dataset(tmp_path, "h", {"holdout_of": "ok"}))
    with pytest.raises(RuntimeError, match="not a pitch"):
        pt.check_trainable(_dataset(tmp_path, "b", {"kind": "ball-clips"}))
    with pytest.raises(RuntimeError, match="golden or test match"):
        pt.load_frames(ok, NAMES, forbidden_matches=["m1"])
    assert len(pt.load_frames(ok, NAMES)) == 6


def test_a_tiny_run_trains_records_and_goes_on_after_a_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from saha_ml import progress

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAHA_MODELS_DIR", str(tmp_path / "models"))
    _dataset(tmp_path / "data", "tiny-a", {"golden": False}, match="m1")
    _dataset(tmp_path / "data", "tiny-b", {"golden": False}, match="m2")
    run = TC.runs[0].model_copy(
        update={"name": "tiny", "backbone": "resnet18", "pretrained": False, "input": 256,
                "crop": (128, 96), "channels": 16, "epochs": 3, "batch": 2, "amp": False}
    )  # fmt: skip
    cfg = load_keypoints_config()
    small = cfg.model_copy(
        update={
            "train": TC.model_copy(
                update={"runs": [run], "workers": 0, "device": "cpu", "val_share": 0.3,
                        "datasets": ["tiny-a", "tiny-b"]}
            )
        }
    )  # fmt: skip
    monkeypatch.setattr(pt, "load_keypoints_config", lambda: small)
    monkeypatch.setattr("saha_ml.ingest.sampler.untrainable_matches", lambda: [])

    real, calls = pt.validate, []

    def cut_at_epoch_2(*args: object) -> dict[str, object]:
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)  # type: ignore[arg-type]

    with monkeypatch.context() as m:
        m.setattr(pt, "validate", cut_at_epoch_2)
        with pytest.raises(KeyboardInterrupt):
            pt.train("tiny", tag="t", log=lambda _: None)
    out = next((tmp_path / "models" / "tiny").glob("*_t"))
    assert (out / pt.CHECKPOINT).exists() and not (out / pt.TRAIN_INFO).exists()
    assert pt.train("tiny", resume=f"tiny/{out.name}", log=lambda _: None) == out

    info = json.loads((out / pt.TRAIN_INFO).read_text())
    assert info["task"] == pt.TASK and info["resumed_at"] == [2]
    assert [r["epoch"] for r in info["history"]] == [1, 2, 3]
    assert len(info["valid_frames"]) == 4 and len(info["train_frames"]) == 8
    assert info["valid"]["frames"] == 4 and info["valid"]["labeled"] == 4
    assert set(info["valid"]["recall_per_keypoint"]) == set(NAMES)
    (entry,) = progress.from_training(out / pt.TRAIN_INFO)
    assert entry["area"] == "pitch" and entry["kind"] == "validation"
    assert entry["labeled"] == {"keypoints": 4, "frames": 4}
    with pytest.raises(RuntimeError, match="finished"):
        pt.train("tiny", resume=f"tiny/{out.name}", log=lambda _: None)
