"""`saha pitch eval`: scoring keypoints against golden labels, the refusals, and a tiny trained
model end to end (on the CPU), into the accuracy history."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from saha_ml.ingest.sampler import GoldenConfig, GoldenEval
from saha_ml.pitch import evaluate as pe
from saha_ml.pitch import train as pt
from saha_ml.pitch.labels import KeypointLabel

from .test_pitch_train import NAMES, TC, _dataset

K = len(NAMES)
SPOT, POST = NAMES.index("center_spot"), NAMES.index("post_l_near")


def _frame(i: int, labels: dict[str, KeypointLabel]) -> pt.LabeledFrame:
    return pt.LabeledFrame("gold", "g1", Path(f"g1_f{i:06d}.jpg"), labels)


def _nothing() -> list[tuple[float, float, float]]:
    return [(0.0, 0.0, 0.01)] * K  # every keypoint below any threshold


def test_keypoints_are_found_wrong_or_missed() -> None:
    frames = [
        _frame(0, {"center_spot": KeypointLabel(100, 100, False)}),
        _frame(1, {"center_spot": KeypointLabel(500, 500, True)}),
        _frame(2, {"center_spot": KeypointLabel(800, 800, False)}),
    ]
    preds = [_nothing(), _nothing(), _nothing()]
    preds[0][SPOT] = (103.0, 104.0, 0.9)  # 5 px away: found
    preds[1][SPOT] = (560.0, 500.0, 0.9)  # 60 px away: wrong and missed
    preds[2][SPOT] = (800.0, 800.0, 0.1)  # below the threshold: missed
    preds[2][POST] = (10.0, 10.0, 0.8)  # nothing labeled there: wrong
    s = pe.score_keypoints(frames, preds, NAMES, threshold=0.3, match_px=20)
    assert (s["labeled"], s["found"], s["wrong"], s["missed"]) == (3, 1, 2, 2)
    assert s["error_px"] == 5.0 and s["error_px_median"] == 5.0
    assert s["visible"] == {"labeled": 2, "recall": 0.5}
    assert s["occluded"] == {"labeled": 1, "recall": 0.0}
    assert s["frames_with_found"] == {"2": 0, "4": 0} and s["frames_with_wrong"] == 2
    spot = next(k for k in s["per_keypoint"] if k["name"] == "center_spot")
    assert (spot["labeled"], spot["found"], spot["wrong"], spot["recall"]) == (3, 1, 1, 0.3333)
    post = next(k for k in s["per_keypoint"] if k["name"] == "post_l_near")
    assert (post["labeled"], post["wrong"], post["recall"]) == (0, 1, None)
    assert [f["found"] for f in s["per_frame"]] == [1, 0, 0]


@pytest.fixture
def tiny_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A 2-epoch model on two small training datasets, and a golden match g1 with its labels."""
    pytest.importorskip("torch")
    from saha_ml.pitch.config import load_keypoints_config

    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAHA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SAHA_PROGRESS_DIR", str(tmp_path / "docs"))
    _dataset(tmp_path / "data", "tiny-a", {"golden": False}, match="m1")
    _dataset(tmp_path / "data", "tiny-b", {"golden": False}, match="m2")
    _dataset(tmp_path / "data", "gold", {"golden": True}, match="g1")
    golden = GoldenConfig(
        matches=["g1"],
        label_every_s=10,
        eval=GoldenEval(boxes={}, baselines=[], pitch={"g1": "gold"}),
    )
    monkeypatch.setattr("saha_ml.ingest.sampler.load_golden_config", lambda: golden)
    run = TC.runs[0].model_copy(
        update={"name": "tiny", "backbone": "resnet18", "pretrained": False, "input": 256,
                "crop": (128, 96), "channels": 16, "epochs": 2, "batch": 2, "amp": False}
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
    return pt.train("tiny", tag="t", log=lambda _: None)


def _jobs(tmp_path: Path, state: str) -> None:
    export = next((tmp_path / "data" / "datasets" / "gold" / "labels").glob("*.zip"))
    jobs = [{"id": 1, "stage": "annotation", "state": state, "updated": "x"}]
    export.with_suffix(".jobs.json").write_text(json.dumps({"task": 1, "jobs": jobs}))


def test_a_tiny_model_is_scored_on_golden_labels_into_the_history(
    tiny_model: Path, tmp_path: Path
) -> None:
    from saha_ml import progress

    ref = f"tiny/{tiny_model.name}"
    _jobs(tmp_path, "in progress")
    with pytest.raises(RuntimeError, match="before the review was finished"):
        pe.run_pitch_eval(ref, device="cpu", log=lambda _: None, record=False)
    (dry,) = pe.run_pitch_eval(
        ref,
        device="cpu",
        log=lambda _: None,
        out_root=tmp_path / "dry",
        record=False,
        require_finished=False,
    )
    assert progress.from_pitch_eval(dry / "results.json") == []  # not reviewed: not recorded

    _jobs(tmp_path, "completed")
    (out,) = pe.run_pitch_eval(ref, device="cpu", log=lambda _: None)
    r = json.loads((out / "results.json").read_text())
    info = json.loads((tiny_model / pt.TRAIN_INFO).read_text())
    assert r["threshold"] == info["threshold"] and r["model"] == ref
    assert r["frames"] == 6 and r["score"]["labeled"] == 6
    assert len(list((out / "overlays").glob("*.jpg"))) == 6
    assert "Pitch keypoints on golden match g1" in (out / "report.md").read_text()
    (e,) = progress.from_pitch_eval(out / "results.json")
    assert e["area"] == "golden" and e["kind"] == "test"
    assert e["benchmark"] == "g1 (gold): pitch keypoints"
    assert e["labeled"] == {"keypoints": 6, "frames": 6}
    log = (tmp_path / "docs" / "metrics.jsonl").read_text()
    assert "g1 (gold): pitch keypoints" in log


def test_a_model_that_saw_golden_frames_is_refused(tiny_model: Path, tmp_path: Path) -> None:
    path = tiny_model / pt.TRAIN_INFO
    info = json.loads(path.read_text())
    info["train_frames"].append("gold/g1_f000000.jpg")
    path.write_text(json.dumps(info))
    _jobs(tmp_path, "completed")
    with pytest.raises(RuntimeError, match="golden or test frames"):
        pe.run_pitch_eval(f"tiny/{tiny_model.name}", device="cpu", log=lambda _: None)
