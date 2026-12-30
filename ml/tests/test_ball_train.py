"""Training the multi-frame ball model: scoring, crops and targets, splits, and the refusals."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from saha_ml.ball import train as bt
from saha_ml.ball.config import load_ball_config
from saha_ml.ball.metrics import best_threshold, score

TC = load_ball_config().train
RUN = next(r for r in TC.runs if r.name == "wasb-512")


def test_score_counts_found_wrong_and_missed() -> None:
    pairs = [
        ((100.0, 100.0), (105.0, 100.0, 0.9)),  # found, 5 px off
        ((100.0, 100.0), (200.0, 100.0, 0.9)),  # too far: wrong and missed
        (None, (50.0, 50.0, 0.9)),  # no ball: wrong
        ((10.0, 10.0), None),  # missed
        ((10.0, 10.0), (10.0, 10.0, 0.2)),  # below the threshold: missed
        (None, None),  # nothing, rightly
    ]
    s = score(pairs, threshold=0.5, match_px=12)
    assert (s.found, s.wrong, s.missed, s.labeled, s.frames) == (1, 2, 3, 4, 6)
    assert s.error_px == 5.0 and s.precision == pytest.approx(1 / 3) and s.recall == 0.25
    threshold, best = best_threshold(pairs, match_px=12)
    assert threshold <= 0.2 and best.found == 2  # a low threshold also takes the 0.2 one


def test_crops_map_points_both_ways_and_mirror() -> None:
    for flip in (False, True):
        crop = bt.Crop(400, 200, 960, 540, (512, 288), flip=flip)
        p = (700.0, 450.0)
        assert crop.to_video(*crop.to_out(p)) == pytest.approx(p)
    plain, mirrored = (
        bt.Crop(0, 0, 1920, 1080, (512, 288)),
        bt.Crop(0, 0, 1920, 1080, (512, 288), True),
    )
    assert plain.to_out((0.0, 0.0))[0] + mirrored.to_out((0.0, 0.0))[0] == pytest.approx(511)


def test_ball_crops_keep_the_ball_inside() -> None:
    cfg = TC.model_copy(update={"ball_crop_share": 1.0})
    rng = random.Random(3)
    for _ in range(200):
        ball = (rng.uniform(0, 1919), rng.uniform(0, 1079))
        crop = bt.pick_crop([None, ball, None], RUN, cfg, rng)
        x, y = crop.to_out(ball)
        assert -0.5 <= x <= crop.out[0] - 0.5 and -0.5 <= y <= crop.out[1] - 0.5
        assert (
            crop.x0 >= 0 and crop.y0 >= 0 and crop.x0 + crop.w <= 1920 and crop.y0 + crop.h <= 1080
        )


def _clip(tmp_path: Path, balls: list[tuple[float, float] | None]) -> bt.LabeledClip:
    images = []
    for i, ball in enumerate(balls):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        if ball is not None:
            cv2.circle(frame, (round(ball[0]), round(ball[1])), 8, (255, 255, 255), -1)
        path = tmp_path / f"m_f{i:06d}.png"
        cv2.imwrite(str(path), frame)
        images.append(path)
    return bt.LabeledClip("d", "m_c000000", "m", "open", tuple(images), tuple(balls))


@pytest.mark.parametrize("flip", [False, True])
def test_targets_sit_on_the_ball_in_the_picture(tmp_path: Path, flip: bool) -> None:
    clip = _clip(tmp_path, [(600.0, 400.0), None, (900.0, 300.0)])
    crop = bt.Crop(300, 100, 960, 540, (512, 288), flip=flip)
    x, y = bt.sample(clip, 0, crop, radius=2.5)
    assert x.shape == (9, 288, 512) and y.shape == (3, 288, 512)
    assert y[1].sum() == 0  # ball not visible: an empty target
    for k in (0, 2):
        bright = x[3 * k : 3 * k + 3].mean(axis=0)
        iy, ix = np.argwhere(bright > (bright.max() + bright.min()) / 2).mean(axis=0)
        ty, tx = np.argwhere(y[k] > 0).mean(axis=0)
        assert abs(ix - tx) <= 1 and abs(iy - ty) <= 1  # the disc is where the ball is drawn


def test_whole_clips_per_match_are_set_aside() -> None:
    def clip(match: str, i: int) -> bt.LabeledClip:
        return bt.LabeledClip("d", f"{match}_c{i:06d}", match, "open", (), ())

    clips = [clip("a", i) for i in range(10)] + [clip("b", i) for i in range(3)] + [clip("c", 0)]
    train, valid = bt.split_clips(clips, 0.2, seed=1)
    assert sorted(c.match_id for c in valid) == ["a", "a", "b"]
    assert len(train) == 11 and not {c.id for c in train} & {c.id for c in valid}
    assert bt.split_clips(clips, 0.0, seed=1)[1] == []


def test_validation_windows_cover_every_frame_once() -> None:
    assert bt.windows_of(90) == list(range(0, 88, 3))
    assert bt.windows_of(10) == [0, 3, 6, 7]


def test_loss_prefers_the_right_heatmap() -> None:
    torch = pytest.importorskip("torch")
    target = torch.zeros(1, 3, 8, 8)
    target[0, 1, 4, 4] = 1
    right = target * 0.9 + 0.05
    wrong = 1 - right
    assert bt.wbce(right, target) < bt.wbce(wrong, target)


def test_held_out_datasets_are_refused(tmp_path: Path) -> None:
    (tmp_path / "dataset.json").write_text(
        json.dumps({"kind": "ball-clips", "holdout_of": "x", "clips": []})
    )
    with pytest.raises(RuntimeError, match="never trained on"):
        bt.check_trainable(tmp_path)


def test_eval_scores_each_kind_of_clip() -> None:
    from saha_ml.ball.evaluate import frame_of, summarize

    def clip(i: int, kind: str, balls: list[tuple[float, float] | None]) -> bt.LabeledClip:
        images = tuple(Path(f"m_f{i * 100 + k:06d}.jpg") for k in range(len(balls)))
        return bt.LabeledClip(f"d{i}", f"m_c{i:06d}", "m", kind, images, tuple(balls))

    clips = [clip(0, "fast", [(10.0, 10.0), (20.0, 10.0)]), clip(1, "open", [None, (5.0, 5.0)])]
    assert frame_of(clips[1].images[1]) == 101
    preds = {
        clips[0].id: [(10.0, 11.0, 0.9), None],
        clips[1].id: [(50.0, 50.0, 0.9), (5.0, 5.0, 0.3)],
    }
    r = summarize(clips, preds, threshold=0.5, match_px=12)
    assert r["all"]["found"] == 1 and r["all"]["wrong"] == 1 and r["all"]["missed"] == 2
    assert r["per_kind"]["fast"]["recall"] == 0.5 and r["per_kind"]["open"]["recall"] == 0.0
    # and per held-out dataset, so each stays comparable on its own
    assert (
        r["per_dataset"]["d0"]["all"]["found"] == 1 and r["per_dataset"]["d1"]["all"]["wrong"] == 1
    )
    assert list(r["per_dataset"]["d1"]["per_kind"]) == ["open"]
    assert "per_dataset" not in summarize(clips[:1], preds, threshold=0.5, match_px=12)


def test_predictions_come_back_in_video_coordinates(tmp_path: Path) -> None:
    """A stand-in model whose heatmap is each frame's brightness finds the drawn ball where it
    was labeled: the frame reading, shrinking and the mapping back to video pixels agree."""
    torch = pytest.importorskip("torch")
    from saha_ml.detect.wasb import MEAN, STD

    balls = [(300.0 + 40 * i, 200.0 + 25 * i) if i % 4 else None for i in range(10)]
    clip = _clip(tmp_path, balls)

    def bright(x: torch.Tensor) -> dict[int, torch.Tensor]:
        b, _, h, w = x.shape
        rgb = x.view(b, 3, 3, h, w) * torch.tensor(STD).view(1, 1, 3, 1, 1) + torch.tensor(
            MEAN
        ).view(1, 1, 3, 1, 1)
        return {0: (rgb.mean(dim=2) - 0.5) * 20}  # logits: high on the white ball

    class Bright:
        def eval(self) -> Bright:
            return self

        def __call__(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
            return bright(x)

    preds = bt.predict_clip(Bright(), clip, RUN, "cpu", batch=2)
    for label, pred in zip(balls, preds, strict=True):
        if label is None:
            assert pred is None
        else:
            assert pred is not None and math.hypot(pred[0] - label[0], pred[1] - label[1]) < 3


# Resuming a stopped run: a tiny stand-in network on synthetic clips, on the CPU.


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    torch = pytest.importorskip("torch")
    models = tmp_path / "models"
    monkeypatch.setenv("SAHA_MODELS_DIR", str(models))
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    run = bt.TrainRun(
        name="tiny", init="scratch", input=128, crop=(64, 40), epochs=4, batch=2, lr=0.01,
        lr_steps=[2, 3],
    )  # fmt: skip
    cfg = load_ball_config()
    small = cfg.model_copy(
        update={
            "train": TC.model_copy(
                update={"runs": [run], "workers": 0, "val_share": 0.5, "device": "cpu"}
            )
        }
    )
    clips = []
    for c in range(2):
        folder = tmp_path / f"clip{c}"
        folder.mkdir()
        images, balls = [], []
        for i in range(6):
            ball = (400.0 + 90 * i + 200 * c, 300.0 + 40 * i)
            frame = np.zeros((1080, 1920, 3), np.uint8)
            cv2.circle(frame, (round(ball[0]), round(ball[1])), 10, (255, 255, 255), -1)
            images.append(folder / f"m_f{100 * c + i:06d}.png")
            cv2.imwrite(str(images[-1]), frame)
            balls.append(ball)
        clips.append(bt.LabeledClip("d", f"m_c{c:06d}", "m", "open", tuple(images), tuple(balls)))

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(9, 3, 3, padding=1)

        def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
            return {0: self.conv(x)}

    def network(cfg: object, weights: Path | None) -> torch.nn.Module:
        net = Tiny()
        if weights is not None:
            net.load_state_dict(torch.load(weights, weights_only=True)["model_state_dict"])
        return net

    monkeypatch.setattr(bt, "load_ball_config", lambda: small)
    monkeypatch.setattr(bt, "check_trainable", lambda dataset: {})
    monkeypatch.setattr(bt, "load_labeled_clips", lambda dataset, forbidden_matches=(): clips)
    monkeypatch.setattr(bt, "latest_clips_export", lambda dataset: Path("export.zip"))
    monkeypatch.setattr(bt, "build_network", network)
    return models / "tiny"


def _cut_off_at(monkeypatch: pytest.MonkeyPatch, epoch: int) -> None:
    """The run is cut off while scoring `epoch`, as when Colab disconnects."""
    real, calls = bt.validate, []

    def validate(*args: object) -> dict[str, object]:
        calls.append(1)
        if len(calls) == epoch:
            raise KeyboardInterrupt
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(bt, "validate", validate)


def _scores(out: Path) -> list[tuple[object, ...]]:
    info = json.loads((out / bt.TRAIN_INFO).read_text())
    return [(r["epoch"], r.get("loss"), r.get("valid")) for r in info["history"]]


def test_a_stopped_run_goes_on_from_its_last_epoch_as_if_never_stopped(
    tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = bt.train("tiny", tag="whole", log=lambda _: None)
    with monkeypatch.context() as m:
        _cut_off_at(m, 3)
        with pytest.raises(KeyboardInterrupt):
            bt.train("tiny", tag="cut", log=lambda _: None)
    cut = next(tiny.glob("*_cut"))
    assert not (cut / bt.TRAIN_INFO).exists() and (cut / bt.CHECKPOINT).exists()

    assert bt.train("tiny", resume=f"tiny/{cut.name}", log=lambda _: None) == cut
    assert _scores(cut) == _scores(whole)  # the same optimizer, schedule and samples
    info = json.loads((cut / bt.TRAIN_INFO).read_text())
    assert info["resumed_at"] == [3] and "resumed_from" not in info
    with pytest.raises(RuntimeError, match="finished"):
        bt.train("tiny", resume=f"tiny/{cut.name}", log=lambda _: None)


def test_a_run_with_only_best_pt_goes_on_from_it_in_a_new_folder(
    tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as m:
        _cut_off_at(m, 4)
        with pytest.raises(KeyboardInterrupt):
            bt.train("tiny", tag="old", log=lambda _: None)
    old = next(tiny.glob("*_old"))
    (old / bt.CHECKPOINT).unlink()  # as runs saved before last.pt existed
    import torch

    kept = torch.load(old / bt.WEIGHTS, weights_only=True)["epoch"]
    with pytest.raises(RuntimeError, match="go on after it"):
        bt.train("tiny", tag="new", resume=f"tiny/{old.name}", from_epoch=kept, log=print)

    new = bt.train("tiny", tag="new", resume=f"tiny/{old.name}", from_epoch=4, log=print)
    info = json.loads((new / bt.TRAIN_INFO).read_text())
    assert info["resumed_from"]["epoch"] == kept and info["resumed_from"]["first_epoch"] == 4
    assert info["resumed_from"]["optimizer"] == "fresh"
    assert [r["epoch"] for r in info["history"]] == [kept, 4]
    assert info["history"][0]["loaded"] == f"tiny/{old.name}/{bt.WEIGHTS}"
    assert info["best_epoch"] in (kept, 4) and (new / bt.WEIGHTS).exists()
    assert (old / bt.WEIGHTS).exists() and not (old / bt.TRAIN_INFO).exists()  # left as it was


def test_resuming_refuses_what_it_cannot_continue(tiny: Path) -> None:
    with pytest.raises(RuntimeError, match="goes with --resume"):
        bt.train("tiny", from_epoch=3, log=lambda _: None)
    with pytest.raises(FileNotFoundError):
        bt.train("tiny", resume="tiny/2026-01-01_nothing", log=lambda _: None)


def test_going_on_from_a_finished_run_keeps_its_validation_clips() -> None:
    def clip(match: str, i: int) -> bt.LabeledClip:
        return bt.LabeledClip("d", f"{match}_c{i:06d}", match, "open", (), ())

    old = [clip("a", i) for i in range(6)]
    new = [clip("a", 10 + i) for i in range(4)] + [clip("b", i) for i in range(3)]
    src = {"train_clips": [c.id for c in old[:4]], "valid_clips": [c.id for c in old[4:]]}
    train, valid = bt.split_from(old + new, src, 0.2, seed=1)
    assert {c.id for c in old[4:]} <= {c.id for c in valid}  # it never learned from them
    assert {c.id for c in old[:4]} <= {c.id for c in train}
    assert sorted(c.match_id for c in valid if c in new) == ["a", "b"]  # new clips split alone
    assert len(train) + len(valid) == 13 and not {c.id for c in train} & {c.id for c in valid}


def test_clips_whose_cvat_job_was_never_saved_are_left_out(tmp_path: Path) -> None:
    from saha_ml.ball.clips import DATASET_KIND

    ds = tmp_path / "air"
    (ds / "labels").mkdir(parents=True)
    clips = [{"id": f"m_c{s:06d}", "match_id": "m", "start": s, "end": s + 3} for s in (10, 50)]
    (ds / "dataset.json").write_text(json.dumps({"kind": DATASET_KIND, "clips": clips}))
    names = [f"m_f{f:06d}.jpg" for s in (10, 50) for f in range(s, s + 3)]
    (ds / "labels" / "frames.json").write_text(json.dumps(names))
    export = ds / "labels" / "cvat-video-1.1_2026-12-29T000000Z.zip"
    export.write_bytes(b"")
    assert bt.unchecked_clips(ds) == set()  # pulled before job states were kept
    jobs = [{"id": 1, "state": "new"}, {"id": 2, "state": "in progress"}]
    export.with_suffix(".jobs.json").write_text(json.dumps({"jobs": jobs}))
    with pytest.raises(RuntimeError, match="pull it again"):
        bt.unchecked_clips(ds)
    jobs[0]["frames"], jobs[1]["frames"] = [0, 2], [3, 5]
    export.with_suffix(".jobs.json").write_text(json.dumps({"jobs": jobs}))
    assert bt.unchecked_clips(ds) == {"m_c000010"}


def test_a_finished_run_goes_on_with_more_data_in_a_new_folder(tiny: Path) -> None:
    one = ["d"]  # the fixture gives the same clips for every dataset
    old = bt.train("tiny", tag="old", epochs=2, datasets=one, log=lambda _: None)
    with pytest.raises(RuntimeError, match="needs --from-epoch"):
        bt.train("tiny", tag="more", start_from=f"tiny/{old.name}", log=lambda _: None)
    with pytest.raises(RuntimeError, match="not both"):
        bt.train("tiny", start_from=f"tiny/{old.name}", resume="x", from_epoch=3)
    more = bt.train(
        "tiny", tag="more", start_from=f"tiny/{old.name}", from_epoch=3, datasets=one, log=print
    )
    info = json.loads((more / bt.TRAIN_INFO).read_text())
    before = json.loads((old / bt.TRAIN_INFO).read_text())
    assert info["valid_clips"] == before["valid_clips"]
    assert info["resumed_from"]["finished_run"] and info["resumed_from"]["first_epoch"] == 3
    assert [r["epoch"] for r in info["history"]] == [before["best_epoch"], 3, 4]


def test_a_runs_last_epoch_is_taken_as_a_model_of_its_own(tiny: Path) -> None:
    import torch

    from saha_ml.ball.evaluate import find_model

    run = bt.train("tiny", tag="t", epochs=2, datasets=["d"], log=lambda _: None)
    out = bt.take_last_epoch(f"tiny/{run.name}")
    assert out.name == run.name + bt.LAST_SUFFIX
    folder, info = find_model(f"tiny/{out.name}")
    before = json.loads((run / bt.TRAIN_INFO).read_text())
    last = before["history"][-1]
    assert folder == out and info["best_epoch"] == 2
    assert info["threshold"] == last["valid"]["threshold"] and info["valid"] == last["valid"]
    assert info["valid_clips"] == before["valid_clips"]
    assert info["taken_from"]["weights"] == f"tiny/{run.name}/{bt.CHECKPOINT}"
    weights = torch.load(out / bt.WEIGHTS, weights_only=True)["model_state_dict"]
    want = torch.load(run / bt.CHECKPOINT, weights_only=True)["model_state_dict"]
    assert all(torch.equal(weights[k], want[k]) for k in want)
    with pytest.raises(FileExistsError):
        bt.take_last_epoch(f"tiny/{run.name}")
