"""Ball clips: picking the moments and the clips, the held-out split, the pre-filled CVAT
tracks, reading the labels back, and a whole sample-and-prefill run on a synthetic match."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saha_ml.ball import clips, evaluate
from saha_ml.ball.clips import (
    Clip,
    air_moments,
    crowded_moments,
    fast_moments,
    near_moments,
    pick_clips,
    split_holdout,
)
from saha_ml.ball.labels import BallPoint, one_ball, parse_video_xml
from saha_ml.detect.base import Box, Detection
from saha_ml.ingest.pipeline import ingest
from saha_ml.labeling.cvat import ball_tracks

from .test_ingest import data_root, fake_downloader, make_clip, needs_ffmpeg  # noqa: F401

CFG = clips.load_ball_config().clips  # 3 s clips, fast gaps 0.5-2 s and 400 px, 3 feet in 200 px


def test_fast_moments_are_long_jumps_across_a_gap() -> None:
    known = [(0, 100, 100), (30, 700, 100), (40, 720, 100), (70, 760, 100), (71, 100, 100)]
    # 0->30: 29 frames lost, 600 px: fast. 40->70: lost long enough but only 40 px. 70->71: no gap.
    assert fast_moments(known, 30.0, CFG) == [15]


def test_air_moments_are_balls_seen_in_the_air_then_lost() -> None:
    # 30 fps, 3 s clips: air_min_s 0.1 (3 frames), air_lost_s 0.3 (9 frames), half clip 45
    n = 600
    seen = np.r_[0:120, 140:200, 250:300, 300:400, 500:600]
    in_air = np.r_[100:120, 198:200, 300:320, 480:500]
    # 100-119: high, then lost for 20 frames (120-139): a moment at its end, frame 119.
    # 198-199: too short, though lost after it. 300-319: seen all the way after it (and
    # before): none.
    # 480-499: in the air, lost before it (frames 435-479 unseen, 45 of 45): its start, 480.
    assert air_moments(in_air, seen, n, 30.0, CFG) == [119, 480]
    assert air_moments(np.array([], int), seen, n, 30.0, CFG) == []


def test_crowded_moments_need_enough_feet_near_the_ball() -> None:
    feet = {
        1: np.array([[100, 100], [150, 120], [90, 260], [900, 100]], dtype=float),
        2: np.array([[100, 100], [150, 120], [900, 100]], dtype=float),
    }
    assert crowded_moments([(1, 100, 110), (2, 100, 110), (3, 0, 0)], feet, CFG) == [1]


def _pick(counts: dict[str, int], taken: dict[str, list[float]] | None = None) -> list[Clip]:
    found = {
        "a": {"fast": [300, 310, 900], "crowded": [1500], "open": list(range(0, 3000, 30))},
        "b": {"fast": [600], "crowded": [], "open": list(range(0, 3000, 30))},
    }
    return pick_clips(
        found,
        counts,
        fps={"a": 30.0, "b": 30.0},
        good={"a": [(0, 3000)], "b": [(0, 2000)]},
        taken=taken or {},
        cfg=CFG,
    )


def test_near_moments_are_balls_low_in_the_picture() -> None:
    low = CFG.near_min_y
    seen = [(1, 500.0, low - 1), (2, 500.0, low), (3, 900.0, 1000.0)]
    assert near_moments(seen, CFG) == [2, 3]


def test_clips_are_apart_inside_good_footage_and_from_every_match() -> None:
    picked = _pick({"fast": 3, "open": 4})
    assert [c.kind for c in picked].count("fast") == 3
    assert {c.match_id for c in picked if c.kind == "fast"} == {"a", "b"}
    assert {c.match_id for c in picked if c.kind == "open"} == {"a", "b"}
    for c in picked:
        assert c.end - c.start == 90
        assert c.start >= 0 and c.end <= (3000 if c.match_id == "a" else 2000)
    for i, c in enumerate(picked):
        for d in picked[i + 1 :]:
            if c.match_id == d.match_id:
                assert c.start - d.end >= 180 or d.start - c.end >= 180  # 6 s apart
    with pytest.raises(RuntimeError, match="only 1 crowded"):
        _pick({"crowded": 2})


def test_clips_keep_away_from_frames_already_in_a_dataset() -> None:
    picked = _pick(
        {"fast": 2}, taken={"a": [10.0], "b": [40.0]}
    )  # a: 300/310 are at 10 s, too near
    assert sorted((c.match_id, c.start) for c in picked) == [("a", 855), ("b", 555)]


def test_holdout_takes_the_kinds_in_turn() -> None:
    cs = [
        Clip("a", i * 1000, i * 1000 + 90, k)
        for i, k in enumerate(["fast", "fast", "crowded", "open", "open"])
    ]
    kept, held = split_holdout(cs, 3, seed=1)
    assert sorted(c.kind for c in held) == ["crowded", "fast", "open"] and len(kept) == 2


def test_prefilled_ball_tracks_follow_the_path_and_stop_at_the_clip() -> None:
    names = [f"m_f{i:06d}.jpg" for i in range(8)]
    states = ["filled", "seen", "filled", "seen", "none", "none", "seen", "filled"]
    record = {
        "images": {
            n: ({"state": s, "x": 10.0 * i, "y": 5.0} if s != "none" else {"state": s})
            for i, (n, s) in enumerate(zip(names, states, strict=True))
        }
    }
    frames = {n: i for i, n in enumerate([*names, "next_f000000.jpg"])}
    (track,) = ball_tracks(record, frames, [names], label_id=7)
    got = [(s["frame"], s["outside"], s["points"][0]) for s in track["shapes"]]
    # first frame (filled, at the edge) and seen frames are keyframes; gaps start `outside`;
    # the last frame is a keyframe too, and the track is closed on the next clip's first frame
    assert got == [
        (0, False, 0.0),
        (1, False, 10.0),
        (3, False, 30.0),
        (4, True, 30.0),
        (6, False, 60.0),
        (7, False, 70.0),
        (8, True, 70.0),
    ]
    assert track["frame"] == 0 and track["label_id"] == 7


def test_the_detectors_own_ball_fills_the_paths_holes() -> None:
    from saha_ml.detect.base import Box, Detection

    def ball(score: float) -> Detection:
        return Detection(Box(100, 200, 110, 210), "ball", score)

    person = Detection(Box(0, 0, 50, 100), "player", 0.99)
    seen = {"state": "seen", "x": 1.0, "y": 2.0, "conf": 0.9}
    assert clips.detector_sighting(seen, [ball(0.95)], 0.5) is seen  # the path's sighting stays
    for state in ({"state": "none"}, {"state": "filled", "x": 1.0, "y": 2.0, "conf": None}):
        assert clips.detector_sighting(state, [person, ball(0.3)], 0.5) is state  # too weak
        got = clips.detector_sighting(state, [person, ball(0.3), ball(0.7)], 0.5)
        assert got == {"state": "detector", "x": 105.0, "y": 205.0, "conf": 0.7}


def test_a_ball_models_own_dots_fill_the_paths_holes_before_the_detectors() -> None:
    seen = {"state": "seen", "x": 1.0, "y": 2.0, "conf": 0.9}
    filled = {"state": "filled", "x": 1.0, "y": 2.0, "conf": None}
    for point in (seen, filled):  # the path, rebuilt with the model's dots, already chose
        assert clips.model_sighting(point, (5.0, 5.0, 0.9)) is point
    none = {"state": "none"}
    assert clips.model_sighting(none, None) is none
    got = clips.model_sighting(none, (100.04, 200.06, 0.4567))
    assert got == {"state": "model", "x": 100.0, "y": 200.1, "conf": 0.457}
    # the detector's own ball doesn't replace the model's dot
    assert clips.detector_sighting(got, [Detection(Box(0, 0, 9, 9), "ball", 0.99)], 0.5) is got


def test_detector_model_and_visual_dots_are_keyframes_on_their_own() -> None:
    names = [f"m_f{i:06d}.jpg" for i in range(7)]
    record = {
        "images": {
            names[0]: {"state": "none"},
            names[1]: {"state": "detector", "x": 5.0, "y": 6.0},
            names[2]: {"state": "none"},
            names[3]: {"state": "visual", "x": 7.0, "y": 8.0},
            names[4]: {"state": "hidden"},
            names[5]: {"state": "model", "x": 9.0, "y": 9.0},
            names[6]: {"state": "none"},
        }
    }
    (track,) = ball_tracks(record, {n: i for i, n in enumerate(names)}, [names], label_id=1)
    got = [(s["frame"], s["outside"]) for s in track["shapes"]]
    assert got == [(1, False), (2, True), (3, False), (4, True), (5, False), (6, True)]


def test_answers_by_eye_replace_all_but_the_paths_own_sightings() -> None:
    seen = {"state": "seen", "x": 1.0, "y": 2.0, "conf": 0.9}
    assert clips.eye_answer(seen, None) is seen and clips.eye_answer(seen, (5.0, 5.0)) is seen
    for point in (
        {"state": "none"},
        {"state": "filled", "x": 1.0, "y": 2.0, "conf": None},
        {"state": "detector", "x": 1.0, "y": 2.0, "conf": 0.6},
    ):
        assert clips.eye_answer(point, None) == {"state": "hidden"}
        assert clips.eye_answer(point, (10.04, 20.06)) == {
            "state": "visual",
            "x": 10.0,
            "y": 20.1,
            "conf": None,
        }


def test_points_placed_by_eye_are_read_per_clip(tmp_path: Path) -> None:
    rows = [
        {"clip": c, "image": f"images/{c}_f{f:06d}.jpg"}
        for c in ("m_c000010", "m_c000500")
        for f in range(3)
    ]
    assert clips.visual_points(tmp_path, rows) == {}
    (tmp_path / clips.VISUAL_FILE).write_text(
        json.dumps({"m_c000500": {"1": [10.0, 20.0], "2": None, "0": "?"}})
    )
    assert clips.visual_points(tmp_path, rows) == {
        "m_c000500_f000001.jpg": (10.0, 20.0),
        "m_c000500_f000002.jpg": None,  # no ball visible; "?" (unsure) is left out
    }


def test_ball_labels_are_read_from_the_video_export() -> None:
    xml = b"""<annotations><version>1.1</version>
      <track id="0" label="ball" source="manual">
        <points frame="0" keyframe="1" outside="0" occluded="0" points="10.0,20.0" z_order="0"/>
        <points frame="1" keyframe="0" outside="0" occluded="1" points="12.5,21.0" z_order="0"/>
        <points frame="2" keyframe="1" outside="1" occluded="0" points="12.5,21.0" z_order="0"/>
      </track></annotations>"""
    got = parse_video_xml(xml, ["a.jpg", "b.jpg", "c.jpg"])
    assert got["a.jpg"][0].x == 10.0 and got["a.jpg"][0].keyframe
    assert got["b.jpg"][0].occluded and not got["b.jpg"][0].keyframe
    assert got["c.jpg"] == []


def test_where_a_frame_has_two_balls_the_captains_added_one_wins() -> None:
    def pt(x: float, source: str) -> BallPoint:
        return BallPoint(x, 20.0, False, True, source)

    assert one_ball([], 6) is None
    assert one_ball([pt(10, "auto")], 6) == pt(10, "auto")
    # the pre-fill's ball (edited or not) gives way to the one the captain added
    assert one_ball([pt(10, "auto"), pt(500, "manual")], 6) == pt(500, "manual")
    assert one_ball([pt(500, "manual"), pt(10, "semi-auto")], 6) == pt(500, "manual")
    # the captain clicking one ball twice: their mean
    both = one_ball([pt(10, "manual"), pt(14, "manual"), pt(300, "auto")], 6)
    assert both is not None and both.x == 12 and both.source == "manual"
    with pytest.raises(ValueError, match="apart"):
        one_ball([pt(10, "manual"), pt(100, "manual")], 6)
    with pytest.raises(ValueError, match="none added"):
        one_ball([pt(10, "auto"), pt(100, "semi-auto")], 6)


def _fake_tracked(match: str, n_frames: int) -> None:
    from saha_ml.quality.run import match_dir

    folder = match_dir(match)
    (folder / "track").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [{"t_start": 0.0, "t_end": n_frames / 30, "status": "good", "confidence": 1.0}]
        ),
        folder / "quality.parquet",
    )
    rows = [
        {
            "frame": f,
            "img_x": None if 40 <= f < 70 else (50.0 if f < 40 else 250.0) + f,
            "img_y": 90.0,
            "conf": None if 40 <= f < 70 else 0.9,
            "interpolated": False,
            "in_gap": 40 <= f < 70,
        }
        for f in range(n_frames)
    ]
    pq.write_table(pa.Table.from_pylist(rows), folder / "track" / "ball.parquet")
    from saha_ml.detect.base import Box, Detection
    from saha_ml.track.detections import to_table

    (folder / "detect").mkdir()
    pq.write_table(
        to_table([50, 60], [[Detection(Box(300, 80, 310, 90), "ball", 0.9)], []]),
        folder / "detect" / "part-0.parquet",
    )
    (folder / "detect" / "detect.json").write_text(
        json.dumps(
            {
                "fps": 30.0,
                "settings": {"every_n_frames": 1},
                "chunks": {"0": {"start": 0, "end": n_frames, "file": "part-0.parquet"}},
            }
        )
    )
    pq.write_table(
        pa.table({"frame": [0], "x1": [0.0], "x2": [10.0], "y2": [50.0]}),
        folder / "track" / "tracks.parquet",
    )
    (folder / "track" / "track.json").write_text(
        json.dumps({"settings": {"ball": {}}, "created_at": "x", "git_commit": "y"})
    )


@needs_ffmpeg
def test_sample_and_prefill_clips(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=12))
    ingest("https://youtu.be/yTW5cxUMdMc", "m-one", downloader=downloader, log=lambda _: None)
    _fake_tracked("m-one", 360)
    cfg = CFG.model_copy(update={"clip_s": 1.0, "min_gap_s": 1.0, "fast_jump_px": 100})

    out = clips.sample_clips(
        "ball-test", {"fast": 1, "open": 2}, holdout=1, config=cfg, log=lambda _: None
    )
    info = json.loads((out / "dataset.json").read_text())
    held = out.with_name(out.name + "-holdout")
    held_info = json.loads((held / "dataset.json").read_text())
    assert info["kind"] == "ball-clips" and info["clip_frames"] == 30
    assert len(info["clips"]) + len(held_info["clips"]) == 3
    assert held_info["holdout_of"] == out.name
    assert held_info["clips"][0]["kind"] == "fast"  # the kinds take turns, fast first
    with (out / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 == len(list((out / "images").iterdir()))
    assert {r["kind"] for r in rows} == {"open"}

    record = json.loads(clips.prefill(out, config=cfg, log=lambda _: None).read_text())
    assert set(record["images"]) == {Path(r["image"]).name for r in rows}
    assert record["detector_min_score"] == cfg.prefill_detector_score
    for r in rows:  # the detector's ball (frame 50, in the path's gap) wherever it was picked
        if int(r["frame"]) == 50:
            assert record["images"][Path(r["image"]).name]["state"] == "detector"

    # With a trained ball model (a stand-in here, with a dot in every frame): the path rebuilt
    # around each clip with its dots (a stand-in too, with the ball in every other frame), and
    # the model's own dot where that path has none.
    class FakeModel:
        def predict_clip(self, frames: list[Any]) -> list[list[Detection]]:
            assert len(frames) == 3
            return [[Detection(Box(300, 400, 310, 410), "ball", 0.8)] for _ in frames]

    def fake_path(
        cs: list[Any], pad_s: float, model: tuple[Any, float]
    ) -> dict[str, list[dict[str, Any] | None]]:
        assert pad_s == clips.load_ball_config().eval.path_pad_s and model[1] == 0.4
        assert all(c.images == tuple(sorted(c.images)) for c in cs)
        return {
            c.id: [
                {"img_x": 7.0, "img_y": 8.0, "conf": 0.5, "interpolated": k % 4 == 2}
                if k % 2 == 0
                else None
                for k in range(len(c.images))
            ]
            for c in cs
        }

    monkeypatch.setattr(evaluate, "load_model", lambda ref, device: (FakeModel(), 0.4, ref))
    monkeypatch.setattr(evaluate, "ball_rows_around_clips", fake_path)
    with_model = json.loads(
        clips.prefill(out, config=cfg, model="wasb-x", device="cpu", log=lambda _: None).read_text()
    )
    assert with_model["model"]["name"] == "wasb-x" and with_model["model"]["threshold"] == 0.4
    assert record["model"] is None
    for clip in {r["clip"] for r in rows}:
        names = sorted(Path(r["image"]).name for r in rows if r["clip"] == clip)
        got = [with_model["images"][n] for n in names]
        assert [p["state"] for p in got[:4]] == ["seen", "model", "filled", "model"]
        assert (got[0]["x"], got[1]["x"], got[1]["conf"]) == (7.0, 305.0, 0.8)

    # Answers by eye: a point where there was none, no ball over a fill or the detector's own
    # dot, and the path's own sightings kept whatever the answer.
    by_clip: dict[str, list[str]] = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(Path(r["image"]).name)
    answers: dict[str, dict[str, list[float] | None]] = {}
    expected = {}
    for clip, names in by_clip.items():
        for k, name in enumerate(names):
            state = record["images"][name]["state"]
            answers.setdefault(clip, {})[str(k)] = [1.0, 2.0] if state == "none" else None
            expected[name] = {"none": "visual", "seen": "seen"}.get(state, "hidden")
    (out / clips.VISUAL_FILE).write_text(json.dumps(answers))
    again = json.loads(clips.prefill(out, config=cfg, log=lambda _: None).read_text())
    assert {n: again["images"][n]["state"] for n in expected} == expected
    with pytest.raises(RuntimeError, match="from scratch"):
        clips.prefill(held, log=lambda _: None)
    with pytest.raises(RuntimeError, match="favour that model"):
        clips.prefill(held, config=cfg, allow_holdout=True, model="wasb-x", log=lambda _: None)
    held_record = clips.prefill(held, config=cfg, allow_holdout=True, log=lambda _: None)
    assert json.loads(held_record.read_text())["holdout"] is True
    assert record["holdout"] is False
    with pytest.raises(RuntimeError, match="already exists"):
        clips.sample_clips("ball-test", {"open": 1}, config=cfg, log=lambda _: None)


@needs_ffmpeg
def test_a_test_match_gives_only_held_out_clips(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.ball.train import check_trainable
    from saha_ml.ingest.sampler import held_out_from

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=12))
    ingest("https://youtu.be/yTW5cxUMdMc", "m-one", downloader=downloader, log=lambda _: None)
    _fake_tracked("m-one", 360)
    monkeypatch.setattr(clips, "test_matches", lambda: ["m-one"])
    cfg = CFG.model_copy(update={"clip_s": 1.0, "min_gap_s": 1.0, "fast_jump_px": 100})

    with pytest.raises(RuntimeError, match="no tracked matches"):  # never picked by default
        clips.sample_clips("ball-test", {"open": 1}, config=cfg, log=lambda _: None)
    with pytest.raises(ValueError, match="held out already"):
        clips.sample_clips(
            "ball-test", {"open": 1}, holdout=1, matches=["m-one"], config=cfg, log=lambda _: None
        )
    out = clips.sample_clips(
        "ball-test", {"fast": 1, "open": 1}, matches=["m-one"], config=cfg, log=lambda _: None
    )
    info = json.loads((out / "dataset.json").read_text())
    assert info["test_matches"] == ["m-one"] and len(info["clips"]) == 2
    assert not out.with_name(out.name + "-holdout").exists()
    assert held_out_from(info) == "from the test match m-one"
    with pytest.raises(RuntimeError, match="test match m-one: never trained on"):
        check_trainable(out)
    with pytest.raises(RuntimeError, match="from scratch"):
        clips.prefill(out, config=cfg, log=lambda _: None)


@needs_ffmpeg
def test_open_clips_need_the_ball_seen_in_them(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
) -> None:
    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=12))
    ingest("https://youtu.be/yTW5cxUMdMc", "m-one", downloader=downloader, log=lambda _: None)
    _fake_tracked("m-one", 360)  # the ball path sees no ball in frames 40-69
    cfg = CFG.model_copy(update={"clip_s": 1.0, "open_every_s": 1 / 30})
    open_ = clips.moments("m-one", cfg)["open"]
    # a 30-frame clip centred on 55 spans frames 40-69, with no sighting; 54 and 56 reach one
    assert 54 in open_ and 55 not in open_ and 56 in open_
