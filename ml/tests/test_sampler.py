"""The labeling frame sampler: selection rules on synthetic candidates, then a full run on a
tiny synthetic match."""

from __future__ import annotations

import csv
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from saha_ml.ingest import sampler
from saha_ml.ingest.pipeline import ingest
from saha_ml.ingest.sampler import (
    Candidate,
    drop_near,
    load_sampler_config,
    quotas,
    read_frame,
    select,
    split_holdout,
)

from .test_ingest import data_root, fake_downloader, make_clip, needs_ffmpeg  # noqa: F401

CFG = load_sampler_config()


def fake_candidates(matches=("a", "b"), n=200, blurry_every=10) -> list[Candidate]:
    rng = np.random.default_rng(0)
    out = []
    for m in matches:
        for i in range(n):
            out.append(
                Candidate(
                    match_id=m,
                    frame=i * 60,
                    t=i * 2.0,
                    status="blurry" if i % blurry_every == 0 else "good",
                    measures={
                        "turf_fraction": float(rng.uniform(0.3, 0.7)),
                        "relative_sharpness": float(rng.uniform(0.2, 1.3)),
                        "player_blobs": float(rng.integers(3, 30)),
                        "mean_value": float(rng.uniform(100, 130)),
                    },
                    layout=rng.uniform(0, 255, size=96).astype(np.float32),
                )
            )
    return out


def test_selection_respects_count_quotas_and_gaps() -> None:
    picks = select(fake_candidates(), 40, CFG)
    assert len(picks) == 40
    assert Counter(p.match_id for p in picks) == {"a": 20, "b": 20}
    assert Counter(p.status for p in picks)["blurry"] == 4  # 10% of each match's 20
    for m in ("a", "b"):
        times = sorted(p.t for p in picks if p.match_id == m)
        assert all(b - a >= CFG.min_gap_s for a, b in itertools.pairwise(times))
    again = select(fake_candidates(), 40, CFG)
    assert [(p.match_id, p.frame) for p in again] == [
        (p.match_id, p.frame) for p in picks
    ]  # seeded


def test_quotas_are_capped_by_supply_and_the_rest_is_filled() -> None:
    cands = fake_candidates(blurry_every=100)  # only 2 blurry candidates per match
    assert quotas(cands, 40, CFG)[("a", "blurry")] == 2
    assert len(select(cands, 40, CFG)) == 40


def test_spreads_out_rather_than_clustering() -> None:
    cands = fake_candidates(n=300)
    for c in cands[:250]:  # most candidates are near-identical scenes
        c.layout = np.zeros(96, np.float32)
        c.measures = dict.fromkeys(c.measures, 1.0)
    picks = select(cands, 20, CFG)
    distinct = [p for p in picks if p.layout.any()]
    assert len(distinct) >= 10  # rare, different scenes are favoured


@needs_ffmpeg
def test_read_frame_is_frame_exact(tmp_path: Path) -> None:
    clip = tmp_path / "counter.mp4"
    # A white bar whose x position is 2 * the frame number; keyframes every 48 frames.
    frames = np.zeros((120, 64, 320, 3), np.uint8)
    for i in range(120):
        frames[i, :, 2 * i : 2 * i + 2] = 255
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x64",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-g", "48", "-pix_fmt", "yuv420p", str(clip)],
        input=frames.tobytes(),
        check=True,
    )  # fmt: skip
    capture = cv2.VideoCapture(str(clip))
    for frame in (0, 1, 47, 48, 49, 100, 119):
        image = read_frame(capture, frame)
        x = int(np.argmax(image[32, :, 0]))
        assert abs(x - 2 * frame) <= 1, (frame, x)


@needs_ffmpeg
def test_sample_frames_writes_a_dataset(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.quality.run import run_quality

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=20))
    for match in ("m-one", "m-two"):
        ingest("https://youtu.be/yTW5cxUMdMc", match, downloader=downloader, log=lambda _: None)
        run_quality(match, log=lambda _: None)

    out = sampler.sample_frames(
        "trial", count=4, purpose="test", kind="pitch-keypoints", log=lambda _: None
    )
    rows = list(csv.DictReader((out / "manifest.csv").open()))
    assert len(rows) == 4 and {r["match_id"] for r in rows} == {"m-one", "m-two"}
    for r in rows:
        image = cv2.imread(str(out / r["image"]))
        assert image.shape == (180, 320, 3)  # full resolution, not the proxy
        assert r["youtube"].startswith("https://youtu.be/yTW5cxUMdMc?t=")
    info = json.loads((out / "dataset.json").read_text())
    assert info["n_images"] == 4 and info["golden"] is False
    assert info["kind"] == "pitch-keypoints"  # `saha cvat push` sends it to the pitch project
    with pytest.raises(RuntimeError, match="never overwritten"):
        sampler.sample_frames("trial", count=4, log=lambda _: None)

    monkeypatch.setattr(sampler, "golden_matches", lambda: ["m-two"])
    with pytest.raises(RuntimeError, match="golden set"):
        sampler.sample_frames("leak", count=4, matches=["m-one", "m-two"], log=lambda _: None)
    only_training = sampler.sample_frames("train", count=2, log=lambda _: None)
    plain = json.loads((only_training / "dataset.json").read_text())
    assert plain["matches"] == ["m-one"] and "kind" not in plain  # frames for boxes


def test_holdout_is_random_spread_over_matches_and_disjoint() -> None:
    picks = select(fake_candidates(("a", "b", "c"), n=100), 60, CFG)
    kept, held = split_holdout(picks, 10, seed=7)
    assert len(kept) == 50 and len(held) == 10
    assert not {(c.match_id, c.frame) for c in kept} & {(c.match_id, c.frame) for c in held}
    assert sorted(Counter(c.match_id for c in held).values()) == [3, 3, 4]  # each its share
    assert split_holdout(picks, 10, seed=7)[1] == held  # same seed, same split
    assert split_holdout(picks, 0, seed=7) == (picks, [])
    with pytest.raises(RuntimeError, match="too few"):
        split_holdout(picks[:5], 5, seed=7)


def test_frames_near_ones_already_in_a_dataset_are_skipped() -> None:
    cands = fake_candidates(("a", "b"), n=10)  # one every 2 s
    left = drop_near(cands, {"a": [10.0]}, gap_s=6.0)
    assert {c.t for c in left if c.match_id == "a"} == {0.0, 2.0, 4.0, 16.0, 18.0}
    assert len([c for c in left if c.match_id == "b"]) == 10


@needs_ffmpeg
def test_sample_frames_writes_a_holdout_and_avoids_earlier_datasets(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
) -> None:
    from saha_ml.quality.run import run_quality

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=40))
    for match in ("m-one", "m-two"):
        ingest("https://youtu.be/yTW5cxUMdMc", match, downloader=downloader, log=lambda _: None)
        run_quality(match, log=lambda _: None)

    out = sampler.sample_frames("batch", count=4, holdout=2, log=lambda _: None)
    held = out.with_name(f"{out.name}-holdout")
    rows = {d: list(csv.DictReader((d / "manifest.csv").open())) for d in (out, held)}
    assert (len(rows[out]), len(rows[held])) == (4, 2)
    assert not {r["image"] for r in rows[out]} & {r["image"] for r in rows[held]}
    assert {r["match_id"] for r in rows[held]} == {"m-one", "m-two"}  # one from each
    info = json.loads((out / "dataset.json").read_text())
    held_info = json.loads((held / "dataset.json").read_text())
    assert info["holdout"] == held.name and held_info["holdout_of"] == out.name
    assert "never pre-filled" in held_info["purpose"]

    taken = [(r["match_id"], float(r["t_s"])) for d in rows for r in rows[d]]
    later = sampler.sample_frames("later", count=2, log=lambda _: None)
    for r in csv.DictReader((later / "manifest.csv").open()):
        for match, t in taken:
            assert r["match_id"] != match or abs(float(r["t_s"]) - t) >= CFG.min_gap_s
    with pytest.raises(ValueError, match="holdout"):
        sampler.sample_frames("g", count=None, holdout=1, golden=True, log=lambda _: None)
    with pytest.raises(ValueError, match="leave out --count"):
        sampler.sample_frames("g", count=2, golden=True, log=lambda _: None)


@needs_ffmpeg
def test_golden_frames_follow_an_even_grid(
    tmp_path: Path,
    data_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saha_ml.quality.run import run_quality

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=40))
    ingest("https://youtu.be/yTW5cxUMdMc", "gold", downloader=downloader, log=lambda _: None)
    run_quality("gold", log=lambda _: None)
    monkeypatch.setattr(sampler, "golden_matches", lambda: ["gold"])
    monkeypatch.setattr(
        sampler,
        "load_golden_config",
        lambda: sampler.GoldenConfig(matches=["gold"], label_every_s=10),
    )
    out = sampler.sample_frames("eval", count=None, golden=True, log=lambda _: None)
    times = sorted(float(r["t_s"]) for r in csv.DictReader((out / "manifest.csv").open()))
    assert times == pytest.approx([0.0, 10.0, 20.0, 30.0], abs=0.21)
    assert json.loads((out / "dataset.json").read_text())["golden"] is True

    # Pitch keypoints: a coarser grid over the same match, on frames that already have boxes.
    monkeypatch.setattr(
        sampler,
        "load_golden_config",
        lambda: sampler.GoldenConfig(matches=["gold"], label_every_s=10, pitch_label_every_s=20),
    )
    pitch = sampler.sample_frames(
        "eval-pitch", count=None, golden=True, kind="pitch-keypoints", log=lambda _: None
    )
    times = sorted(float(r["t_s"]) for r in csv.DictReader((pitch / "manifest.csv").open()))
    assert times == pytest.approx([0.0, 20.0], abs=0.21)
    assert json.loads((pitch / "dataset.json").read_text())["kind"] == "pitch-keypoints"


def test_golden_config_reads_unquoted_dates() -> None:
    cfg = sampler.GoldenConfig.model_validate(
        yaml.safe_load("matches:\n  - 2026-10-21\n  - other-match\nlabel_every_s: 10\n")
    )
    assert cfg.matches == ["2026-10-21", "other-match"]
