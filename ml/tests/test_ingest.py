"""Ingest without the network: a tiny synthetic video stands in for the YouTube download."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from saha_ml.ingest.pipeline import IngestError, ingest, load_ingested
from saha_ml.ingest.youtube import youtube_id
from saha_ml.media import max_interval_error

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=yTW5cxUMdMc&t=820s",
        "https://youtu.be/yTW5cxUMdMc?si=abcdef",
        "youtube.com/live/yTW5cxUMdMc",
        "https://m.youtube.com/shorts/yTW5cxUMdMc",
        "https://www.youtube.com/embed/yTW5cxUMdMc",
        "yTW5cxUMdMc",
    ],
)
def test_youtube_id(url: str) -> None:
    assert youtube_id(url) == "yTW5cxUMdMc"


@pytest.mark.parametrize("url", ["https://vimeo.com/123", "https://youtube.com/watch?v=short", ""])
def test_youtube_id_rejects_other_urls(url: str) -> None:
    with pytest.raises(ValueError):
        youtube_id(url)


def test_max_interval_error() -> None:
    fps = Fraction(30)
    assert max_interval_error([i / 30 for i in range(100)], fps) == pytest.approx(0, abs=1e-9)
    jitter = [i / 30 for i in range(100)]
    jitter[50] += 0.01
    assert max_interval_error(jitter, fps) == pytest.approx(0.01, abs=1e-6)


def make_clip(path: Path, *, seconds: float = 3, fps: int = 30, size: str = "320x180") -> Path:
    """A green 'pitch' with moving dark boxes, H.264 + AAC, like a YouTube download."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=0x3a8c32:s={size}:r={fps}:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-vf", "drawbox=x='20+40*t':y=60:w=8:h=20:color=0x202080:t=fill,"
                   "drawbox=x=200:y='40+10*t':w=8:h=20:color=0x202080:t=fill",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SAHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def fake_downloader(clip: Path):
    calls: list[str] = []

    def download(url: str, out_dir: Path, settings) -> tuple[Path, dict]:
        calls.append(url)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "download.mp4"
        shutil.copy(clip, target)
        info = {
            "title": "test clip",
            "upload_date": "20261203",
            "duration": 3,
            "availability": "public",
            "playable_in_embed": True,
            "format_id": "137+140",
            "vcodec": "avc1.640028",
            "acodec": "mp4a.40.2",
            "tbr": 3100.0,
        }
        return target, info

    return download, calls


@needs_ffmpeg
def test_ingest_copies_a_constant_frame_rate_h264_video(tmp_path: Path, data_root: Path) -> None:
    clip = make_clip(tmp_path / "clip.mp4")
    downloader, calls = fake_downloader(clip)
    meta = ingest(
        "https://youtu.be/yTW5cxUMdMc", "test-match", downloader=downloader, log=lambda _: None
    )
    folder = data_root / "videos" / "test-match"
    assert meta.normalize == "copied"
    assert meta.video.n_frames == 90 and meta.video.constant_frame_rate
    assert meta.proxy.n_frames == 90 and meta.proxy.height == 360
    assert meta.video.has_audio and not meta.proxy.has_audio
    assert meta.source.youtube_id == "yTW5cxUMdMc" and meta.source.upload_date == "2026-12-03"
    assert (folder / "video.mp4").exists() and (folder / "proxy.mp4").exists()
    assert not (folder / "download.mp4").exists()  # keep_download: false
    assert load_ingested("test-match") == meta

    again = ingest(
        "https://youtu.be/yTW5cxUMdMc", "test-match", downloader=downloader, log=lambda _: None
    )
    assert again == meta and len(calls) == 1  # already ingested: nothing downloaded twice
    with pytest.raises(IngestError, match="already holds"):
        ingest(
            "https://youtu.be/aaaaaaaaaaa", "test-match", downloader=downloader, log=lambda _: None
        )


@needs_ffmpeg
def test_ingest_re_encodes_variable_frame_rate(tmp_path: Path, data_root: Path) -> None:
    clip = make_clip(tmp_path / "clip.mp4")
    vfr = tmp_path / "vfr.mp4"
    # Drop every third frame while keeping timestamps: the frame interval is no longer constant.
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(clip),
         "-vf", "select='not(eq(mod(n,3),2))'", "-fps_mode", "vfr",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy", str(vfr)],
        check=True,
    )  # fmt: skip
    downloader, _ = fake_downloader(vfr)
    meta = ingest(
        "https://youtu.be/yTW5cxUMdMc", "vfr-match", downloader=downloader, log=lambda _: None
    )
    assert meta.normalize == "re-encoded"
    assert meta.video.constant_frame_rate and meta.video.max_interval_error_ms <= 1.0
    assert meta.proxy.n_frames == meta.video.n_frames


def test_bad_match_ids_are_rejected(data_root: Path) -> None:
    with pytest.raises(IngestError, match="bad match id"):
        ingest("https://youtu.be/yTW5cxUMdMc", "Bad Id", log=lambda _: None)


@needs_ffmpeg
def test_quality_and_render_run_on_an_ingested_clip(tmp_path: Path, data_root: Path) -> None:
    from saha_ml.quality.run import load_segments, run_quality
    from saha_ml.render.coverage import render_coverage

    downloader, _ = fake_downloader(make_clip(tmp_path / "clip.mp4", seconds=4))
    ingest("https://youtu.be/yTW5cxUMdMc", "q-match", downloader=downloader, log=lambda _: None)
    summary = run_quality("q-match", log=lambda _: None)
    rows = load_segments("q-match")
    assert rows[0]["t_start"] == 0.0 and rows[-1]["t_end"] == pytest.approx(4.0)
    assert summary["n_samples"] == 20 and 0 <= summary["coverage"]["coverage_pct"] <= 100
    assert (
        run_quality("q-match", log=lambda _: None)["created_at"] == summary["created_at"]
    )  # cached
    out = render_coverage("q-match", log=lambda _: None)
    assert out.exists() and out.stat().st_size > 0
