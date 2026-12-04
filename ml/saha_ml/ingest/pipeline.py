"""`saha ingest`: download a match video, make a constant-frame-rate copy and a small proxy.

data/videos/<match_id>/
    video.mp4    H.264, constant frame rate, source resolution (max 1080p), with audio
    proxy.mp4    the same frames at the same times, 360p, no audio (fast work on the Mac)
    video.json   where it came from and what it is (IngestedVideo)

Every step checks its output, so a rerun after an interruption continues where it stopped.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from saha_ml import __version__
from saha_ml.ingest.settings import IngestConfig, load_ingest_config
from saha_ml.ingest.youtube import download, youtube_id
from saha_ml.media import (
    MediaError,
    StreamInfo,
    frame_times,
    max_interval_error,
    probe,
    run_ffmpeg,
    tool_version,
)
from saha_ml.paths import data_dir

INGEST_SCHEMA = "ingest-1"
_MATCH_ID = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")  # same rule as the contract's MatchId


class IngestError(RuntimeError):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Model):
    origin: Literal["youtube", "camera_original"]
    youtube_id: str | None
    url: str | None
    title: str | None
    channel: str | None
    upload_date: str | None
    """YYYY-MM-DD, as YouTube reports it (often the day after the match)."""
    duration_s: float | None
    availability: str | None
    """public / unlisted / private ...: only public and unlisted videos embed for teammates."""
    playable_in_embed: bool | None
    format_id: str | None
    vcodec: str | None
    acodec: str | None
    tbr_kbps: float | None


class VideoFile(_Model):
    path: str
    """Relative to data/videos/<match_id>/."""
    codec: str
    width: int
    height: int
    fps: str
    """Exact frame rate as a fraction, e.g. "30/1"."""
    n_frames: int
    duration_s: float
    constant_frame_rate: bool
    max_interval_error_ms: float
    has_audio: bool
    size_bytes: int

    @property
    def fps_value(self) -> float:
        return float(Fraction(self.fps))


class IngestedVideo(_Model):
    schema_version: Literal["ingest-1"] = INGEST_SCHEMA
    match_id: str
    source: Source
    normalize: Literal["copied", "re-encoded"]
    video: VideoFile
    proxy: VideoFile
    tools: dict[str, str]
    created_at: AwareDatetime


def video_dir(match_id: str) -> Path:
    return data_dir() / "videos" / match_id


def load_ingested(match_id: str) -> IngestedVideo:
    path = video_dir(match_id) / "video.json"
    if not path.exists():
        raise IngestError(f"match {match_id} is not ingested (no {path}): run `saha ingest` first")
    return IngestedVideo.model_validate_json(path.read_text(encoding="utf-8"))


def _measure(path: Path, out_dir: Path) -> tuple[StreamInfo, VideoFile]:
    info = probe(path)
    times = frame_times(path)
    error_s = max_interval_error(times, info.fps)
    return info, VideoFile(
        path=path.relative_to(out_dir).as_posix(),
        codec=info.codec,
        width=info.width,
        height=info.height,
        fps=f"{info.fps.numerator}/{info.fps.denominator}",
        n_frames=len(times),
        duration_s=round(len(times) / float(info.fps), 3),
        constant_frame_rate=False,  # decided by the caller against the configured tolerance
        max_interval_error_ms=round(error_s * 1000, 3),
        has_audio=info.has_audio,
        size_bytes=info.size_bytes,
    )


def _source(url: str, video_id: str, info: dict[str, Any]) -> Source:
    upload = info.get("upload_date")
    tbr = info.get("tbr")
    return Source(
        origin="youtube",
        youtube_id=video_id,
        url=url,
        title=info.get("title"),
        channel=info.get("channel") or info.get("uploader"),
        upload_date=f"{upload[:4]}-{upload[4:6]}-{upload[6:8]}" if upload else None,
        duration_s=info.get("duration"),
        availability=info.get("availability"),
        playable_in_embed=info.get("playable_in_embed"),
        format_id=info.get("format_id"),
        vcodec=info.get("vcodec"),
        acodec=info.get("acodec"),
        tbr_kbps=round(float(tbr), 1) if tbr else None,
    )


def ingest(
    url: str,
    match_id: str,
    *,
    config: IngestConfig | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
    downloader: Callable[..., tuple[Path, dict[str, Any]]] = download,
) -> IngestedVideo:
    """Download and prepare one match video. Returns its metadata (also in video.json)."""
    if not _MATCH_ID.match(match_id):
        raise IngestError(
            f"bad match id {match_id!r}: use lowercase letters, digits and dashes, e.g. 2026-12-02"
        )
    cfg = config or load_ingest_config()
    video_id = youtube_id(url)
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    out = video_dir(match_id)
    meta_path = out / "video.json"

    if meta_path.exists():
        existing = IngestedVideo.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if existing.source.youtube_id != video_id:
            raise IngestError(
                f"{out} already holds video {existing.source.youtube_id}; pick another --match-id"
            )
        if (
            not force
            and (out / existing.video.path).exists()
            and (out / existing.proxy.path).exists()
        ):
            log(
                f"{match_id}: already ingested ({existing.video.n_frames} frames). Use --force to redo."
            )
            return existing

    log(f"{match_id}: downloading {canonical}")
    downloaded, info = downloader(canonical, out, cfg.download)
    source = _source(canonical, video_id, info)
    if source.availability not in {None, "public", "unlisted"} or source.playable_in_embed is False:
        log(
            f"warning: this video is {source.availability}, embeddable={source.playable_in_embed}. "
            "The website can only play public or unlisted videos that allow embedding."
        )

    tolerance_s = cfg.normalize.cfr_tolerance_ms / 1000
    src, src_file = _measure(downloaded, out)
    src_cfr = src_file.max_interval_error_ms / 1000 <= tolerance_s
    log(
        f"{match_id}: source {src.width}x{src.height} {src.codec} {float(src.fps):g} fps, "
        f"{src_file.n_frames} frames, {'constant' if src_cfr else 'VARIABLE'} frame rate"
    )
    can_copy = (
        src.codec == "h264"
        and src.pix_fmt == "yuv420p"
        and src_cfr
        and src.height <= cfg.normalize.max_height
    )

    video_tmp = out / "video.tmp.mp4"
    video_path = out / "video.mp4"
    common = ["-y", "-i", str(downloaded), "-map", "0:v:0", "-map", "0:a:0?"]
    if can_copy:
        log(f"{match_id}: copying into video.mp4 (no re-encoding)")
        run_ffmpeg(
            [*common, "-c", "copy", "-movflags", "+faststart", str(video_tmp)],
            duration_s=src.duration_s,
            label="copy",
        )
    else:
        fps = f"{src.fps.numerator}/{src.fps.denominator}"
        log(
            f"{match_id}: re-encoding to constant {float(src.fps):g} fps H.264 (CRF {cfg.normalize.crf})"
        )
        run_ffmpeg(
            [
                *common,
                "-vf",
                f"scale=-2:'min({cfg.normalize.max_height},ih)'",
                "-fps_mode",
                "cfr",
                "-r",
                fps,
                "-c:v",
                "libx264",
                "-crf",
                str(cfg.normalize.crf),
                "-preset",
                cfg.normalize.preset,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(video_tmp),
            ],
            duration_s=src.duration_s,
            label="re-encode",
        )
    _, video_file = _measure(video_tmp, out)
    if video_file.max_interval_error_ms / 1000 > tolerance_s:
        raise MediaError(
            f"video.mp4 is not constant frame rate (max interval error {video_file.max_interval_error_ms} ms)"
        )
    video_tmp.replace(video_path)
    video_file = video_file.model_copy(update={"path": "video.mp4", "constant_frame_rate": True})

    proxy_tmp = out / "proxy.tmp.mp4"
    log(f"{match_id}: making the {cfg.proxy.height}p proxy")
    run_ffmpeg(
        [
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"scale=-2:{cfg.proxy.height}",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-crf",
            str(cfg.proxy.crf),
            "-preset",
            cfg.proxy.preset,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(proxy_tmp),
        ],
        duration_s=video_file.duration_s,
        label="proxy",
    )
    _, proxy_file = _measure(proxy_tmp, out)
    if proxy_file.n_frames != video_file.n_frames:
        raise MediaError(
            f"proxy has {proxy_file.n_frames} frames but video.mp4 has {video_file.n_frames}"
        )
    proxy_tmp.replace(out / "proxy.mp4")
    proxy_file = proxy_file.model_copy(update={"path": "proxy.mp4", "constant_frame_rate": True})

    meta = IngestedVideo(
        match_id=match_id,
        source=source,
        normalize="copied" if can_copy else "re-encoded",
        video=video_file,
        proxy=proxy_file,
        tools={
            "saha_ml": __version__,
            "yt_dlp": _yt_dlp_version(),
            "ffmpeg": tool_version("ffmpeg"),
        },
        created_at=datetime.now(UTC),
    )
    meta_path.write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if not cfg.download.keep_download and downloaded.resolve() != video_path.resolve():
        downloaded.unlink(missing_ok=True)
    log(
        f"{match_id}: done. {video_file.width}x{video_file.height}, {video_file.n_frames} frames "
        f"({video_file.duration_s / 60:.1f} min), {video_file.size_bytes / 1e9:.2f} GB; "
        f"proxy {proxy_file.size_bytes / 1e6:.0f} MB"
    )
    return meta


def _yt_dlp_version() -> str:
    try:
        from yt_dlp.version import __version__ as version
    except ImportError:  # pragma: no cover
        return "unknown"
    return str(version)
