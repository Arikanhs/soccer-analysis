"""Download match videos from YouTube with yt-dlp."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from saha_ml.ingest.settings import DownloadSettings

_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


def youtube_id(url_or_id: str) -> str:
    """The 11-character video id from a YouTube URL (or an id itself)."""
    text = url_or_id.strip()
    if _ID.match(text):
        return text
    parsed = urlparse(text if "://" in text else f"https://{text}")
    host = (parsed.hostname or "").lower()
    candidate: str | None = None
    if host in {"youtu.be", "www.youtu.be"}:
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in _HOSTS:
        if parsed.path == "/watch":
            candidate = (parse_qs(parsed.query).get("v") or [None])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
                candidate = parts[1]
    if candidate and _ID.match(candidate):
        return candidate
    raise ValueError(f"not a YouTube video URL: {url_or_id}")


def _options(settings: DownloadSettings) -> dict[str, Any]:
    runtimes = [name for name in settings.js_runtimes if shutil.which(name)]
    if not runtimes:
        raise RuntimeError(
            "yt-dlp needs a JavaScript runtime for YouTube: install Node or Deno "
            f"(looked for: {', '.join(settings.js_runtimes)})."
        )
    options: dict[str, Any] = {
        "js_runtimes": {name: {} for name in runtimes},
        "noplaylist": True,
    }
    if settings.cookies_from_browser:
        options["cookiesfrombrowser"] = (settings.cookies_from_browser,)
    return options


def fetch_info(url: str, settings: DownloadSettings) -> dict[str, Any]:
    """Video metadata without downloading."""
    from yt_dlp import YoutubeDL

    options = _options(settings) | {"skip_download": True, "quiet": True}
    with YoutubeDL(options) as ydl:  # type: ignore[arg-type]
        return ydl.sanitize_info(ydl.extract_info(url, download=False))


def download(url: str, out_dir: Path, settings: DownloadSettings) -> tuple[Path, dict[str, Any]]:
    """Download (resuming a partial download) to out_dir/download.<ext>. Returns the file and
    yt-dlp's info for the chosen formats."""
    from yt_dlp import YoutubeDL

    out_dir.mkdir(parents=True, exist_ok=True)
    options = _options(settings) | {
        "format": settings.format,
        "outtmpl": {"default": str(out_dir / "download.%(ext)s")},
        "merge_output_format": "mp4",
        "continuedl": True,
        "noprogress": False,
    }
    with YoutubeDL(options) as ydl:  # type: ignore[arg-type]
        info = ydl.sanitize_info(ydl.extract_info(url, download=True))
    downloads = info.get("requested_downloads") or []
    if not downloads or not downloads[0].get("filepath"):
        raise RuntimeError("yt-dlp finished without reporting the downloaded file")
    return Path(downloads[0]["filepath"]), info
