"""ml/configs/ingest.yaml, validated."""

from __future__ import annotations

from pydantic import Field

from saha_ml.config import ConfigModel, load_config


class DownloadSettings(ConfigModel):
    format: str
    js_runtimes: list[str] = Field(min_length=1)
    cookies_from_browser: str | None = None
    keep_download: bool = False


class NormalizeSettings(ConfigModel):
    max_height: int = Field(gt=0)
    crf: int = Field(ge=0, le=51)
    preset: str
    cfr_tolerance_ms: float = Field(ge=0)


class ProxySettings(ConfigModel):
    height: int = Field(gt=0)
    crf: int = Field(ge=0, le=51)
    preset: str


class IngestConfig(ConfigModel):
    download: DownloadSettings
    normalize: NormalizeSettings
    proxy: ProxySettings


def load_ingest_config() -> IngestConfig:
    return load_config("ingest", IngestConfig)
