"""ml/configs/quality.yaml, validated."""

from __future__ import annotations

import hashlib
import json

from pydantic import Field, model_validator

from saha_ml.config import ConfigModel, load_config


class TurfSettings(ConfigModel):
    hue: tuple[int, int]
    min_saturation: int = Field(ge=0, le=255)
    min_value: int = Field(ge=0, le=255)

    @model_validator(mode="after")
    def _hue_range(self) -> TurfSettings:
        low, high = self.hue
        if not 0 <= low < high <= 179:
            raise ValueError("turf hue must be [low, high] within 0..179")
        return self


class DarkSettings(ConfigModel):
    max_mean_value: float = Field(ge=0, le=255)


class CutSettings(ConfigModel):
    min_histogram_change: float = Field(gt=0, le=2)
    window_s: float = Field(ge=0)


class OffPitchSettings(ConfigModel):
    max_turf_fraction: float = Field(ge=0, le=1)


class BlurSettings(ConfigModel):
    max_relative_sharpness: float = Field(ge=0)


class PlayerSettings(ConfigModel):
    min_blob_area: float = Field(gt=0, lt=1)
    max_blob_area: float = Field(gt=0, lt=1)
    min_pitch_region: float = Field(gt=0, lt=1)
    line_bridge_px: int = Field(ge=1)


class SmoothingSettings(ConfigModel):
    window_s: float = Field(ge=0)
    min_segment_s: float = Field(ge=0)


class QualityConfig(ConfigModel):
    sample_fps: float = Field(gt=0, le=30)
    turf: TurfSettings
    dark: DarkSettings
    cut: CutSettings
    off_pitch: OffPitchSettings
    blur: BlurSettings
    players: PlayerSettings
    smoothing: SmoothingSettings

    def fingerprint(self) -> str:
        """Changes whenever a setting changes, so stale outputs are recomputed."""
        return _digest(self.model_dump(mode="json"))

    def measure_fingerprint(self) -> str:
        """Changes only when per-frame measuring changes. When it hasn't, the cached
        measures are reused and only the classification is redone (seconds, not minutes)."""
        return _digest(self.model_dump(mode="json", include={"sample_fps", "turf", "players"}))


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def load_quality_config() -> QualityConfig:
    return load_config("quality", QualityConfig)
