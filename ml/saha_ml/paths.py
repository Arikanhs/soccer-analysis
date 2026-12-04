"""Where things live. Every location can be overridden with an environment variable
(in Colab, point SAHA_DATA_DIR / SAHA_MODELS_DIR at Google Drive)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent


def repo_root() -> Path:
    """The checkout this package runs from (ml/saha_ml -> repo root)."""
    return Path(os.environ.get("SAHA_REPO_ROOT", _PACKAGE_DIR.parents[1]))


def config_dir() -> Path:
    """YAML configs (pitch, rules, later thresholds and models)."""
    return Path(os.environ.get("SAHA_CONFIG_DIR", repo_root() / "ml" / "configs"))


def data_dir() -> Path:
    """Videos, frames, datasets and pipeline outputs. Gitignored; see docs/storage.md."""
    return Path(os.environ.get("SAHA_DATA_DIR", repo_root() / "data"))


def models_dir() -> Path:
    """Model weights. Gitignored; see docs/storage.md."""
    return Path(os.environ.get("SAHA_MODELS_DIR", repo_root() / "models"))


def contract_dir() -> Path:
    """packages/contract: generated JSON Schema, zod/TS types and fixtures."""
    return repo_root() / "packages" / "contract"


def git_commit() -> str | None:
    """Short commit hash of the checkout, recorded in datasets and reports. None outside git."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root()), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None
