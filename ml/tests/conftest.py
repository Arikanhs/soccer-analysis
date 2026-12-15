from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from saha_ml.fixtures import FixtureBundle, build_fixture
from saha_ml.fixtures.generator import MATCH_ID
from saha_ml.paths import contract_dir


@pytest.fixture(autouse=True)
def _own_accuracy_history(tmp_path_factory: pytest.TempPathFactory, monkeypatch) -> None:
    """Commands that add to the accuracy history write to a throwaway folder in tests."""
    monkeypatch.setenv("SAHA_PROGRESS_DIR", str(tmp_path_factory.mktemp("progress")))


@pytest.fixture(scope="session")
def fixture_bundle() -> FixtureBundle:
    """The synthetic fixture, built once per test run."""
    return build_fixture()


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    """The committed folder of the first fixture match."""
    return contract_dir() / "fixtures" / MATCH_ID


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
