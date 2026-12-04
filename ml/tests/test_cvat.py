"""CVAT helpers that don't need a running server."""

from __future__ import annotations

from pathlib import Path

import pytest

from saha_ml.labeling import cvat


def test_label_spec_matches_the_labeling_guide() -> None:
    spec = cvat.label_spec(cvat.load_cvat_config().projects["detection"])
    by_name = {label["name"]: label for label in spec}
    assert set(by_name) == {"player", "goalkeeper", "referee", "ball", "unusable"}
    assert by_name["unusable"]["type"] == "tag"
    assert by_name["ball"]["attributes"][0]["name"] == "in_play"
    guide = (Path(__file__).parents[2] / "docs" / "labeling.md").read_text(encoding="utf-8")
    for name in by_name:
        assert f"`{name}`" in guide, f"{name} is not described in docs/labeling.md"


def test_credentials_come_from_env_or_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CVAT_USER", raising=False)
    monkeypatch.delenv("CVAT_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nCVAT_USER=admin\nCVAT_PASSWORD='s3cret=x'\n")
    assert cvat.credentials(env) == ("admin", "s3cret=x")
    monkeypatch.setenv("CVAT_PASSWORD", "from-env")
    assert cvat.credentials(env) == ("admin", "from-env")
    monkeypatch.delenv("CVAT_PASSWORD")
    with pytest.raises(RuntimeError, match="no CVAT login"):
        cvat.credentials(tmp_path / "missing.env")


def test_dataset_images(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no images/ folder"):
        cvat.dataset_images(tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "b.jpg").write_bytes(b"x")
    (tmp_path / "images" / "a.jpg").write_bytes(b"x")
    (tmp_path / "images" / "notes.txt").write_text("skip me")
    assert [p.name for p in cvat.dataset_images(tmp_path)] == ["a.jpg", "b.jpg"]
