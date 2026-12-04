"""Notebooks are committed without outputs: outputs can contain video frames (ADR 0003)."""

from __future__ import annotations

import json

import pytest

from saha_ml.paths import repo_root

NOTEBOOKS = sorted((repo_root() / "notebooks").rglob("*.ipynb"))


def test_there_is_a_colab_template() -> None:
    assert any(p.name == "run_saha.ipynb" for p in NOTEBOOKS)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_outputs(path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], f"{path.name}: clear outputs before committing"
            assert cell["execution_count"] is None
        assert "attachments" not in cell, f"{path.name}: no pasted images"
