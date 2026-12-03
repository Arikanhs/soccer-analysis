"""Committed generated files must match their sources, and fixtures must match the schema."""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from saha_ml.fixtures import render_fixtures
from saha_ml.jsonio import sync_files
from saha_ml.paths import contract_dir, repo_root
from saha_ml.schemas import DOCUMENTS
from saha_ml.schemas.export import render_contract

from .conftest import load_json


def _stale(files: dict) -> list[str]:
    return [str(p.relative_to(repo_root())) for p in sync_files(files, check=True)]


def test_contract_files_are_up_to_date() -> None:
    assert _stale(render_contract()) == [], "run `make contract`"


def test_fixture_files_are_up_to_date() -> None:
    assert _stale(render_fixtures()) == [], "run `make fixtures`"


def test_fixture_build_is_deterministic() -> None:
    assert render_fixtures() == render_fixtures()


def _fixture_files() -> list[tuple[str, str]]:
    fixtures = contract_dir() / "fixtures"
    pairs = [("roster", "roster.json")]
    for match_dir in sorted(p for p in fixtures.iterdir() if p.is_dir()):
        for name in DOCUMENTS:
            if name != "roster":
                pairs.append((name, f"{match_dir.name}/{name}.json"))
    return pairs


@pytest.mark.parametrize(("doc", "relpath"), _fixture_files())
def test_fixture_matches_exported_json_schema(doc: str, relpath: str) -> None:
    schema = load_json(contract_dir() / "schema" / f"{doc}.schema.json")
    instance = load_json(contract_dir() / "fixtures" / relpath)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(instance)]
    assert errors == []
