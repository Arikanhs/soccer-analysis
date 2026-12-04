"""Export the contract: one JSON Schema per published file, plus the zod/TS module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic.json_schema import GenerateJsonSchema, models_json_schema

from saha_ml.paths import contract_dir

from . import DOCUMENTS, SCHEMA_VERSION, ContractModel
from .zodgen import generate_zod

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"


class _ContractJsonSchema(GenerateJsonSchema):
    """Pydantic's generator without auto-generated field titles ("Match Id")."""

    def field_title_should_be_set(self, schema: Any) -> bool:
        return False


def document_schema(model: type[ContractModel]) -> dict[str, Any]:
    """Self-contained JSON Schema for one published file (what the JSON looks like on disk)."""
    schema = model.model_json_schema(mode="serialization", schema_generator=_ContractJsonSchema)
    return {"$schema": JSON_SCHEMA_DIALECT, **schema}


def contract_definitions() -> dict[str, Any]:
    """All models of all published files as one set of shared definitions."""
    _, combined = models_json_schema(
        [(model, "serialization") for model in DOCUMENTS.values()],
        schema_generator=_ContractJsonSchema,
    )
    return combined["$defs"]


def render_contract() -> dict[Path, str]:
    """Every generated contract file and its content."""
    out_dir = contract_dir()
    files = {
        out_dir / "schema" / f"{name}.schema.json": json.dumps(
            document_schema(model), indent=2, ensure_ascii=False
        )
        + "\n"
        for name, model in DOCUMENTS.items()
    }
    files[out_dir / "src" / "generated" / "contract.ts"] = generate_zod(
        contract_definitions(), schema_version=SCHEMA_VERSION
    )
    return files
