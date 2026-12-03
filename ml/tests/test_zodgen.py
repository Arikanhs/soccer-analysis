from __future__ import annotations

import pytest

from saha_ml.schemas.zodgen import ZodGenError, generate_zod


def _gen(defs: dict) -> str:
    return generate_zod(defs, schema_version="9.9.9")


def test_object_fields_constraints_and_docs() -> None:
    out = _gen(
        {
            "Thing": {
                "type": "object",
                "additionalProperties": False,
                "description": "A thing.",
                "required": ["n", "name", "when", "maybe"],
                "properties": {
                    "n": {"type": "integer", "minimum": 0, "exclusiveMaximum": 5},
                    "name": {"type": "string", "pattern": "^a/b$", "description": "Its name."},
                    "when": {"type": "string", "format": "date"},
                    "maybe": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "opt": {"type": "boolean"},
                },
            }
        }
    )
    assert 'export const SCHEMA_VERSION = "9.9.9" as const;' in out
    assert "/** A thing. */\nexport const Thing = z.strictObject({" in out
    assert "  n: z.number().int().gte(0).lt(5)," in out
    assert "  /** Its name. */\n  name: z.string().regex(/^a\\/b$/)," in out
    assert "  when: z.iso.date()," in out
    assert "  maybe: z.number().nullable()," in out
    assert "  opt: z.boolean().optional()," in out
    assert "export type Thing = z.infer<typeof Thing>;" in out


def test_enums_literals_unions_and_refs_in_dependency_order() -> None:
    out = _gen(
        {
            "Zeta": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "team", "v", "items"],
                "properties": {
                    "kind": {"const": "z", "type": "string"},
                    "team": {"$ref": "#/$defs/Alpha"},
                    "v": {"enum": [1, 2], "type": "integer"},
                    "items": {
                        "type": "array",
                        "items": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                        "minItems": 1,
                    },
                },
            },
            "Alpha": {"enum": ["us", "opponent"], "type": "string"},
        }
    )
    assert out.index("export const Alpha") < out.index("export const Zeta")
    assert 'export const Alpha = z.enum(["us", "opponent"]);' in out
    assert '  kind: z.literal("z"),' in out
    assert "  team: Alpha," in out
    assert "  v: z.union([z.literal(1), z.literal(2)])," in out
    assert "  items: z.array(z.union([z.string(), z.number()])).min(1)," in out


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "number", "multipleOf": 2},
        {"type": "string", "format": "email"},
        {"type": "object", "properties": {"a": {"type": "string"}}},  # extra keys not forbidden
        {"type": "array"},
        {"oneOf": [{"type": "string"}]},
    ],
)
def test_unsupported_schema_fails_loudly(schema: dict) -> None:
    with pytest.raises(ZodGenError):
        _gen({"Bad": schema})


def test_circular_references_fail() -> None:
    node = {
        "type": "object",
        "additionalProperties": False,
        "required": ["next"],
        "properties": {"next": {"$ref": "#/$defs/Node"}},
    }
    with pytest.raises(ZodGenError, match="circular"):
        _gen({"Node": node})
