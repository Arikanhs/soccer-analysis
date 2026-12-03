"""Deterministic JSON text for generated files, and writing only what changed."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def to_json_text(
    value: Any,
    *,
    inline_threshold: int = 8,
    inline_separators: tuple[str, str] = (", ", ": "),
) -> str:
    """Pretty JSON that stays diff-friendly for big lists.

    Lists of scalars go on one line. Lists with at least `inline_threshold` objects get one
    compact object per line (one event per line in events.json); shorter ones are indented.
    """

    def fmt(node: Any, depth: int) -> str:
        pad = "  " * depth
        inner = "  " * (depth + 1)
        if isinstance(node, dict):
            if not node:
                return "{}"
            items = [
                f"{inner}{json.dumps(k, ensure_ascii=False)}: {fmt(v, depth + 1)}"
                for k, v in node.items()
            ]
            return "{\n" + ",\n".join(items) + f"\n{pad}}}"
        if isinstance(node, list):
            if not node:
                return "[]"
            if all(not isinstance(v, dict | list) for v in node):
                separators = (",", ":") if len(node) > 16 else (", ", ": ")
                return json.dumps(node, ensure_ascii=False, separators=separators)
            if len(node) >= inline_threshold:
                rows = [
                    inner + json.dumps(v, ensure_ascii=False, separators=inline_separators)
                    for v in node
                ]
            else:
                rows = [inner + fmt(v, depth + 1) for v in node]
            return "[\n" + ",\n".join(rows) + f"\n{pad}]"
        return json.dumps(node, ensure_ascii=False)

    return fmt(value, 0) + "\n"


def sync_files(files: Mapping[Path, str], *, check: bool) -> list[Path]:
    """Return the paths whose content differs from `files`; write them unless `check`."""
    changed: list[Path] = []
    for path, content in files.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current != content:
            changed.append(path)
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
    return changed
