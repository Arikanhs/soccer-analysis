"""Our local CVAT: create labeling projects and push frame datasets as tasks (ADR 0005).

CVAT runs in Docker on the Mac (`make cvat-up`) at http://localhost:8080 only.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from saha_ml.config import ConfigModel, load_config
from saha_ml.paths import repo_root

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class Attribute(ConfigModel):
    name: str
    input_type: Literal["checkbox", "select", "radio", "text", "number"]
    default_value: str
    values: list[str]
    mutable: bool = True


class Label(ConfigModel):
    name: str
    type: Literal["rectangle", "tag", "points", "skeleton", "any"]
    color: str | None = None
    attributes: list[Attribute] = Field(default_factory=list)


class ProjectSpec(ConfigModel):
    name: str
    labels: list[Label] = Field(min_length=1)


class CvatConfig(ConfigModel):
    host: str
    image_quality: int = Field(ge=1, le=100)
    projects: dict[str, ProjectSpec]


def load_cvat_config() -> CvatConfig:
    return load_config("cvat", CvatConfig)


def label_spec(project: ProjectSpec) -> list[dict[str, Any]]:
    """Labels as the CVAT API expects them."""
    out = []
    for label in project.labels:
        item: dict[str, Any] = {"name": label.name, "type": label.type, "attributes": []}
        if label.color:
            item["color"] = label.color
        for attr in label.attributes:
            item["attributes"].append(attr.model_dump())
        out.append(item)
    return out


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of a .env file (comments and blank lines skipped)."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def credentials(env_file: Path | None = None) -> tuple[str, str]:
    file_values = read_env_file(env_file or repo_root() / ".env")
    user = os.environ.get("CVAT_USER") or file_values.get("CVAT_USER")
    password = os.environ.get("CVAT_PASSWORD") or file_values.get("CVAT_PASSWORD")
    if not user or not password:
        raise RuntimeError(
            "no CVAT login: set CVAT_USER and CVAT_PASSWORD in .env (`make cvat-admin` creates them)"
        )
    return user, password


def dataset_images(dataset: Path) -> list[Path]:
    folder = dataset / "images"
    if not folder.is_dir():
        raise RuntimeError(f"{dataset} has no images/ folder (make one with `saha sample-frames`)")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise RuntimeError(f"{folder} has no images")
    return images


def _client(cfg: CvatConfig):
    from cvat_sdk import make_client

    return make_client(cfg.host, credentials=credentials())


def ensure_project(client: Any, spec: ProjectSpec, log: Callable[[str], None] = print) -> int:
    """The project's id, creating it with our labels if it doesn't exist yet."""
    for project in client.projects.list():
        if project.name == spec.name:
            existing = {label.name for label in project.get_labels()}
            wanted = {label.name for label in spec.labels}
            if existing != wanted:
                log(
                    f"warning: project {spec.name!r} has labels {sorted(existing)}, the config "
                    f"has {sorted(wanted)}. Fix it in CVAT, or rename the project in cvat.yaml."
                )
            return int(project.id)
    project = client.projects.create(spec={"name": spec.name, "labels": label_spec(spec)})
    log(f"created CVAT project {spec.name!r} (id {project.id})")
    return int(project.id)


def setup(*, cfg: CvatConfig | None = None, log: Callable[[str], None] = print) -> dict[str, int]:
    """Create every configured project that doesn't exist yet."""
    cfg = cfg or load_cvat_config()
    with _client(cfg) as client:
        return {key: ensure_project(client, spec, log) for key, spec in cfg.projects.items()}


def push(
    dataset: Path,
    *,
    project: str = "detection",
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Upload a dataset's images as one task, named after the dataset folder."""
    cfg = cfg or load_cvat_config()
    if project not in cfg.projects:
        raise RuntimeError(f"unknown project {project!r}; configured: {', '.join(cfg.projects)}")
    images = dataset_images(dataset)
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects[project], log)
        name = dataset.name
        if any(t.name == name and t.project_id == project_id for t in client.tasks.list()):
            raise RuntimeError(f"a task named {name!r} already exists in that project")
        task = client.tasks.create_from_data(
            spec={"name": name, "project_id": project_id},
            resources=[str(p) for p in images],
            data_params={"image_quality": cfg.image_quality, "sorting_method": "natural"},
        )
    log(
        f"created task {name!r} (id {task.id}) with {len(images)} images: {cfg.host}/tasks/{task.id}"
    )
    return int(task.id)
