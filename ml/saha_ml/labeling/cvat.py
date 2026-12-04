"""Our local CVAT: create labeling projects and push frame datasets as tasks (ADR 0005).

CVAT runs in Docker on the Mac (`make cvat-up`) at http://localhost:8080 only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from saha_ml.config import ConfigModel, load_config
from saha_ml.paths import repo_root

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PREFILL_FILE = "prefill.json"  # written by `saha detect prefill` into a dataset folder
EXPORT_FORMAT = "CVAT for images 1.1"  # what saha_ml.detect.dataset reads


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


def prefill_shapes(
    record: dict[str, Any], frames: dict[str, int], labels: list[Any]
) -> list[dict[str, Any]]:
    """CVAT rectangles for a prefill.json `record`. `frames`: image name -> the task's frame
    index; `labels`: the project's labels (id, name, attributes). Attributes get their defaults,
    and nothing is marked occluded: the captain sets both while correcting."""
    by_name = {label.name: label for label in labels}
    shapes = []
    for image, boxes in record["images"].items():
        if image not in frames:
            raise RuntimeError(f"{image} is not in the task")
        for box in boxes:
            label = by_name.get(box["label"])
            if label is None:
                raise RuntimeError(f"label {box['label']!r} is not in the CVAT project")
            shapes.append(
                {
                    "type": "rectangle",
                    "frame": frames[image],
                    "label_id": label.id,
                    "points": box["box"],
                    "occluded": False,
                    "z_order": 0,
                    "source": "auto",
                    "score": box["score"],
                    "attributes": [
                        {"spec_id": a.id, "value": a.default_value} for a in label.attributes
                    ],
                }
            )
    return shapes


def _upload_prefill(client: Any, task: Any, project_id: int, record: dict[str, Any]) -> int:
    from cvat_sdk.api_client import models

    frames = {Path(f.name).name: i for i, f in enumerate(task.get_frames_info())}
    labels = client.projects.retrieve(project_id).get_labels()
    shapes = [
        models.LabeledShapeRequest(
            **{
                **shape,
                "type": models.ShapeType(shape["type"]),
                "attributes": [models.AttributeValRequest(**a) for a in shape["attributes"]],
            }
        )
        for shape in prefill_shapes(record, frames, labels)
    ]
    task.set_annotations(models.LabeledDataRequest(shapes=shapes))
    saved = len(task.get_annotations().shapes)
    if saved != len(shapes):
        raise RuntimeError(f"uploaded {len(shapes)} boxes but CVAT has {saved}")
    return saved


def push(
    dataset: Path,
    *,
    project: str = "detection",
    prefill: bool = False,
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Upload a dataset's images as one task, named after the dataset folder. With `prefill`,
    also upload the boxes in its prefill.json, for the captain to correct."""
    cfg = cfg or load_cvat_config()
    if project not in cfg.projects:
        raise RuntimeError(f"unknown project {project!r}; configured: {', '.join(cfg.projects)}")
    images = dataset_images(dataset)
    record = None
    prefill_path = dataset / PREFILL_FILE
    if prefill:
        if not prefill_path.exists():
            raise RuntimeError(f"no {PREFILL_FILE}: run `saha detect prefill {dataset}` first")
        record = json.loads(prefill_path.read_text(encoding="utf-8"))
        if set(record["images"]) != {p.name for p in images}:
            raise RuntimeError(f"{PREFILL_FILE} doesn't cover exactly the dataset's images")
    elif prefill_path.exists():
        log(f"note: {dataset.name} has a {PREFILL_FILE}; pass --prefill to upload its boxes")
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
        log(f"created task {name!r} (id {task.id}) with {len(images)} images")
        if record is not None:
            saved = _upload_prefill(client, task, project_id, record)
            log(f"pre-filled {saved} boxes from {record['candidate']['name']}")
    log(f"open it at {cfg.host}/tasks/{task.id}")
    return int(task.id)


def export_path(dataset: Path, now: datetime | None = None) -> Path:
    """labels/cvat-images-1.1_<UTC time>.zip: names sort by time, so the newest is last."""
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H%M%SZ")
    return dataset / "labels" / f"cvat-images-1.1_{stamp}.zip"


def _task(client: Any, dataset: Path, project_id: int) -> Any:
    tasks = [t for t in client.tasks.list() if t.name == dataset.name]
    tasks = [t for t in tasks if t.project_id == project_id]
    if len(tasks) != 1:
        raise RuntimeError(f"expected one task named {dataset.name!r}, found {len(tasks)}")
    return tasks[0]


def match_prefilled(
    shapes: list[Any],
    frames: dict[str, int],
    label_ids: dict[str, int],
    boxes: dict[str, list[dict[str, Any]]],
) -> tuple[list[int], dict[str, list[dict[str, Any]]]]:
    """(shape ids, boxes found): the task's shapes that are still exactly these pre-filled
    boxes: same frame, label and corners, not marked occluded. A box the captain moved,
    resized, relabeled or marked occluded doesn't match, so it is never touched."""
    index: dict[tuple[Any, ...], list[int]] = {}
    for s in shapes:
        if getattr(s.type, "value", s.type) != "rectangle" or s.occluded:
            continue
        key = (s.frame, s.label_id, tuple(round(v, 1) for v in s.points))
        index.setdefault(key, []).append(s.id)
    ids: list[int] = []
    found: dict[str, list[dict[str, Any]]] = {}
    for name, bs in boxes.items():
        for b in bs:
            key = (frames[name], label_ids[b["label"]], tuple(b["box"]))
            if index.get(key):
                ids.append(index[key].pop())
                found.setdefault(name, []).append(b)
    return ids, found


def remove_prefilled(
    dataset: Path,
    boxes: dict[str, list[dict[str, Any]]],
    *,
    project: str = "detection",
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, list[dict[str, Any]]]:
    """Delete these pre-filled boxes from the dataset's task where they are unchanged (see
    `match_prefilled`). Returns the boxes deleted."""
    cfg = cfg or load_cvat_config()
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects[project], log)
        task = _task(client, dataset, project_id)
        frames = {Path(f.name).name: i for i, f in enumerate(task.get_frames_info())}
        labels = client.projects.retrieve(project_id).get_labels()
        shapes = task.get_annotations().shapes
        ids, found = match_prefilled(shapes, frames, {lb.name: lb.id for lb in labels}, boxes)
        wanted = sum(len(bs) for bs in boxes.values())
        if ids:
            task.remove_annotations(ids=ids)
        left = len(task.get_annotations().shapes)
        if len(shapes) - left != len(ids):
            raise RuntimeError(
                f"asked CVAT to delete {len(ids)} boxes, it deleted {len(shapes) - left}"
            )
    log(f"deleted {len(ids)} boxes from task {task.id}; {wanted - len(ids)} had been changed, kept")
    return found


def pull(
    dataset: Path,
    *,
    project: str = "detection",
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Export the labels of the dataset's task (no images) into its labels/ folder."""
    from cvat_sdk.core.proxies.types import Location

    cfg = cfg or load_cvat_config()
    if project not in cfg.projects:
        raise RuntimeError(f"unknown project {project!r}; configured: {', '.join(cfg.projects)}")
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects[project], log)
        task = _task(client, dataset, project_id)
        for job in task.get_jobs():
            log(f"job {job.id}: stage {job.stage}, state {job.state}")
        out = export_path(dataset)
        out.parent.mkdir(parents=True, exist_ok=True)
        task.export_dataset(EXPORT_FORMAT, out, include_images=False, location=Location.LOCAL)
    log(f"saved the labels of task {task.id} to {out}")
    return out
