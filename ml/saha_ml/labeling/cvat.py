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
from saha_ml.paths import dataset_dir, repo_root

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PREFILL_FILE = "prefill.json"  # `saha detect prefill` or `saha ball prefill` writes it
# Pitch keypoints placed for the captain to check: {"images": {image: [{"label", "xy",
# "occluded"?}]}}. Uploaded with `saha cvat prefill-points`, a job at a time.
POINTS_PREFILL_FILE = "prefill_points.json"
EXPORT_FORMAT = "CVAT for images 1.1"  # what saha_ml.detect.dataset reads
# Ball clips keep their tracks (keyframes, outside) in CVAT's video format; frames.json next
# to the export maps the task's frame numbers to image names.
CLIPS_EXPORT_FORMAT = "CVAT for video 1.1"
CLIPS_KIND = "ball-clips"  # dataset.json "kind" of `saha ball sample-clips` datasets
PITCH_KIND = "pitch-keypoints"  # dataset.json "kind" of `saha sample-frames --pitch` datasets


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
    # Frames per CVAT job for frame datasets (None: CVAT's default, one job for the task)
    job_size: int | None = Field(default=None, ge=1)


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


def dataset_info(dataset: Path) -> dict[str, Any]:
    path = dataset / "dataset.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def default_project(info: dict[str, Any]) -> str:
    """The cvat.yaml project a dataset goes to unless --project says otherwise: ball clips to
    `ball`, pitch-keypoint frames to `pitch`, other frames (boxes) to `detection`."""
    return {CLIPS_KIND: "ball", PITCH_KIND: "pitch"}.get(info.get("kind", ""), "detection")


def clip_images(dataset: Path) -> list[list[str]]:
    """Image names of each clip of a ball-clips dataset, in frame order."""
    import csv

    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips: dict[str, list[tuple[int, str]]] = {}
    for r in rows:
        clips.setdefault(r["clip"], []).append((int(r["frame"]), Path(r["image"]).name))
    return [[name for _, name in sorted(v)] for _, v in sorted(clips.items())]


def ball_tracks(
    record: dict[str, Any], frames: dict[str, int], clips: list[list[str]], label_id: int
) -> list[dict[str, Any]]:
    """One CVAT track per clip from a ball prefill record. A keyframe where the ball path, a
    ball model or the detector saw the ball or it was placed by eye, nothing where the path filled a gap
    (CVAT fills in between keyframes in a straight line, as the ball step does) except at a
    clip's first and last frame, and `outside` where the ball is unknown or was judged hidden
    by eye. Each track ends after its clip's last frame, so it never runs into the
    next clip."""
    n_frames = len(frames)
    tracks = []
    for names in clips:
        shapes: list[dict[str, Any]] = []
        last: list[float] | None = None
        visible = False
        for k, name in enumerate(names):
            p = record["images"][name]
            edge = k in (0, len(names) - 1)
            if p["state"] in ("seen", "model", "detector", "visual") or (
                p["state"] == "filled" and edge
            ):
                last = [p["x"], p["y"]]
                shapes.append(_point(frames[name], last, outside=False))
                visible = True
            elif p["state"] in ("none", "hidden") and visible:
                assert last is not None
                shapes.append(_point(frames[name], last, outside=True))
                visible = False
        if not shapes:
            continue
        after = frames[names[-1]] + 1
        if visible and after < n_frames:
            assert last is not None
            shapes.append(_point(after, last, outside=True))
        tracks.append(
            {
                "frame": shapes[0]["frame"],
                "label_id": label_id,
                "group": 0,
                "source": "auto",
                "attributes": [],
                "shapes": shapes,
            }
        )
    return tracks


def _point(frame: int, xy: list[float], *, outside: bool) -> dict[str, Any]:
    return {
        "type": "points",
        "frame": frame,
        "points": list(xy),
        "outside": outside,
        "occluded": False,
        "z_order": 0,
        "rotation": 0.0,
        "attributes": [],
    }


def _upload_ball_prefill(
    client: Any, task: Any, project_id: int, record: dict[str, Any], clips: list[list[str]]
) -> int:
    from cvat_sdk.api_client import models

    frames = {Path(f.name).name: i for i, f in enumerate(task.get_frames_info())}
    labels = {lb.name: lb.id for lb in client.projects.retrieve(project_id).get_labels()}
    if "ball" not in labels:
        raise RuntimeError("the CVAT project has no `ball` label")
    tracks = [
        models.LabeledTrackRequest(
            **{
                **t,
                "shapes": [
                    models.TrackedShapeRequest(**{**s, "type": models.ShapeType(s["type"])})
                    for s in t["shapes"]
                ],
            }
        )
        for t in ball_tracks(record, frames, clips, labels["ball"])
    ]
    task.set_annotations(models.LabeledDataRequest(tracks=tracks))
    saved = len(task.get_annotations().tracks)
    if saved != len(tracks):
        raise RuntimeError(f"uploaded {len(tracks)} ball tracks but CVAT has {saved}")
    return saved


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
    project: str | None = None,
    prefill: bool = False,
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Upload a dataset's images as one task, named after the dataset folder. With `prefill`,
    also upload its prefill.json (boxes, or for ball clips the ball as tracks), for the captain
    to correct. The project follows the dataset's kind (`default_project`); ball clips get one
    job per clip."""
    cfg = cfg or load_cvat_config()
    dataset = dataset_dir(dataset)
    info = dataset_info(dataset)
    clips = info.get("kind") == CLIPS_KIND
    project = project or default_project(info)
    if project not in cfg.projects:
        raise RuntimeError(f"unknown project {project!r}; configured: {', '.join(cfg.projects)}")
    images = dataset_images(dataset)
    record = None
    prefill_path = dataset / PREFILL_FILE
    if prefill:
        if not prefill_path.exists():
            command = "saha ball prefill" if clips else "saha detect prefill"
            raise RuntimeError(f"no {PREFILL_FILE}: run `{command} {dataset}` first")
        record = json.loads(prefill_path.read_text(encoding="utf-8"))
        if set(record["images"]) != {p.name for p in images}:
            raise RuntimeError(f"{PREFILL_FILE} doesn't cover exactly the dataset's images")
    elif prefill_path.exists():
        log(f"note: {dataset.name} has a {PREFILL_FILE}; pass --prefill to upload it")
    clip_names = clip_images(dataset) if clips else []
    if clips and any(len(c) != info["clip_frames"] for c in clip_names):
        raise RuntimeError("every clip must have clip_frames images (one CVAT job each)")
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects[project], log)
        name = dataset.name
        if any(t.name == name and t.project_id == project_id for t in client.tasks.list()):
            raise RuntimeError(f"a task named {name!r} already exists in that project")
        spec: dict[str, Any] = {"name": name, "project_id": project_id}
        if clips:
            spec["segment_size"] = info["clip_frames"]
        elif cfg.projects[project].job_size:
            spec["segment_size"] = cfg.projects[project].job_size
        task = client.tasks.create_from_data(
            spec=spec,
            resources=[str(p) for p in images],
            data_params={"image_quality": cfg.image_quality, "sorting_method": "natural"},
        )
        log(f"created task {name!r} (id {task.id}) with {len(images)} images")
        if clips:
            order = [Path(f.name).name for f in task.get_frames_info()]
            n = info["clip_frames"]
            if [order[i : i + n] for i in range(0, len(order), n)] != clip_names:
                raise RuntimeError("CVAT's frame order doesn't put each clip in one job")
            log(f"{len(clip_names)} clips, one job each")
        if record is not None and clips:
            saved = _upload_ball_prefill(client, task, project_id, record, clip_names)
            model = (record.get("model") or {}).get("name")
            path = f"the ball path with {model}'s dots" if model else "the ball path"
            log(f"pre-filled the ball as {saved} tracks, from {path} and the detector")
        elif record is not None:
            saved = _upload_prefill(client, task, project_id, record)
            log(f"pre-filled {saved} boxes from {record['candidate']['name']}")
    log(f"open it at {cfg.host}/tasks/{task.id}")
    return int(task.id)


def point_shapes(
    record: dict[str, Any], frames: dict[str, int], labels: list[Any]
) -> list[dict[str, Any]]:
    """CVAT points for a prefill_points.json `record`, one shape per keypoint. `frames`: image
    name -> the task's frame index; `labels`: the project's labels (id, name)."""
    by_name = {label.name: label for label in labels}
    shapes = []
    for image, points in record["images"].items():
        if image not in frames:
            raise RuntimeError(f"{image} is not in the task")
        for point in points:
            label = by_name.get(point["label"])
            if label is None:
                raise RuntimeError(f"label {point['label']!r} is not in the CVAT project")
            shapes.append(
                {
                    "type": "points",
                    "frame": frames[image],
                    "label_id": label.id,
                    "points": [float(v) for v in point["xy"]],
                    "occluded": bool(point.get("occluded", False)),
                    "z_order": 0,
                    "source": "auto",
                    "attributes": [],
                }
            )
    return shapes


def _untouched(job: Any) -> bool:
    """Nobody has started the job: still `new`, and no labels in it."""
    state = str(getattr(job.state, "value", job.state))
    labels = job.get_annotations()
    return state == "new" and not (labels.shapes or labels.tags or labels.tracks)


def prefill_points(
    dataset: Path, *, cfg: CvatConfig | None = None, log: Callable[[str], None] = print
) -> int:
    """Upload a pitch dataset's prefill_points.json into its CVAT task, job by job: into each
    job that has points in the file and that nobody has started. Jobs already pre-filled or
    being labeled are left alone, so this can run again as more frames get pre-filled."""
    from cvat_sdk.api_client import models
    from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction

    cfg = cfg or load_cvat_config()
    dataset = dataset_dir(dataset)
    if dataset_info(dataset).get("kind") != PITCH_KIND:
        raise RuntimeError(f"{dataset.name} isn't a pitch keypoint dataset (`--pitch`)")
    path = dataset / POINTS_PREFILL_FILE
    if not path.exists():
        raise RuntimeError(f"{dataset.name} has no {POINTS_PREFILL_FILE}")
    record = json.loads(path.read_text(encoding="utf-8"))
    total = 0
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects["pitch"], log)
        task = _task(client, dataset, project_id)
        frames = {Path(f.name).name: i for i, f in enumerate(task.get_frames_info())}
        shapes = point_shapes(record, frames, client.projects.retrieve(project_id).get_labels())
        for job in sorted(task.get_jobs(), key=lambda j: j.start_frame):
            mine = [s for s in shapes if job.start_frame <= s["frame"] <= job.stop_frame]
            if not mine:
                continue
            where = f"job {job.id} (frames {job.start_frame}-{job.stop_frame})"
            if not _untouched(job):
                log(f"{where}: already pre-filled or started, left alone")
                continue
            request = [
                models.LabeledShapeRequest(**{**s, "type": models.ShapeType(s["type"])})
                for s in mine
            ]
            job.update_annotations(
                models.PatchedLabeledDataRequest(shapes=request),
                action=AnnotationUpdateAction.CREATE,
            )
            saved = len(job.get_annotations().shapes)
            if saved != len(mine):
                raise RuntimeError(f"{where}: uploaded {len(mine)} points but CVAT has {saved}")
            log(f"{where}: pre-filled {saved} points")
            total += saved
    return total


def export_path(dataset: Path, now: datetime | None = None, *, video: bool = False) -> Path:
    """labels/cvat-images-1.1_<UTC time>.zip (ball clips: cvat-video-1.1_...): names sort by
    time, so the newest is last."""
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H%M%SZ")
    kind = "video" if video else "images"
    return dataset / "labels" / f"cvat-{kind}-1.1_{stamp}.zip"


def jobs_path(export: Path) -> Path:
    """Beside an export: its task's jobs (stage, state) when it was pulled."""
    return export.with_suffix(".jobs.json")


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
    project: str | None = None,
    cfg: CvatConfig | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Export the labels of the dataset's task (no images) into its labels/ folder. Ball
    clips are exported in the video format, with frames.json mapping frames to images. Each
    job's stage and state go beside the export (`jobs_path`), so a reader can tell whether the
    labels were finished when they were pulled."""
    from cvat_sdk.core.proxies.types import Location

    cfg = cfg or load_cvat_config()
    dataset = dataset_dir(dataset)
    info = dataset_info(dataset)
    clips = info.get("kind") == CLIPS_KIND
    project = project or default_project(info)
    if project not in cfg.projects:
        raise RuntimeError(f"unknown project {project!r}; configured: {', '.join(cfg.projects)}")
    with _client(cfg) as client:
        project_id = ensure_project(client, cfg.projects[project], log)
        task = _task(client, dataset, project_id)
        jobs = []
        for job in task.get_jobs():
            log(f"job {job.id}: stage {job.stage}, state {job.state}")
            jobs.append(
                {
                    "id": job.id,
                    "stage": str(getattr(job.stage, "value", job.stage)),
                    "state": str(getattr(job.state, "value", job.state)),
                    "updated": str(job.updated_date),
                    "frames": [job.start_frame, job.stop_frame],
                }
            )
        out = export_path(dataset, video=clips)
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt = CLIPS_EXPORT_FORMAT if clips else EXPORT_FORMAT
        task.export_dataset(fmt, out, include_images=False, location=Location.LOCAL)
        jobs_path(out).write_text(json.dumps({"task": task.id, "jobs": jobs}, indent=1) + "\n")
        if clips:
            names = [Path(f.name).name for f in task.get_frames_info()]
            (out.parent / "frames.json").write_text(json.dumps(names, indent=0) + "\n")
    log(f"saved the labels of task {task.id} to {out}")
    return out
