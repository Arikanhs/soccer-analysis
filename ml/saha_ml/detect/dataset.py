"""Labeled frames for scoring: a dataset folder from `saha sample-frames` (images/,
manifest.csv) plus a CVAT export ("CVAT for images 1.1", zipped) in its labels/ folder."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from saha_ml.detect.base import Box
from saha_ml.paths import data_dir

UNUSABLE_TAG = "unusable"  # frame-level tag in CVAT (configs/cvat.yaml): skip the frame


@dataclass(frozen=True)
class LabeledBox:
    label: str
    box: Box
    occluded: bool
    # Balls: the `in_play` attribute (docs/labeling.md), true for the match ball, false for a
    # spare one; None when the box doesn't carry it.
    in_play: bool | None = None


@dataclass(frozen=True)
class LabeledFrame:
    image: Path
    match_id: str
    boxes: tuple[LabeledBox, ...]
    frame: int | None = None  # frame number in data/videos/<match_id>/video.mp4


def parse_cvat_images_xml(xml_text: str) -> dict[str, tuple[LabeledBox, ...]]:
    """Boxes per image file name. Frames tagged `unusable` are left out."""
    root = ET.fromstring(xml_text)
    out: dict[str, tuple[LabeledBox, ...]] = {}
    for image in root.iter("image"):
        if any(tag.get("label") == UNUSABLE_TAG for tag in image.iter("tag")):
            continue
        out[image.get("name", "")] = tuple(
            LabeledBox(
                label=b.get("label", ""),
                box=Box(*(float(b.get(k, "nan")) for k in ("xtl", "ytl", "xbr", "ybr"))),
                occluded=b.get("occluded") == "1",
                in_play=_flag(b, "in_play"),
            )
            for b in image.iter("box")
        )
    return out


def _flag(box: ET.Element, name: str) -> bool | None:
    for a in box.iter("attribute"):
        if a.get("name") == name:
            return (a.text or "").strip().lower() == "true"
    return None


def latest_export(dataset: Path) -> Path:
    """The newest CVAT export in labels/ (file names carry the export date)."""
    exports = sorted((dataset / "labels").glob("*.zip"))
    if not exports:
        raise FileNotFoundError(f"no CVAT export (*.zip) in {dataset / 'labels'}")
    return exports[-1]


def load_labeled_frames(
    name: str, *, forbidden_matches: Collection[str] = ()
) -> list[LabeledFrame]:
    """Labeled frames of data/datasets/<name>. Raises if a frame comes from a forbidden match
    (the golden matches must never be used to choose or tune a model)."""
    dataset = data_dir() / "datasets" / name
    with zipfile.ZipFile(latest_export(dataset)) as z:
        labels = parse_cvat_images_xml(z.read("annotations.xml").decode("utf-8"))
    frames: list[LabeledFrame] = []
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["match_id"] in forbidden_matches:
                raise ValueError(f"{name} has frames from {row['match_id']}, a golden match")
            file_name = Path(row["image"]).name
            if file_name in labels:
                frame = int(row["frame"]) if row.get("frame") else None
                frames.append(
                    LabeledFrame(dataset / row["image"], row["match_id"], labels[file_name], frame)
                )
    if not frames:
        raise ValueError(f"no labeled frames in {dataset}")
    return frames
