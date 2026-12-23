"""Read the captain's pitch keypoint labels: the newest labels/cvat-images-1.1_*.zip export of a
pitch-keypoints dataset (`saha cvat pull`), one point per keypoint per frame at most."""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree


@dataclass(frozen=True)
class KeypointLabel:
    x: float
    y: float
    occluded: bool


Labels = dict[str, KeypointLabel]  # keypoint name -> its label, in one frame


def latest_export(dataset: Path) -> Path:
    exports = sorted((dataset / "labels").glob("cvat-images-1.1_*.zip"))
    if not exports:
        raise FileNotFoundError(f"{dataset.name}: no labels yet; run `saha cvat pull {dataset}`")
    return exports[-1]


def parse_images_xml(xml: bytes, names: Sequence[str]) -> dict[str, Labels]:
    """Every image's keypoints, by image file name. A label that isn't a configured keypoint,
    a keypoint twice in one frame, or a shape other than a single point is an error."""
    known = set(names)
    out: dict[str, Labels] = {}
    for image in ElementTree.fromstring(xml).iter("image"):
        name = Path(image.get("name", "")).name
        points: Labels = {}
        for shape in image:
            label = shape.get("label", "")
            if shape.tag == "tag":
                continue
            if shape.tag != "points" or ";" in shape.get("points", ""):
                raise ValueError(f"{name}: {label} is a {shape.tag}, not a single point")
            if label not in known:
                raise ValueError(f"{name}: {label!r} is not a keypoint of the pitch config")
            if label in points:
                raise ValueError(f"{name}: {label} labeled twice")
            x, y = (float(v) for v in shape.get("points", "").split(","))
            points[label] = KeypointLabel(x, y, shape.get("occluded") == "1")
        out[name] = points
    return out


def load_keypoint_labels(dataset: Path, names: Sequence[str]) -> dict[str, Labels]:
    """The labels of every image of the dataset's newest export."""
    with zipfile.ZipFile(latest_export(dataset)) as z:
        return parse_images_xml(z.read("annotations.xml"), names)
