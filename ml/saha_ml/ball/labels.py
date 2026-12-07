"""Read the captain's ball labels on clips: the newest labels/cvat-video-1.1_*.zip export
(`saha cvat pull`), with labels/frames.json mapping CVAT's frame numbers to image names.

In CVAT's video format every frame of a track is listed, keyframes and the frames CVAT filled
in between them; frames marked outside (ball not visible) have no ball.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree


@dataclass(frozen=True)
class BallPoint:
    x: float
    y: float
    occluded: bool
    keyframe: bool  # placed by the captain (or the pre-fill) rather than filled in by CVAT


def parse_video_xml(xml: bytes, names: list[str]) -> dict[str, list[BallPoint]]:
    """Visible ball points per image name."""
    root = ElementTree.fromstring(xml)
    out: dict[str, list[BallPoint]] = {name: [] for name in names}
    for track in root.iter("track"):
        if track.get("label") != "ball":
            continue
        for p in track.iter("points"):
            if p.get("outside") == "1":
                continue
            frame = int(p.get("frame", "-1"))
            if not 0 <= frame < len(names):
                raise ValueError(f"frame {frame} is outside the task's {len(names)} frames")
            first = p.get("points", "").split(";")[0]
            x, y = (float(v) for v in first.split(","))
            out[names[frame]].append(
                BallPoint(x, y, p.get("occluded") == "1", p.get("keyframe") == "1")
            )
    return out


def latest_clips_export(dataset: Path) -> Path:
    exports = sorted((dataset / "labels").glob("cvat-video-1.1_*.zip"))
    if not exports:
        raise FileNotFoundError(f"{dataset.name}: no labels yet; run `saha cvat pull {dataset}`")
    return exports[-1]


def load_ball_labels(dataset: Path) -> dict[str, BallPoint | None]:
    """The ball in every image of a labeled clips dataset, or None where it isn't visible.
    Two visible balls in one frame are an error: only the match ball is labeled."""
    names = json.loads((dataset / "labels" / "frames.json").read_text())
    with zipfile.ZipFile(latest_clips_export(dataset)) as z:
        xml = z.read("annotations.xml")
    points = parse_video_xml(xml, names)
    double = sorted(n for n, ps in points.items() if len(ps) > 1)
    if double:
        raise ValueError(f"two balls labeled in {len(double)} frames, e.g. {double[:3]}")
    return {n: (ps[0] if ps else None) for n, ps in points.items()}
