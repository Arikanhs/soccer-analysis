"""Read the captain's ball labels on clips: the newest labels/cvat-video-1.1_*.zip export
(`saha cvat pull`), with labels/frames.json mapping CVAT's frame numbers to image names.

In CVAT's video format every frame of a track is listed, keyframes and the frames CVAT filled
in between them; frames marked outside (ball not visible) have no ball. Each track keeps its
source: "auto" for a pre-fill, "semi-auto" once the captain edits it, "manual" for points the
captain added. Where a frame has two balls, the captain's added one is kept (`one_ball`).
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
    source: str = ""  # its CVAT track's: "manual" where the captain added it


def parse_video_xml(xml: bytes, names: list[str]) -> dict[str, list[BallPoint]]:
    """Visible ball points per image name."""
    root = ElementTree.fromstring(xml)
    out: dict[str, list[BallPoint]] = {name: [] for name in names}
    for track in root.iter("track"):
        if track.get("label") != "ball":
            continue
        source = track.get("source", "")
        for p in track.iter("points"):
            if p.get("outside") == "1":
                continue
            frame = int(p.get("frame", "-1"))
            if not 0 <= frame < len(names):
                raise ValueError(f"frame {frame} is outside the task's {len(names)} frames")
            first = p.get("points", "").split(";")[0]
            x, y = (float(v) for v in first.split(","))
            out[names[frame]].append(
                BallPoint(x, y, p.get("occluded") == "1", p.get("keyframe") == "1", source)
            )
    return out


def latest_clips_export(dataset: Path) -> Path:
    exports = sorted((dataset / "labels").glob("cvat-video-1.1_*.zip"))
    if not exports:
        raise FileNotFoundError(f"{dataset.name}: no labels yet; run `saha cvat pull {dataset}`")
    return exports[-1]


def one_ball(points: list[BallPoint], same_click_px: float) -> BallPoint | None:
    """The ball of a frame from its visible points. Where there are several, the captain's
    added points (source "manual") win over the pre-fill's (the captain, 2026-12-29: "if there
    are 2 balls use the one I added"); several of those within `same_click_px` of their mean are
    one ball clicked twice, kept as their mean. Two balls apart are an error: only the match
    ball is labeled."""
    if len(points) <= 1:
        return points[0] if points else None
    added = [p for p in points if p.source == "manual"]
    if not added:
        raise ValueError(f"{len(points)} balls labeled, none added by the captain")
    if not _together(added, same_click_px):
        raise ValueError(f"{len(added)} balls added by the captain, apart")
    if len(added) == 1:
        return added[0]
    first = added[0]
    return BallPoint(
        sum(p.x for p in added) / len(added),
        sum(p.y for p in added) / len(added),
        all(p.occluded for p in added),
        True,
        first.source,
    )


def _together(points: list[BallPoint], px: float) -> bool:
    mx = sum(p.x for p in points) / len(points)
    my = sum(p.y for p in points) / len(points)
    return all((p.x - mx) ** 2 + (p.y - my) ** 2 <= px**2 for p in points)


def load_ball_labels(
    dataset: Path, same_click_px: float | None = None
) -> dict[str, BallPoint | None]:
    """The ball in every image of a labeled clips dataset, or None where it isn't visible
    (`one_ball` where a frame has several points; `labels.same_click_px` in ball.yaml)."""
    if same_click_px is None:
        from saha_ml.ball.config import load_ball_config

        same_click_px = load_ball_config().labels.same_click_px
    names = json.loads((dataset / "labels" / "frames.json").read_text())
    with zipfile.ZipFile(latest_clips_export(dataset)) as z:
        xml = z.read("annotations.xml")
    out: dict[str, BallPoint | None] = {}
    for name, ps in parse_video_xml(xml, names).items():
        try:
            out[name] = one_ball(ps, same_click_px)
        except ValueError as e:
            raise ValueError(f"{dataset.name}, {name}: {e}") from None
    return out
