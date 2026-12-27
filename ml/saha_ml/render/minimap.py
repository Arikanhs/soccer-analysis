"""`saha render minimap <match>`: review video of pitch registration (M3).

On top, the match video with the pitch lines where the fitted camera puts them (yellow; red on
a flagged frame, where the camera was carried too long without keypoints of its own), and the
people the track stage kept: boxes coloured by role (by team, in its shirt colour, once the teams
stage has run) if the positions stage keeps them on the turf, grey if it drops them. Below, the
pitch from above:

- the turf the camera sees (lighter), and the camera at the near boards;
- each person kept on the turf as a dot coloured by role, or by team in its shirt colour with a
  ring round a keeper, with their track number (and a letter for each piece after a cut), where
  the smoothed track puts them (positions stage): filled where
  placed by the feet, hollow where placed by the head (rough: feet at the near boards or out of
  frame);
- each person dropped as a small grey cross where they were placed (behind the boards, in the
  stands);
- the ball (yellow; hollow where filled in across a gap) with its last second; in the air, a
  big yellow ring on the straight line from where it left the turf to where it came back, or,
  where its landing wasn't seen, the camera's line of sight to it, dashed (it is somewhere on
  that line); a big grey ring where it wasn't seen, between sightings.

Written to data/matches/<id>/review/minimap[_<start>s].mp4, at `render.width` pixels wide
(configs/track.yaml). Needs the camera-fit and positions stages; uses the teams stage's if it is
newer than the positions."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.media import MediaError, tool
from saha_ml.quality.run import match_dir
from saha_ml.render.tracks import ROLE_COLOURS, _clock

LINES = (0, 220, 255)
LINES_FLAGGED = (0, 0, 255)
DROPPED = (150, 150, 150)
BALL = (0, 230, 255)
BALL_LOST = (200, 200, 200)
FILLED = (255, 255, 255)
BACKGROUND = (32, 32, 32)
TURF = (40, 70, 40)
SEEN = (60, 115, 60)
MARKINGS = (225, 225, 225)
KEEPER_RING = (0, 160, 255)
MARGIN_M = 3.0  # drawn around the pitch, so people just outside it show
FEET = ("on_turf",)
LEGEND_PX = 40  # under the pitch
LEGEND = (
    "people: dot placed by the feet   ring: by the head (rough)   grey x: dropped (not on the "
    "turf)   light: what the camera sees",
    "ball: yellow dot on the turf   white ring: filled in by the tracker   big yellow ring: in "
    "the air   dashed line: in the air, somewhere on it (camera's line of sight)   big grey "
    "ring: not seen (between sightings)",
)


def _dashed(
    img: np.ndarray, a: Any, b: Any, colour: tuple[int, int, int], dash: int = 7, gap: int = 5
) -> None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = float(np.hypot(*(b - a)))
    for s in np.arange(0.0, n, dash + gap):
        p = a + (b - a) * s / max(n, 1e-9)
        q = a + (b - a) * min(s + dash, n) / max(n, 1e-9)
        ends = [tuple(np.round(e).astype(int).tolist()) for e in (p, q)]
        cv2.line(img, ends[0], ends[1], colour, 1, cv2.LINE_AA)


class Minimap:
    """The pitch from above, `width` pixels wide."""

    def __init__(
        self, pitch, width: int, teams: dict[str, tuple[int, int, int]] | None = None
    ) -> None:
        self.pitch = pitch
        self.scale = width / (pitch.length + 2 * MARGIN_M)
        self.width = width
        self.legend_px = LEGEND_PX + (18 if teams else 0)
        self.height = round((pitch.width + 2 * MARGIN_M) * self.scale / 2) * 2 + 24 + self.legend_px
        self.base = np.full((self.height, width, 3), BACKGROUND, np.uint8)
        cv2.fillPoly(self.base, [self.px(pitch.boards())], TURF, cv2.LINE_AA)
        rows = list(LEGEND)
        for row, text in enumerate(rows):
            cv2.putText(
                self.base, text, (6, self.height - self.legend_px + 16 + 16 * row),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA,
            )  # fmt: skip
        if teams:  # a row of swatches: each team in its shirt colour, a keeper's ring
            y, x = self.height - 10, 6
            for name, colour in (*teams.items(), ("keeper", None)):
                c = (x + 6, y - 4)
                if colour is None:
                    cv2.circle(self.base, c, 6, (200, 200, 200), -1, cv2.LINE_AA)
                    cv2.circle(self.base, c, 9, KEEPER_RING, 2, cv2.LINE_AA)
                else:
                    _dot(self.base, c, colour, True)
                label = f"team {name}" if name in ("A", "B") else name
                cv2.putText(
                    self.base, label, (x + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 200, 200), 1, cv2.LINE_AA,
                )  # fmt: skip
                x += 30 + 9 * len(label)
        self.lines = [self.px(line) for line in pitch.markings()]

    def px(self, xy) -> np.ndarray | tuple[int, int]:
        """Meters -> pixels; the near boards at the bottom, x = 0 on the left."""
        a = np.asarray(xy, float)
        u = (a[..., 0] + MARGIN_M) * self.scale
        v = 24 + (self.pitch.width + MARGIN_M - a[..., 1]) * self.scale
        out = np.round(np.stack([u, v], -1)).astype(np.int32)
        return tuple(int(c) for c in out) if out.ndim == 1 else out


def _dot(img: np.ndarray, c: Any, colour: tuple[int, int, int], filled: bool) -> None:
    """A person's dot, ringed in a contrasting grey so a black or a white shirt shows."""
    light = sum(colour) > 3 * 128
    cv2.circle(img, c, 6, colour, -1 if filled else 2, cv2.LINE_AA)
    cv2.circle(img, c, 7, (60, 60, 60) if light else (190, 190, 190), 1, cv2.LINE_AA)


def _name(track: int, piece: int) -> str:
    """A track's number, with a letter for each piece after a cut: 283, 283b, 283c."""
    return str(track) + ("" if not piece else chr(ord("a") + piece))


def _footprint(params: np.ndarray, m, size: tuple[int, int], n: int = 24) -> np.ndarray:
    """The turf the camera sees, as a polygon in meters: the image's edge on the turf, cut at
    60 m from the camera where a ray goes over the horizon or far."""
    from saha_ml.pitch.geometry import rotation, to_pitch

    w, h = size
    t = np.linspace(0, 1, n, endpoint=False)
    edge = np.concatenate(
        [
            np.column_stack([t * w, np.zeros(n)]),
            np.column_stack([np.full(n, w - 1.0), t * h]),
            np.column_stack([(1 - t) * w, np.full(n, h - 1.0)]),
            np.column_stack([np.zeros(n), (1 - t) * h]),
        ]
    )
    ground, hits = to_pitch(edge, params, m)
    c = np.asarray(m.position[:2])
    far = 60.0
    rel = ground - c
    dist = np.hypot(rel[:, 0], rel[:, 1])
    bad = ~hits | (dist > far)
    if bad.any():  # over the horizon: the ray's direction on the turf, 60 m out
        r = rotation(*params[:3])
        f = np.exp(params[3])
        ray = np.column_stack([(edge - np.asarray(m.centre)) / f, np.ones(len(edge))])
        world = ray @ r  # R^T @ ray, per row
        direction = world[:, :2] / np.maximum(np.hypot(world[:, 0], world[:, 1]), 1e-9)[:, None]
        ground[bad] = c + far * direction[bad]
    return ground


def render_minimap(
    match_id: str,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.ingest.sampler import read_frame
    from saha_ml.pitch.fit import load_camera_fit
    from saha_ml.pitch.geometry import load_pitch_geometry, project
    from saha_ml.pitch.positions import BALL as BALL_FILE
    from saha_ml.pitch.positions import load_people, positions_dir
    from saha_ml.team.assign import load_teams, team_colours
    from saha_ml.track.config import load_track_config
    from saha_ml.track.tracking import track_dir

    meta = load_ingested(match_id)
    fps = meta.video.fps_value
    size = (meta.video.width, meta.video.height)
    fit = load_camera_fit(match_id)
    if fit is None:
        raise RuntimeError(f"{match_id}: no camera fit; run the camera-fit stage")
    pitch = load_pitch_geometry()
    people_t = load_people(match_id)
    tracks_t = pq.read_table(track_dir(match_id) / "tracks.parquet")
    if people_t.num_rows != tracks_t.num_rows:
        raise RuntimeError(f"{match_id}: positions are older than the tracks; rerun the stage")
    n = len(fit.params)
    first = 0 if start_s is None else round(start_s * fps)
    last = n if duration_s is None else first + round(duration_s * fps)
    first, last = max(first, 0), min(last, n)
    if last <= first:
        raise RuntimeError("nothing in that time range")

    frame_col = people_t["frame"].to_numpy()
    rows = np.flatnonzero((frame_col >= first) & (frame_col < last))
    p = people_t.take(rows).to_pydict()
    t = tracks_t.take(rows).to_pydict()
    people: dict[int, list[dict]] = defaultdict(list)
    pieces = p.get("piece") or [0] * len(p["frame"])  # older positions have no pieces
    teams = load_teams(match_id, people_t.num_rows)
    team_bgr: dict[str, tuple[int, int, int]] | None = None
    box_team: list[str | None] = [None] * len(p["frame"])
    roles = p["role"]
    if teams is not None:
        boxes_t, info = teams
        tb = boxes_t.take(rows).to_pydict()
        pieces, box_team = tb["piece"], tb["team"]
        roles = [r if q is None else q for r, q in zip(p["role"], tb["role"], strict=True)]
        team_bgr = {name: rgb[::-1] for name, rgb in team_colours(info).items()}
        log(f"{match_id}: people coloured by team (teams stage)")
    for i, f in enumerate(p["frame"]):
        people[f].append(
            {
                "track": _name(p["track_id"][i], pieces[i]),
                "role": roles[i],
                "team": box_team[i],
                "xy": (p["x_m"][i], p["y_m"][i]),
                "status": p["status"][i],
                "kept": p["kept"][i],
                "box": (t["x1"][i], t["y1"][i], t["x2"][i], t["y2"][i]),
            }
        )
    b = pq.read_table(positions_dir(match_id) / BALL_FILE).to_pydict()
    air = b.get("in_air") or [False] * len(b["frame"])
    seen = b.get("seen") or [True] * len(b["frame"])
    balls = {
        f: (x, y, filled, up, lost)
        for f, x, y, filled, up, lost in zip(
            b["frame"], b["x_m"], b["y_m"], b["interpolated"], air,
            [not v for v in seen], strict=True,
        )
        if first - fps <= f < last and x is not None and np.isfinite(x)
    }  # fmt: skip
    sights = {
        f: line
        for f, *line in zip(
            b["frame"], *(b.get(f"sight_{c}_m") or [None] * len(b["frame"])
                          for c in ("x0", "y0", "x1", "y1")), strict=True,
        )
        if first <= f < last and line[0] is not None and np.isfinite(line[0])
    }  # fmt: skip

    w = load_track_config().render.width
    scale = w / size[0]
    h = round(size[1] * scale / 2) * 2
    mini = Minimap(pitch, w, team_bgr)
    out_h = h + mini.height
    markings = pitch.markings()
    marks_xyz = np.concatenate([np.column_stack([ln, np.zeros(len(ln))]) for ln in markings])
    marks_split = np.cumsum([len(ln) for ln in markings])[:-1]

    out_dir = match_dir(match_id) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if start_s is None and duration_s is None else f"_{round(first / fps)}s"
    out_path = out_dir / f"minimap{suffix}.mp4"
    tmp_path = out_dir / f"minimap{suffix}.tmp.mp4"
    cmd = [
        tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{out_h}", "-r", meta.video.fps,
        "-i", "-",
        "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(tmp_path),
    ]  # fmt: skip
    capture = cv2.VideoCapture(str(video_dir(match_id) / meta.video.path))
    started = time.monotonic()
    shown: list[dict] = []
    trail = max(1, round(fps))
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        assert proc.stdin is not None
        try:
            image = read_frame(capture, first)
            for frame in range(first, last):
                if frame > first:
                    ok, image = capture.read()
                    if not ok:
                        break
                if frame in people:  # between tracked frames, keep the last people
                    shown = people[frame]
                video = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                board = mini.base.copy()
                mi = int(fit.which[frame])
                params = fit.params[frame]
                flagged = bool(fit.flagged[frame])
                if mi >= 0 and np.isfinite(params).all():
                    m = fit.mountings[mi]
                    seen = mini.px(_footprint(params, m, size))
                    cv2.fillPoly(board, [seen], SEEN, cv2.LINE_AA)
                    board[-mini.legend_px :] = mini.base[
                        -mini.legend_px :
                    ]  # the legend stays readable
                    uv, front = project(marks_xyz, params, m)
                    colour = LINES_FLAGGED if flagged else LINES
                    for line, ok_ in zip(
                        np.split(uv * scale, marks_split),
                        np.split(front, marks_split),
                        strict=True,
                    ):
                        runs = np.split(np.arange(len(ok_)), np.flatnonzero(np.diff(ok_)) + 1)
                        pts = [
                            np.round(line[r]).astype(np.int32)
                            for r in runs
                            if len(r) > 1 and ok_[r[0]]
                        ]
                        cv2.polylines(video, pts, False, colour, 1, cv2.LINE_AA)
                    cv2.drawMarker(
                        board,
                        mini.px(m.position[:2]),
                        (255, 255, 255),
                        cv2.MARKER_TRIANGLE_UP,
                        12,
                        2,
                    )
                for line in mini.lines:
                    cv2.polylines(board, [line], False, MARKINGS, 1, cv2.LINE_AA)
                for r in shown:
                    if team_bgr is not None and r["team"] in team_bgr:
                        colour = team_bgr[r["team"]] if r["kept"] else DROPPED
                    else:
                        colour = (
                            ROLE_COLOURS.get(r["role"], (255, 255, 255)) if r["kept"] else DROPPED
                        )
                    x1, y1, x2, y2 = (round(v * scale) for v in r["box"])
                    cv2.rectangle(video, (x1, y1), (x2, y2), colour, 1 if not r["kept"] else 2)
                    x, y = r["xy"]
                    if x is None or not np.isfinite(x):
                        continue
                    c = mini.px((x, y))
                    if not r["kept"]:
                        cv2.drawMarker(board, c, DROPPED, cv2.MARKER_TILTED_CROSS, 8, 1)
                        continue
                    by_feet = r["status"] in FEET
                    if team_bgr is not None and r["team"] in team_bgr:
                        _dot(board, c, colour, by_feet)
                        if r["role"] == "goalkeeper":
                            cv2.circle(board, c, 10, KEEPER_RING, 2, cv2.LINE_AA)
                        text = (230, 230, 230)
                    else:
                        cv2.circle(board, c, 6, colour, -1 if by_feet else 2, cv2.LINE_AA)
                        text = colour
                    cv2.putText(
                        board, str(r["track"]), (c[0] + 7, c[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, text, 1, cv2.LINE_AA,
                    )  # fmt: skip
                path = [balls[f] for f in range(frame - trail, frame + 1) if f in balls]
                if len(path) > 1:
                    pts = mini.px(np.array([(x, y) for x, y, *_ in path]))
                    cv2.polylines(board, [pts], False, BALL, 1, cv2.LINE_AA)
                if frame in sights:  # in the air, can't be placed: somewhere on this line
                    x0, y0, x1, y1 = sights[frame]
                    _dashed(board, mini.px((x0, y0)), mini.px((x1, y1)), BALL)
                if frame in balls:
                    x, y, filled, up, lost = balls[frame]
                    if lost:  # not seen: somewhere near the line between where it was last and next
                        cv2.circle(board, mini.px((x, y)), 8, BALL_LOST, 2, cv2.LINE_AA)
                    elif (
                        up
                    ):  # in the air: on the line from where it left the turf to where it landed
                        cv2.circle(board, mini.px((x, y)), 8, BALL, 2, cv2.LINE_AA)
                    else:
                        cv2.circle(
                            board, mini.px((x, y)), 5, FILLED if filled else BALL,
                            1 if filled else -1, cv2.LINE_AA,
                        )  # fmt: skip
                conf = float(fit.confidence[frame])
                text = (
                    f"{_clock(frame / fps)}  frame {frame}  camera confidence {conf:.2f}"
                    + ("  FLAGGED" if flagged else "")
                    + ("" if mi >= 0 else "  no camera")
                )
                cv2.putText(
                    board, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    LINES_FLAGGED if flagged or mi < 0 else (255, 255, 255), 1, cv2.LINE_AA,
                )  # fmt: skip
                proc.stdin.write(np.ascontiguousarray(np.vstack([video, board])).tobytes())
        finally:
            capture.release()
            proc.stdin.close()
            code = proc.wait()
        if code != 0:
            errors.seek(0)
            raise MediaError(f"ffmpeg failed: {errors.read().decode(errors='replace')[-800:]}")
    tmp_path.replace(out_path)
    log(f"rendered {(last - first) / fps:.0f} s in {time.monotonic() - started:.0f} s: {out_path}")
    return out_path
