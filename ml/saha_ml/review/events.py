"""`saha review events <match>`: a local page to check the events stage's touches against the video;
`saha review passes <match>`: the same for passes alone (labels/passes.json).

A few fixed windows of the match (`review` in configs/events.yaml: spread by time only, never
picked by the predictions) open pre-filled with the stage's touches and "out" ends. The captain
deletes the wrong ones, adds the missed ones at the right moment, and sets each touch's team,
player (ours) and action (pass, shot, other). Every change saves at once to
data/matches/<id>/labels/events.json, the answer key of `saha events eval`.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PAGE = Path(__file__).with_name("events.html")
PASS_PAGE = Path(__file__).with_name("passes.html")
CHUNK = 4 << 20  # bytes per range answer


def open_labels(match_id: str, log: Callable[[str], None] = print) -> dict[str, Any]:
    """The saved labels, or new ones: windows picked and pre-filled from the events stage."""
    from saha_ml.events.config import load_events_config
    from saha_ml.events.labels import load_labels, pick_windows, prefill, save_labels
    from saha_ml.events.run import SUMMARY, events_dir
    from saha_ml.identity.roster import load_roster
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.team.assign import teams_dir
    from saha_ml.team.check import our_letter

    doc = load_labels(match_id)
    if doc is not None:
        return doc
    if not (events_dir(match_id) / SUMMARY).exists():
        raise RuntimeError(
            f"{match_id}: run the events stage first (saha run-match {match_id} --stage events)"
        )
    cfg = load_events_config()
    video = load_ingested(match_id).video
    sides = json.loads((teams_dir(match_id) / "teams.json").read_text()).get("sides") or {}
    half = sides.get("halftime_frame")
    windows = pick_windows(
        video.duration_s, half / video.fps_value if half else None, cfg, match_id
    )
    ours = our_letter(match_id) or ""
    roster = {p["name"] for p in load_roster()}
    doc = {
        "match_id": match_id,
        "windows": windows,
        "items": prefill(match_id, windows, ours, roster),
    }
    save_labels(match_id, doc)
    log(
        f"{match_id}: {len(windows)} windows, {len(doc['items'])} items pre-filled from the events stage"
    )
    return doc


def open_pass_labels(match_id: str, log: Callable[[str], None] = print) -> dict[str, Any]:
    """The saved pass labels, or new ones: the touch check's windows and the passes in it where
    the captain checked touches (their work kept), else the windows picked and pre-filled with
    the events stage's passes."""
    from saha_ml.events.labels import (
        load_labels,
        load_passes,
        passes_from_touches,
        passes_path,
        prefill_passes,
        save_labels,
    )  # fmt: skip
    from saha_ml.identity.roster import load_roster
    from saha_ml.team.check import our_letter

    doc = load_passes(match_id)
    if doc is not None:
        return doc
    touches = load_labels(match_id)
    checked = touches is not None and any(w.get("done") for w in touches["windows"])
    if checked:
        windows = [{"start_s": w["start_s"], "end_s": w["end_s"], "done": False}
                   for w in touches["windows"]]  # fmt: skip
        items = passes_from_touches(touches)
        how = "from the captain's touch check"
    else:
        windows = [
            {"start_s": w["start_s"], "end_s": w["end_s"], "done": False}
            for w in open_labels(match_id, log)["windows"]
        ]
        roster = {p["name"] for p in load_roster()}
        items = prefill_passes(match_id, windows, our_letter(match_id) or "", roster)
        how = "from the events stage"
    doc = {"match_id": match_id, "windows": windows, "items": items}
    save_labels(match_id, doc, passes_path(match_id))
    log(f"{match_id}: {len(windows)} windows, {len(items)} passes pre-filled {how}")
    return doc


def boxes_of(match_id: str, items: list[dict[str, Any]]) -> dict[str, list[float]]:
    """The box of the player each pre-filled touch (or pass's kick) went to, in video pixels
    (drawn on the page)."""
    import pyarrow.parquet as pq

    from saha_ml.events.run import TOUCHES, events_dir
    from saha_ml.quality.run import match_dir

    touches = pq.read_table(events_dir(match_id) / TOUCHES, columns=["t", "row"]).to_pylist()
    by_t = {round(t["t"], 2): t["row"] for t in touches}
    rows = {
        by_t[i["t"]]: i["id"]
        for i in items
        if i["source"] in ("auto", "touches") and by_t.get(i["t"], -1) >= 0
    }
    if not rows:
        return {}
    track = pq.read_table(
        match_dir(match_id) / "track" / "tracks.parquet", columns=["x1", "y1", "x2", "y2"]
    )
    out = {}
    for row, item in rows.items():
        out[item] = [round(float(track[c][row].as_py()), 1) for c in ("x1", "y1", "x2", "y2")]
    return out


def serve(match_id: str, *, port: int = 8771, open_browser: bool = True,
          log: Callable[[str], None] = print, passes: bool = False) -> None:  # fmt: skip
    """The touch check of a match, or with `passes` its pass check."""
    from saha_ml.events.labels import (
        check_items,
        check_passes,
        labels_path,
        passes_path,
        save_labels,
    )  # fmt: skip
    from saha_ml.identity.roster import load_roster
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.paths import data_dir

    ing = load_ingested(match_id)
    video_path = data_dir() / "videos" / match_id / ing.video.path
    doc = open_pass_labels(match_id, log) if passes else open_labels(match_id, log)
    check = check_passes if passes else check_items
    path = passes_path(match_id) if passes else labels_path(match_id)
    roster = [p["name"] for p in load_roster()]
    boxes = boxes_of(match_id, doc["items"])
    lock = threading.Lock()
    page = (PASS_PAGE if passes else PAGE).read_bytes()
    size = video_path.stat().st_size
    golden = match_id in set(golden_matches())

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any) -> None:
            self._send(
                HTTPStatus.OK, json.dumps(data, ensure_ascii=False).encode(), "application/json"
            )

        def _video(self) -> None:
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            start = int(m.group(1)) if m and m.group(1) else 0
            end = int(m.group(2)) if m and m.group(2) else size - 1
            end = min(end, start + CHUNK - 1, size - 1)
            with video_path.open("rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if m else HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if m:
                self.send_header("Content-Range", f"bytes {start}-{start + len(body) - 1}/{size}")
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with lock:
                    self._json({
                        "match_id": match_id, "golden": golden, "fps": ing.video.fps_value,
                        "width": ing.video.width, "height": ing.video.height, "roster": roster,
                        "windows": doc["windows"], "items": doc["items"], "boxes": boxes,
                        "removed": doc.get("removed", []),
                        "saved_at": doc.get("saved_at"),
                    })  # fmt: skip
            elif self.path == "/video.mp4":
                self._video()
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                items = check(body["items"], set(roster))
                removed = check(body.get("removed", []), set(roster))
                done = [bool(d) for d in body["done"]]
                by = list(body.get("by") or [None] * len(done))
                with lock:
                    if len(done) != len(doc["windows"]) or len(by) != len(done):
                        raise ValueError("windows changed")
                    for w, d, b in zip(doc["windows"], done, by, strict=True):
                        w["done"] = d
                        if b in ("claude", "captain") and d:
                            w["by"] = b
                        else:
                            w.pop("by", None)
                    doc["items"] = items
                    doc["removed"] = removed
                    doc["saved_at"] = save_labels(match_id, doc, path)
                self._json({"saved_at": doc["saved_at"]})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"{match_id}: check the {'passes' if passes else 'touches'} at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
