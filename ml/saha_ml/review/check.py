"""`saha review check`: a local page to fix the captain's saved names that are likely wrong.

Per checked match, the items `saha_ml.identity.check` finds: two pieces with the same name on
screen at the same moment (the frame with both boxes, each piece's crops), and pieces that clearly
look like another player. Each piece can be given another name, sent to the opponents or put under
"two or more people"; an item can also be marked "same person" (the tracker followed one player
twice). Every answer is saved at once (labels/identities.json and labels/check.json). How each
player looks elsewhere on the same match is shown beside them. Served on localhost only.
"""

from __future__ import annotations

import json
import subprocess
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.identity.check import (
    NOT_OURS,
    TWO,
    apply_fix,
    find_suspects,
    load_check,
    mark_same_person,
)
from saha_ml.quality.run import match_dir

PAGE = Path(__file__).with_name("check.html")


def identities_page_running(match_id: str) -> bool:
    """Whether `saha review identities <match_id>` runs (its page would overwrite the labels)."""
    try:
        out = subprocess.run(["ps", "-ax", "-o", "command"], capture_output=True, text=True).stdout
    except OSError:
        return False
    return any("review identities" in line and match_id in line for line in out.splitlines())


def spread(rows: list[int], frames: np.ndarray, want: int) -> list[int]:
    """Up to `want` crop rows spread over time."""
    rows = sorted(rows, key=lambda r: int(frames[r]))
    if len(rows) <= want:
        return rows
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, want)]


def match_state(match_id: str, log: Callable[[str], None]) -> tuple[dict[str, Any], Any]:
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import load_crops
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_identity_config().check
    found = find_suspects(match_id)
    crops = load_crops(match_id)
    assert crops is not None
    frames = crops["frame"].to_numpy()
    rows, names, seconds = found["rows"], found["names"], found["seconds"]
    fps = found["fps"]
    shown = {k for it in found["items"] for k in it["pieces"]}
    strips = {k: spread(rows.get(k, []), frames, cfg.strip) for k in shown}
    wanted = {it["name"] for it in found["items"]} | {
        it["looks_like"] for it in found["items"] if it.get("looks_like")
    }
    refs: dict[str, list[int]] = {}
    for n in wanted:
        theirs = sorted(
            (k for k, v in names.items() if v == n and k not in shown and rows.get(k)),
            key=lambda k: -seconds.get(k, 0),
        )[: cfg.ref_pieces]
        refs[n] = [r for k in theirs for r in spread(rows[k], frames, 3)]
    times = {str(r): round(float(frames[r]) / fps, 1) for rs in strips.values() for r in rs}
    log(f"{match_id}: {len(found['items'])} names to check")
    state = {
        "id": match_id,
        "golden": match_id in set(golden_matches()),
        "items": found["items"],
        "names": {k: names.get(k) for k in shown},
        "seconds": {k: seconds.get(k) for k in shown},
        "strips": strips,
        "refs": refs,
        "times": times,
        "fps": fps,
        "answers": load_check(match_id).get("answers", {}),
        "moved": load_check(match_id).get("moved", {}),
    }
    return state, crops["jpeg"]


def frame_jpeg(match_id: str, frame: int, tracks: list[int], caps: dict[str, Any]) -> bytes:
    """The frame with the two pieces' boxes (1 orange, 2 blue), cropped around them."""
    import cv2
    import pyarrow.parquet as pq

    from saha_ml.paths import data_dir

    tr = pq.read_table(
        match_dir(match_id) / "track" / "tracks.parquet",
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"],
        filters=[("frame", "=", frame)],
    ).to_pydict()
    box = {
        t: (x1, y1, x2, y2)
        for t, x1, y1, x2, y2 in zip(
            tr["track_id"], tr["x1"], tr["y1"], tr["x2"], tr["y2"], strict=True
        )
    }
    if match_id not in caps:
        caps[match_id] = cv2.VideoCapture(str(data_dir() / "videos" / match_id / "video.mp4"))
    cap = caps[match_id]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, im = cap.read()
    if not ok:
        raise ValueError(f"{match_id}: can't read frame {frame}")
    got = [box[t] for t in tracks if t in box]
    for (x1, y1, x2, y2), col, lab in zip(got, ((0, 140, 255), (255, 120, 0)), "12", strict=False):
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 4)
        cv2.putText(
            im, lab, (int(x1), max(30, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4
        )
    if got:
        h, w = im.shape[:2]
        x1 = int(max(0, min(b[0] for b in got) - 0.25 * w))
        x2 = int(min(w, max(b[2] for b in got) + 0.25 * w))
        y1 = int(max(0, min(b[1] for b in got) - 0.2 * h))
        y2 = int(min(h, max(b[3] for b in got) + 0.2 * h))
        im = im[y1:y2, x1:x2]
    scale = 480 / im.shape[0]
    im = cv2.resize(im, (int(im.shape[1] * scale), 480))
    return bytes(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())


def serve(
    matches: list[str] | None = None,
    *,
    port: int = 8768,
    open_browser: bool = True,
    log: Callable[[str], None] = print,
) -> None:
    from saha_ml.identity.gallery import labelled_matches
    from saha_ml.identity.roster import load_roster

    todo = matches or labelled_matches()
    if not todo:
        raise RuntimeError("no checked matches (labels/identities.json)")
    state: dict[str, Any] = {
        "matches": [],
        "roster": [p["name"] for p in load_roster()],
        "not_ours": NOT_OURS,
        "two": TWO,
    }
    jpegs: dict[str, Any] = {}
    for m in todo:
        s, j = match_state(m, log)
        state["matches"].append(s)
        jpegs[m] = j
    page = PAGE.read_bytes()
    lock = threading.Lock()
    caps: dict[str, Any] = {}
    frames: dict[tuple[str, int, tuple[int, ...]], bytes] = {}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with lock:
                    body = json.dumps(state, ensure_ascii=False).encode()
                self._send(HTTPStatus.OK, body, "application/json")
            elif self.path.startswith("/crop/"):
                match, _, name = self.path.removeprefix("/crop/").partition("/")
                try:
                    i = int(name.removesuffix(".jpg"))
                    self._send(HTTPStatus.OK, jpegs[match][i].as_py(), "image/jpeg", cache=True)
                except (ValueError, IndexError, KeyError):
                    self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
            elif self.path.startswith("/frame/"):
                try:
                    match, f, t1, t2 = (
                        self.path.removeprefix("/frame/").removesuffix(".jpg").split("/")
                    )
                    k = (match, int(f), (int(t1), int(t2)))
                    with lock:
                        if k not in frames:
                            frames[k] = frame_jpeg(match, int(f), [int(t1), int(t2)], caps)
                        body = frames[k]
                    self._send(HTTPStatus.OK, body, "image/jpeg", cache=True)
                except (ValueError, KeyError) as exc:
                    self._send(HTTPStatus.NOT_FOUND, str(exc).encode(), "text/plain")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                match = str(body["match"])
                if match not in jpegs:
                    raise ValueError(f"no checked match {match}")
                if identities_page_running(match):
                    raise ValueError(
                        f"`saha review identities {match}` is open: close it first (it would "
                        "overwrite these fixes)"
                    )
                with lock:
                    if self.path == "/api/fix":
                        out = apply_fix(match, str(body["piece"]), str(body["choice"]))
                        for m in state["matches"]:
                            if m["id"] == match and out["piece"] in m["names"]:
                                m["names"][out["piece"]] = out["name"]
                    elif self.path == "/api/same":
                        same = bool(body.get("same", True))
                        at = mark_same_person(match, str(body["item"]), same)
                        out = {"saved_at": at}
                        for m in state["matches"]:
                            if m["id"] == match:
                                m["answers"][str(body["item"])] = {"same_person": same, "at": at}
                    else:
                        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                        return
                self._send(HTTPStatus.OK, json.dumps(out).encode(), "application/json")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"check your saved names at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
