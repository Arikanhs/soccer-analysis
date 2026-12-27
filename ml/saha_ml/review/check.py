"""`saha review check`: a local page to fix saved names that are likely wrong.

Per match, the items `saha_ml.identity.check` finds in the captain's saved names (checked
matches), teaching answers and quick-crop answers: two pieces (or crops) with the same name on
screen at the same moment (the frame with both boxes, each piece's crops), and pieces that clearly
look like another player. Each piece can be given another name, sent to the opponents or put under
"two or more people"; single photos can be picked (click, shift-click for a run) and moved to
another player, the opponents or "not sure"; an item can be marked "same person" (the tracker
followed one player twice). Suggested fixes (`check.suggestions`, written after looking over the
cards) are shown on each card, with the photos they flag outlined, and can be applied in one
click. Every answer is saved at once. How each player looks elsewhere on the same match is shown
beside them. Served on localhost only.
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
    REMOVE,
    TWO,
    apply_fix,
    apply_photos,
    apply_teach_fix,
    find_quick_suspects,
    find_suspects,
    find_teach_suspects,
    load_check,
    load_suggestions,
    mark_same_person,
    photo_moves,
)
from saha_ml.paths import data_dir

PAGE = Path(__file__).with_name("check.html")
SOURCES = ("identities", "teach", "quick")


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


def photo_state(
    match_id: str,
    source: str,
    strips: dict[str, list[int]],
    names: dict[str, str | None],
    frames: np.ndarray,
) -> dict[str, dict[str, str]]:
    """Per piece shown, its photos moved away from its name: crop row -> where to."""
    out: dict[str, dict[str, str]] = {}
    if source == "quick":
        from saha_ml.identity.quick import crop_answers

        ans = crop_answers(match_id)
        for k in strips:
            c, n = int(k[1:]), names.get(k)
            if n and ans.get((c, n)) == "yes":
                continue
            kept = sorted(nn for (cc, nn), a in ans.items() if cc == c and a == "yes")
            out[k] = {str(c): kept[0] if kept else REMOVE}
        return out
    from saha_ml.identity.teach import removed_frames

    moves, gone_of = photo_moves(match_id), removed_frames(match_id)
    for k, rs in strips.items():
        own = names.get(k)
        t, p = (int(x) for x in k.split(":"))
        moved, gone = moves.get(k, {}), gone_of.get((t, p, own), set()) if own else set()
        d: dict[str, str] = {}
        for r in rs:
            f = int(frames[r])
            to = moved.get(f, (None, None))[0]
            if to is not None and to != own:
                d[str(r)] = to
            elif f in gone:
                d[str(r)] = REMOVE
        if d:
            out[k] = d
    return out


def match_state(
    match_id: str, source: str, log: Callable[[str], None]
) -> tuple[dict[str, Any] | None, Any, np.ndarray]:
    """The page's state of one match and source, its crops' jpegs and frames (None: nothing to
    check on a teaching or quick match)."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_identity_config().check
    if source == "quick":
        from saha_ml.identity.quick import load_quick

        found = find_quick_suspects(match_id)
        table = load_quick(match_id) if found["items"] else None
    else:
        from saha_ml.identity.crops import load_crops

        found = (find_suspects if source == "identities" else find_teach_suspects)(match_id)
        table = load_crops(match_id) if found["items"] or source == "identities" else None
    if table is None:
        return None, None, np.zeros(0)
    frames = table["frame"].to_numpy()
    rows, names, seconds = found["rows"], found["names"], found["seconds"]
    fps = found["fps"]
    shown = {k for it in found["items"] for k in it["pieces"]}
    strips = {k: spread(rows.get(k, []), frames, cfg.strip) for k in shown}
    wanted = {it["name"] for it in found["items"]} | {
        it["looks_like"] for it in found["items"] if it.get("looks_like")
    }
    per = 3 if source != "quick" else 1
    refs: dict[str, list[int]] = {}
    for n in wanted:
        theirs = sorted(
            (k for k, v in names.items() if v == n and k not in shown and rows.get(k)),
            key=lambda k: -seconds.get(k, len(rows[k])),
        )[: cfg.ref_pieces * (1 if per == 3 else 6)]
        refs[n] = [r for k in theirs for r in spread(rows[k], frames, per)]
    times = {
        str(r): round(float(frames[r]) / fps, 1)
        for rs in list(strips.values()) + list(refs.values())
        for r in rs
    }
    log(f"{match_id} ({source}): {len(found['items'])} names to check")
    shown_names = {k: names.get(k) for k in shown}
    state = {
        "id": match_id,
        "source": source,
        "golden": match_id in set(golden_matches()),
        "items": found["items"],
        "names": shown_names,
        "seconds": {k: seconds.get(k) for k in shown},
        "strips": strips,
        "refs": refs,
        "times": times,
        "fps": fps,
        "answers": load_check(match_id).get("answers", {}),
        "moved": load_check(match_id).get("moved", {}),
        "photos": photo_state(match_id, source, strips, shown_names, frames),
        "page_moved": sorted(photo_moves(match_id)) if source != "quick" else [],
    }
    return state, table["jpeg"], frames


def frame_jpeg(match_id: str, frame: int, boxes: list[list[float]], caps: dict[str, Any]) -> bytes:
    """The frame with the two boxes (1 orange, 2 blue), cropped around them."""
    import cv2

    if match_id not in caps:
        caps[match_id] = cv2.VideoCapture(str(data_dir() / "videos" / match_id / "video.mp4"))
    cap = caps[match_id]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, im = cap.read()
    if not ok:
        raise ValueError(f"{match_id}: can't read frame {frame}")
    for (x1, y1, x2, y2), col, lab in zip(
        boxes, ((0, 140, 255), (255, 120, 0)), "12", strict=False
    ):
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 4)
        cv2.putText(
            im, lab, (int(x1), max(30, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4
        )
    if boxes:
        h, w = im.shape[:2]
        x1 = int(max(0, min(b[0] for b in boxes) - 0.25 * w))
        x2 = int(min(w, max(b[2] for b in boxes) + 0.25 * w))
        y1 = int(max(0, min(b[1] for b in boxes) - 0.2 * h))
        y2 = int(min(h, max(b[3] for b in boxes) + 0.2 * h))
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
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.gallery import labelled_matches
    from saha_ml.identity.quick import quick_matches
    from saha_ml.identity.roster import load_roster
    from saha_ml.identity.teach import taught_matches

    todo = [(m, "identities") for m in labelled_matches()]
    todo += [(m, "teach") for m in taught_matches()]
    todo += [(m, "quick") for m in quick_matches()]
    if matches:
        todo = [(m, s) for m, s in todo if m in matches]
    if not todo:
        raise RuntimeError("no checked matches, teaching answers or quick answers")
    suggestions = load_suggestions(data_dir() / load_identity_config().check.suggestions)
    state: dict[str, Any] = {
        "matches": [],
        "roster": [p["name"] for p in load_roster()],
        "not_ours": NOT_OURS,
        "two": TWO,
        "remove": REMOVE,
    }
    tabs: list[dict[str, Any]] = []
    for m, source in todo:
        s, jpeg, frames = match_state(m, source, log)
        if s is None:
            continue
        s["suggestions"] = {
            it["id"]: suggestions[f"{m}|{it['id']}"]
            for it in s["items"]
            if f"{m}|{it['id']}" in suggestions
        }
        state["matches"].append(s)
        tabs.append({"match": m, "source": source, "jpeg": jpeg, "frames": frames})
    page = PAGE.read_bytes()
    lock = threading.Lock()
    caps: dict[str, Any] = {}
    frame_cache: dict[tuple[int, int], bytes] = {}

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
                tab, _, name = self.path.removeprefix("/crop/").partition("/")
                try:
                    jpeg = tabs[int(tab)]["jpeg"][int(name.removesuffix(".jpg"))].as_py()
                    self._send(HTTPStatus.OK, jpeg, "image/jpeg", cache=True)
                except (ValueError, IndexError, KeyError):
                    self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
            elif self.path.startswith("/frame/"):
                try:
                    tab, i = (
                        int(x)
                        for x in self.path.removeprefix("/frame/").removesuffix(".jpg").split("/")
                    )
                    it = state["matches"][tab]["items"][i]
                    with lock:
                        if (tab, i) not in frame_cache:
                            frame_cache[(tab, i)] = frame_jpeg(
                                tabs[tab]["match"], int(it["frame"]), it["boxes"], caps
                            )
                        body = frame_cache[(tab, i)]
                    self._send(HTTPStatus.OK, body, "image/jpeg", cache=True)
                except (ValueError, KeyError, IndexError) as exc:
                    self._send(HTTPStatus.NOT_FOUND, str(exc).encode(), "text/plain")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                tab = int(body["tab"])
                t, m = tabs[tab], state["matches"][tab]
                match, source = t["match"], t["source"]
                if source == "identities" and identities_page_running(match):
                    raise ValueError(
                        f"`saha review identities {match}` is open: close it first (it would "
                        "overwrite these fixes)"
                    )
                with lock:
                    if self.path == "/api/fix":
                        piece, choice = str(body["piece"]), str(body["choice"])
                        own = m["names"].get(piece)
                        if source == "identities":
                            out = apply_fix(match, piece, choice)
                            m["names"][piece] = out["name"]
                        elif source == "teach":
                            out = apply_teach_fix(match, piece, choice, str(own))
                            m["names"][piece] = out["name"]
                        else:
                            to = REMOVE if choice == TWO else choice
                            out = apply_photos(match, source, piece, [int(piece[1:])], to, own)
                    elif self.path == "/api/photos":
                        piece = str(body["piece"])
                        rows = [int(r) for r in body["rows"]]
                        out = apply_photos(
                            match, source, piece, rows, str(body["to"]), m["names"].get(piece)
                        )
                    elif self.path == "/api/same":
                        same = bool(body.get("same", True))
                        at = mark_same_person(match, str(body["item"]), same)
                        out = {"saved_at": at}
                        m["answers"][str(body["item"])] = {"same_person": same, "at": at}
                    else:
                        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                        return
                    m["photos"] = photo_state(match, source, m["strips"], m["names"], t["frames"])
                    if source != "quick":
                        m["page_moved"] = sorted(photo_moves(match))
                    out["photos"] = m["photos"]
                    out["page_moved"] = m["page_moved"]
                    out["names"] = m["names"]
                self._send(HTTPStatus.OK, json.dumps(out).encode(), "application/json")
            except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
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
