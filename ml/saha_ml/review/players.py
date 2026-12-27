"""`saha review players`: every photo of each of our players, on every match, to spot wrong ones.

Per player, the photos the models are taught as them (training) and the ones they are scored
against (golden's names and the test match's clips), whatever the date, from
`saha_ml.identity.everyone`. Each match is a section; photos come least like the player first
(their look against the mean look of the player's training photos), and a photo that looks more
like another player says who. Photos can be picked (click, shift-click a run, double-click a whole
piece or track) and moved to another player, the opponents or "not sure", saved at once where that
photo's label lives: a checked or teaching match's labels/teach.json (`photos`), a quick or clips
match's labels/quick.json, a test match's labels/clips.json (`crops`). Golden's and the test
match's photos are the answer key: fixing them changes no model. Served on localhost only;
refuses to save while another review page runs (it could overwrite the same labels).
"""

from __future__ import annotations

import json
import subprocess
import threading
import webbrowser
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from saha_ml.identity.check import NOT_OURS, REMOVE, apply_photos
from saha_ml.identity.everyone import (
    GOLDEN,
    NAMES,
    TEACH,
    TEST,
    TEST_CLIPS,
    TRAINING,
    Everyone,
    Photo,
    collect,
    likeness,
    match_looks,
    match_photos,
    summary,
    unlike,
)

PAGE = Path(__file__).with_name("players.html")


def other_review_pages() -> list[str]:
    """Other `saha review` pages running now (they may write the same labels)."""
    try:
        out = subprocess.run(["ps", "-ax", "-o", "command"], capture_output=True, text=True).stdout
    except OSError:
        return []
    return [
        line.split("saha review", 1)[1].strip()
        for line in out.splitlines()
        if "saha review" in line and "review players" not in line and "grep" not in line
    ]


def load_jpegs(photos: list[Photo]) -> dict[str, bytes]:
    """The photos' JPEGs, read once from each match's crops tables."""
    from saha_ml.identity.crops import load_crops
    from saha_ml.identity.quick import load_quick

    out: dict[str, bytes] = {}
    by: dict[tuple[str, str], list[Photo]] = {}
    for p in photos:
        by.setdefault((p.match, p.table), []).append(p)
    for (m, table), ps in by.items():
        t = load_crops(m) if table == "crops" else load_quick(m)
        assert t is not None
        col = t["jpeg"]
        out |= {p.key: col[p.row].as_py() for p in ps}
    return out


def photo_json(everyone: Everyone, p: Photo, margin: float) -> dict[str, Any]:
    own, near, near_sim = likeness(everyone, p.key)
    return {
        "k": p.key, "m": p.match, "kind": p.kind, "source": p.source, "unit": p.unit,
        "owner": p.owner, "player": p.player, "t": round(p.seconds, 1), "clip": p.clip,
        "sim": round(own, 3), "near": near, "near_sim": round(near_sim, 3),
        "unlike": unlike(everyone, p.key, margin),
    }  # fmt: skip


def move(everyone: Everyone, keys: list[str], to: str) -> dict[str, str | None]:
    """Moves photos to `to` (a player, NOT_OURS or REMOVE) where each one's label lives, then
    reads those matches' labels again: photo key -> who it is now (None: no one of ours)."""
    from saha_ml.identity.clips import name_clip_crops

    photos = [everyone.photos[k] for k in keys if k in everyone.photos]
    groups: dict[tuple[str, str, str, str | None], list[int]] = {}
    for p in photos:
        groups.setdefault((p.match, p.source, p.unit, p.owner), []).append(p.row)
    for (m, source, unit, owner), rows in groups.items():
        if source == TEST_CLIPS:
            name_clip_crops(m, rows, to)
        elif source in (NAMES, TEACH):
            apply_photos(m, "identities" if source == NAMES else "teach", unit, rows, to, owner)
        else:
            apply_photos(m, "quick", unit, rows, to, None)
    out: dict[str, str | None] = {}
    for m in sorted({p.match for p in photos}):
        old = [k for k, p in everyone.photos.items() if p.match == m]
        new = {p.key: p for p in match_photos(m)}
        for k in old:
            everyone.photos.pop(k)
        everyone.photos |= new
        missing = [p for k, p in new.items() if k not in everyone.looks]
        if missing:
            everyone.looks |= match_looks(m, missing)
    for p in photos:
        now = everyone.photos.get(p.key)
        out[p.key] = now.player if now else None
    return out


def serve(
    *, port: int = 8770, open_browser: bool = True, log: Callable[[str], None] = print
) -> None:
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.roster import load_roster

    margin = load_identity_config().check.unlike_margin
    log("gathering every labelled photo of our players (a minute or two)…")
    everyone = collect(log=log)
    jpegs = load_jpegs(list(everyone.photos.values()))
    gone: dict[str, Photo] = {}  # photos moved off our players this session (to move back)
    roster = [p["name"] for p in load_roster()]
    lock = threading.Lock()
    page = PAGE.read_bytes()

    def state() -> dict[str, Any]:
        s = summary(everyone, margin)
        players = sorted(s, key=lambda n: -(s[n][TRAINING] + s[n][GOLDEN] + s[n][TEST]))
        return {
            "players": [{"name": n, **s[n]} for n in players],
            "roster": roster,
            "not_ours": NOT_OURS,
            "remove": REMOVE,
            "kinds": [TRAINING, GOLDEN, TEST],
        }

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any) -> None:
            self._send(
                HTTPStatus.OK, json.dumps(data, ensure_ascii=False).encode(), "application/json"
            )

        def do_GET(self) -> None:
            from urllib.parse import parse_qs, unquote, urlparse

            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif u.path == "/api/state":
                with lock:
                    self._json(state())
            elif u.path == "/api/player":
                name = parse_qs(u.query).get("name", [""])[0]
                with lock:
                    ps = [
                        photo_json(everyone, p, margin)
                        for p in everyone.photos.values()
                        if p.player == name
                    ]
                self._json({"name": name, "photos": ps})
            elif u.path.startswith("/img/"):
                key = unquote(u.path.removeprefix("/img/").removesuffix(".jpg"))
                body = jpegs.get(key)
                if body is None:
                    self._send(HTTPStatus.NOT_FOUND, b"no such photo", "text/plain")
                else:
                    self._send(HTTPStatus.OK, body, "image/jpeg", cache=True)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/move":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                keys, to = [str(k) for k in body["keys"]], str(body["to"])
                if to not in roster and to not in (NOT_OURS, REMOVE):
                    raise ValueError(f"not a player: {to}")
                if others := other_review_pages():
                    raise ValueError(
                        "another review page is open (saha review " + "; ".join(others)
                        + "): close it first, it could overwrite these fixes"
                    )  # fmt: skip
                with lock:
                    for k in keys:  # a photo moved off our players earlier: back in the list
                        if k not in everyone.photos and k in gone:
                            everyone.photos[k] = gone[k]
                    before = {k: everyone.photos[k] for k in keys if k in everyone.photos}
                    out = move(everyone, keys, to)
                    for k, who in out.items():
                        if who is None:
                            gone[k] = before[k]
                at = datetime.now(UTC).isoformat(timespec="seconds")
                self._json({"players": out, "saved_at": at})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"every photo of each player at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
