"""`saha review names <match>`: who played, and our team's blank rows named in a click (M5).

After a new match is processed, our team's rows the gallery couldn't name are left off the
website, and a player whose rows are all blank goes missing (2026-12-29: one did on 2026-12-09,
their rows looking only a little more like them than a teammate). The page asks two things:

- who played: pre-ticked with the players named on the match for `names.review.played_minutes`
  or more; a ticked player named for under `short_minutes` is flagged;
- each blank row of our team (`min_row_minutes` or more of it unnamed), biggest first: one of the
  players it looks most like among those ticked, someone else, not ours, or can't tell.

Saved to data/matches/<id>/labels/names.json (never in git):

    {"match_id": ..., "saved_at": ..., "by": "captain", "played": ["<name>", ...],
     "rows": [{"group": "A11", "answer": "<name>" | "not ours" | "can't tell",
               "pieces": [[track_id, piece], ...]}, ...]}

The events stage names a row's pieces from it as from the captain's teaching answers
(`names.taught`), and the gallery suggests only the players who played (`played_players`). Run
the events and stats stages and `saha publish` after saving. Served on localhost only.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from saha_ml.quality.run import match_dir

LABELS = Path("labels") / "names.json"
PAGE = Path(__file__).with_name("names.html")
NOT_OURS, CANT_TELL = "not ours", "can't tell"


def names_path(match_id: str) -> Path:
    return match_dir(match_id) / LABELS


def load_names(match_id: str) -> dict[str, Any] | None:
    path = names_path(match_id)
    return json.loads(path.read_text()) if path.exists() else None


def played_players(match_id: str) -> list[str] | None:
    """The players the captain said played (labels/names.json), None if not said."""
    saved = load_names(match_id)
    return list(saved["played"]) if saved and saved.get("played") else None


def row_answers(match_id: str) -> tuple[dict[tuple[int, int], str], set[tuple[int, int]]]:
    """The pieces of rows the captain named on the page (piece -> name), and of rows they said
    aren't ours."""
    from saha_ml.identity.roster import canonical, load_roster

    saved = load_names(match_id) or {}
    roster = load_roster()
    named: dict[tuple[int, int], str] = {}
    not_ours: set[tuple[int, int]] = set()
    for r in saved.get("rows", []):
        keys = [(int(t), int(p)) for t, p in r["pieces"]]
        if r["answer"] == NOT_OURS:
            not_ours.update(keys)
        elif r["answer"] != CANT_TELL:
            named.update(dict.fromkeys(keys, canonical(r["answer"], roster)))
    return named, not_ours


def _spread(rows: list[int], k: int) -> list[int]:
    if len(rows) <= k:
        return rows
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, k).round()]


def build_state(match_id: str) -> dict[str, Any]:
    """Who played (saved, else pre-ticked), each of our players' minutes named on the match, and
    our team's blank rows (and those answered here) with crops and their most alike players."""
    from saha_ml.events.config import load_events_config
    from saha_ml.events.run import load_match
    from saha_ml.identity import gallery as G
    from saha_ml.identity.crops import CROPS, identity_dir, load_crops
    from saha_ml.identity.group import PIECES
    from saha_ml.identity.roster import load_roster
    from saha_ml.identity.split import crop_pieces

    cfg = load_events_config().names.review
    if cfg is None:
        raise RuntimeError("configs/events.yaml: no names.review")
    m = load_match(match_id)
    people, fps, ours = m["people"], m["fps"], m["ours"]
    roster = [p["name"] for p in load_roster()]
    on_page = Counter(people.person[people.team == ours].tolist())
    minutes = {n: round(on_page.get(n, 0) / fps / 60, 1) for n in roster}

    pieces = pq.read_table(identity_dir(match_id) / PIECES).to_pydict()
    of_group: dict[str, list[tuple[int, int]]] = {}
    first: dict[str, int] = {}
    size: Counter[str] = Counter()  # boxes
    for t, p, team, g, f0, n in zip(
        pieces["track_id"], pieces["piece"], pieces["team"], pieces["group"],
        pieces["first_frame"], pieces["boxes"], strict=True,
    ):  # fmt: skip
        if g and team == ours:
            of_group.setdefault(g, []).append((int(t), int(p)))
            first[g] = min(first.get(g, int(f0)), int(f0))
            size[g] += int(n)
    saved = load_names(match_id) or {}
    answered = {r["group"]: r["answer"] for r in saved.get("rows", [])}
    blank_min = {g: on_page.get(g, 0) / fps / 60 for g in of_group}
    shown = sorted(
        (g for g in of_group if blank_min[g] >= cfg.min_row_minutes or g in answered),
        key=lambda g: -size[g],
    )
    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops; run the appearance stage")
    crop_rows: dict[tuple[int, int], list[int]] = {}
    for i, (t, p) in enumerate(
        zip(crops["track_id"].to_numpy(), crop_pieces(match_id, crops), strict=True)
    ):
        crop_rows.setdefault((int(t), int(p)), []).append(i)
    gallery = G.load_gallery(exclude=match_id)
    index = G._crop_index(match_id, space=match_id)
    owners = np.asarray(gallery["owners"])
    rows = []
    for g in shown:
        mine = [i for k in of_group[g] for i in crop_rows.get(k, [])]
        alike: list[list[Any]] = []
        if index is not None and gallery["players"]:
            at, emb = index
            r = [i for k in of_group[g] for i in at.get(f"{k[0]}:{k[1]}", [])]
            if r:
                c = G._centroid(emb, r)
                sim = gallery["centroids"] @ c
                alike = sorted(
                    ([p, round(float(sim[owners == p].max()), 3)] for p in gallery["players"]),
                    key=lambda v: -v[1],
                )
        rows.append(
            {
                "group": g,
                "minutes": round(size[g] / fps / 60, 1),
                "first_s": round(first[g] / fps),
                "crops": _spread(mine, cfg.crops_per_row),
                "alike": alike,
                "answer": answered.get(g, ""),
                "pieces": [list(k) for k in of_group[g]],
            }
        )
    played = saved.get("played") or [n for n in roster if minutes[n] >= cfg.played_minutes]
    return {
        "match_id": match_id,
        "crop_tag": f"{match_id}-{int((identity_dir(match_id) / CROPS).stat().st_mtime)}",
        "saved_at": saved.get("saved_at"),
        "roster": roster,
        "played": played,
        "played_said": bool(saved.get("played")),
        "minutes": minutes,
        "rows": rows,
        "short_minutes": cfg.short_minutes,
        "candidates": cfg.candidates,
    }


def save_names(match_id: str, body: dict[str, Any], state: dict[str, Any]) -> Path:
    """Who played and the rows answered, with their pieces."""
    roster = set(state["roster"])
    played = [p for p in body.get("played", []) if p in roster]
    pieces = {r["group"]: r["pieces"] for r in state["rows"]}
    rows = []
    for g, answer in (body.get("rows") or {}).items():
        if not answer or g not in pieces:
            continue
        if answer not in roster and answer not in (NOT_OURS, CANT_TELL):
            raise ValueError(f"{answer}: not in the roster")
        rows.append({"group": g, "answer": answer, "pieces": pieces[g]})
    out = {
        "match_id": match_id,
        "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "by": "captain",
        "played": played,
        "rows": rows,
    }
    path = names_path(match_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def serve(
    match_id: str,
    *,
    port: int = 8773,
    open_browser: bool = True,
    log: Callable[[str], None] = print,
) -> None:
    from saha_ml.identity.crops import load_crops

    log(f"{match_id}: reading the match (about half a minute)")
    state = build_state(match_id)
    crops = load_crops(match_id)
    assert crops is not None
    jpegs = crops["jpeg"].to_pylist()
    page = PAGE.read_bytes()
    lock = threading.Lock()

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
                tag, _, name = self.path.removeprefix("/crop/").partition("/")
                try:
                    if tag != state["crop_tag"]:
                        raise ValueError(tag)
                    self._send(
                        HTTPStatus.OK, jpegs[int(name.removesuffix(".jpg"))], "image/jpeg", True
                    )
                except (ValueError, IndexError):
                    self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            nonlocal state
            if self.path != "/api/save":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with lock:
                    path = save_names(match_id, body, state)
                    state = build_state(match_id)
                log(f"saved {path}")
                self._send(HTTPStatus.OK, json.dumps(state).encode(), "application/json")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"{match_id}: who played and blank rows at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
