"""`saha review identities <match>`: a local page to check and fix who is who (Phase M4).

The identity stage groups a match's pieces into players. The page shows each team's groups as
rows of crops, one per piece, biggest group first; it opens on our team, since only our players
are identified for now (captain, 2026-12-24). The captain names our players' groups, moves
pieces that are in the wrong group, merges groups that are one player, puts pieces that hold two
or more people (a swap the cuts missed) under "mixed", and says which team is ours. Rows filed
under the opponents or the referee that look like our team are listed under "Maybe ours", each
with the named row it looks most like (moved there in one click, or marked not ours). Save writes
the result to data/matches/<match_id>/labels/identities.json (never in git):

    {"match_id": ..., "saved_at": ..., "by": "captain", "ours": "A",
     "groups": [{"id": "A1", "team": "A", "name": "...", "pieces": [[track_id, piece], ...]},
                {"id": "mixed", "team": "mixed", ...}],
     "pieces": {"<track_id>:<piece>": {"first_frame": ..., "last_frame": ...}, ...},
     "actions": {"moved": 12, "merged": 3, "named": 6, "team_changed": 1, "mixed": 2, ...},
     "not_ours": ["B23", ...],
     "started_from": {"identity_created_at": ..., "embedder": ...}}

Saved labels are training data for the embedder, the seed of the gallery (named players carry to
the next match) and, on a golden match, what identity accuracy is scored against. Once saved,
the page opens on the saved labels, not the stage's groups. Served on localhost only.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from saha_ml.quality.run import match_dir

LABELS = Path("labels") / "identities.json"
PAGE = Path(__file__).with_name("identities.html")


def labels_path(match_id: str) -> Path:
    return match_dir(match_id) / LABELS


def roster() -> list[str]:
    """Our players' names, from data/roster.json ({"players": [{"name": ...}, ...]}) and the
    gallery; both stay in data/, never in git."""
    from saha_ml.paths import data_dir

    names: list[str] = []
    path = data_dir() / "roster.json"
    if path.exists():
        names += [p["name"] for p in json.loads(path.read_text()).get("players", [])]
    from saha_ml.identity.gallery import load_gallery

    names += [p for p in load_gallery()["players"] if p not in names]
    return names


def build_state(match_id: str) -> dict[str, Any]:
    """Everything the page shows: groups (saved labels if any, else the stage's), pieces with
    their crops, the teams' colours, which team is ours, suggested names."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import CROPS, identity_dir, load_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.group import GROUPS, PIECES
    from saha_ml.identity.split import crop_pieces
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.team.assign import INFO, team_colours, teams_dir
    from saha_ml.team.check import our_letter

    folder = identity_dir(match_id)
    if not (folder / PIECES).exists():
        raise RuntimeError(f"{match_id}: no identity groups yet; run the identity stage")
    crops = load_crops(match_id)
    if crops is None:
        raise RuntimeError(f"{match_id}: no crops, or older than the teams stage")
    fps = load_ingested(match_id).video.fps_value
    pieces = pq.read_table(folder / PIECES).to_pydict()
    info = json.loads((folder / GROUPS).read_text())
    teams_info = json.loads((teams_dir(match_id) / INFO).read_text())
    colours = team_colours(teams_info)
    crop_rows: dict[str, list[int]] = {}
    for i, (t, p) in enumerate(
        zip(crops["track_id"].to_numpy(), crop_pieces(match_id, crops), strict=True)
    ):
        crop_rows.setdefault(f"{int(t)}:{int(p)}", []).append(i)
    cfg = load_identity_config()
    emb = embed_match(match_id, cfg.embedder, cfg, log=lambda _: None)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    looks = {}  # each piece's look: its crops' mean embedding, unit length (for "Maybe ours")
    for key, rows in crop_rows.items():
        m = emb[rows].mean(0)
        looks[key] = np.round(m / max(float(np.linalg.norm(m)), 1e-9), 3).tolist()
    out_pieces = {}
    stage_groups: dict[str, dict[str, Any]] = {}
    for i, key in enumerate(
        f"{t}:{p}" for t, p in zip(pieces["track_id"], pieces["piece"], strict=True)
    ):
        if key not in crop_rows:
            continue
        fit = pieces["fit"][i]
        out_pieces[key] = {
            "team": pieces["team"][i],
            "role": pieces["role"][i],
            "boxes": int(pieces["boxes"][i]),
            "first_frame": int(pieces["first_frame"][i]),
            "last_frame": int(pieces["last_frame"][i]),
            "first_s": round(pieces["first_frame"][i] / fps, 1),
            "seconds": round(pieces["boxes"][i] / fps, 1),
            "fit": None if fit is None or np.isnan(fit) else round(float(fit), 3),
            "crops": crop_rows[key],
        }
        g = pieces["group"][i]
        if g:
            stage_groups.setdefault(
                g, {"id": g, "team": pieces["team"][i], "name": "", "pieces": []}
            )
            stage_groups[g]["pieces"].append(key)
    saved = None
    path = labels_path(match_id)
    if path.exists():
        saved = json.loads(path.read_text())
    if saved:
        groups = [
            {**g, "pieces": [f"{t}:{p}" for t, p in g["pieces"] if f"{t}:{p}" in out_pieces]}
            for g in saved["groups"]
        ]
        ours = saved.get("ours")
    else:
        groups = list(stage_groups.values())
        ours = our_letter(match_id)
    from saha_ml.identity.gallery import suggest_names

    return {
        "match_id": match_id,
        # crops are served at /crop/<crop_tag>/<i>.jpg: a new match or new crops, a new address
        "crop_tag": f"{match_id}-{int((folder / CROPS).stat().st_mtime)}",
        "fps": fps,
        "saved": bool(saved),
        "saved_at": saved.get("saved_at") if saved else None,
        "ours": ours,
        "colours": {k: "#{:02x}{:02x}{:02x}".format(*v) for k, v in colours.items()},
        "groups": groups,
        "pieces": out_pieces,
        "roster": roster(),
        "suggestions": suggest_names(match_id) if not saved else {},
        "nearest": info.get("nearest", {}),
        "looks": {k: v for k, v in looks.items() if k in out_pieces},
        "maybe_ours_margin": cfg.review.maybe_ours_margin,
        "not_ours": saved.get("not_ours", []) if saved else [],
        "started_from": {
            "identity_created_at": info.get("created_at"),
            "embedder": info.get("embedder"),
        },
    }


def save_labels(match_id: str, body: dict[str, Any], state: dict[str, Any]) -> Path:
    """The page's groups as labels: pieces as (track_id, piece) with their frames."""
    pieces = state["pieces"]
    groups = []
    for g in body["groups"]:
        keys = [k for k in g["pieces"] if k in pieces]
        if not keys:
            continue
        groups.append(
            {
                "id": g["id"],
                "team": g.get("team"),
                "name": (g.get("name") or "").strip(),
                "pieces": [[int(k.split(":")[0]), int(k.split(":")[1])] for k in keys],
            }
        )
    used = {f"{t}:{p}" for g in groups for t, p in g["pieces"]}
    out = {
        "match_id": match_id,
        "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "by": "captain",
        "ours": body.get("ours"),
        "groups": groups,
        "pieces": {
            k: {"first_frame": pieces[k]["first_frame"], "last_frame": pieces[k]["last_frame"]}
            for k in sorted(used)
        },
        "actions": body.get("actions", {}),
        "not_ours": sorted(set(body.get("not_ours") or [])),  # "Maybe ours" rows judged not ours
        "started_from": state["started_from"],
    }
    path = labels_path(match_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def serve(
    match_id: str,
    *,
    port: int = 8765,
    open_browser: bool = True,
    log: Callable[[str], None] = print,
) -> None:
    from saha_ml.identity.crops import load_crops

    state = build_state(match_id)
    crops = load_crops(match_id)
    assert crops is not None
    jpegs = crops["jpeg"].to_pylist()
    page = PAGE.read_bytes()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str, cache: bool = False) -> None:
            # only crops are cached, at addresses unique to the match and its crops; the page
            # and the state never are, so a restarted page shows its new version at once
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            nonlocal state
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
                    i = int(name.removesuffix(".jpg"))
                    self._send(HTTPStatus.OK, jpegs[i], "image/jpeg", cache=True)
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
                    path = save_labels(match_id, body, state)
                    state = build_state(match_id)
                log(f"saved {path}")
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"saved_at": state["saved_at"]}).encode(),
                    "application/json",
                )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"{match_id}: review identities at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
