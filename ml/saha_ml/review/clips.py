"""`saha review clips`: a local page to name the people followed through the clips (M4).

`saha identity clips` follows each person through short clips of matches not used yet. Here each
match's tracks are grouped into people by look (never two tracks alive at once in a clip) and each
group is pre-named by the gallery where it clearly looks like one of our players (the gallery's
bars), else offered the three players it looks most like; a group whose best look is under
`clips.not_ours_below` opens as "not ours". Each track shows `clips.strip` crops as unlike each
other as possible (front, side, back: every angle the person turned to). The captain names a
group once, and fixes a single track if it is someone else or holds two people.

Every change is saved at once to data/matches/<id>/labels/clips.json (never in git; reloading
keeps it). Only a match marked done teaches: its names become quick answers
(data/matches/<id>/labels/quick.json, one yes answer per player with all their tracks' crops, and
a no answer for the player a track was pre-named and isn't), which the look head and the gallery
use. A test match's names (`test_matches` in golden.yaml) only ever score the models
(`saha identity eval-clips`). Served on localhost only.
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

from saha_ml.identity.check import PHOTO_MOVE
from saha_ml.identity.clips import LABELS, NOT_OURS, TWO, clip_labels
from saha_ml.quality.run import match_dir

PAGE = Path(__file__).with_name("clips.html")


def clip_matches() -> list[str]:
    """Matches whose quick crops are clips (test matches included), never golden."""
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.paths import data_dir

    root = data_dir() / "matches"
    out = []
    for p in sorted(root.iterdir()) if root.exists() else []:
        info = p / "quick" / "crops.json"
        if p.name in golden_matches() or not info.exists():
            continue
        if json.loads(info.read_text()).get("source") == "clips":
            out.append(p.name)
    return out


def diverse(emb: np.ndarray, rows: np.ndarray, want: int) -> list[int]:
    """Up to `want` of a track's crops as unlike each other as possible (farthest first from
    the first crop), in time order: the angles the person turned to."""
    rows = np.asarray(rows)
    if len(rows) <= want:
        return [int(r) for r in rows]
    e = emb[rows]
    chosen = [0]
    dist = 1 - e @ e[0]
    while len(chosen) < want:
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, 1 - e @ e[j])
    return [int(rows[j]) for j in sorted(chosen)]


def match_state(match_id: str, gallery: dict[str, Any], players: list[str]) -> dict[str, Any]:
    """One match on the page: its groups of tracks, pre-named, and the saved names."""
    from saha_ml.identity.clips import clips_dir, group_tracks
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.quick import created_at, quick_fps
    from saha_ml.ingest.sampler import test_matches

    cfg = load_identity_config()
    g = group_tracks(match_id, gallery)
    t, keep, emb = g["table"], g["keep"], g["emb"]
    fps = quick_fps(match_id)
    saved = clip_labels(match_id) or {}
    if saved.get("crops_created_at") not in (None, created_at(match_id)):
        raise RuntimeError(f"{match_dir(match_id) / LABELS} is about other crops of {match_id}")
    saved_tracks = saved.get("tracks", {})
    rows = []
    for gi, members in enumerate(g["groups"]):
        sims = g["sims"][gi]
        order = np.argsort(-sims)
        if g["names"][gi]:
            prefill = g["names"][gi]
        elif len(sims) and sims[order[0]] < cfg.clips.not_ours_below:
            prefill = NOT_OURS
        else:
            prefill = ""
        tracks = []
        for k in sorted(members, key=lambda k: t["first"][keep[k]]):
            i = keep[k]
            tid = t["ids"][i]
            tracks.append({
                "id": tid,
                "clip": int(t["clip"][i]),
                "at": round(float(t["first"][i]) / fps, 1),
                "seconds": round(float(t["last"][i] - t["first"][i]) / fps, 1),
                "crops": diverse(emb, t["rows"][i], cfg.clips.strip),
                "n": len(t["rows"][i]),
                "saved": saved_tracks.get(str(tid)),
            })  # fmt: skip
        rows.append({
            "key": f"g{gi}",
            "prefill": prefill,
            "candidates": [[g["players"][j], round(float(sims[j]), 2)] for j in order[:3]],
            "tracks": tracks,
        })  # fmt: skip
    info = json.loads((match_dir(match_id) / "quick" / "crops.json").read_text())
    meta = clips_dir(match_id).parent / "clips.json"
    title = json.loads(meta.read_text()).get("title") if meta.exists() else None
    return {
        "id": match_id,
        "title": title,
        "test": match_id in test_matches(),
        "done": bool(saved.get("done")),
        "saved_at": saved.get("saved_at"),
        "starts": info.get("starts"),
        "rows": rows,
        "tracks_shown": len(keep),
        "tracks_all": len(t["ids"]),
    }


def ready(match_id: str) -> bool:
    """Whether a clips match's crops are embedded (`saha identity clips` finished it)."""
    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.quick import created_at, quick_dir
    from saha_ml.paths import models_dir

    cfg = load_identity_config()
    spec = cfg.embedders[cfg.gallery.embedder or cfg.embedder]
    of = json.loads((models_dir() / str(spec.run) / "train.json").read_text())["of"]
    made = created_at(match_id)
    for name in of:
        meta = quick_dir(match_id) / "embeddings" / f"{name}.json"
        if not meta.exists() or json.loads(meta.read_text()).get("crops") != made:
            return False
    return True


def build_state(
    log: Callable[[str], None] = print, state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The page's matches; with `state`, the earlier one plus matches finished since."""
    from saha_ml.identity.gallery import load_gallery
    from saha_ml.review.identities import roster

    if state is None:
        state = {"matches": [], "roster": roster(), "not_ours": NOT_OURS, "two": TWO}
    have = {m["id"] for m in state["matches"]}
    new = [m for m in clip_matches() if m not in have and ready(m)]
    if new:
        gallery = load_gallery()
        for m in new:
            log(f"{m}: grouping its tracks")
            state["matches"].append(match_state(m, gallery, state["roster"]))
        state["matches"].sort(key=lambda d: (d["test"], d["id"]))  # the test match last
    return state


def save(match_id: str, body: dict[str, Any], log: Callable[[str], None] = print) -> dict[str, Any]:
    """Writes the match's names; once it's done (not a test match), its quick answers too."""
    from saha_ml.identity.quick import answers_path, created_at, load_quick
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.ingest.sampler import test_matches

    roster = load_roster()
    players = {p["name"] for p in roster}
    tracks: dict[str, str] = {}
    for k, v in (body.get("tracks") or {}).items():
        if not v:
            continue
        name = v if v in (NOT_OURS, TWO) else canonical(v, roster)
        if name not in players and name not in (NOT_OURS, TWO):
            raise ValueError(f"not in the roster: {v}")
        tracks[str(int(k))] = name
    prefill = {str(int(k)): v for k, v in (body.get("prefill") or {}).items() if v}
    now = datetime.now(UTC).isoformat(timespec="seconds")
    before = clip_labels(match_id) or {}
    doc = {
        "match_id": match_id,
        "saved_at": now,
        "by": "captain",
        "crops_created_at": created_at(match_id),
        "done": bool(body.get("done")),
        "tracks": tracks,
        "prefill": prefill,
    }
    if before.get("crops"):  # single photos named in `saha review players`: kept
        doc["crops"] = before["crops"]
    path = match_dir(match_id) / LABELS
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    if doc["done"] and match_id not in test_matches():
        table = load_quick(match_id)
        assert table is not None
        track = table["track"].to_numpy()
        by_track: dict[int, list[int]] = {}
        for i, tr in enumerate(track.tolist()):
            by_track.setdefault(int(tr), []).append(i)
        yes: dict[str, list[int]] = {}
        no: dict[str, list[int]] = {}
        for k, name in tracks.items():
            crops = by_track.get(int(k), [])
            if name in players:
                yes.setdefault(name, []).extend(crops)
            was = prefill.get(k)
            if isinstance(was, str) and was in players and was != name:
                no.setdefault(was, []).extend(crops)
        qpath = answers_path(match_id)
        old = json.loads(qpath.read_text()) if qpath.exists() else {}
        kept = [
            a for a in old.get("answers", []) if a.get("source") not in ("clips page", PHOTO_MOVE)
        ]
        moved = [a for a in old.get("answers", []) if a.get("source") == PHOTO_MOVE]
        answers = kept + [
            {"player": n, "crops": sorted(c), "answer": "yes", "not_crops": [], "at": now,
             "source": "clips page"}
            for n, c in sorted(yes.items())
        ] + [
            {"player": n, "crops": sorted(c), "answer": "no", "not_crops": [], "at": now,
             "source": "clips page"}
            for n, c in sorted(no.items())
        ] + moved  # single photos moved later still win (the last answer about a crop counts)  # fmt: skip
        qdoc = {"match_id": match_id, "by": "captain", "crops_created_at": created_at(match_id),
                "answers": answers}  # fmt: skip
        tmp = qpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(qdoc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(qpath)
        log(f"{match_id}: {sum(map(len, yes.values()))} crops named for {len(yes)} players")
    return {"saved_at": now}


def serve(
    *, port: int = 8767, open_browser: bool = True, log: Callable[[str], None] = print
) -> None:
    from saha_ml.identity.quick import load_quick

    state = build_state(log)
    jpegs: dict[str, Any] = {}

    def refresh() -> None:  # matches finished since the page started
        build_state(log, state)
        for m in state["matches"]:
            if m["id"] not in jpegs:
                table = load_quick(m["id"])
                assert table is not None
                jpegs[m["id"]] = table["jpeg"]

    refresh()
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
                    refresh()
                    body = json.dumps(state, ensure_ascii=False).encode()
                self._send(HTTPStatus.OK, body, "application/json")
            elif self.path.startswith("/crop/"):
                match, _, name = self.path.removeprefix("/crop/").partition("/")
                try:
                    i = int(name.removesuffix(".jpg"))
                    self._send(HTTPStatus.OK, jpegs[match][i].as_py(), "image/jpeg", cache=True)
                except (ValueError, IndexError, KeyError):
                    self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                match = str(body["match"])
                if match not in jpegs:
                    raise ValueError(f"no clips match {match}")
                with lock:
                    out = save(match, body, log)
                    for m in state["matches"]:
                        if m["id"] == match:
                            m["done"], m["saved_at"] = bool(body.get("done")), out["saved_at"]
                            saved = {str(k): v for k, v in (body.get("tracks") or {}).items()}
                            for row in m["rows"]:
                                for tr in row["tracks"]:
                                    tr["saved"] = saved.get(str(tr["id"])) or None
                self._send(HTTPStatus.OK, json.dumps(out).encode(), "application/json")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    log(f"name the people in the clips at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
