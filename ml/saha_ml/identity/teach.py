"""`saha review teach`: quick yes/no questions that teach the models our players (Phase M4).

The captain doesn't check every match. Instead, for each player of the roster, the page shows a
strip of the player from the matches already checked, and a few pieces from matches not checked
(no saved identities; never golden) that may be them: pieces whose look is near the player's
(the gallery's space, as names are suggested: the player first or second, at
`teach.min_similarity` or more), and pieces where the player's shirt number was read; pieces in
a group already suggested as the player are skipped (an answer there teaches little). Players
with the fewest examples come first. Each answer is saved at once to
data/matches/<match_id>/labels/teach.json (never in git):

    {"match_id": ..., "by": "captain",
     "answers": [{"piece": [track_id, piece], "player": "...", "answer": "yes" | "no" | "unsure",
                  "at": ...}, ...]}

A later answer about the same piece and player replaces the earlier one. A piece answered "yes"
for one player is that player: the look head is taught it as a named piece
(saha_ml/identity/head.py), the gallery holds it (names are suggested from it on other matches),
and the number reader is taught its boxes (saha_ml/numbers/tune.py). A "no" teaches the head
that the piece isn't that player. These matches have no full check, so they never count as
checked matches: `saha identity eval` and `saha identity players` don't score them, and they
only ever add training examples for the checked matches' honest scores.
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

from saha_ml.paths import data_dir

TEACH = Path("labels") / "teach.json"
PAGE = Path(__file__).parents[1] / "review" / "teach.html"
ANSWERS = ("yes", "no", "unsure")


def teach_path(match_id: str) -> Path:
    return data_dir() / "matches" / match_id / TEACH


def load_answers(match_id: str) -> list[dict[str, Any]]:
    path = teach_path(match_id)
    return list(json.loads(path.read_text()).get("answers", [])) if path.exists() else []


def latest(answers: list[dict[str, Any]]) -> dict[tuple[int, int, str], str]:
    """(track_id, piece, player) -> the last answer given."""
    from saha_ml.identity.roster import canonical, load_roster

    roster = load_roster()
    out: dict[tuple[int, int, str], str] = {}
    for a in answers:
        t, p = a["piece"]
        out[(int(t), int(p), canonical(a["player"], roster))] = a["answer"]
    return out


def answered(match_id: str, answer: str) -> dict[str, list[tuple[int, int]]]:
    """Player -> pieces answered `answer` for them on the match. A piece said to be one player
    is never also kept as another ("yes" twice: the piece is left out)."""
    last = latest(load_answers(match_id))
    out: dict[str, list[tuple[int, int]]] = {}
    yes_for: dict[tuple[int, int], set[str]] = {}
    for (t, p, name), a in last.items():
        if a == "yes":
            yes_for.setdefault((t, p), set()).add(name)
    for (t, p, name), a in last.items():
        if a != answer or (answer == "yes" and len(yes_for[(t, p)]) > 1):
            continue
        out.setdefault(name, []).append((t, p))
    return out


def taught_matches() -> list[str]:
    """Matches with teaching answers and no full check."""
    from saha_ml.review.identities import labels_path

    return sorted(
        p.parents[1].name
        for p in (data_dir() / "matches").glob(f"*/{TEACH.as_posix()}")
        if not labels_path(p.parents[1].name).exists()
    )


def save_answer(match_id: str, piece: tuple[int, int], player: str, answer: str) -> Path:
    if answer not in ANSWERS:
        raise ValueError(f"answer {answer!r}: one of {ANSWERS}")
    path = teach_path(match_id)
    doc = (
        json.loads(path.read_text())
        if path.exists()
        else {"match_id": match_id, "by": "captain", "answers": []}
    )
    doc["answers"].append({
        "piece": [int(piece[0]), int(piece[1])],
        "player": player,
        "answer": answer,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
    })  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def unchecked_matches() -> list[str]:
    """Matches with identity groups, no full check, and not golden: where questions come from."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import PIECES
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.review.identities import labels_path

    golden = set(golden_matches())
    return sorted(
        p.name
        for p in (data_dir() / "matches").iterdir()
        if (identity_dir(p.name) / PIECES).exists()
        and not labels_path(p.name).exists()
        and p.name not in golden
    )


def spread(rows: list[int], k: int) -> list[int]:
    """Up to k of a piece's crops, spread over it."""
    if len(rows) <= k:
        return list(rows)
    return [rows[int(i)] for i in np.linspace(0, len(rows) - 1, k).round()]


def piece_reads(match_id: str) -> dict[str, Counter[str]]:
    """Per piece ("t:p") of the match, its confident shirt-number reads (every box read)."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.group import BOXES
    from saha_ml.numbers.config import load_numbers_config
    from saha_ml.numbers.read import load_box_numbers

    box = load_box_numbers(match_id)
    out: dict[str, Counter[str]] = {}
    if box is None:
        return out
    bar = load_numbers_config().min_confidence
    b = pq.read_table(identity_dir(match_id) / BOXES, columns=["track_id", "piece"])
    track, piece = b["track_id"].to_pylist(), b["piece"].to_pylist()
    for r, n, c in zip(
        box["row"].to_numpy(), box["number"].to_pylist(), box["confidence"].to_numpy(), strict=True
    ):
        if n and c >= bar:
            out.setdefault(f"{track[r]}:{piece[r]}", Counter())[n] += 1
    return out


def build_state(
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], dict[str, dict[int, bytes]]]:
    """The page's players (references and questions) and the crops it shows, per match."""
    import pyarrow.parquet as pq

    from saha_ml.identity.config import load_identity_config
    from saha_ml.identity.crops import identity_dir, load_crops
    from saha_ml.identity.gallery import (
        _centroid,
        _crop_index,
        labelled_matches,
        load_gallery,
        suggest_names,
    )
    from saha_ml.identity.group import PIECES
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.numbers.vote import roster_numbers
    from saha_ml.review.identities import labels_path
    from saha_ml.team.check import our_letter

    cfg = load_identity_config()
    t = cfg.teach
    roster = load_roster()
    number_of = {n: k for k, names in roster_numbers().items() for n in names}
    players = [p["name"] for p in roster]
    crops_of: dict[str, dict[int, bytes]] = {}
    shown: dict[str, set[int]] = {}

    def show(m: str, rows: list[int]) -> list[int]:
        shown.setdefault(m, set()).update(rows)
        return rows

    # references: each player's biggest named pieces on the checked matches, and pieces said yes
    examples: dict[str, list[tuple[str, list[int]]]] = {p: [] for p in players}
    for m in labelled_matches():
        labels = json.loads(labels_path(m).read_text())
        index = _crop_index(m)
        if index is None:
            continue
        rows, _ = index
        for g in labels["groups"]:
            if g.get("name") and g.get("team") == labels.get("ours"):
                name = canonical(g["name"], roster)
                for tp in g["pieces"]:
                    r = rows.get(f"{tp[0]}:{tp[1]}", [])
                    if r:
                        examples.setdefault(name, []).append((m, r))
    asked = {m: latest(load_answers(m)) for m in unchecked_matches()}
    for m, last in asked.items():
        index = _crop_index(m)
        if index is None:
            continue
        rows, _ = index
        for (tr, pc, name), a in last.items():
            if a == "yes" and rows.get(f"{tr}:{pc}"):
                examples.setdefault(name, []).append((m, rows[f"{tr}:{pc}"]))
    # questions: pieces of our team on unchecked matches that may be each player
    questions: dict[str, list[dict[str, Any]]] = {p: [] for p in players}
    for m in unchecked_matches():
        ours = our_letter(m)
        index = _crop_index(m, space=m)
        gallery = load_gallery(exclude=m)
        if index is None or ours is None or not gallery["players"]:
            continue
        rows, emb = index
        pieces = pq.read_table(identity_dir(m) / PIECES).to_pydict()
        named = {g: v.get("name") for g, v in suggest_names(m).items()}  # already named: skip
        reads = piece_reads(m)
        fps = load_ingested(m).video.fps_value
        owners = np.asarray(gallery["owners"])
        names = list(gallery["players"])
        keys, groups, cents, seconds = [], [], [], []
        for tr, pc, team, grp, boxes in zip(
            pieces["track_id"], pieces["piece"], pieces["team"], pieces["group"],
            pieces["boxes"], strict=True,
        ):  # fmt: skip
            r = rows.get(f"{tr}:{pc}", [])
            if team != ours or len(r) < t.min_crops:
                continue
            keys.append((int(tr), int(pc)))
            groups.append(grp)
            cents.append(_centroid(emb, r))
            seconds.append(int(boxes))
        if not keys:
            continue
        sims = np.stack(cents) @ gallery["centroids"].T
        best = np.stack([sims[:, owners == n].max(1) for n in names], axis=1)  # piece x player
        order = np.argsort(-best, axis=1)
        last = asked.get(m, {})
        for j, name in enumerate(names):
            if name not in questions:
                continue
            number = number_of.get(name)
            cands = []
            for i, (tr, pc) in enumerate(keys):
                if (tr, pc, name) in last or (groups[i] and named.get(groups[i]) == name):
                    continue
                rank = int(np.where(order[i] == j)[0][0])
                read = reads.get(f"{tr}:{pc}", Counter()).get(number, 0) if number else 0
                if (rank <= 1 and best[i, j] >= t.min_similarity) or read:
                    other = best[i, order[i][1] if rank == 0 else order[i][0]]
                    cands.append((read, float(best[i, j]), float(best[i, j] - other), i))
            cands.sort(key=lambda c: (-c[0], -c[1]))
            per_group: Counter[str] = Counter()
            for read, sim, margin, i in cands:
                grp = groups[i] or f"none{i}"
                if per_group[grp] >= t.per_group:
                    continue
                per_group[grp] += 1
                tr, pc = keys[i]
                questions[name].append({
                    "match": m,
                    "piece": [tr, pc],
                    "similarity": round(sim, 3),
                    "margin": round(margin, 3),
                    "number_reads": read,
                    "seconds": round(seconds[i] / fps, 1),
                    "crops": show(m, spread(rows[f"{tr}:{pc}"], t.crops_shown)),
                })  # fmt: skip
        log(f"{m}: questions found")
    out_players = []
    for name in players:
        ex = sorted(examples.get(name, []), key=lambda e: -len(e[1]))
        refs = [{"match": m, "crop": show(m, spread(r, 1))[0]} for m, r in ex[: t.references]]
        q = sorted(questions[name], key=lambda c: (-c["number_reads"], -c["similarity"]))
        out_players.append({
            "name": name,
            "number": number_of.get(name),
            "examples": len(ex),
            "references": refs,
            "questions": q[: t.per_player],
        })  # fmt: skip
    out_players.sort(key=lambda p: p["examples"])
    for m, idx in shown.items():
        crops = load_crops(m)
        assert crops is not None
        jpegs = crops["jpeg"]
        crops_of[m] = {i: jpegs[i].as_py() for i in sorted(idx)}
    done = {m: len(load_answers(m)) for m in unchecked_matches()}
    return {"players": out_players, "answers_so_far": done}, crops_of


def serve(
    *, port: int = 8766, open_browser: bool = True, log: Callable[[str], None] = print
) -> None:
    state, crops_of = build_state(log)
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
                self._send(
                    HTTPStatus.OK,
                    json.dumps(state, ensure_ascii=False).encode(),
                    "application/json",
                )
            elif self.path.startswith("/crop/"):
                m, _, name = self.path.removeprefix("/crop/").partition("/")
                try:
                    body = crops_of[m][int(name.removesuffix(".jpg"))]
                    self._send(HTTPStatus.OK, body, "image/jpeg", cache=True)
                except (KeyError, ValueError):
                    self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/answer":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if body["match"] not in crops_of:
                    raise ValueError(f"no questions on {body['match']}")
                with lock:
                    save_answer(body["match"], tuple(body["piece"]), body["player"], body["answer"])
                self._send(HTTPStatus.OK, b'{"ok": true}', "application/json")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    n = sum(len(p["questions"]) for p in state["players"])
    log(f"teach the models our players: {n} questions at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
