"""`saha review teach`: quick yes/no questions that teach the models our players (Phase M4).

The captain doesn't check every match. Instead, for each player of the roster, the page shows a
strip of the player from the matches already checked, and pieces from matches not checked (no
saved identities; never golden) that may be them: pieces whose look is near the player's (the
gallery's space, as names are suggested: the player first or second, at `teach.min_similarity`
or more), and pieces where the player's shirt number was read; pieces in a group already
suggested as the player, and pieces said to be another player, are skipped. With a
`saha identity players` report on disk, only players named right less than `teach.focus_below`
of their time get new questions (the weakest first); every player's earlier "yes" pieces are
shown again, to remove crops. Each answer is saved at once to
data/matches/<match_id>/labels/teach.json (never in git):

    {"match_id": ..., "by": "captain",
     "answers": [{"piece": [track_id, piece], "player": "...", "answer": "yes" | "no" | "unsure",
                  "not_frames": [frame, ...], "at": ...}, ...]}

A later answer about the same piece and player replaces the earlier one. A piece answered "yes"
for one player is that player, except the crops the captain removed (`not_frames`, the frames of
crops showing someone else: a piece can hold a swap): the look head is taught its other crops as
a named piece and each removed crop as not that player (saha_ml/identity/head.py), the gallery
holds its other crops (names are suggested from them on other matches), and the number reader is
taught its boxes, but not those nearer in time to a removed crop than to a kept one
(saha_ml/numbers/tune.py). A "no" teaches the head that the piece isn't that player.

Training and scoring stay apart: golden is never asked about, shown, or used to pick questions
(its saved names are left out of the page's gallery). The first round (2026-12-25) picked its
questions with golden's names in the gallery; the answers to the 39 questions that wouldn't have
been picked without them are listed under "picked_with_golden" in teach.json, kept (they aren't
asked again) but never taught. These matches have no full check, so
they never count as checked matches: `saha identity eval` and `saha identity players` don't
score them, and they only ever add training examples for the checked matches' honest scores.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections import Counter
from collections.abc import Callable, Sequence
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


def golden_picked(match_id: str) -> set[tuple[int, int, str]]:
    """(track_id, piece, player) of answers to questions picked with golden's names: never
    taught."""
    from saha_ml.identity.roster import canonical, load_roster

    path = teach_path(match_id)
    if not path.exists():
        return set()
    roster = load_roster()
    return {
        (int(t), int(p), canonical(n, roster))
        for t, p, n in json.loads(path.read_text()).get("picked_with_golden", [])
    }


def answered(match_id: str, answer: str) -> dict[str, list[tuple[int, int]]]:
    """Player -> pieces answered `answer` for them on the match, to teach. A piece said to be
    one player is never also kept as another ("yes" twice: the piece is left out), and answers
    to questions picked with golden's names are left out."""
    skip = golden_picked(match_id)
    last = {k: v for k, v in latest(load_answers(match_id)).items() if k not in skip}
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


def removed_frames(match_id: str) -> dict[tuple[int, int, str], set[int]]:
    """(track_id, piece, player) -> frames of the crops the captain removed from a piece whose
    last answer for that player is "yes"."""
    from saha_ml.identity.roster import canonical, load_roster

    roster = load_roster()
    out: dict[tuple[int, int, str], set[int]] = {}
    for a in load_answers(match_id):
        t, p = a["piece"]
        key = (int(t), int(p), canonical(a["player"], roster))
        out[key] = {int(f) for f in a.get("not_frames", [])} if a["answer"] == "yes" else set()
    return {k: v for k, v in out.items() if v}


def checked_fixes(
    match_id: str,
) -> tuple[dict[tuple[int, int, str], set[int]], set[tuple[int, int, str]]]:
    """A checked match's fixes, made in the page's strip of examples: (track_id, piece, player)
    -> frames of crops of a piece named that player that show someone else, and the named pieces
    that aren't that player at all (answered "no")."""
    wrong = {(t, p, n) for n, ps in answered(match_id, "no").items() for t, p in ps}
    return removed_frames(match_id), wrong


def yes_crops(
    match_id: str, rows: dict[str, list[int]], frames: np.ndarray
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Player -> per piece answered yes for them (as `answered`): its crops' rows kept, and the
    rows the captain removed. `rows`: "track_id:piece" -> crop rows; `frames`: frame per crop
    row."""
    removed = removed_frames(match_id)
    out: dict[str, list[tuple[list[int], list[int]]]] = {}
    for name, pieces in answered(match_id, "yes").items():
        for t, p in pieces:
            r = rows.get(f"{t}:{p}", [])
            gone = removed.get((t, p, name), set())
            out.setdefault(name, []).append((
                [i for i in r if int(frames[i]) not in gone],
                [i for i in r if int(frames[i]) in gone],
            ))  # fmt: skip
    return out


def near_kept(box_frames: np.ndarray, crop_frames: np.ndarray, removed: set[int]) -> np.ndarray:
    """Per box of a piece, True unless the piece's crop nearest in time is one the captain
    removed (ties go to the earlier crop)."""
    box_frames = np.asarray(box_frames)
    if not removed or len(crop_frames) == 0:
        return np.ones(len(box_frames), bool)
    c = np.sort(np.asarray(crop_frames))
    nearest = c[np.abs(box_frames[:, None] - c[None, :]).argmin(1)]
    return ~np.isin(nearest, sorted(removed))


def crop_frames(match_id: str) -> np.ndarray:
    """The frame of each crop row of the match's crops table."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import CROPS, identity_dir

    return pq.read_table(identity_dir(match_id) / CROPS, columns=["frame"])["frame"].to_numpy()


def focus_players(below: float) -> dict[str, float] | None:
    """Players named right less than `below` of their time in the latest `saha identity players`
    report, with that share; None without a report."""
    folder = data_dir() / "reports" / "identity"
    reports = sorted(folder.glob("players_*/results.json")) if folder.exists() else []
    if not reports:
        return None
    players = json.loads(reports[-1].read_text())["players"]
    return {
        p: float(s["named_right"] or 0.0)
        for p, s in players.items()
        if (s["named_right"] or 0.0) < below
    }


def save_answer(
    match_id: str,
    piece: tuple[int, int],
    player: str,
    answer: str,
    not_frames: list[int] | None = None,
) -> Path:
    if answer not in ANSWERS:
        raise ValueError(f"answer {answer!r}: one of {ANSWERS}")
    if not_frames and answer != "yes":
        raise ValueError("crops are removed only from a yes answer")
    path = teach_path(match_id)
    doc = (
        json.loads(path.read_text())
        if path.exists()
        else {"match_id": match_id, "by": "captain", "answers": []}
    )
    entry: dict[str, Any] = {
        "piece": [int(piece[0]), int(piece[1])],
        "player": player,
        "answer": answer,
    }
    if not_frames:
        entry["not_frames"] = sorted({int(f) for f in not_frames})
    entry["at"] = datetime.now(UTC).isoformat(timespec="seconds")
    doc["answers"].append(entry)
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
    log: Callable[[str], None] = print, players_asked: Sequence[str] | None = None
) -> tuple[dict[str, Any], dict[str, dict[int, bytes]]]:
    """The page's players (references, questions and earlier yes answers) and the crops it
    shows, per match. Golden's saved names never pick, show or rank anything here. Questions go
    to `players_asked` if given (roster spelling), else to the players named right under
    `teach.focus_below`. A player whose number others of ours wear too gets the pieces that look
    most like them first (the look tells the wearers apart), not the most read. For players asked
    about by name, pieces in rows already named them are asked too (quick yeses that become
    examples), up to `teach.per_group_asked` a row."""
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
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.numbers.vote import roster_numbers
    from saha_ml.review.identities import labels_path
    from saha_ml.team.check import our_letter

    cfg = load_identity_config()
    t, g_cfg = cfg.teach, cfg.gallery
    golden = set(golden_matches())
    roster = load_roster()
    number_of = {n: k for k, names in roster_numbers().items() for n in names}
    players = [p["name"] for p in roster]
    focus = focus_players(t.focus_below)
    if players_asked:
        unknown = [p for p in players_asked if canonical(p, roster) not in players]
        if unknown:
            raise ValueError(f"not in the roster: {', '.join(unknown)}")
        shares = focus_players(1.01) or {}
        focus = {canonical(p, roster): shares.get(canonical(p, roster)) for p in players_asked}
        log(f"questions for the players asked about: {len(focus)}")
    elif focus is None:
        log("no `saha identity players` report: questions for every player")
    else:
        log(f"questions for players named right under {t.focus_below:.0%}: {len(focus)}")
    shared = {n for n, ws in roster_numbers().items() if len(ws) > 1}
    crops_of: dict[str, dict[int, bytes]] = {}
    shown: dict[str, set[int]] = {}
    frames_of: dict[str, np.ndarray] = {}

    def show(m: str, rows: list[int]) -> list[int]:
        shown.setdefault(m, set()).update(rows)
        return rows

    def frames(m: str, rows: list[int]) -> list[int]:
        if m not in frames_of:
            frames_of[m] = crop_frames(m)
        return [int(frames_of[m][i]) for i in rows]

    # references: each player's biggest named pieces on the checked matches (not golden), and
    # the pieces said yes. Any crop in the strip can be removed (someone else): its piece then
    # opens below the strip, to remove its other wrong crops or answer that none of it is them.
    examples: dict[str, list[dict[str, Any]]] = {p: [] for p in players}

    def example(
        m: str, tp: tuple[int, int], r: list[int], answer: str, gone: set[int], checked: bool
    ) -> dict[str, Any]:
        return {"match": m, "piece": list(tp), "rows": r, "answer": answer, "not_frames": gone,
                "checked": checked}  # fmt: skip

    for m in labelled_matches():
        if m in golden:
            continue
        labels = json.loads(labels_path(m).read_text())
        index = _crop_index(m)
        if index is None:
            continue
        rows, _ = index
        fixed = latest(load_answers(m))
        removed = removed_frames(m)
        for g in labels["groups"]:
            if g.get("name") and g.get("team") == labels.get("ours"):
                name = canonical(g["name"], roster)
                for tr, pc in ((int(a), int(b)) for a, b in g["pieces"]):
                    r = rows.get(f"{tr}:{pc}", [])
                    if r:
                        examples.setdefault(name, []).append(example(
                            m, (tr, pc), r, fixed.get((tr, pc, name), "yes"),
                            removed.get((tr, pc, name), set()), True,
                        ))  # fmt: skip
    asked = {m: latest(load_answers(m)) for m in unchecked_matches()}
    earlier: dict[str, list[dict[str, Any]]] = {p: [] for p in players}
    for m in asked:
        index = _crop_index(m)
        if index is None:
            continue
        rows, _ = index
        removed = removed_frames(m)
        for (tr, pc), name in (
            ((tp[0], tp[1]), n) for n, tps in answered(m, "yes").items() for tp in tps
        ):
            r = rows.get(f"{tr}:{pc}", [])
            if not r:
                continue
            gone = removed.get((tr, pc, name), set())
            if len(r) > len(gone):
                examples.setdefault(name, []).append(example(m, (tr, pc), r, "yes", gone, False))
            crops = show(m, spread(r, t.crops_shown))
            earlier.setdefault(name, []).append({
                "match": m,
                "piece": [tr, pc],
                "crops": crops,
                "frames": frames(m, crops),
                "not_frames": sorted(gone),
                "answer": "yes",
            })  # fmt: skip

    def piece_card(e: dict[str, Any]) -> dict[str, Any]:
        crops = show(e["match"], spread(e["rows"], t.crops_shown))
        first = crops[len(crops) // 2] if crops else e["rows"][0]
        return {
            "match": e["match"],
            "piece": e["piece"],
            "crop": first,
            "frame": frames(e["match"], [first])[0],
            "crops": crops,
            "frames": frames(e["match"], crops),
            "not_frames": sorted(e["not_frames"]),
            "answer": e["answer"],
            "checked": e["checked"],
        }

    # questions: pieces of our team on unchecked matches that may be each player
    questions: dict[str, list[dict[str, Any]]] = {p: [] for p in players}
    for m in unchecked_matches():
        ours = our_letter(m)
        index = _crop_index(m, space=m)
        gallery = load_gallery(exclude=m, skip=golden)
        if index is None or ours is None or not gallery["players"]:
            continue
        rows, emb = index
        pieces = pq.read_table(identity_dir(m) / PIECES).to_pydict()
        named = {g: v.get("name") for g, v in suggest_names(m, skip=golden).items()}
        reads = piece_reads(m)
        fps = load_ingested(m).video.fps_value
        owners = np.asarray(gallery["owners"])
        names = list(gallery["players"])
        last = asked.get(m, {})
        someone = {(tr, pc) for (tr, pc, _), a in last.items() if a == "yes"}
        keys, groups, cents, seconds = [], [], [], []
        for tr, pc, team, grp, boxes in zip(
            pieces["track_id"], pieces["piece"], pieces["team"], pieces["group"],
            pieces["boxes"], strict=True,
        ):  # fmt: skip
            r = rows.get(f"{tr}:{pc}", [])
            if team != ours or len(r) < t.min_crops or (int(tr), int(pc)) in someone:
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
        for name in players:
            if focus is not None and name not in focus:
                continue
            number = number_of.get(name)
            j = names.index(name) if name in names else None
            cands = []
            for i, (tr, pc) in enumerate(keys):
                already = bool(groups[i]) and named.get(groups[i]) == name
                if (tr, pc, name) in last or (already and not players_asked):
                    continue
                read = reads.get(f"{tr}:{pc}", Counter()).get(number, 0) if number else 0
                sim, margin, close = 0.0, 0.0, False
                if j is not None:
                    rank = int(np.where(order[i] == j)[0][0])
                    other = best[i, order[i][1] if rank == 0 else order[i][0]]
                    sim, margin = float(best[i, j]), float(best[i, j] - other)
                    close = rank <= 1 and sim >= t.min_similarity
                    top = best[i, order[i][0]]
                    if rank > 0 and top >= g_cfg.min_similarity and top - sim >= g_cfg.min_margin:
                        read = 0  # clearly someone else by look (the keeper's shirt reads 7)
                if close or read:
                    cands.append((read, sim, margin, i))
            if number in shared:  # the wearers look apart, so the look ranks
                cands.sort(key=lambda c: -c[1])
            else:
                cands.sort(key=lambda c: (-c[0], -c[1]))
            per_group: Counter[str] = Counter()
            cap = t.per_group_asked if players_asked else t.per_group
            for read, sim, margin, i in cands:
                grp = groups[i] or f"none{i}"
                if per_group[grp] >= cap:
                    continue
                per_group[grp] += 1
                tr, pc = keys[i]
                crops = show(m, spread(rows[f"{tr}:{pc}"], t.crops_shown))
                questions[name].append({
                    "match": m,
                    "piece": [tr, pc],
                    "similarity": round(sim, 3),
                    "margin": round(margin, 3),
                    "number_reads": read,
                    "seconds": round(seconds[i] / fps, 1),
                    "crops": crops,
                    "frames": frames(m, crops),
                    "row_named": bool(groups[i]) and named.get(groups[i]) == name,
                })  # fmt: skip
        log(f"{m}: questions found")
    # quick crops (`saha identity quick`): rows of crops from sampled frames, on matches not
    # yet run through the whole pipeline; they come first
    from saha_ml.identity.quick import load_quick, quick_matches, quick_questions

    quick_rows: dict[str, list[dict[str, Any]]] = {}
    quick_shown: dict[str, set[int]] = {}
    for m in quick_matches():
        wanted = [n for n in players if focus is None or n in focus]
        found = quick_questions(m, wanted, load_gallery(exclude=m, skip=golden), cfg)
        for name, rows in found.items():
            quick_rows.setdefault(name, []).extend(rows)
            for r in rows:
                quick_shown.setdefault(r["src"], set()).update(r["crops"])
        log(f"{m}: quick crops: {sum(len(r) for r in found.values())} rows")
    out_players = []
    for name in players:
        if number_of.get(name) in shared:
            q = sorted(questions[name], key=lambda c: -c["similarity"])
        else:
            q = sorted(questions[name], key=lambda c: (-c["number_reads"], -c["similarity"]))
        asked_about = focus is None or name in focus
        if not asked_about and not earlier.get(name) and not examples.get(name):
            continue  # nothing to ask, fix or show
        ex = sorted(examples.get(name, []), key=lambda e: -len(e["rows"]))
        good = [e for e in ex if e["answer"] != "no"]
        refs = [piece_card(e) for e in good[: t.references]]
        flagged = [  # pieces of checked matches fixed earlier (yes answers are under "earlier")
            piece_card(e) for e in ex if e["checked"] and (e["not_frames"] or e["answer"] != "yes")
        ]
        out_players.append({
            "name": name,
            "number": number_of.get(name),
            "examples": len(good),
            "named_right": None if focus is None else focus.get(name),
            "focus": focus is None or name in focus,
            "references": refs,
            "flagged": flagged,
            "questions": (quick_rows.get(name, []) + q[: t.per_player]) if asked_about else [],
            "earlier": earlier.get(name, []),
        })  # fmt: skip
    # the players asked about first, the least often named right first; then the others
    out_players.sort(
        key=lambda p: (not p["focus"], p["named_right"] if p["named_right"] is not None else 0,
                       p["examples"])
    )  # fmt: skip
    for m, idx in shown.items():
        crops = load_crops(m)
        assert crops is not None
        jpegs = crops["jpeg"]
        crops_of[m] = {i: jpegs[i].as_py() for i in sorted(idx)}
    for src, idx in quick_shown.items():
        table = load_quick(src.removesuffix("~quick"))
        assert table is not None
        crops_of[src] = {i: table["jpeg"][i].as_py() for i in sorted(idx)}
    done = {m: len(load_answers(m)) for m in unchecked_matches()}
    return {"players": out_players, "answers_so_far": done}, crops_of


def save_from_page(body: dict[str, Any], crops_of: dict[str, dict[int, bytes]]) -> Path:
    """Saves an answer the page sent: on a quick row (kind "quick") to the match's quick
    answers, else to its teaching answers. Only matches the page shows are taken."""
    not_frames = [int(f) for f in body.get("not_frames") or []]
    if body.get("kind") == "quick":
        from saha_ml.identity.quick import save_answer as save_quick

        if f"{body['match']}~quick" not in crops_of:
            raise ValueError(f"no quick crops shown for {body['match']}")
        return save_quick(body["match"], body["player"], body["crops"], body["answer"], not_frames)
    if body["match"] not in crops_of:
        raise ValueError(f"no questions on {body['match']}")
    return save_answer(
        body["match"], tuple(body["piece"]), body["player"], body["answer"], not_frames
    )


class QuickRows:
    """More rows of a quick match's crops while the page runs: by the player's yes crops on
    the match, or from one of its look groups ("people in this match")."""

    def __init__(self, crops_of: dict[str, dict[int, bytes]]) -> None:
        from saha_ml.identity.config import load_identity_config
        from saha_ml.identity.roster import load_roster

        self.crops_of = crops_of
        self.cfg = load_identity_config()
        self.roster = load_roster()
        self.data: dict[str, dict[str, Any]] = {}

    def _match(self, match: str) -> dict[str, Any]:
        from saha_ml.identity.quick import gallery_space, load_quick
        from saha_ml.ingest.pipeline import load_ingested

        if f"{match}~quick" not in self.crops_of:
            raise ValueError(f"no quick crops shown for {match}")
        if match not in self.data:
            table = load_quick(match)
            assert table is not None
            self.data[match] = {
                "emb": gallery_space(match),
                "frame": table["frame"].to_numpy(),
                "fps": load_ingested(match).video.fps_value,
                "jpegs": table["jpeg"],
            }
        return self.data[match]

    def _show(self, match: str, crops: Sequence[int]) -> None:
        jpegs = self._match(match)["jpegs"]
        self.crops_of[f"{match}~quick"].update({i: jpegs[i].as_py() for i in crops})

    def more(self, match: str, player: str) -> dict[str, Any] | None:
        from saha_ml.identity.quick import more_like_yes
        from saha_ml.identity.roster import canonical

        d = self._match(match)
        row = more_like_yes(
            match, canonical(player, self.roster), d["emb"], d["frame"], d["fps"],
            set(self.crops_of[f"{match}~quick"]), self.cfg,
        )  # fmt: skip
        if row:
            self._show(match, row["crops"])
        return row

    def people(self, match: str) -> list[dict[str, Any]]:
        from saha_ml.identity.quick import people

        d = self._match(match)
        if "groups" not in d:
            d["groups"] = people(d["emb"], self.cfg.quick.people_groups)[1]
        q = self.cfg.quick
        out = []
        for g, crops in enumerate(d["groups"]):
            if len(crops) >= q.min_group_crops:
                shown = crops[: q.group_shown]
                self._show(match, shown)
                out.append({"id": g, "crops": shown, "size": len(crops)})
        return out

    def group(self, match: str, player: str, g: int) -> dict[str, Any] | None:
        from saha_ml.identity.quick import group_row
        from saha_ml.identity.roster import canonical

        d = self._match(match)
        if "groups" not in d:
            self.people(match)
        row = group_row(
            match, canonical(player, self.roster), d["groups"][g], d["frame"], d["fps"],
            set(), self.cfg,
        )  # fmt: skip
        if row:
            self._show(match, row["crops"])
        return row


def serve(
    *,
    port: int = 8766,
    open_browser: bool = True,
    log: Callable[[str], None] = print,
    players: Sequence[str] | None = None,
) -> None:
    from urllib.parse import parse_qs, urlparse

    from saha_ml.identity.quick import quick_matches

    state, crops_of = build_state(log, players)

    page = PAGE.read_bytes()
    lock = threading.Lock()
    rows = QuickRows(crops_of)
    state["quick_matches"] = [m for m in quick_matches() if f"{m}~quick" in crops_of]
    state["quick_more_rows"] = rows.cfg.quick.more_rows
    # what happened since the page started, so a reload of the page keeps it: the answers given
    # and the rows found while it ran (more like these, a person picked)
    state["answered"], state["extra"] = [], []

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any) -> None:
            self._send(HTTPStatus.OK, json.dumps(data, ensure_ascii=False).encode(),
                       "application/json")  # fmt: skip

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if path in ("/", "/index.html"):
                    self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                elif path == "/api/state":
                    with lock:
                        self._json(state)
                elif path == "/api/more":
                    with lock:
                        row = rows.more(q["match"], q["player"])
                        if row:
                            state["extra"].append({"player": q["player"], "row": row})
                        self._json({"row": row})
                elif path == "/api/people":
                    with lock:
                        self._json({"groups": rows.people(q["match"])})
                elif path == "/api/group":
                    with lock:
                        row = rows.group(q["match"], q["player"], int(q["id"]))
                        if row:
                            state["extra"].append({"player": q["player"], "row": row})
                        self._json({"row": row})
                elif path.startswith("/crop/"):
                    m, _, name = path.removeprefix("/crop/").partition("/")
                    try:
                        body = crops_of[m][int(name.removesuffix(".jpg"))]
                        self._send(HTTPStatus.OK, body, "image/jpeg", cache=True)
                    except (KeyError, ValueError):
                        self._send(HTTPStatus.NOT_FOUND, b"no such crop", "text/plain")
                else:
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            except (KeyError, ValueError, IndexError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/answer":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with lock:
                    save_from_page(body, crops_of)
                    state["answered"].append(
                        {
                            k: body.get(k)
                            for k in ("match", "piece", "player", "answer", "not_frames")
                        }
                    )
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
