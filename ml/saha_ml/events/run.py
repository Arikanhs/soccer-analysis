"""`saha run-match <id> --stage events`: touches, passes, shots, possession and heatmaps (M5).

Reads the positions stage (people and the ball in meters), the teams stage (teams, keepers, the
side each team defends per half) and the identity stage (look groups, named as a new match's
would be: `suggest_names`, from the other matches only; with `names.checked`, the captain's saved
names and teams where the match's identities were checked). Writes:

    data/matches/<id>/events/touches.parquet   one row per touch
    data/matches/<id>/events/events.parquet    passes and shots
    data/matches/<id>/events/rebounds.parquet  the ball off the boards
    data/matches/<id>/events/heatmaps.npz      per named player of ours and per team: counts per cell
    data/matches/<id>/events/events.json       counts per team and player, possession, settings

Coordinates are the pitch's (x along the length from the camera's left goal); the heatmaps are
turned so our team attacks toward +x in both halves. Player names: never in git.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.events.chains import Event, Geometry, Sides, build_events, possession
from saha_ml.events.config import EventsConfig, load_events_config
from saha_ml.events.detect import Ball, People, Picture, Rebound, Touch, detect_touches
from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir

TOUCHES, EVENTS, REBOUNDS, HEATMAPS, SUMMARY = (
    "touches.parquet", "events.parquet", "rebounds.parquet", "heatmaps.npz", "events.json",
)  # fmt: skip


def events_dir(match_id: str) -> Path:
    return match_dir(match_id) / "events"


def _cols(path: Path, names: list[str] | None = None) -> dict[str, np.ndarray]:
    t = pq.read_table(path, columns=names)
    return {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}


def checked_people(
    match_id: str, track: np.ndarray, piece: np.ndarray, frame: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per identity box, the person and team the captain saved (labels/identities.json, with the
    single photos moved in `saha review check`): our team's rows by name (rows with one name are
    one player), every other row as itself; None where nobody can be said (a piece holding two
    people, a photo moved to "not sure"). None for a match whose identities aren't checked."""
    from saha_ml.identity.check import NOT_OURS, REMOVE, box_moves
    from saha_ml.identity.evaluate import MIXED
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.review.identities import labels_path

    path = labels_path(match_id)
    if not path.exists():
        return None
    labels = json.loads(path.read_text())
    roster, ours = load_roster(), labels.get("ours")
    who: dict[tuple[int, int], str | None] = {}
    team_of: dict[tuple[int, int], str | None] = {}
    for g in labels["groups"]:
        mixed = g.get("team") == MIXED
        name = canonical(g["name"], roster) if g.get("name") and g.get("team") == ours else None
        for t, p in g["pieces"]:
            who[(int(t), int(p))] = None if mixed else name or f"row {g['id']}"
            team_of[(int(t), int(p))] = None if mixed else g.get("team")
    keys = list(zip(track.tolist(), piece.tolist(), strict=True))
    person = np.array([who.get(k) for k in keys], object)
    team = np.array([team_of.get(k) for k in keys], object)
    moved = box_moves(match_id, track, piece, frame)
    for i in np.flatnonzero(moved != None):  # noqa: E711
        if moved[i] == REMOVE:
            person[i] = None
        elif moved[i] == NOT_OURS:  # one of theirs or the referee: which isn't saved
            person[i], team[i] = None, None
        else:
            person[i], team[i] = canonical(moved[i], roster), ours
    return person, team


NOT_THEM = ""  # a piece the captain said isn't the player its row is named after
ANSWERED, ROW_ANSWERED, SUGGESTED = 2, 1, 0  # how far a taught name is trusted


def taught_people(
    match_id: str,
    track: np.ndarray,
    piece: np.ndarray,
    group: np.ndarray,
    names: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, dict[str, str]] | None:
    """Per identity box of a match whose identities aren't checked, what the captain's answers
    on it say: the teaching answers (labels/teach.json, the last answer per piece and player;
    those picked with golden's names too: they only keep golden out of teaching) and the rows
    named on `saha review names` (labels/names.json; they win). A piece answered yes for one
    player, or in a row named there, is that player (ANSWERED). A row with no suggested name
    (`names`: group -> name) whose answered pieces all say one player is that player
    (ROW_ANSWERED). A piece answered no for the name its row gets, or in a row said not to be
    ours, is NOT_THEM. None where the answers say nothing. Also each box's trust, and the rows
    the answers name. None for a match without answers."""
    from saha_ml.identity.teach import latest, load_answers
    from saha_ml.review.names import row_answers

    last = latest(load_answers(match_id))
    on_page, not_ours = row_answers(match_id)
    if not last and not on_page and not not_ours:
        return None
    yes: dict[tuple[int, int], set[str]] = {}
    no: dict[tuple[int, int], set[str]] = {}
    for (t, p, name), answer in last.items():
        (yes if answer == "yes" else no).setdefault((t, p), set()).add(name)
    said = {k: next(iter(v)) for k, v in yes.items() if len(v) == 1}  # two yeses: unsure
    said.update(on_page)
    keys = list(zip(track.tolist(), piece.tolist(), strict=True))
    rows_say: dict[str, set[str]] = {}
    for k, g in zip(keys, group.tolist(), strict=True):
        if g and k in said:
            rows_say.setdefault(g, set()).add(said[k])
    rows = {g: next(iter(v)) for g, v in rows_say.items() if len(v) == 1 and g not in names}
    out = np.full(len(keys), None, object)
    trust = np.full(len(keys), SUGGESTED, np.int8)
    for i, (k, g) in enumerate(zip(keys, group.tolist(), strict=True)):
        if k in not_ours:
            out[i] = NOT_THEM
        elif k in said:
            out[i], trust[i] = said[k], ANSWERED
        elif (n := names.get(g) or rows.get(g)) is not None:
            if n in no.get(k, ()):
                out[i] = NOT_THEM
            elif g in rows:
                out[i], trust[i] = rows[g], ROW_ANSWERED
    return out, trust, rows


def clashing_pieces(
    person: np.ndarray,
    trust: np.ndarray,
    key: list[tuple[int, int]],
    frame: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    named: set[str],
    apart_m: float,
    share: float,
) -> set[tuple[int, int]]:
    """Pieces (`key` per box: identity track and piece) whose name a more trusted box contradicts:
    in `share` or more of a piece's boxes, another box with the same name stands more than
    `apart_m` away in the same frame (two people) and is trusted more (`trust`). Boxes of our
    team only (`person` in `named`)."""
    at: dict[tuple[int, str], list[int]] = {}
    size: Counter[tuple[int, int]] = Counter()
    for i in np.flatnonzero([n in named for n in person]):
        at.setdefault((int(frame[i]), person[i]), []).append(int(i))
        size[key[i]] += 1
    lost: Counter[tuple[int, int]] = Counter()
    for ii in at.values():
        for a in ii if len(ii) > 1 else ():
            if any(
                trust[b] > trust[a] and np.hypot(x[a] - x[b], y[a] - y[b]) > apart_m for b in ii
            ):
                lost[key[a]] += 1
    return {k for k, c in lost.items() if c >= share * size[k]}


def load_match(match_id: str, cfg: EventsConfig | None = None) -> dict[str, Any]:
    """Everything the rules need for one match, as arrays."""
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.gallery import suggest_names
    from saha_ml.identity.group import BOXES
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.pitch.geometry import load_pitch_geometry
    from saha_ml.team.check import our_letter

    base = match_dir(match_id)
    video = load_ingested(match_id).video
    fps = video.fps_value
    b = _cols(base / "positions" / "ball.parquet")
    n = int(b["frame"].max()) + 1
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    x[b["frame"]], y[b["frame"]] = b["x_m"], b["y_m"]
    known = np.isfinite(x)
    valid = np.zeros(n, bool)
    valid[b["frame"]] = (
        np.isfinite(b["x_m"]) & ~b["in_air"].astype(bool) & ~b["camera_flagged"].astype(bool)
    )
    ball = Ball(x=x, y=y, valid=valid, known=known)

    p = _cols(
        base / "positions" / "people.parquet",
        ["frame", "track_id", "piece", "x_m", "y_m", "speed_mps", "kept"],
    )
    teams = _cols(base / "teams" / "boxes.parquet", ["team", "role"])
    ident = _cols(identity_dir(match_id) / BOXES, ["frame", "track_id", "piece", "group"])
    groups = ident["group"]
    ours = our_letter(match_id)
    cfg = cfg or load_events_config()
    checked = (
        checked_people(match_id, ident["track_id"], ident["piece"], ident["frame"])
        if cfg.names.checked
        else None
    )
    taught = None
    if checked is None:
        names = {g: s["name"] for g, s in suggest_names(match_id).items() if s.get("name")}
        if cfg.names.taught:
            taught = taught_people(
                match_id, ident["track_id"], ident["piece"], ident["group"], names
            )
        if taught is not None:  # a piece the captain named is ours
            teams = {k: v.astype(object) for k, v in teams.items()}
            for i in np.flatnonzero((taught[0] != None) & (taught[0] != NOT_THEM)):  # noqa: E711
                teams["team"][i] = ours
                if teams["role"][i] == "referee":
                    teams["role"][i] = "player"
    else:  # the captain's: a saved row's team replaces the teams stage's
        names = {}
        teams = {k: v.astype(object) for k, v in teams.items()}
        for i in np.flatnonzero(checked[1] != None):  # noqa: E711
            teams["team"][i] = checked[1][i]
            if checked[1][i] == "referee":
                teams["role"][i] = "referee"
            elif teams["role"][i] == "referee":
                teams["role"][i] = "player"
    keep = p["kept"].astype(bool) & np.isfinite(p["x_m"])
    rows = np.flatnonzero(keep)
    team = np.array([t if t else "" for t in teams["team"][rows]], object)
    role = np.array([r if r else "player" for r in teams["role"][rows]], object)
    saved = (
        checked[0][rows]
        if checked is not None
        else taught[0][rows]
        if taught is not None
        else np.full(len(rows), None, object)
    )
    person = np.array(
        [
            f"piece {int(tr)}:{int(pc)}"
            if s == NOT_THEM
            else s or names.get(g) or (g if g else f"piece {int(tr)}:{int(pc)}")
            for s, g, tr, pc in zip(
                saved, groups[rows], p["track_id"][rows], p["piece"][rows], strict=True
            )
        ],
        object,
    )
    if checked is not None:
        names = {n: n for n in checked[0][rows][team == ours] if n and not n.startswith("row ")}
    elif taught is not None:  # the captain's names too, and theirs win a clash
        names = {**names, **{n: n for n in taught[0] if n}}
        ids = list(
            zip(ident["track_id"][rows].tolist(), ident["piece"][rows].tolist(), strict=True)
        )
        drop = clashing_pieces(
            person, taught[1][rows], ids, p["frame"][rows], p["x_m"][rows], p["y_m"][rows],
            set(names.values()), cfg.names.clash_apart_m, cfg.names.clash_share,
        )  # fmt: skip
        for i in (i for i, k in enumerate(ids) if k in drop):
            person[i] = f"piece {int(p['track_id'][rows[i]])}:{int(p['piece'][rows[i]])}"
    order = np.argsort(p["frame"][rows], kind="stable")
    people = People(
        frame=p["frame"][rows][order], x=p["x_m"][rows][order].astype(float),
        y=p["y_m"][rows][order].astype(float), person=person[order], team=team[order],
        role=role[order], row=rows[order], speed=p["speed_mps"][rows][order].astype(float),
    )  # fmt: skip
    sides_doc = json.loads((base / "teams" / "teams.json").read_text())["sides"]
    sides = Sides(
        int(sides_doc["halftime_frame"]), tuple(bool(v) for v in sides_doc["a_defends_low"])
    )  # type: ignore[arg-type]
    pitch = load_pitch_geometry()
    geo = Geometry(pitch.length, pitch.width, pitch.dims["goal_width_m"])
    release, long_ball = cfg.keeper_release, cfg.pass_.long_ball
    wanted = (release is not None and release.enabled) or (
        long_ball is not None and long_ball.enabled
    )
    picture = load_picture(match_id, n, (video.width, video.height)) if wanted else None
    return {
        "fps": fps, "ball": ball, "people": people, "sides": sides, "geo": geo, "pitch": pitch,
        "ours": ours, "named": set(names.values()),
        "names": "checked" if checked is not None else "taught" if taught is not None
        else "suggested", "picture": picture,
    }  # fmt: skip


def load_picture(match_id: str, n: int, size: tuple[int, int] = (1920, 1080)) -> Picture:
    """The track stage's ball in pixels where it was seen (not filled in), and every person's
    box, row for row with the positions stage's people table."""
    base = match_dir(match_id)
    b = _cols(base / "track" / "ball.parquet", ["frame", "img_x", "img_y", "conf"])
    conf = np.asarray(b["conf"], float)
    bx_all, by_all = np.asarray(b["img_x"], float), np.asarray(b["img_y"], float)
    seen = np.isfinite(conf) & np.isfinite(bx_all) & np.isfinite(by_all) & (b["frame"] < n)
    bx, by = np.full(n, np.nan), np.full(n, np.nan)
    bx[b["frame"][seen]], by[b["frame"][seen]] = bx_all[seen], by_all[seen]
    t = _cols(base / "track" / "tracks.parquet", ["frame", "x1", "y1", "x2", "y2"])
    p = _cols(base / "positions" / "people.parquet", ["frame"])
    if len(t["frame"]) != len(p["frame"]) or not np.array_equal(t["frame"], p["frame"]):
        raise RuntimeError(f"{match_id}: the positions stage's people aren't row for row the "
                           "track stage's boxes: run the positions stage again")  # fmt: skip
    boxes = np.column_stack([np.asarray(t[c], float) for c in ("x1", "y1", "x2", "y2")])
    return Picture(ball_x=bx, ball_y=by, boxes=boxes, width=size[0], height=size[1])


def our_frame(x: np.ndarray, y: np.ndarray, frame: np.ndarray, sides: Sides, ours: str,
              geo: Geometry) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Pitch coordinates turned so `ours` attacks toward +x (turned 180 degrees where they defend
    the high-x goal)."""
    flip = np.array([not sides.defends_low(ours, int(f)) for f in frame])
    return np.where(flip, geo.length - x, x), np.where(flip, geo.width - y, y)


def heatmaps(m: dict[str, Any], cfg: EventsConfig) -> dict[str, np.ndarray]:
    """Counts per cell (rows along the width, columns along the length) of where each named
    player of ours, and each team, stood, every heatmap.every_n_frames-th frame."""
    pe, geo = m["people"], m["geo"]
    take = pe.frame % cfg.heatmap.every_n_frames == 0
    x, y = our_frame(pe.x[take], pe.y[take], pe.frame[take], m["sides"], m["ours"], geo)
    cell = cfg.heatmap.cell_m
    nx, ny = int(np.ceil(geo.length / cell)), int(np.ceil(geo.width / cell))
    cx = np.clip((x / cell).astype(int), 0, nx - 1)
    cy = np.clip((y / cell).astype(int), 0, ny - 1)
    out: dict[str, np.ndarray] = {}
    keys = {"team:ours": pe.team[take] == m["ours"],
            "team:theirs": (pe.team[take] != m["ours"]) & np.isin(pe.team[take], ["A", "B"])}  # fmt: skip
    for name in sorted(m["named"]):
        keys[f"player:{name}"] = pe.person[take] == name
    for key, sel in keys.items():
        grid = np.zeros((ny, nx), np.int32)
        np.add.at(grid, (cy[sel], cx[sel]), 1)
        out[key] = grid
    return out


def summarize(touches: list[Touch], events: list[Event], held: dict[str, float],
              m: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """Counts per team (ours / theirs) and per named player of ours."""
    ours = m["ours"]
    side = lambda t: "ours" if t == ours else "theirs"  # noqa: E731
    teams: dict[str, Counter[str]] = {"ours": Counter(), "theirs": Counter()}
    players: dict[str, Counter[str]] = defaultdict(Counter)

    def bump(team: str, person: str, key: str) -> None:
        if team not in ("A", "B"):
            return
        teams[side(team)][key] += 1
        if team == ours and person in m["named"]:
            players[person][key] += 1

    for t in touches:
        bump(t.team, t.person, "touches")
    for e in events:
        bump(e.team, e.person, f"{e.type}es" if e.type == "pass" else f"{e.type}s")
        bump(e.team, e.person, f"{e.type}_{e.outcome}")
    total = held["A"] + held["B"]
    fps = m["fps"]
    return {
        "teams": {k: dict(v) for k, v in teams.items()},
        "players": {k: dict(v) for k, v in sorted(players.items())},
        "possession_s": {side(k): round(v, 1) for k, v in held.items()},
        "possession_pct": {
            side(k): round(100 * v / total, 1) if total else None for k, v in held.items()
        },
        "ball_known_share": round(float(m["ball"].known.mean()), 4),
        "ball_on_turf_share": round(float(m["ball"].valid.mean()), 4),
        "minutes": round(len(m["ball"].x) / fps / 60, 1),
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({}), path)


def played_but_short(
    match_id: str, m: dict[str, Any], cfg: EventsConfig
) -> dict[str, float] | None:
    """Players who played (the captain's word on `saha review names`, else everyone named) who
    are named on our team for under `names.review.short_minutes`: {name: minutes}. None without
    the review settings."""
    from saha_ml.review.names import played_players

    if cfg.names.review is None:
        return None
    people = m["people"]
    boxes = Counter(people.person[people.team == m["ours"]].tolist())
    played = played_players(match_id) or sorted(m["named"])
    minutes = {p: boxes.get(p, 0) / m["fps"] / 60 for p in played}
    return {p: round(v, 1) for p, v in minutes.items() if v < cfg.names.review.short_minutes}


def run_events(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    cfg = load_events_config()
    m = load_match(match_id)
    fps, pitch = m["fps"], m["pitch"]

    def near_boards(x: float, y: float, margin: float) -> bool:
        return bool(pitch.past_boards(x, y) > -margin)

    touches, rebounds = detect_touches(
        m["ball"], m["people"], cfg, fps, near_boards, picture=m.get("picture")
    )
    events = build_events(
        touches, rebounds, m["ball"], m["sides"], m["geo"], cfg, fps, near_boards,
        picture=m.get("picture"),
    )  # fmt: skip
    held = possession(touches, m["ball"], cfg, fps)
    out = events_dir(match_id)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / TOUCHES, [
        {"frame": t.frame, "t": t.frame / fps, "x_m": t.x, "y_m": t.y, "row": t.row, "person": t.person,
         "team": t.team, "role": t.role, "dist_m": t.dist, "second_m": t.second if np.isfinite(t.second) else None,
         "change_mps": t.change, "kind": t.kind, "confidence": t.confidence}
        for t in touches
    ])  # fmt: skip
    _write(out / EVENTS, [
        {"type": e.type, "frame": e.frame, "t": e.frame / fps, "frame_end": e.frame_end, "team": e.team,
         "person": e.person, "row": e.row, "x_m": e.x, "y_m": e.y, "end_x_m": e.end_x, "end_y_m": e.end_y,
         "outcome": e.outcome, "recipient": e.recipient, "via_wall": e.via_wall,
         "confidence": e.confidence, "touches": e.touches}
        for e in events
    ])  # fmt: skip
    _write(
        out / REBOUNDS,
        [{"frame": r.frame, "x_m": r.x, "y_m": r.y, "change_mps": r.change} for r in rebounds],
    )
    grids = heatmaps(m, cfg)
    np.savez_compressed(out / HEATMAPS, **grids)
    summary = {
        "match_id": match_id,
        "ours": m["ours"],
        "names": m["names"],
        **summarize(touches, events, held, m),
        "touches": len(touches),
        "touch_kinds": dict(Counter(t.kind for t in touches)),
        "events": dict(Counter(f"{e.type} {e.outcome}" for e in events)),
        "rebounds": len(rebounds),
        "heatmap": {
            "cell_m": cfg.heatmap.cell_m,
            "every_n_frames": cfg.heatmap.every_n_frames,
            "keys": sorted(grids),
        },
        "settings": cfg.model_dump(by_alias=True),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    short = played_but_short(match_id, m, cfg)
    if short is not None:
        summary["played_but_short"] = short
    (out / SUMMARY).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if short:
        log(
            f"{match_id}: warning: {len(short)} who played are named under "
            f"{cfg.names.review.short_minutes:g} min (missing?): `saha review names {match_id}`"
        )
    pct = summary["possession_pct"]
    log(
        f"{match_id}: {len(touches)} touches, {sum(e.type == 'pass' for e in events)} passes, "
        f"{sum(e.type == 'shot' for e in events)} shots, {len(rebounds)} rebounds; possession "
        f"ours {pct.get('ours')}%, theirs {pct.get('theirs')}% -> {out}"
    )
    return out


def load_rebounds(match_id: str) -> list[Rebound]:
    d = _cols(events_dir(match_id) / REBOUNDS)
    return [Rebound(int(f), float(x), float(y), float(c)) for f, x, y, c in
            zip(d.get("frame", []), d.get("x_m", []), d.get("y_m", []), d.get("change_mps", []), strict=True)]  # fmt: skip
