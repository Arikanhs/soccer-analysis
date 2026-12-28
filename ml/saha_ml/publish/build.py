"""`saha publish <match>`: a processed match as the data contract's files, for the website.

Reads the events stage (touches, passes, shots), the stats stage (stats.json, duels), the
positions stage (where everyone and the ball were), the teams stage (halves, sides) and the
roster, and writes data/matches/<id>/publish/{roster,match,events,stats,positions}.json, checked
with `check_bundle`. Our named players are the stats stage's (names as a new match gets them);
opponents aren't identified, so their events carry no player. Coordinates are turned so we
attack toward +x in both halves. Never in git: names.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from saha_ml.publish.config import PublishConfig, load_publish_config
from saha_ml.quality.run import match_dir

FILES = ("roster", "match", "events", "stats", "positions")


def publish_dir(match_id: str) -> Path:
    return match_dir(match_id) / "publish"


def site_env() -> dict[str, str]:
    """TEAM_NAME and SAHA_IMPORT_TOKEN from the environment, else the root .env."""
    from saha_ml.labeling.cvat import read_env_file
    from saha_ml.paths import repo_root

    env = read_env_file(repo_root() / ".env")
    for key in ("TEAM_NAME", "SAHA_IMPORT_TOKEN"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def parse_title(
    title: str, team_word: str, stage_words: list[str]
) -> tuple[str | None, str | None]:
    """(opponent, stage) from a title like "<date> <stage> X vs Y (4-6 Win!!!) - <stage>": the side
    without `team_word` is the opponent; the stage is the first of `stage_words` in the title."""
    stage = None
    low = title.lower()
    for word in stage_words:
        k = low.find(word.lower())
        if k >= 0:
            stage = title[k : k + len(word)]
            break
    head = title.split("(")[0]
    head = re.sub(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}\s*", "", head)
    for word in stage_words:
        head = re.sub(re.escape(word), " ", head, flags=re.IGNORECASE)
    sides = [
        " ".join(s.split()).strip(" -–—:|") for s in re.split(r"\s+vs\.?\s+", head, flags=re.I)
    ]
    if len(sides) != 2 or not team_word:
        return None, stage
    mine = [team_word.lower() in s.lower() for s in sides]
    if mine.count(True) != 1:
        return None, stage
    return sides[mine.index(False)] or None, stage


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def coverage_runs(known: np.ndarray, fps: float, merge_gap_s: float,
                  min_good_s: float) -> list[tuple[int, int, bool]]:  # fmt: skip
    """Back-to-back [start, end) frame runs and whether each is good: where the ball's place is
    known, gaps up to `merge_gap_s` inside bridged, good runs shorter than `min_good_s` dropped."""
    good = np.asarray(known, bool).copy()
    if not len(good):
        return []
    for a, b in _runs(~good):
        if a > 0 and b < len(good) and b - a <= merge_gap_s * fps:
            good[a:b] = True
    for a, b in _runs(good):
        if b - a < min_good_s * fps:
            good[a:b] = False
    edges = np.flatnonzero(np.diff(good.astype(int))) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(good)]
    return [(int(a), int(b), bool(good[a])) for a, b in zip(starts, ends, strict=True)]


def tracks_of(samples: np.ndarray, x: np.ndarray, y: np.ndarray,
              max_gap: float) -> list[tuple[int, list[float | None], list[float | None]]]:  # fmt: skip
    """Sightings at sample indices `samples` (ascending, unique) as tracks: one track while the
    gaps between sightings are at most `max_gap` samples (null where unseen), a new one after."""
    out: list[tuple[int, list[float | None], list[float | None]]] = []
    if not len(samples):
        return out
    cut = np.flatnonzero(np.diff(samples) > max_gap) + 1
    for part in np.split(np.arange(len(samples)), cut):
        s = samples[part]
        start, n = int(s[0]), int(s[-1] - s[0] + 1)
        xs: list[float | None] = [None] * n
        ys: list[float | None] = [None] * n
        for k, i in enumerate(s - start):
            xs[i], ys[i] = round(float(x[part[k]]), 2), round(float(y[part[k]]), 2)
        out.append((start, xs, ys))
    return out


Track = tuple[str, int, list[float | None], list[float | None]]


def unbridge_crowds(tracks: list[Track], n: int, max_on: int) -> list[Track]:
    """Players' tracks with each unseen stretch removed (the track split there) where bridging
    it would put more than `max_on` players on the pitch at once (a player just subbed off)."""
    span = np.zeros(n, int)
    for _, start, xs, _ in tracks:
        span[start : start + len(xs)] += 1
    over = span > max_on
    if not over.any():
        return tracks
    out: list[Track] = []
    for ref, start, xs, ys in tracks:
        seen = np.array([v is not None for v in xs])
        keep = np.ones(len(xs), bool)
        for a, b in _runs(~seen):
            if over[start + a : start + b].any():
                keep[a:b] = False
        out.extend((ref, start + a, xs[a:b], ys[a:b]) for a, b in _runs(keep))
    return out


@dataclass
class Built:
    folder: Path
    events: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build(match_id: str, cfg: PublishConfig | None = None, *,
          log: Callable[[str], None] = print) -> Built:  # fmt: skip
    """Write the match's contract files to data/matches/<id>/publish/ and check them."""
    from saha_ml import __version__
    from saha_ml.config import load_pitch, load_rules
    from saha_ml.events.run import EVENTS, TOUCHES, events_dir, load_match, our_frame
    from saha_ml.identity.roster import load_roster
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.paths import git_commit
    from saha_ml.schemas import (
        AttackDirection,
        Coverage,
        CoverageSegment,
        EventsDoc,
        EventSubtype,
        EventType,
        MatchDoc,
        MatchEvent,
        Opponent,
        Outcome,
        Participant,
        Period,
        PeriodPositions,
        PipelineInfo,
        PositionsDoc,
        PositionTrack,
        Role,
        RosterDoc,
        RosterPlayer,
        Score,
        SegmentStatus,
        Source,
        SourceVideo,
        StatsDoc,
        Team,
    )  # fmt: skip
    from saha_ml.schemas.bundle import check_bundle, load_bundle
    from saha_ml.stats.run import DUELS, STATS, slug, stats_dir

    cfg = cfg or load_publish_config()
    env = site_env()
    team_name = env.get("TEAM_NAME") or "Our team"
    ing = load_ingested(match_id)
    if ing.source is None or not ing.source.youtube_id:
        raise RuntimeError(f"{match_id}: no YouTube video recorded at ingest")
    m = load_match(match_id)
    fps, ours, people, sides, geo = m["fps"], m["ours"], m["people"], m["sides"], m["geo"]
    if not ours:
        raise RuntimeError(f"{match_id}: which team is ours isn't known (teams stage)")
    ball = m["ball"]
    n_frames = len(ball.known)
    stats = StatsDoc.model_validate_json((stats_dir(match_id) / STATS).read_text())

    # roster: our players, ids from their names (the stats stage's refs)
    raw = load_roster()
    shared = Counter(p.get("number") for p in raw if p.get("number") is not None)
    number = {
        p["name"]: p.get("number") if shared[p.get("number")] == 1 else None for p in raw
    }  # a number two players wear isn't anyone's (the contract wants them unique)
    roster = RosterDoc(team_name=team_name, players=[
        RosterPlayer(player_id=slug(p["name"]), display_name=p["name"],
                     shirt_number=number[p["name"]], positions=[], active=True)
        for p in raw
    ])  # fmt: skip
    ids = {p.player_id for p in roster.players}
    name_of = {f"us:{slug(n)}": n for n in m["named"]}
    for p in stats.players:
        if p.player_id is None and p.ref.removeprefix("us:") in ids:
            p.player_id = p.ref.removeprefix("us:")
        elif p.player_id is not None and p.player_id not in ids:
            p.player_id = None
    ref_of = {name_of[p.ref]: p.ref for p in stats.players if p.ref in name_of}

    # halves: the teams stage's halftime, our side per half
    h = sides.halftime_frame
    bounds = [(0, h), (h, n_frames)] if 0 < h < n_frames else [(0, n_frames)]
    periods = [
        Period(
            period=k + 1, duration_s=round((b - a) / fps, 3),
            our_direction=AttackDirection.POSITIVE_X if sides.defends_low(ours, a)
            else AttackDirection.NEGATIVE_X,
            youtube_id=ing.source.youtube_id, youtube_offset_s=round(a / fps, 3),
        )
        for k, (a, b) in enumerate(bounds)
    ]  # fmt: skip
    segments, good_s = [], 0.0
    for k, (a, b) in enumerate(bounds):
        known = ball.known[a:b]
        for sa, sb, good in coverage_runs(
            known, fps, cfg.coverage.merge_gap_s, cfg.coverage.min_good_s
        ):
            share = float(np.mean(known[sa:sb] if good else ~known[sa:sb]))
            segments.append(CoverageSegment(
                period=k + 1, t_start=round(sa / fps, 3), t_end=round(sb / fps, 3),
                status=SegmentStatus.GOOD if good else SegmentStatus.BALL_LOST,
                confidence=round(share, 3),
            ))  # fmt: skip
            good_s += (sb - sa) / fps if good else 0.0
    total_s = sum(p.duration_s for p in periods)

    # participants: our named players; a keeper if they kept goal most of their time
    roles: dict[str, Role] = {}
    for name, ref in ref_of.items():
        k = (people.person == name) & (people.team == ours)
        keeper = float(np.mean(people.role[k] == "goalkeeper")) if k.any() else 0.0
        roles[ref] = Role.GOALKEEPER if keeper > 0.5 else Role.OUTFIELD
    participants = [
        Participant(ref=p.ref, team=Team.US, player_id=p.player_id,
                    shirt_number=number.get(name_of.get(p.ref, "")),
                    role=roles.get(p.ref, Role.OUTFIELD))
        for p in stats.players
    ]  # fmt: skip
    us = next(t for t in stats.teams if t.team == Team.US)
    them = next(t for t in stats.teams if t.team == Team.OPPONENT)
    opponent, stage = parse_title(
        ing.source.title or "", team_name.split()[0] if team_name else "", cfg.title.stage_words
    )
    try:
        played = datetime.strptime(match_id[:10], "%Y-%m-%d").date()
    except ValueError as exc:
        raise RuntimeError(f"{match_id}: the match id doesn't start with its date") from exc
    pitch = load_pitch()
    match = MatchDoc(
        match_id=match_id, synthetic=False, date=played, competition=stage,
        venue_id=pitch.venue_id, opponent=Opponent(name=(opponent or "Opponent")[:80]),
        score=Score(us=us.goals, opponent=them.goals, verified=False), periods=periods,
        source_video=SourceVideo(origin="youtube", fps=fps, width=ing.video.width,
                                 height=ing.video.height),
        pitch=pitch.geometry(), participants=participants,
        coverage=Coverage(coverage_pct=round(100 * good_s / total_s, 2), segments=segments),
        pipeline=PipelineInfo(name="saha-ml", version=__version__, git_commit=git_commit(),
                              processed_at=datetime.now(UTC)),
    )  # fmt: skip

    # events, in our attack frame, from good footage only
    def side(letter: str | None) -> Team | None:
        return Team.US if letter == ours else Team.OPPONENT if letter in ("A", "B") else None

    def who(name: str | None, team: Team | None) -> str | None:
        return ref_of.get(name or "") if team == Team.US else None

    def place(x: float | None, y: float | None, frame: int) -> tuple[float | None, float | None]:
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            return None, None
        ox, oy = our_frame(np.array([x]), np.array([y]), np.array([frame]), sides, ours, geo)
        return (round(float(np.clip(ox[0], 0, geo.length)), 2),
                round(float(np.clip(oy[0], 0, geo.width)), 2))  # fmt: skip

    def when(frame: int) -> dict[str, Any]:
        k = 1 if len(bounds) == 2 and frame >= bounds[1][0] else 0
        off = periods[k].youtube_offset_s
        t = round(max(0.0, frame / fps - off), 3)
        return {"period": k + 1, "t": t, "youtube_t": round(off + t, 3), "frame": int(frame)}

    def ended(frame: int, end: int | None) -> float | None:
        if end is None or end < frame:
            return None
        return when(int(end))["t"] if when(int(end))["period"] == when(frame)["period"] else None

    blank = {"subtype": None, "outcome": None, "t_end": None, "recipient": None,
             "opponent": None, "end_x": None, "end_y": None, "via_wall": False, "xg": None,
             "related_event_ids": [], "source": Source.AUTO, "verified": False}  # fmt: skip
    rows: list[dict[str, Any]] = []
    ev_dir = events_dir(match_id)
    touches = pq.read_table(ev_dir / TOUCHES).to_pylist()
    touch_id: dict[int, str] = {}
    for i, t in enumerate(touches):
        team = side(t["team"])
        if team is None:
            continue
        x, y = place(t["x_m"], t["y_m"], t["frame"])
        touch_id[i] = f"t{i:05d}"
        rows.append(blank | when(t["frame"]) | {
            "id": touch_id[i], "type": EventType.TOUCH, "team": team,
            "player": who(t["person"], team), "x": x, "y": y,
            "confidence": round(float(t["confidence"]), 3),
        })  # fmt: skip
    for i, e in enumerate(pq.read_table(ev_dir / EVENTS).to_pylist()):
        team = side(e["team"])
        if team is None or e["type"] not in ("pass", "shot"):
            continue
        x, y = place(e["x_m"], e["y_m"], e["frame"])
        ex, ey = place(e["end_x_m"], e["end_y_m"], e["frame"])
        is_pass = e["type"] == "pass"
        eid = f"{'p' if is_pass else 's'}{i:04d}"
        rows.append(blank | when(e["frame"]) | {
            "id": eid, "type": EventType.PASS if is_pass else EventType.SHOT,
            "subtype": EventSubtype.OPEN_PLAY, "outcome": Outcome(e["outcome"]),
            "t_end": ended(e["frame"], e["frame_end"]), "team": team,
            "player": who(e["person"], team),
            "recipient": who(e["recipient"], team) if is_pass and e["outcome"] == "complete" else None,
            "x": x, "y": y, "end_x": ex, "end_y": ey, "via_wall": bool(e["via_wall"]),
            "related_event_ids": [touch_id[k] for k in e["touches"] or [] if k in touch_id],
            "confidence": round(float(e["confidence"]), 3),
        })  # fmt: skip
        if not is_pass and e["outcome"] == "saved" and len(e["touches"] or []) > 1:
            kt = touches[e["touches"][1]]
            kteam = side(kt["team"])
            if kteam is not None:
                kx, ky = place(kt["x_m"], kt["y_m"], kt["frame"])
                rows.append(blank | when(kt["frame"]) | {
                    "id": f"v{i:04d}", "type": EventType.SAVE, "team": kteam,
                    "player": who(kt["person"], kteam), "x": kx, "y": ky,
                    "related_event_ids": [eid], "confidence": round(float(kt["confidence"]), 3),
                })  # fmt: skip
    conf_at = {t["frame"]: float(t["confidence"]) for t in touches}
    duels_path = stats_dir(match_id) / DUELS
    for i, d in enumerate(pq.read_table(duels_path).to_pylist() if duels_path.exists() else []):
        team, dteam = side(d["carrier_team"]), side(d["defender_team"])
        if team is None or dteam is None or team == dteam or d["frame"] not in conf_at:
            continue
        x, y = place(d["x"], d["y"], d["frame"])
        rows.append(blank | when(d["frame"]) | {
            "id": f"d{i:04d}", "type": EventType.DUEL, "subtype": EventSubtype.GROUND,
            "outcome": Outcome(d["outcome"]), "t_end": ended(d["frame"], d["frame_end"]),
            "team": team, "player": who(d["carrier"], team), "opponent": who(d["defender"], dteam),
            "x": x, "y": y, "confidence": round(conf_at[d["frame"]], 3),
        })  # fmt: skip
    out = Built(publish_dir(match_id))
    kept = []
    for r in rows:
        seg = match.segment_at(r["period"], r["t"])
        if seg is None or seg.status != SegmentStatus.GOOD:
            out.dropped[r["type"].value] += 1
            continue
        kept.append(r)
    alive = {r["id"] for r in kept}
    for r in kept:
        r["related_event_ids"] = [k for k in r["related_event_ids"] if k in alive]
    kept.sort(key=lambda r: (r["period"], r["t"]))
    events = EventsDoc(match_id=match_id, events=[MatchEvent(**r) for r in kept])
    out.events = Counter(r["type"].value for r in kept)

    # positions: our named players and the ball, every 1/positions_fps s
    step = fps / cfg.positions_fps
    gap = cfg.track_gap_s * cfg.positions_fps
    pos_periods = []
    for k, (a, b) in enumerate(bounds):
        n = max(1, math.ceil((b - a) / step))
        frames = np.minimum(a + np.round(np.arange(n) * step).astype(int), n_frames - 1)
        tracks = []
        bx, by = ball.x[frames], ball.y[frames]
        seen = np.flatnonzero(np.isfinite(bx) & np.isfinite(by))
        if len(seen):
            ox, oy = our_frame(bx[seen], by[seen], frames[seen], sides, ours, geo)
            ox, oy = np.clip(ox, 0, geo.length), np.clip(oy, 0, geo.width)
            for start, xs, ys in tracks_of(seen, ox, oy, max_gap=n):
                tracks.append(PositionTrack(ref="ball", start=start, x=xs, y=ys))
        ours_tracks: list[Track] = []
        for name, ref in sorted(ref_of.items(), key=lambda kv: kv[1]):
            sel = (people.person == name) & (people.team == ours) & (people.frame >= a)
            sel &= people.frame < b
            f = people.frame[sel]
            s = np.round((f - a) / step).astype(int)
            on_grid = (np.abs(f - (a + s * step)) < 0.5) & (s < n)
            f, s = f[on_grid], s[on_grid]
            s, first = np.unique(s, return_index=True)
            if not len(s):
                continue
            px, py = people.x[sel][on_grid][first], people.y[sel][on_grid][first]
            ox, oy = our_frame(px, py, f[first], sides, ours, geo)
            ox, oy = np.clip(ox, 0, geo.length), np.clip(oy, 0, geo.width)
            ours_tracks += [(ref, *tr) for tr in tracks_of(s, ox, oy, max_gap=gap)]
        for ref, start, xs, ys in unbridge_crowds(
            ours_tracks, n, load_rules().max_players_on_pitch
        ):
            tracks.append(PositionTrack(ref=ref, start=start, x=xs, y=ys))
        pos_periods.append(PeriodPositions(period=k + 1, t0=0.0, n_samples=n, tracks=tracks))
    positions = PositionsDoc(match_id=match_id, fps=cfg.positions_fps, periods=pos_periods)

    out.folder.mkdir(parents=True, exist_ok=True)
    for name, doc in (("roster", roster), ("match", match), ("events", events),
                      ("stats", stats), ("positions", positions)):  # fmt: skip
        (out.folder / f"{name}.json").write_text(doc.model_dump_json() + "\n", encoding="utf-8")
    report = check_bundle(
        load_bundle(out.folder), max_players_per_team=load_rules().max_players_on_pitch
    )
    out.errors, out.warnings = report.errors, report.warnings
    log(
        f"{match_id}: vs {match.opponent.name} {us.goals}-{them.goals}"
        f"{f' ({stage})' if stage else ''}; {len(participants)} of ours; coverage "
        f"{match.coverage.coverage_pct:.1f}% ({len(segments)} segments); events "
        f"{dict(out.events)}; left out in lost footage {dict(out.dropped) or 'none'}; "
        f"{sum(len(p.tracks) for p in pos_periods)} position tracks -> {out.folder}"
    )
    for w in out.warnings:
        log(f"  warning: {w}")
    for e in out.errors[:20]:
        log(f"  error: {e}")
    return out


def push(match_id: str, *, url: str | None = None, roster: bool = True,
         cfg: PublishConfig | None = None) -> dict[str, Any]:  # fmt: skip
    """Send the match's built files (and the roster) to the site's import endpoint."""
    cfg = cfg or load_publish_config()
    token = site_env().get("SAHA_IMPORT_TOKEN")
    if not token:
        raise RuntimeError("no SAHA_IMPORT_TOKEN in the environment or the root .env")
    folder = publish_dir(match_id)
    body = {
        name: json.loads((folder / f"{name}.json").read_text())
        for name in FILES
        if (folder / f"{name}.json").exists() and (roster or name != "roster")
    }
    request = urllib.request.Request(
        (url or cfg.site_url).rstrip("/") + "/api/v1/import",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=cfg.timeout_s) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"the site answered {exc.code}: {exc.read().decode()[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"can't reach the site ({exc.reason}): is `make dev` running?") from exc
