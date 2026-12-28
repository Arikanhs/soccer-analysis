"""`saha run-match <id> --stage stats`: per-player and per-team numbers (M5, from M6's list).

Reads the events stage (touches, passes, shots, possession), the positions stage (running) and
the identity stage's names (as a new match gets them). Writes:

    data/matches/<id>/stats/stats.json    the data contract's StatsDoc (our named players, teams)
    data/matches/<id>/stats/details.json  per player: the moments behind each number (video
                                          seconds), running details, shots' distance and angle
    data/matches/<id>/stats/duels.parquet the duel engine's duels

Opponents aren't identified: team totals only. Goals come from the video's title (the final
score) where it has one; the stage's own goal calls are too few to count (docs/evaluation.md).
Player names: never in git.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saha_ml.paths import git_commit
from saha_ml.quality.run import match_dir
from saha_ml.stats.config import StatsConfig, load_stats_config

STATS, DETAILS, DUELS = "stats.json", "details.json", "duels.parquet"
COUNT_KEYS = (
    "touches", "passes", "passes_completed", "shots", "shots_on_target", "goals", "dribbles",
    "dribbles_won", "tackles", "tackles_won", "dribbled_past", "saves",
)  # fmt: skip


def stats_dir(match_id: str) -> Path:
    return match_dir(match_id) / "stats"


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:64] or "player"


def title_score(title: str) -> tuple[int, int] | None:
    """(ours, theirs) from a title like "... (4-6 Win!!!)" or "... (7-4 loss)"; the winner has
    the larger number whichever side it is written on."""
    m = re.search(r"\((\d+)\s*-\s*(\d+)\s*(win|loss|lost|draw|tie)", title, re.IGNORECASE)
    if not m:
        return None
    a, b, word = int(m.group(1)), int(m.group(2)), m.group(3).lower()
    if word == "win":
        return max(a, b), min(a, b)
    if word in ("loss", "lost"):
        return min(a, b), max(a, b)
    return (a, b) if a == b else None


def shot_geometry(x: float, y: float, attack_high: bool, length: float, width: float,
                  goal: float) -> tuple[float, float]:  # fmt: skip
    """Distance (m) to the attacked goal's centre and the angle (degrees) the goal mouth fills."""
    gx = length if attack_high else 0.0
    p1, p2 = (gx, width / 2 - goal / 2), (gx, width / 2 + goal / 2)
    a1 = math.atan2(p1[1] - y, p1[0] - x)
    a2 = math.atan2(p2[1] - y, p2[0] - x)
    ang = abs(a2 - a1)
    ang = min(ang, 2 * math.pi - ang)
    return math.hypot(gx - x, width / 2 - y), math.degrees(ang)


def run_stats(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    from saha_ml.config import load_pitch, load_rules
    from saha_ml.events.config import load_events_config
    from saha_ml.events.run import EVENTS, SUMMARY, TOUCHES, events_dir, load_match, our_frame
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.schemas import (
        CountStats,
        DistanceStats,
        PlayerStats,
        RateStats,
        StatsDoc,
        StatsSettings,
        TeamStats,
    )  # fmt: skip
    from saha_ml.stats.distance import running
    from saha_ml.stats.duels import ATTACKER_WON, DEFENDER_WON, find_duels

    cfg: StatsConfig = load_stats_config()
    # without intercepted passes (a lost ball isn't told from a pass cut out), pass attempts
    # aren't known: only passes that reached a teammate are counted
    unknown = set() if load_events_config().pass_.intercepted else {"passes"}
    rules = load_rules()
    pitch_cfg = load_pitch()
    ing = load_ingested(match_id)
    m = load_match(match_id)
    fps, ours, people, sides, geo = m["fps"], m["ours"], m["people"], m["sides"], m["geo"]
    theirs = {"A": "B", "B": "A"}.get(ours or "", "")
    ev_dir = events_dir(match_id)
    touches = pq.read_table(ev_dir / TOUCHES).to_pylist()
    events = pq.read_table(ev_dir / EVENTS).to_pylist()
    summary = json.loads((ev_dir / SUMMARY).read_text())
    named = sorted(n for n in m["named"] if np.any((people.person == n) & (people.team == ours)))
    from saha_ml.identity.roster import load_roster

    rostered = {str(p["name"]) for p in load_roster()}  # their roster ids: slug(name)

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    team_counts = {"us": Counter(), "opponent": Counter()}
    moments: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    side = lambda t: "us" if t == ours else "opponent" if t == theirs else None  # noqa: E731

    def bump(team: str, person: str | None, key: str, moment: dict | None = None) -> None:
        s = side(team)
        if s is None:
            return
        team_counts[s][key] += 1
        if s == "us" and person in named:
            counts[person][key] += 1
            if moment is not None:
                moments[person][key].append(moment)

    tsec = lambda f: round(f / fps, 2)  # noqa: E731
    tx, ty = our_frame(
        np.array([t["x_m"] for t in touches]), np.array([t["y_m"] for t in touches]),
        np.array([t["frame"] for t in touches]), sides, ours, geo,
    ) if touches and ours else (np.zeros(len(touches)), np.zeros(len(touches)))  # fmt: skip
    for t, x, y in zip(touches, tx, ty, strict=True):
        # where, turned so we attack toward +x in both halves (the heatmaps' frame): a touch map
        mom = {
            "t": tsec(t["frame"]),
            "kind": t["kind"],
            "x": round(float(x), 1),
            "y": round(float(y), 1),
        }
        bump(t["team"], t["person"], "touches", mom)
    shots_out = []
    for e in events:
        mom = {"t": tsec(e["frame"]), "outcome": e["outcome"]}
        if e["type"] == "pass":
            bump(e["team"], e["person"], "passes", mom | {"to": e["recipient"]})
            if e["outcome"] == "complete":
                bump(e["team"], e["person"], "passes_completed")
        elif e["type"] == "shot":
            high = sides.defends_low(e["team"], e["frame"])
            dist, ang = shot_geometry(
                e["x_m"], e["y_m"], high, geo.length, geo.width, geo.goal_width
            )
            mom |= {"distance_m": round(dist, 1), "angle_deg": round(ang, 1)}
            shots_out.append(
                {
                    "team": side(e["team"]),
                    "person": e["person"] if e["person"] in named else None,
                    **mom,
                }
            )
            bump(e["team"], e["person"], "shots", mom)
            if e["outcome"] in ("goal", "saved"):
                bump(e["team"], e["person"], "shots_on_target")
            if e["outcome"] == "saved" and len(e["touches"]) > 1:
                keeper = touches[e["touches"][1]]
                bump(keeper["team"], keeper["person"], "saves", {"t": tsec(keeper["frame"])})

    duels = find_duels(touches, people, sides, cfg.duel, fps)
    for d in duels:
        mom = {"t": tsec(d.frame), "outcome": d.outcome}
        bump(d.carrier_team, d.carrier, "dribbles", mom | {"against": d.defender})
        bump(d.defender_team, d.defender, "tackles", mom | {"against": d.carrier})
        if d.outcome == ATTACKER_WON:
            bump(d.carrier_team, d.carrier, "dribbles_won")
            bump(d.defender_team, d.defender, "dribbled_past")
        elif d.outcome == DEFENDER_WON:
            bump(d.defender_team, d.defender, "tackles_won")

    # running: every row of each named player of ours
    pp = pq.read_table(
        match_dir(match_id) / "positions" / "people.parquet",
        columns=["track_id", "piece", "camera_flagged", "feet_hidden"],
    )
    track = pp["track_id"].to_numpy()[people.row]
    piece = track.astype(np.int64) * 1000 + pp["piece"].to_numpy()[people.row]
    flagged = pp["camera_flagged"].to_numpy(zero_copy_only=False)[people.row].astype(bool)
    unsure = pp["feet_hidden"].to_numpy(zero_copy_only=False)[people.row].astype(bool)
    speed = people.speed if people.speed is not None else np.full(len(people.frame), np.nan)
    scale = "measured" if pitch_cfg.measured else "estimated"
    settings = StatsSettings(
        rate_basis_min=rules.rate_basis_min,
        rate_min_observed_min=cfg.rate_min_observed_min,
        distance_estimate_min_visibility_pct=cfg.distance.estimate_min_visibility_pct,
        sprint_speed_mps=cfg.distance.sprint_speed_mps,
        sprint_min_duration_s=cfg.distance.sprint_min_s,
    )
    known = np.asarray(m["ball"].known, bool)
    players, details = [], {}
    for name in named:
        k = (people.person == name) & (people.team == ours)
        r = running(people.frame[k], people.x[k], people.y[k], speed[k], piece[k], flagged[k],
                    sides.halftime_frame, fps, cfg.distance, unsure[k])  # fmt: skip
        # observed: on the pitch while the footage was good (the ball's place known), the basis
        # for per-44 rates: no touch can be seen while the ball is lost
        observed = round(sum(int(known[a : b + 1].sum()) for a, b in r.on) / fps / 60, 1)
        raw = {key: None if key in unknown else int(counts[name][key]) for key in COUNT_KEYS}
        per44 = (
            {
                key: None if v is None else round(v * settings.rate_basis_min / observed, 2)
                for key, v in raw.items()
            }
            if observed >= cfg.rate_min_observed_min and observed > 0
            else dict.fromkeys(raw)
        )
        players.append(PlayerStats(
            ref=f"us:{slug(name)}", team="us",
            player_id=slug(name) if name in rostered else None, observed_min=observed,
            counts=CountStats(**raw), per44=RateStats(**per44),
            distance=DistanceStats(
                scale=scale,
                visibility_pct=round(r.visibility_pct, 1) if r.visibility_pct is not None else None,
                visible_m=round(r.visible_m), minimum_m=round(r.minimum_m),
                estimated_m=round(r.estimated_m) if r.estimated_m is not None else None,
                sprints=len(r.sprints),
                top_speed_mps=round(r.top_speed_mps, 1) if r.top_speed_mps is not None else None,
            ),
        ))  # fmt: skip
        details[name] = {
            "ref": f"us:{slug(name)}",
            "moments": {key: v for key, v in moments[name].items()},
            "sprints": [s | {"t": tsec(s["frame"])} for s in r.sprints],
            "running": {
                "on_min": round(r.on_s / 60, 1),
                "visible_min": round(r.visible_s / 60, 1),
                "top_speed_t": tsec(r.top_frame) if r.top_frame is not None else None,
            },
        }
    score = title_score(ing.source.title or "") if ing.source else None
    pct = summary.get("possession_pct") or {}
    teams = []
    for s, goals in (
        ("us", score[0] if score else None),
        ("opponent", score[1] if score else None),
    ):
        c = team_counts[s]
        teams.append(TeamStats(
            team=s,
            goals=goals if goals is not None else int(c["goals"]),
            possession_pct=pct.get("ours" if s == "us" else "theirs"),
            counts=CountStats(
                **{key: None if key in unknown else int(c[key]) for key in COUNT_KEYS}
            ),
        ))  # fmt: skip
    doc = StatsDoc(match_id=match_id, settings=settings, players=players, teams=teams)
    out = stats_dir(match_id)
    out.mkdir(parents=True, exist_ok=True)
    (out / STATS).write_text(doc.model_dump_json(indent=1) + "\n", encoding="utf-8")
    (out / DETAILS).write_text(json.dumps({
        "match_id": match_id, "youtube_id": ing.source.youtube_id if ing.source else None,
        "goals_from": "title" if score else "events (too few: confirm on the match sheet)",
        "players": details, "shots": shots_out,
        "duels": dict(Counter(d.outcome for d in duels)),
        "settings": cfg.model_dump(), "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # fmt: skip
    rows = [d.__dict__ | {"t": tsec(d.frame)} for d in duels]
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({}), out / DUELS)
    from saha_ml.stats.page import write_page

    page = write_page(match_id, geo, summary)
    log(
        f"{match_id}: {len(players)} named players of ours, {len(duels)} duels "
        f"({dict(Counter(d.outcome for d in duels))}); goals {score or 'unknown'} -> {out}; page {page}"
    )
    return out
