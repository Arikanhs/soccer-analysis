"""The stats review page: data/matches/<id>/review/stats.html, one file with its data inside.
Open it in a browser; every moment links to the YouTube video at its second. It names players:
never in git."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from saha_ml.paths import data_dir
from saha_ml.quality.run import match_dir

TEMPLATE = Path(__file__).with_name("page.html")


def latest_eval(match_id: str) -> dict | None:
    """The newest `saha events eval` of this match: how far its touches can be trusted."""
    found = sorted((data_dir() / "reports" / "events").glob(f"eval_{match_id}_*/results.json"))
    if not found:
        return None
    d = json.loads(found[-1].read_text())
    r = d["results"]
    pick = lambda k, *f: {x: r[k].get(x) for x in f} if k in r else None  # noqa: E731
    return {
        "created_at": d.get("created_at"),
        "checked_by": r.get("checked_by"),
        "touches": pick("touches", "precision", "recall", "labelled", "team_right"),
        "passes": pick("passes", "precision", "recall", "labelled", "outcome_right"),
        "shots": pick("shots", "precision", "recall", "labelled"),
    }


def write_page(match_id: str, geo, stage_summary: dict) -> Path:
    from saha_ml.events.run import events_dir

    out_stats = match_dir(match_id) / "stats"
    stats = json.loads((out_stats / "stats.json").read_text())
    details = json.loads((out_stats / "details.json").read_text())
    grids = np.load(events_dir(match_id) / "heatmaps.npz")
    by_ref = {v["ref"]: (name, v) for name, v in details["players"].items()}
    players = []
    for p in stats["players"]:
        name, d = by_ref[p["ref"]]
        key = f"player:{name}"
        players.append(p | {
            "name": name, "moments": d["moments"], "sprints": d["sprints"], "running": d["running"],
            "heat": grids[key].tolist() if key in grids else None,
        })  # fmt: skip
    data = {
        "match_id": match_id,
        "youtube_id": details.get("youtube_id"),
        "goals_from": details.get("goals_from"),
        "minutes": stage_summary.get("minutes"),
        "ball_known_share": stage_summary.get("ball_known_share"),
        "geo": {"length": geo.length, "width": geo.width, "goal": geo.goal_width},
        "settings": stats["settings"],
        "teams": stats["teams"],
        "players": players,
        "heat_team": {k.split(":")[1]: grids[k].tolist() for k in grids if k.startswith("team:")},
        "shots": details.get("shots", []),
        "duels": details.get("duels", {}),
        "eval": latest_eval(match_id),
        "created_at": details.get("created_at"),
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*DATA*/null", blob)
    out = match_dir(match_id) / "review" / "stats.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
