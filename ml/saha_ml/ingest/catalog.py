"""`saha videos catalog`: every video on our channel, and what each one is used for.

The channel's address and the catalog stay in data/videos/ (gitignored: titles name the team), as
catalog.json and a readable catalog.md. Per video: the date played (from its title or description,
else none), the upload date, its length, the match id it was ingested as, the stages run, the
labels saved, and its use. The use is derived from the configs and the data, never typed: test
(golden.yaml), checked (the captain's names saved: training data and a development check),
teaching (identity groups, unchecked: questions on `saha review teach`), downloaded, or not used.
Notes typed per video (`notes` in catalog.json, by YouTube id) are kept across refreshes."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from saha_ml.paths import data_dir

CATALOG, PAGE = "catalog.json", "catalog.md"
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ("january", "february", "march", "april", "may", "june", "july", "august", "september",
         "october", "november", "december")
    )
}  # fmt: skip
# Each stage's output file; detect, ball-model and pitch-keypoints are per minute (`chunks`).
STAGE_FILES = {
    "detect": "detect/detect.json",
    "ball-model": "ball_model/ball_model.json",
    "pitch-keypoints": "pitch_keypoints/pitch_keypoints.json",
    "camera-fit": "camera_fit/camera_fit.json",
    "track": "track/track.json",
    "positions": "positions/positions.json",
    "teams": "teams/teams.json",
    "appearance": "identity/crops.json",
    "numbers": "identity/numbers.json",
    "identity": "identity/groups.json",
}
QUICK_FILE = "quick/crops.json"  # `saha identity quick`: crops of sampled frames


def videos_dir() -> Path:
    return data_dir() / "videos"


def _valid(y: int, m: int, d: int) -> str | None:
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def played_date(*texts: str | None) -> str | None:
    """The first date written in the texts (2026-10-21, 09-23-2026, 9/2/2026, 10/07/2026,
    "September 30, 2026", 11-11-26), as YYYY-MM-DD; None if there is none."""
    for text in texts:
        if not text:
            continue
        for pattern, order in (
            (r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b", "ymd"),
            (r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d\d)\b", "mdy"),
            (r"\b(\d{1,2})-(\d{1,2})-(\d\d)\b", "mdy2"),
        ):
            for g in re.finditer(pattern, text):
                a, b, c = (int(x) for x in g.groups())
                y, m, d = {"ymd": (a, b, c), "mdy": (c, a, b), "mdy2": (2000 + c, a, b)}[order]
                if found := _valid(y, m, d):
                    return found
        g = re.search(r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(20\d\d)\b", text)
        month = _MONTHS.get(g.group(1).lower()) if g else None
        if g and month and (found := _valid(int(g.group(3)), month, int(g.group(2)))):
            return found
    return None


def ingested() -> dict[str, str]:
    """YouTube id -> the match id it was ingested as (data/videos/<id>/video.json)."""
    out = {}
    for p in sorted(videos_dir().glob("*/video.json")):
        source = json.loads(p.read_text()).get("source", {})
        if source.get("youtube_id"):
            out[source["youtube_id"]] = p.parent.name
    return out


def stages_run(match_id: str) -> dict[str, float]:
    """Stage -> share of the match done (1.0 for a stage that ran)."""
    folder = data_dir() / "matches" / match_id
    out = {}
    for stage, rel in STAGE_FILES.items():
        path = folder / rel
        if not path.exists():
            continue
        info = json.loads(path.read_text())
        if "chunks" in info and info.get("n_frames"):
            chunks = info["chunks"].values() if isinstance(info["chunks"], dict) else []
            done = sum(c["end"] - c["start"] for c in chunks)
            out[stage] = min(1.0, done / info["n_frames"])
        else:
            out[stage] = 1.0
    if (folder / QUICK_FILE).exists():
        out["quick crops"] = 1.0
    return out


def labels_saved(match_id: str) -> dict[str, int]:
    """What the captain saved for a match: names (groups), teaching answers, team crops."""
    folder = data_dir() / "matches" / match_id / "labels"
    out = {}
    if (p := folder / "identities.json").exists():
        out["names"] = sum(1 for g in json.loads(p.read_text())["groups"] if g.get("name"))
    if (p := folder / "teach.json").exists():
        out["teaching answers"] = len(json.loads(p.read_text())["answers"])
    if (p := folder / "quick.json").exists():
        out["quick answers"] = len(json.loads(p.read_text())["answers"])
    teams = folder / "teams.json"
    if teams.exists() and (n := len(json.loads(teams.read_text()).get("boxes", []))):
        out["team answers"] = n
    return out


def use_of(match_id: str | None, stages: dict[str, float], labels: dict[str, int]) -> str:
    from saha_ml.ingest.sampler import golden_matches, test_matches

    if match_id is None:
        return "not used"
    if match_id in golden_matches():
        return "test (golden): never trained or tuned on"
    if match_id in test_matches():
        return "test: never trained on"
    if "names" in labels:
        return "training, checked: the captain's names (also a development check)"
    if stages.get("identity") == 1.0:
        return "training, unchecked: teaching questions"
    if stages.get("quick crops") == 1.0:
        return "training, unchecked: teaching questions on quick crops"
    if stages:
        return "being processed"
    return "downloaded, not processed"


@dataclass(frozen=True)
class Listing:
    """What the channel says about one video."""

    youtube_id: str
    title: str
    upload_date: str | None
    duration_s: float | None
    fps: float | None
    description: str


def list_channel(channel: str, known: dict[str, dict[str, Any]]) -> list[Listing]:
    """The channel's videos, newest first. Metadata is fetched only for videos not in `known`
    (the last catalog's entries, by YouTube id)."""
    from yt_dlp import YoutubeDL

    from saha_ml.ingest.settings import load_ingest_config
    from saha_ml.ingest.youtube import _options, fetch_info

    settings = load_ingest_config().download
    url = channel.rstrip("/")
    if "/@" in url and not url.endswith("/videos"):
        url += "/videos"
    options = _options(settings) | {"quiet": True, "extract_flat": True, "skip_download": True}
    options.pop("noplaylist", None)
    with YoutubeDL(options) as ydl:  # type: ignore[arg-type]
        flat = ydl.extract_info(url, download=False) or {}
    out = []
    for e in flat.get("entries") or []:
        vid = e["id"]
        if vid in known:
            k = known[vid]
            out.append(
                Listing(vid, k["title"], k["upload_date"], k["duration_s"], k["fps"],
                        k.get("description", ""))
            )  # fmt: skip
            continue
        info = fetch_info(f"https://www.youtube.com/watch?v={vid}", settings)
        up = info.get("upload_date")
        out.append(
            Listing(
                vid,
                info.get("title") or e.get("title") or "",
                f"{up[:4]}-{up[4:6]}-{up[6:]}" if up else None,
                info.get("duration"),
                info.get("fps"),
                (info.get("description") or "")[:300],
            )
        )
    return out


def build_catalog(listings: list[Listing], notes: dict[str, str]) -> list[dict[str, Any]]:
    """One entry per video, with the local state and use."""
    local = ingested()
    rows = []
    for v in listings:
        match_id = local.get(v.youtube_id)
        stages = stages_run(match_id) if match_id else {}
        labels = labels_saved(match_id) if match_id else {}
        rows.append(
            {
                "youtube_id": v.youtube_id,
                "url": f"https://www.youtube.com/watch?v={v.youtube_id}",
                "title": v.title,
                "played": played_date(v.title, v.description),
                "upload_date": v.upload_date,
                "duration_s": v.duration_s,
                "fps": v.fps,
                "description": v.description,
                "match_id": match_id,
                "stages": stages,
                "labels": labels,
                "use": use_of(match_id, stages, labels),
                "note": notes.get(v.youtube_id, ""),
            }
        )
    # ingested videos no longer on the channel stay listed
    for vid, match_id in local.items():
        if vid not in {v.youtube_id for v in listings}:
            stages, labels = stages_run(match_id), labels_saved(match_id)
            rows.append(
                {"youtube_id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                 "title": "(no longer on the channel)", "played": None, "upload_date": None,
                 "duration_s": None, "fps": None, "description": "", "match_id": match_id,
                 "stages": stages, "labels": labels, "use": use_of(match_id, stages, labels),
                 "note": notes.get(vid, "")}
            )  # fmt: skip
    rows.sort(key=lambda r: r["played"] or r["upload_date"] or "", reverse=True)
    return rows


def _stages_text(stages: dict[str, float]) -> str:
    if not stages:
        return ""
    if all(stages.get(s) == 1.0 for s in STAGE_FILES):
        return "all" + (", quick crops" if "quick crops" in stages else "")
    return ", ".join(s if v == 1.0 else f"{s} {v:.0%}" for s, v in stages.items())


def page(rows: list[dict[str, Any]], channel: str, updated: str) -> str:
    lines = [
        "# Match videos",
        "",
        f"Every video on {channel}, newest first, and what the pipeline uses it for. Written by "
        f"`saha videos catalog` ({updated}); edit only the notes, in catalog.json.",
        "",
        "Uses: **test** is scored only, never trained or tuned on; **training, checked** has the "
        "captain's names (a development check too, by models trained without it); **training, "
        "unchecked** gives teaching questions; anything else isn't used.",
        "",
        "| Played | Match id | Title | Length | Use | Stages run | Labels | Note |",
        "|---|---|---|--:|---|---|---|---|",
    ]
    for r in rows:
        length = f"{r['duration_s'] / 60:.0f} min" if r["duration_s"] else ""
        if r["fps"] and r["fps"] != 30:
            length += f", {r['fps']:g} fps"
        labels = ", ".join(f"{v} {k}" for k, v in r["labels"].items())
        played = r["played"] or (f"uploaded {r['upload_date']}" if r["upload_date"] else "")
        title = f"[{r['title']}]({r['url']})".replace("|", "/")
        lines.append(
            f"| {played} | {r['match_id'] or ''} | {title} | {length} | {r['use']} | "
            f"{_stages_text(r['stages'])} | {labels} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def run_catalog(
    channel: str | None = None,
    *,
    lister: Callable[[str, dict[str, dict[str, Any]]], list[Listing]] = list_channel,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Refresh data/videos/catalog.json and catalog.md. The channel is remembered there."""
    from datetime import UTC, datetime

    path = videos_dir() / CATALOG
    old = json.loads(path.read_text()) if path.exists() else {}
    channel = channel or old.get("channel")
    if not channel:
        raise RuntimeError("no channel yet: pass its address once (--channel)")
    known = {r["youtube_id"]: r for r in old.get("videos", []) if r.get("upload_date")}
    notes = old.get("notes", {})
    rows = build_catalog(lister(channel, known), notes)
    updated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    videos_dir().mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"channel": channel, "updated": updated, "notes": notes, "videos": rows},
                   indent=1, ensure_ascii=False) + "\n"
    )  # fmt: skip
    (videos_dir() / PAGE).write_text(page(rows, channel, updated))
    used = sum(1 for r in rows if r["use"] != "not used")
    log(f"{len(rows)} videos, {used} in use: {videos_dir() / PAGE}")
    return rows
