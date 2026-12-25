"""`saha identity players`: how well each of our players is identified, against the captain's saves.

For each match with saved identities (labels/identities.json, from `saha review identities`) and
all of them together, per player of our team the captain named:

- **on screen:** minutes of their kept boxes;
- **named right / offered / named someone else / left blank:** shares of their boxes, by the
  name suggested for the identity stage's group holding each box (looks and shirt numbers from
  the other matches only, with the models taught without the match: what a new match gets);
  "offered" is a choice of players that includes them (a shared number);
- **when the name is given:** of the labelled boxes in groups suggested this player, the share
  that are them (the boxes the captain put under the opponents or the referee count as not them);
- **rows:** the identity stage's groups holding `players.row_min_share` or more of their boxes,
  and the share in the biggest one (their completeness);
- **own number read:** of their boxes the numbers stage read, the share with a confident read of
  their roster number;
- **mistaken for** (their boxes named someone else) and **mistaken for them** (others' boxes in
  groups named them).

Pieces under "two or more people" are left out, as in `saha identity eval`, so the shares add up
to its `named_accuracy`. Player names stay out of git: the report is written to
data/reports/identity/players_<time>/ (results.json, report.md).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from saha_ml.paths import data_dir, git_commit

OPPONENT, REFEREE, UNNAMED = "an opponent", "the referee", "one of ours, unnamed"


@dataclass
class Tally:
    """One player's counts (boxes) on one match or several."""

    boxes: int = 0
    right: int = 0
    offered: int = 0
    wrong: int = 0
    blank: int = 0
    given: int = 0  # labelled boxes in groups named them
    given_right: int = 0
    read: int = 0  # their boxes the numbers stage read
    own_reads: int = 0
    rows: list[int] = field(default_factory=list)  # per match: groups holding their share
    main_share: list[float] = field(default_factory=list)  # per match: share in the biggest
    mistaken_for: Counter[str] = field(default_factory=Counter)
    mistaken_for_them: Counter[str] = field(default_factory=Counter)

    def add(self, other: Tally) -> None:
        for k in (
            "boxes",
            "right",
            "offered",
            "wrong",
            "blank",
            "given",
            "given_right",
            "read",
            "own_reads",
        ):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.rows += other.rows
        self.main_share += other.main_share
        self.mistaken_for.update(other.mistaken_for)
        self.mistaken_for_them.update(other.mistaken_for_them)

    def summary(self, fps: float) -> dict[str, Any]:
        share = lambda n, d: round(n / d, 4) if d else None  # noqa: E731
        return {
            "minutes": round(self.boxes / fps / 60, 1),
            "named_right": share(self.right, self.boxes),
            "offered": share(self.offered, self.boxes),
            "named_wrong": share(self.wrong, self.boxes),
            "blank": share(self.blank, self.boxes),
            "right_when_named": share(self.given_right, self.given),
            "rows": self.rows,
            "main_row_share": [round(s, 4) for s in self.main_share],
            "own_number_read": share(self.own_reads, self.read),
            "mistaken_for": dict(self.mistaken_for.most_common()),
            "mistaken_for_them": dict(self.mistaken_for_them.most_common()),
        }


def tally(
    person: Sequence[str | None],
    group: Sequence[str | None],
    suggested: dict[str, dict[str, Any]],
    row_min_share: float,
    reads: dict[int, str] | None = None,
    number_of: dict[str, str] | None = None,
) -> dict[str, Tally]:
    """Per player (`person`: a name for our named players, OPPONENT, REFEREE or UNNAMED for other
    labelled boxes, None for boxes left out), their counts against the suggestions per group.
    `reads`: box index -> confident number read, of the boxes the numbers stage read ('' none)."""
    out: dict[str, Tally] = {}
    in_group: dict[str, Counter[str | None]] = {}
    players = {p for p in person if p not in (None, OPPONENT, REFEREE, UNNAMED)}
    for i, (p, g) in enumerate(zip(person, group, strict=True)):
        if p is None:
            continue
        s = suggested.get(g, {}) if g else {}
        named, options = s.get("name"), s.get("options") or ()
        if g and named:
            t = out.setdefault(named, Tally())
            t.given += 1
            t.given_right += p == named
            if p != named:
                t.mistaken_for_them[p] += 1
        if p not in players:
            continue
        t = out.setdefault(p, Tally())
        t.boxes += 1
        if named == p:
            t.right += 1
        elif named:
            t.wrong += 1
            t.mistaken_for[named] += 1
        elif p in options:
            t.offered += 1
        else:
            t.blank += 1
        if g:
            in_group.setdefault(p, Counter())[g] += 1
        if reads is not None and i in reads:
            t.read += 1
            t.own_reads += bool(number_of) and reads[i] != "" and reads[i] == number_of.get(p)
    for p, c in in_group.items():
        t = out[p]
        t.rows.append(sum(n >= row_min_share * t.boxes for n in c.values()))
        t.main_share.append(max(c.values()) / t.boxes)
    return {p: t for p, t in out.items() if p in players}


def match_tally(match_id: str, row_min_share: float) -> tuple[dict[str, Tally], float]:
    """The match's per-player counts, and its frame rate."""
    import pyarrow.parquet as pq

    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.evaluate import MIXED
    from saha_ml.identity.gallery import suggest_names
    from saha_ml.identity.group import BOXES
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.numbers.config import load_numbers_config
    from saha_ml.numbers.read import load_box_numbers
    from saha_ml.numbers.vote import roster_numbers
    from saha_ml.review.identities import labels_path

    labels = json.loads(labels_path(match_id).read_text())
    roster = load_roster()
    ours = labels.get("ours")
    who: dict[tuple[int, int], str] = {}
    for g in labels["groups"]:
        team = g.get("team")
        if team == MIXED:
            continue
        if team == ours:
            p = canonical(g["name"], roster) if g.get("name") else UNNAMED
        else:
            p = REFEREE if team == "referee" else OPPONENT
        for t, q in g["pieces"]:
            who[(int(t), int(q))] = p
    b = pq.read_table(identity_dir(match_id) / BOXES, columns=["track_id", "piece", "group"])
    track, piece, group = (b[c].to_pylist() for c in ("track_id", "piece", "group"))
    person = [who.get((int(t), int(q))) for t, q in zip(track, piece, strict=True)]
    reads = None
    box = load_box_numbers(match_id)
    if box is not None:
        bar = load_numbers_config().min_confidence
        reads = {
            int(r): (n if n and c >= bar else "")
            for r, n, c in zip(
                box["row"].to_numpy(), box["number"].to_pylist(), box["confidence"].to_numpy(),
                strict=True,
            )
        }  # fmt: skip
    number_of = {n: k for k, names in roster_numbers().items() for n in names}
    fps = load_ingested(match_id).video.fps_value
    return tally(person, group, suggest_names(match_id), row_min_share, reads, number_of), fps


def labelled_matches() -> list[str]:
    from saha_ml.review.identities import labels_path

    folder = data_dir() / "matches"
    return sorted(p.name for p in folder.iterdir() if labels_path(p.name).exists())


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def _span(rows: list[int]) -> str:
    if not rows:
        return "–"
    return str(rows[0]) if min(rows) == max(rows) else f"{min(rows)}–{max(rows)}"


def report_md(results: dict[str, Any]) -> str:
    matches = results["matches"]
    lines = [
        "# Our players, identified against the captain's saves",
        "",
        f"Matches: {', '.join(matches)} ({results['created_at']}). Each match is named from the "
        "other matches only, with the models taught without it: what a new match gets.",
        "",
        "| Player | Minutes | Named right | Offered | Named wrong | Blank | Right when named | "
        "Own number read | Rows a match | " + " | ".join(matches) + " |",
        "|---|--:|--:|--:|--:|--:|--:|--:|---|" + "--:|" * len(matches),
    ]
    for p, s in results["players"].items():
        per = [
            _pct((results["per_match"].get(m, {}).get(p) or {}).get("named_right"))
            if p in results["per_match"].get(m, {})
            else "—"
            for m in matches
        ]
        rows = s["rows"]
        lines.append(
            f"| {p} | {s['minutes']:.0f} | {_pct(s['named_right'])} | {_pct(s['offered'])} | "
            f"{_pct(s['named_wrong'])} | {_pct(s['blank'])} | {_pct(s['right_when_named'])} | "
            f"{_pct(s['own_number_read'])} | {_span(rows)} | " + " | ".join(per) + " |"
        )
    t = results["all"]
    lines += [
        "",
        f"All our players' screen time: named right {_pct(t['named_right'])}, offered "
        f"{_pct(t['offered'])}, named wrong {_pct(t['named_wrong'])}, blank {_pct(t['blank'])}; "
        f"names given are right {_pct(t['right_when_named'])} of the time.",
        "",
        "## Mistaken for",
        "",
        "Counts are boxes (each frame a player is seen is one box).",
        "",
    ]
    for p, s in results["players"].items():
        if s["mistaken_for"] or s["mistaken_for_them"]:
            a = ", ".join(f"{q} ({n:,})" for q, n in s["mistaken_for"].items()) or "no one"
            b = ", ".join(f"{q} ({n:,})" for q, n in s["mistaken_for_them"].items()) or "no one"
            lines.append(f"- **{p}:** named as {a}; rows named {p} also held {b}")
    return "\n".join(lines) + "\n"


def run_players(
    matches: Sequence[str] | None = None, *, log: Callable[[str], None] = print
) -> Path:
    from saha_ml.identity.config import load_identity_config

    cfg = load_identity_config()
    matches = list(matches or labelled_matches())
    if not matches:
        raise RuntimeError("no match has saved identities; check one with `saha review identities`")
    total: dict[str, Tally] = {}
    per_match: dict[str, dict[str, Any]] = {}
    fps_seen: list[float] = []
    for m in matches:
        log(f"{m}: naming our players from the other matches")
        t, fps = match_tally(m, cfg.players.row_min_share)
        fps_seen.append(fps)
        per_match[m] = {p: v.summary(fps) for p, v in t.items()}
        for p, v in t.items():
            total.setdefault(p, Tally()).add(v)
    fps = float(np.mean(fps_seen))
    everyone = Tally()
    for v in total.values():
        everyone.add(v)
    order = sorted(total, key=lambda p: -total[p].boxes)
    stamp = datetime.now(UTC)
    results = {
        "matches": matches,
        "row_min_share": cfg.players.row_min_share,
        "players": {p: total[p].summary(fps) for p in order},
        "per_match": per_match,
        "all": everyone.summary(fps),
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    out = data_dir() / "reports" / "identity" / f"players_{stamp:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report_md(results), encoding="utf-8")
    log(report_md(results))
    log(f"report {out / 'report.md'}")
    return out
