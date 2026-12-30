"""`saha identity eval <match>`: the identity stage against the captain's identities (Phase M4).

The captain's saved identities (labels/identities.json, from `saha review identities`) give each
labelled piece a person: its row, or its name for our team (rows with the same name are one
player). Per kept box of a labelled piece, the stage's group is compared with
that person:

- `purity`: per group, the share of its boxes that are its main person, over all its boxes;
- `completeness`: per person, the share of their boxes in their main group;
- `identity_accuracy`: groups matched one to one with people (the Hungarian method, most boxes
  in common), the share of boxes whose group is matched to their own person;
- `named_accuracy`: our team's boxes whose group's suggested name (the gallery, from other
  matches) is the person's name, over our team's boxes of named people.

The headline is our team's score (`our_team`, the team the captain names): the captain checks
our players, and may leave the opponents' and the referee's groups as pre-filled, which would
score them against themselves. Every team's score and all together are in the report too.

Pieces the captain put under "two or more people" (a swap inside the piece) are left out; their
share of the labelled boxes is reported as `mixed_share`. The labels start from the stage's groups and the captain corrects them, which favours the stage
a little. On a golden match the result goes to the golden table of the accuracy history.
Reports in data/reports/identity/eval_<match>_<time>/results.json.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from saha_ml.paths import data_dir, git_commit

MIXED = "mixed"  # the review page's group of pieces holding two or more people


def score(
    label: np.ndarray, group: np.ndarray, weight: np.ndarray | None = None
) -> dict[str, float | int | None]:
    """Purity, completeness and one-to-one identity accuracy of `group` against `label` (one
    entry per box; None in either: left out)."""
    from scipy.optimize import linear_sum_assignment

    ok = np.array([a is not None and b is not None for a, b in zip(label, group, strict=True)])
    if not ok.any():
        return {"purity": None, "completeness": None, "identity_accuracy": None, "boxes": 0}
    w = np.ones(len(label)) if weight is None else weight.astype(float)
    labels, li = np.unique(label[ok].astype(str), return_inverse=True)
    groups, gi = np.unique(group[ok].astype(str), return_inverse=True)
    table = np.zeros((len(groups), len(labels)))
    np.add.at(table, (gi, li), w[ok])
    total = table.sum()
    rows, cols = linear_sum_assignment(-table)
    return {
        "purity": float(table.max(1).sum() / total),
        "completeness": float(table.max(0).sum() / total),
        "identity_accuracy": float(table[rows, cols].sum() / total),
        "boxes": int(ok.sum()),
        "people": len(labels),
        "groups": len(groups),
    }


def _numbers_info(match_id: str) -> dict[str, Any] | None:
    """The numbers stage's run whose reads named groups, if any (names by number and look)."""
    from saha_ml.numbers.read import load_numbers

    if load_numbers(match_id) is None:
        return None
    from saha_ml.identity.crops import identity_dir
    from saha_ml.numbers.read import NUMBERS_INFO, load_box_numbers

    info = json.loads((identity_dir(match_id) / NUMBERS_INFO).read_text())
    out = {k: info.get(k) for k in ("created_at", "reader", "confident_reads", "crops")}
    if load_box_numbers(match_id) is not None:  # the votes are on every box's reads
        out["boxes"] = {k: info["boxes"].get(k) for k in ("boxes", "confident_reads")}
    from saha_ml.numbers.config import load_numbers_config

    out["common"] = load_numbers_config().common_numbers  # count only where the look agrees
    return out


def _naming_info() -> dict[str, Any]:
    """The embedder whose looks name groups across matches (the gallery's)."""
    from saha_ml.identity.config import load_identity_config

    cfg = load_identity_config()
    name = cfg.gallery.embedder or cfg.embedder
    return {
        "embedder": name,
        "run": cfg.embedders[name].run,
        "biggest_first": cfg.gallery.biggest_first,
        "eliminate": cfg.gallery.eliminate,
    }


def run_eval(match_id: str, *, log: Callable[[str], None] = print) -> Path:
    from saha_ml.identity.crops import identity_dir
    from saha_ml.identity.gallery import suggest_names
    from saha_ml.identity.group import BOXES, GROUPS
    from saha_ml.identity.roster import canonical, load_roster
    from saha_ml.ingest.sampler import golden_matches
    from saha_ml.review.identities import labels_path

    path = labels_path(match_id)
    if not path.exists():
        raise RuntimeError(
            f"{match_id}: no saved identities; check them with `saha review identities`"
        )
    labels = json.loads(path.read_text())
    roster = load_roster()
    folder = identity_dir(match_id)
    boxes = pq.read_table(folder / BOXES).to_pydict()
    info = json.loads((folder / GROUPS).read_text())
    person: dict[tuple[int, int], str] = {}
    name: dict[tuple[int, int], str] = {}
    team_of: dict[tuple[int, int], str] = {}
    for g in labels["groups"]:
        if g.get("team") == MIXED:
            continue  # a piece holding two or more people: no one person to score against
        # one name, one person: our team's rows with the same name are one player
        spelled = canonical(g["name"], roster) if g.get("name") else None
        who = f"name:{spelled}" if spelled and g.get("team") == labels.get("ours") else g["id"]
        for t, p in g["pieces"]:
            person[(t, p)] = who
            team_of[(t, p)] = g.get("team")
            if spelled:
                name[(t, p)] = spelled
    keys = list(zip(boxes["track_id"], boxes["piece"], strict=True))
    label = np.array([person.get((int(t), int(p))) for t, p in keys], object)
    # single photos the captain moved (`saha review check`): each box goes with its piece's
    # crop nearest in time; moved to the opponents or "not sure", it isn't scored
    from saha_ml.identity.check import NOT_OURS, REMOVE, box_moves

    moved = box_moves(match_id, boxes["track_id"], boxes["piece"], boxes["frame"])
    box_team = np.array([team_of.get((int(t), int(p))) for t, p in keys], object)
    box_name = np.array([name.get((int(t), int(p))) for t, p in keys], object)
    for i in np.flatnonzero(moved != None):  # noqa: E711
        d = moved[i]
        if d in (NOT_OURS, REMOVE):
            label[i], box_team[i], box_name[i] = None, None, None
        else:
            label[i], box_team[i], box_name[i] = f"name:{d}", labels.get("ours"), d
    group = np.asarray(boxes["group"], object)
    mixed = {
        (int(t), int(p)) for g in labels["groups"] if g.get("team") == MIXED for t, p in g["pieces"]
    }
    in_mixed = np.array([(int(t), int(p)) in mixed for t, p in keys])
    in_mixed[[i for i in np.flatnonzero(moved != None) if label[i] is not None]] = False  # noqa: E711
    labelled = in_mixed | np.array([v is not None for v in label])
    result: dict[str, Any] = {
        "all": score(label, group),
        "mixed_share": float(in_mixed.sum() / labelled.sum()) if labelled.any() else None,
    }
    for team in ("A", "B", "referee"):
        mine = np.array([v == team for v in box_team])
        result[team] = score(label[mine], group[mine])
    ours = labels.get("ours")
    result["our_team"] = ours if ours in result else None
    suggested = suggest_names(match_id)
    if ours and suggested:
        mine = np.array(
            [a == ours and b is not None for a, b in zip(box_team, box_name, strict=True)]
        )
        right = [
            suggested.get(g, {}).get("name") == n
            for n, g, m in zip(box_name, group, mine, strict=True)
            if m
        ]
        result["named_accuracy"] = float(np.mean(right)) if right else None
        result["named_boxes"] = len(right)
    else:
        result["named_accuracy"], result["named_boxes"] = None, 0
    stamp = datetime.now(UTC)
    out = data_dir() / "reports" / "identity" / f"eval_{match_id}_{stamp:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "match_id": match_id,
        "golden": match_id in set(golden_matches()),
        "labels": {"saved_at": labels.get("saved_at"), "actions": labels.get("actions", {})},
        "identity": {
            "created_at": info.get("created_at"),
            "embedder": info.get("embedder"),
            "group_embedder": info.get("group_embedder", info.get("embedder")),
        },
        "numbers": _numbers_info(match_id),
        "naming": _naming_info(),
        "results": result,
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for key, what in ((result["our_team"], "our team"), ("all", "all teams, as labelled")):
        if key is None:
            continue
        a = result[key]
        log(
            f"{match_id}, {what}: identity accuracy {100 * (a['identity_accuracy'] or 0):.1f}%, "
            f"purity {100 * (a['purity'] or 0):.1f}%, completeness "
            f"{100 * (a['completeness'] or 0):.1f}% over {a['boxes']} boxes, "
            f"{a.get('people')} people in {a.get('groups')} groups"
        )
    log(f"report {out / 'results.json'}")
    from saha_ml.progress import sync

    sync(log)
    return out
