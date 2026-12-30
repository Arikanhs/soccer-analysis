"""The accuracy history: every measured result, kept so progress shows over time.

One line per result in `docs/metrics.jsonl` (configs/progress.yaml): what was measured (`area`,
`kind`), on which labels (`benchmark`), with which model or method (`subject`, `weights`), when,
from which report (`source`), and the numbers. Lines are only ever added: a result stays when its
report is deleted, and a re-run adds a new line. `docs/metrics.md` is rewritten from the log, one
table per set of labels, oldest first, since numbers only compare on the same labels.

`sync()` adds what it finds on disk that the log doesn't have yet. `saha progress` runs it, and so
do `saha detect bakeoff`, `saha ball eval` and `saha run-match` with the track, positions or
teams stage when they finish.
Training runs (in Colab) are picked up from models/ the next time it runs on the Mac.

- data/reports/detect/*/results.json (kind `test`): the detector bakeoffs, per scoring dataset
  and, when there are several, all together with the roles;
- data/reports/ball/eval_*.json (`test`): the ball methods on the held-out clips, all together
  and per dataset;
- data/reports/ball/valid_*.json (`validation`): `saha ball eval --on validation`, the ball
  methods on one model's own validation clips, where the ball step's settings are chosen;
- models/*/*/train.json (`validation`): each training run's score on its own validation slice,
  part of its training labels: a guide while training, not a test (detector, ball model and
  pitch keypoint model);
- data/matches/*/track/track.json (`run`): tracking runs. No labels: counts, not accuracy;
- data/matches/*/positions/positions.json (area `visibility`, `run`): what the camera sees of
  the players and the pitch, from the positions stage. No labels: a measure, not accuracy;
- data/matches/*/teams/teams.json (area `teams`): the teams stage's counts (`run`), and its
  check against the captain's answers on the crop sheets (`development`);
- data/reports/eval/*/results.json (area `golden`, `test`): `saha eval` on a golden match,
  the detectors and what the track stage keeps (people, the ball per frame), and the people
  the positions stage keeps on the turf;
- data/reports/pitch/*/results.json (area `golden`, `test`): `saha pitch eval`, a pitch keypoint
  model on a golden match's keypoints;
- data/reports/camera_fit/*/results.json: `saha pitch eval-fit`, a match's camera fit on labeled
  keypoints: area `golden` (`test`) on golden labels, else `camera` (`development`);
- data/reports/identity/bakeoff_*/results.json and grouping_*/results.json (area `identity`,
  `development`): appearance embedders on the free check, and the free grouping check;
- data/reports/identity/eval_*/results.json: `saha identity eval`, the identity stage against
  the captain's identities: area `golden` (`test`) on a golden match, else `identity`;
- data/reports/events/eval_*/results.json: `saha events eval`, the events stage against the
  captain's touches: area `golden` (`test`) on a golden match, else `events` (`development`).

A few early results came from one-off checks, entered once by hand with their source (`check`).
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from saha_ml.config import ConfigModel, load_config
from saha_ml.paths import data_dir, models_dir, repo_root

Entry = dict[str, Any]


class ProgressConfig(ConfigModel):
    log: str
    page: str


def files() -> tuple[Path, Path]:
    """The log and its page."""
    override = os.environ.get("SAHA_PROGRESS_DIR")
    if override:
        return Path(override) / "metrics.jsonl", Path(override) / "metrics.md"
    cfg = load_config("progress", ProgressConfig)
    return repo_root() / cfg.log, repo_root() / cfg.page


def _num(v: Any) -> Any:
    return v if v is None or isinstance(v, int) else round(float(v), 4)


def entry(
    *,
    area: str,
    kind: str,
    benchmark: str,
    subject: str,
    date: str,
    source: str,
    metrics: dict[str, Any],
    labeled: dict[str, int] | None = None,
    weights: str | None = None,
    git_commit: str | None = None,
    notes: Iterable[str] = (),
) -> Entry:
    return {
        "id": f"{source}#{subject}#{benchmark}#{date}",
        "area": area,
        "kind": kind,
        "benchmark": benchmark,
        "subject": subject,
        "weights": weights,
        "date": date,
        "git_commit": git_commit,
        "source": source,
        "labeled": labeled or {},
        "metrics": {k: _num(v) for k, v in metrics.items()},
        "notes": list(notes),
    }


def _source(path: Path) -> str:
    for root, name in ((data_dir(), "data"), (models_dir(), "models")):
        if path.is_relative_to(root):
            return f"{name}/{path.relative_to(root).as_posix()}"
    return path.as_posix()


# --- reading the reports ---------------------------------------------------------------------


def _class_scores(prefix: str, s: dict[str, Any] | None) -> dict[str, Any]:
    if not s:
        return {}
    return {f"{prefix}_{k}": s.get(k) for k in ("ap", "recall", "precision")}


def _counts(person: dict[str, Any] | None, ball: dict[str, Any] | None) -> dict[str, int]:
    out = {}
    if person:
        out["people"] = person["labeled"]
    if ball:
        out["balls"] = ball["labeled"]
    return out


def from_bakeoff(path: Path) -> list[Entry]:
    """A `saha detect bakeoff` results.json: per scoring dataset, and all of them together."""
    r = json.loads(path.read_text())
    datasets = r.get("datasets") or [r["dataset"]]
    out = []
    for x in r["results"]:
        common: dict[str, Any] = {
            "area": "detector",
            "kind": "test",
            "subject": x["name"],
            "weights": (r.get("trained") or {}).get(x["name"]),
            "date": r["created_at"],
            "source": _source(path),
            "git_commit": r.get("git_commit"),
        }
        speed = {"ms_per_frame": x.get("ms_per_frame")}
        if len(datasets) == 1:
            parts = {datasets[0]: (x.get("person"), x["ball"])}
        else:
            parts = {d: (v[0], v[1]) for d, v in (x.get("by_dataset") or {}).items()}
        for name, (person, ball) in parts.items():
            scores = {**_class_scores("ball", ball), **_class_scores("person", person), **speed}
            out.append(
                entry(benchmark=name, metrics=scores, labeled=_counts(person, ball), **common)
            )
        if len(datasets) > 1:
            person, ball = x.get("person"), x["ball"]
            roles = {f"{s['kind']}_ap": s.get("ap") for s in x.get("roles") or []}
            scores = {
                **_class_scores("ball", ball),
                **_class_scores("person", person),
                **roles,
                **speed,
            }
            out.append(
                entry(
                    benchmark=" + ".join(datasets),
                    metrics=scores,
                    labeled=_counts(person, ball),
                    **common,
                )
            )
    return out


def _ball_scores(s: dict[str, Any], threshold: float | None) -> dict[str, Any]:
    a = s["all"]
    return {
        **{k: a.get(k) for k in ("recall", "precision", "f1", "error_px")},
        **{f"{k}_recall": v.get("recall") for k, v in sorted((s.get("per_kind") or {}).items())},
        "threshold": threshold,
    }


def own_validation(datasets: Iterable[str]) -> str:
    """The benchmark of a ball model's own validation clips: they are drawn from its training
    datasets, the same clips for any run on the same datasets."""
    return f"own validation slice of {' + '.join(sorted(datasets))}"


def from_ball_eval(path: Path) -> list[Entry]:
    """A `saha ball eval` report: each method on all the held-out clips, and per dataset; or
    with `--on validation`, on one model's own validation clips."""
    r = json.loads(path.read_text())
    datasets = sorted(r["datasets"])
    prefilled = set(r.get("prefilled") or [])
    validation = r.get("split") == "validation"

    def notes(names: Sequence[str]) -> list[str]:
        return [
            f"{d} was labeled from a pre-fill: the path and the detector may score a little high"
            for d in names
            if d in prefilled
        ]

    out = []
    for method, res in r["results"].items():
        if validation:
            parts = {own_validation(datasets): (res, datasets)}
        else:
            parts = {" + ".join(datasets): (res, datasets)}
            parts |= {d: (s, [d]) for d, s in (res.get("per_dataset") or {}).items()}
        for bench, (s, names) in parts.items():
            out.append(
                entry(
                    area="ball",
                    kind="validation" if validation else "test",
                    benchmark=bench,
                    subject=method,
                    weights=res.get("weights", None if method in ("path", "detector") else method),
                    date=r["created_at"],
                    source=_source(path),
                    git_commit=r.get("git_commit"),
                    metrics=_ball_scores(s, res.get("threshold")),
                    labeled={"balls": s["all"]["labeled"], "frames": s["all"]["frames"]},
                    notes=notes(names),
                )
            )
    return out


def _detector_validation(folder: Path, backend: str) -> dict[str, float] | None:
    """The best validation mAP a detector training run logged (its own CSV)."""
    if backend == "rfdetr":
        path, k50, k5095 = folder / "rfdetr" / "metrics.csv", "val/mAP_50", "val/mAP_50_95"
    elif backend == "ultralytics":
        path = folder / "ultralytics" / "results.csv"
        k50, k5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    else:
        return None
    if not path.exists():
        return None
    with path.open(newline="") as f:
        rows = [
            {k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(f)
        ]
    rows = [row for row in rows if row.get(k5095) and row.get(k50)]
    if not rows:
        return None
    best = max(rows, key=lambda row: float(row[k5095]))
    return {"val_map50": float(best[k50]), "val_map50_95": float(best[k5095])}


def from_training(path: Path) -> list[Entry]:
    """A training run's train.json: its score on its own validation slice."""
    t = json.loads(path.read_text())
    if t.get("task") == "identity-head":
        return _identity_head(path, t)
    if t.get("task") == "numbers-reader":
        return _numbers_reader(path, t)
    run = t.get("run") or {}
    folder = path.parent
    datasets = sorted(t.get("datasets") or {})
    notes = []
    planned = run.get("epochs")
    if planned and t.get("epochs") and t["epochs"] < planned:
        notes.append(f"stopped after {t['epochs']} of {planned} epochs")
    if t.get("limit"):
        notes.append(f"a quick check, limited to {t['limit']}")
    if rf := t.get("resumed_from"):
        notes.append(
            f"went on at epoch {rf['first_epoch']} from {rf['weights']} (epoch {rf['epoch']}), "
            "with a fresh optimizer"
        )
    if t.get("resumed_at"):
        at = ", ".join(str(e) for e in t["resumed_at"])
        notes.append(f"cut off, and continued from its last epoch at epoch {at}")
    history = t.get("history") or []
    if tf := t.get("taken_from"):  # saha ball last-epoch
        notes.append(
            f"the last epoch ({tf['epoch']}) of {tf['weights'].rsplit('/', 1)[0]}, taken as a "
            "model whatever it scored on validation"
        )
    elif history and history[0].get("loaded") and t.get("valid") == history[0].get("valid"):
        notes.append(
            f"no epoch beat the weights it started from: its best.pt is {history[0]['loaded']}"
        )
    common: dict[str, Any] = {
        "kind": "validation",
        "benchmark": own_validation(datasets),
        "subject": run.get("name", folder.parent.name),
        "weights": folder.relative_to(models_dir()).as_posix(),
        "date": t["created_at"],
        "source": _source(path),
        "git_commit": t.get("git_commit"),
        "notes": notes,
    }
    if t.get("task") == "pitch-keypoints":  # the pitch keypoint model (saha_ml/pitch/train.py)
        v = t.get("valid") or {}
        keys = ("recall", "precision", "f1", "error_px", "error_px_median")
        return [
            entry(
                area="pitch",
                metrics={**{k: v.get(k) for k in keys}, "threshold": t.get("threshold")},
                labeled={"keypoints": v.get("labeled", 0), "frames": v.get("frames", 0)},
                **common,
            )
        ]
    if "valid" in t:  # the ball model
        v = t["valid"]
        scores = {k: v.get(k) for k in ("recall", "precision", "f1", "error_px")}
        return [
            entry(
                area="ball",
                metrics={**scores, "threshold": t.get("threshold")},
                labeled={"balls": v["labeled"], "frames": v["frames"]},
                **common,
            )
        ]
    scores = _detector_validation(folder, run.get("backend", ""))
    if scores is None:
        return []
    frames = len(t.get("valid_frames") or [])
    return [entry(area="detector", metrics=scores, labeled={"frames": frames}, **common)]


def _identity_head(path: Path, t: dict[str, Any]) -> list[Entry]:
    """`saha identity train-head`: the free check on each training match, scored by a head
    trained without it; and the joined input embeddings it starts from, on the same match."""
    weights = path.parent.relative_to(models_dir()).as_posix()
    names = t.get("names") or {}
    taught = f" and the captain's names on {len(names)} matches" if names else ""
    out = []
    for what, subject, w in (
        ("held_out", f"head on {' + '.join(t['of'])}{taught}, trained without the match", weights),
        ("joined_input", f"{' + '.join(t['of'])} joined (the head's input)", None),
    ):
        res = t[what]
        per = [(f"free check: {m}", s) for m, s in res["per_match"].items()]
        per.append((f"free check: {len(t['matches'])} training matches together", res["all"]))
        for bench, s in per:
            out.append(
                entry(
                    area="identity",
                    kind="development",
                    benchmark=bench,
                    subject=subject,
                    weights=w,
                    date=t["created_at"],
                    source=_source(path),
                    git_commit=t.get("git_commit"),
                    metrics={k: s.get(k) for k in ("auc", "tpr_at_fpr_1", "tpr_at_fpr_5", "rank1")},
                    labeled={"pairs": (s.get("positive_pairs") or 0) + (s.get("negative_pairs") or 0),
                             "pieces": s.get("rank1_pieces") or 0},
                )
            )  # fmt: skip
    return out


def _numbers_reader(path: Path, t: dict[str, Any]) -> list[Entry]:
    """`saha numbers train`: shirt numbers read on each training match's boxes of named players,
    by the reader taught without that match and by the zero-shot reader."""
    weights = path.parent.relative_to(models_dir()).as_posix()
    keys = (
        "own_number_reads", "own_number_read_share", "other_number_reads",
        "reads_on_players_without_a_number", "groups_numbered_right", "groups_numbered_wrong",
        "named_boxes_in_groups_numbered_right",
    )  # fmt: skip
    out = []
    for what, subject, w, bar_key in (
        (
            "held_out",
            "PARSeq taught our shirts with the captain's names, without the match",
            weights,
            "min_confidence",
        ),
        ("zero_shot", "PARSeq zero-shot", None, "zero_shot_min_confidence"),
    ):
        for m, s in (t.get(what) or {}).items():
            if m not in t.get("held_out", {}):
                continue  # compared only where a copy was taught without the match
            out.append(
                entry(
                    area="identity",
                    kind="development",
                    benchmark=f"shirt numbers on {m}'s boxes of named players",
                    subject=subject,
                    weights=w,
                    date=t["created_at"],
                    source=_source(path),
                    git_commit=t.get("git_commit"),
                    metrics={k: s.get(k) for k in keys},
                    labeled={"boxes": s.get("named_boxes") or 0, "groups": s.get("groups") or 0},
                    notes=[f"confident at {t.get(bar_key) or t.get('min_confidence')}"],
                )
            )
    return out


def from_track(path: Path, golden: Iterable[str] = ()) -> list[Entry]:
    """A match's track.json: counts from the tracking run (no labels, so not accuracy)."""
    t = json.loads(path.read_text())
    n = t.get("processed_frames") or 0
    ball = t.get("ball") or {}
    seen, filled = ball.get("frames_seen"), ball.get("frames_filled")
    by_camera = t.get("new_tracks_by_camera") or []  # first bin: camera still; last: fast pan
    scores = {
        "tracklets": t.get("tracklets"),
        "tracklet_median_s": (t.get("tracklet_seconds") or {}).get("median"),
        "people_per_frame_median": t.get("people_per_frame_median"),
        "ball_seen_share": seen / n if n and seen is not None else None,
        "ball_placed_share": (seen + filled) / n if n and None not in (seen, filled) else None,
        "new_tracks_still": by_camera[0]["new_per_s"] if by_camera else None,
        "new_tracks_fast_pan": by_camera[-1]["new_per_s"] if by_camera else None,
    }
    settings = t.get("settings") or {}
    detect = settings.get("detect") or {}
    track = settings.get("track") or {}
    notes = ["golden match: looked at, never tuned on"] if t["match_id"] in golden else []
    if track.get("tracker") == "botsort":
        compensated = "with" if track.get("camera_motion") else "without"
        notes.append(f"BoT-SORT {compensated} camera-motion compensation")
    elif track.get("tracker") == "bytetrack":
        notes.append("ByteTrack, no camera-motion compensation")
    if t.get("ball_rebuilt"):
        notes.append(f"ball path rebuilt on the people tracked {t.get('people_tracked_at')}")
    if ball.get("model"):
        covered = ball.get("model_frames")
        part = f" on {covered} of {n} frames" if covered is not None and covered < n else ""
        notes.append(f"ball with {ball['model']}'s dots{part}")
    return [
        entry(
            area="tracking",
            kind="run",
            benchmark=t["match_id"],
            subject=detect.get("candidate", "tracker"),
            date=t["created_at"],
            source=_source(path),
            git_commit=t.get("git_commit"),
            metrics=scores,
            labeled={"frames": n},
            notes=notes,
        )
    ]


def from_golden(path: Path) -> list[Entry]:
    """A `saha eval` results.json: the detectors and the people the track stage keeps, then the
    ball per frame (two tables: they count different things). A run whose labels weren't checked
    as reviewed (a dry run) adds nothing."""
    r = json.loads(path.read_text())
    if not r.get("jobs"):
        return []
    lab = r["labeled"]
    detection = f"{r['match_id']} ({r['dataset']}): detection"
    ball = f"{r['match_id']} ({r['dataset']}): the match ball per frame"
    common: dict[str, Any] = {
        "area": "golden",
        "kind": "test",
        "date": r["created_at"],
        "source": _source(path),
        "git_commit": r.get("git_commit"),
    }
    counts = {"frames": r["frames"], "people": lab["people"], "balls": lab["balls"]}
    prefilled = r.get("prefill")
    out = []
    for d in r["detectors"]:
        roles = {f"{s['kind']}_ap": s.get("ap") for s in d.get("roles") or []}
        notes = []
        if d["name"] == r["pipeline"]["detector"]:
            notes.append("the pipeline's detector")
        if d["name"] == prefilled:
            notes.append("the labels started from its boxes: may score a little high")
        out.append(
            entry(
                benchmark=detection,
                subject=d["name"],
                weights=(r.get("trained") or {}).get(d["name"]),
                metrics={
                    **_class_scores("person", d.get("person")),
                    **_class_scores("ball", d["ball"]),
                    **roles,
                },
                labeled=counts,
                notes=notes,
                **common,
            )
        )
    p = r["people"]
    out.append(
        entry(
            benchmark=detection,
            subject="people kept by the track stage",
            metrics={"person_recall": p["recall"], "person_precision": p["precision"]},
            labeled=counts,
            notes=["any role; people outside the boards count as wrong"],
            **common,
        )
    )
    turf = r.get("people_on_turf")
    if turf:
        out.append(
            entry(
                benchmark=detection,
                subject="people kept on the turf (positions stage)",
                metrics={"person_recall": turf["recall"], "person_precision": turf["precision"]},
                labeled=counts,
                notes=["any role; the track stage's people the M3 on-turf filter keeps"],
                **common,
            )
        )
    for b in r["ball"]:
        out.append(
            entry(
                benchmark=ball,
                subject=b["name"],
                weights=b.get("weights"),
                metrics={k: b[k] for k in ("recall", "precision", "f1", "error_px")},
                labeled={"balls": lab["match_ball_frames"], "frames": r["frames"]},
                notes=[b["about"]],
                **common,
            )
        )
    return out


def from_pitch_eval(path: Path) -> list[Entry]:
    """A `saha pitch eval` results.json: a keypoint model on a golden match's keypoints. A run
    whose labels weren't checked as reviewed (a dry run) adds nothing."""
    r = json.loads(path.read_text())
    if not r.get("jobs"):
        return []
    s = r["score"]
    n = r["frames"]
    found = s["frames_with_found"]
    notes = ["at the threshold from its own validation"]
    if r.get("prefill"):
        notes.append("labels pre-filled by hand, not by a model, then checked by the captain")
    return [
        entry(
            area="golden",
            kind="test",
            benchmark=f"{r['match_id']} ({r['dataset']}): pitch keypoints",
            subject=r["run"],
            weights=r["model"],
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                **{k: s.get(k) for k in ("recall", "precision", "f1", "error_px")},
                "error_px_median": s.get("error_px_median"),
                "frames_2_share": found["2"] / n if n else None,
                "frames_4_share": found["4"] / n if n else None,
                "threshold": r.get("threshold"),
            },
            labeled={"keypoints": s["labeled"], "frames": n},
            notes=notes,
        )
    ]


def from_fit_eval(path: Path) -> list[Entry]:
    """A `saha pitch eval-fit` results.json. Golden labels not checked as reviewed (a dry run)
    add nothing."""
    r = json.loads(path.read_text())
    if r["golden"] and not r.get("jobs"):
        return []
    s, fl, match = r["score"], r["floor"], r["match"]
    notes = [f"keypoints from {r['keypoint_model']}", f"pitch {r['pitch']} (paced)"]
    if not r["golden"]:
        notes.append("the keypoint model trained on some of these frames: a guide only")
    return [
        entry(
            area="golden" if r["golden"] else "camera",
            kind="test" if r["golden"] else "development",
            benchmark=f"{r['match_id']} ({r['dataset']}): positions on the pitch",
            subject="camera fit",
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                "error_m_median": s["m"]["median"],
                "error_m_p90": s["m"]["p90"],
                "error_px_median": s["px"]["median"],
                "floor_m_median": fl["m"]["median"],
                "match_fit_share": match["status_share"]["fit"],
                "match_flagged_share": match["flagged_share"],
            },
            labeled={"keypoints": s["m"]["n"], "frames": r["frames"]},
            notes=notes,
        )
    ]


def from_positions(path: Path, golden: Iterable[str] = ()) -> list[Entry]:
    """A match's positions.json: visibility (what the camera sees), no labels."""
    r = json.loads(path.read_text())
    v = r.get("visibility")
    if not v or not v.get("frames"):
        return []
    zones = v.get("zones") or {}
    least = min(zones, key=zones.get) if zones else None
    notes = ["golden match: looked at, never tuned on"] if r["match_id"] in golden else []
    if least:
        notes.append(f"least seen: the {least}")
    return [
        entry(
            area="visibility",
            kind="run",
            benchmark=r["match_id"],
            subject="positions stage",
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                "player_visibility": v.get("player_visibility"),
                "player_visibility_good_camera": v.get("player_visibility_good_camera"),
                "pitch_in_picture": v.get("pitch_in_picture"),
                "least_seen_zone": zones.get(least) if least else None,
                "kept_share": r["kept"] / r["boxes"] if r.get("boxes") else None,
                "frames_flagged_share": v.get("frames_flagged_share"),
            },
            labeled={"frames": v["frames"]},
            notes=notes,
        )
    ]


def from_teams(path: Path, golden: Iterable[str] = ()) -> list[Entry]:
    """A match's teams.json: counts (no labels), and the check against the captain's answers
    on the crop sheets where there is one (a training match: a development check)."""
    r = json.loads(path.read_text())
    notes = ["golden match: looked at, never tuned on"] if r["match_id"] in golden else []
    ht = r.get("halftime_s")
    out = [
        entry(
            area="teams",
            kind="run",
            benchmark=r["match_id"],
            subject="teams stage",
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                "pieces": r["pieces"],
                "kit_cuts": r["kit_cuts"],
                "role_cuts": r.get("role_cuts"),
                "goalkeeper_pieces": r["goalkeeper_pieces"],
                "referee_pieces_by_detector": r["referee_pieces_by_detector"],
                "boxes_with_team_share": r["boxes_with_team"] / r["kept_boxes"]
                if r.get("kept_boxes")
                else None,
                "halftime_min": ht / 60 if ht is not None else None,
            },
            labeled={},
            notes=notes,
        )
    ]
    check = r.get("labels_check")
    if check:
        m = check["measures"]

        def share(key: str) -> float | None:
            v = m.get(key)
            return v["right"] / v["total"] if v and v["total"] else None

        wrong = sorted({w["crop"] for w in check["wrong"] if w.get("crop") is not None})
        out.append(
            entry(
                area="teams",
                kind="development",
                benchmark=f"{r['match_id']}: the captain's crop-sheet answers of "
                f"{check['said_on']}",
                subject="teams stage",
                date=r["created_at"],
                source=_source(path),
                git_commit=r.get("git_commit"),
                metrics={
                    "team_right_share": check["team_right_share"],
                    "flagged_team_right_share": share("team_flagged"),
                    "keeper_right_share": check["keeper_right_share"],
                    "flagged_keeper_right_share": share("keeper_flagged"),
                    "team_boxes": check["team_boxes"],
                    "keeper_boxes": check["keeper_boxes"],
                },
                labeled={"boxes": check["boxes"]},
                notes=[f"still wrong: crops {', '.join(map(str, wrong))}"] if wrong else [],
            )
        )
    return out


def from_identity_bakeoff(path: Path) -> list[Entry]:
    """`saha identity bakeoff`: appearance embedders on the free check, per training match and
    over all of them."""
    r = json.loads(path.read_text())
    out = []
    for name, res in r["results"].items():
        spec = r["embedders"].get(name, {})
        subject = name if spec.get("kind") != "hf" else f"{name} ({spec.get('model')})"
        per = [(f"free check: {m}", s) for m, s in res["per_match"].items()]
        per.append((f"free check: {len(r['matches'])} training matches together", res["all"]))
        for bench, s in per:
            out.append(
                entry(
                    area="identity",
                    kind="development",
                    benchmark=bench,
                    subject=subject,
                    date=r["created_at"],
                    source=_source(path),
                    git_commit=r.get("git_commit"),
                    metrics={
                        "auc": s.get("auc"),
                        "tpr_at_fpr_1": s.get("tpr_at_fpr_1"),
                        "tpr_at_fpr_5": s.get("tpr_at_fpr_5"),
                        "rank1": s.get("rank1"),
                    },
                    labeled={"pairs": (s.get("positive_pairs") or 0) + (s.get("negative_pairs") or 0),
                             "pieces": s.get("rank1_pieces") or 0},
                )
            )  # fmt: skip
    return out


def from_identity_grouping(path: Path) -> list[Entry]:
    """`saha identity check-grouping`: pieces grouped into players, the free grouping check."""
    r = json.loads(path.read_text())
    q = r["settings"]["group"]["link_quantile"]
    out = []
    for name, res in r["results"].items():
        per = [(f"free grouping check: {m}", s) for m, s in res["per_match"].items()]
        per.append(
            (f"free grouping check: {len(r['matches'])} training matches together", res["all"])
        )
        for bench, s in per:
            teams = s.get("groups_per_team") or {}
            out.append(
                entry(
                    area="identity",
                    kind="development",
                    benchmark=bench,
                    subject=f"{name}, bar at the {q:g} quantile",
                    date=r["created_at"],
                    source=_source(path),
                    git_commit=r.get("git_commit"),
                    metrics={
                        "rejoined": s.get("rejoined"),
                        "wrongly_joined": s.get("wrongly_joined"),
                        "groups_a": teams.get("A"),
                        "groups_b": teams.get("B"),
                    },
                    labeled={"split pieces": s.get("split_pieces") or 0,
                             "hidden pairs": s.get("hidden_pairs") or 0},
                )
            )  # fmt: skip
    return out


def _identity_subject(identity: dict[str, Any]) -> str:
    """The identity stage, by the embedder that cut its pieces and, if another, the one that
    grouped them."""
    cut, grouped = identity.get("embedder"), identity.get("group_embedder")
    return f"identity stage ({cut}" + (
        f", grouped by {grouped})" if grouped and grouped != cut else ")"
    )


def from_identity_eval(path: Path) -> list[Entry]:
    """`saha identity eval`: the identity stage against the captain's identities."""
    r = json.loads(path.read_text())
    ours = r["results"].get("our_team")  # the headline since 2026-12-24; earlier: all teams
    a = r["results"][ours] if ours else r["results"]["all"]
    actions = r["labels"].get("actions") or {}
    fixes = sum(v for v in actions.values() if isinstance(v, int))
    notes = [f"the captain's corrections: {fixes} actions"] if actions else []
    if ours:
        notes.append(f"our team: {a.get('people')} people in {a.get('groups')} groups")
    if r["results"].get("named_accuracy") is not None:
        by = (r.get("naming") or {}).get("embedder")
        look = f"look ({by})" if by else "look"
        numbers = r.get("numbers") or {}
        read = " on every box" if numbers.get("boxes") else ""
        if str(numbers.get("reader") or "").startswith("parseq-ours"):
            read += ", the reader taught our shirts"
        if numbers.get("common"):
            read += f"; {', '.join(numbers['common'])} only where the look agrees"
        notes.append(f"names by {look} and shirt number{read}" if numbers else f"names by {look}")
        naming = r.get("naming") or {}
        if naming.get("biggest_first"):
            notes.append("the biggest rows named first")
        if naming.get("eliminate"):
            notes.append("a blank row compared only with players not on screen with it")
    else:
        notes.append("all teams, the unchecked ones included")
    return [
        entry(
            area="golden" if r["golden"] else "identity",
            kind="test" if r["golden"] else "development",
            benchmark=f"{r['match_id']}: the captain's identities",
            subject=_identity_subject(r["identity"]) + (", our team" if ours else ""),
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                "identity_accuracy": a.get("identity_accuracy"),
                "purity": a.get("purity"),
                "completeness": a.get("completeness"),
                "named_accuracy": r["results"].get("named_accuracy"),
            },
            labeled={"boxes": a.get("boxes") or 0, "people": a.get("people") or 0},
            notes=notes,
        )
    ]


def from_clips_eval(path: Path) -> list[Entry]:
    """`saha identity eval-clips`: names given to the people of a clips match (the test match:
    never taught) against the captain's names."""
    r = json.loads(path.read_text())
    res, g = r["results"], r["gallery"]
    look = f"names by look ({g.get('embedder')}"
    look += ", taught looks" if g.get("taught") else ""
    look += ", quick looks" if g.get("quick") else ""
    return [
        entry(
            area="identity",
            kind="test" if r.get("test") else "development",
            benchmark=f"{r['match_id']}: the captain's names of the clips' people",
            subject=look + ")",
            weights=g.get("run"),
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                k: res.get(k)
                for k in (
                    "named_right",
                    "named_wrong",
                    "blank",
                    "right_when_named",
                    "strangers_named",
                )
            },
            labeled={
                "crops": res.get("crops_ours") or 0,
                "tracks": res.get("tracks_ours") or 0,
                "people": res.get("players") or 0,
            },
            notes=[
                "shares of our players' crops (time on screen); strangers: crops of people "
                "not ours given one of our names"
            ],
        )
    ]


def from_events_learn(path: Path) -> list[Entry]:
    """`saha events learn`: passes and passers learned from the captain's labels (Option A),
    beside the rules on the same minutes."""
    r = json.loads(path.read_text())
    out: list[Entry] = []
    blocks = [(m, "development", r["passes"]["development"][m], r["kicker"]["development"].get(m))
              for m in r["passes"]["development"]]  # fmt: skip
    blocks += [(g, "golden", v["passes"], v["kicker"]) for g, v in (r.get("golden") or {}).items()]
    for m, where, passes, kicker in blocks:
        for who in ("learned", "rules"):
            p, k = passes[who], (kicker or {}).get(who) or {}
            out.append(entry(
                area="golden" if where == "golden" else "events",
                kind="test" if where == "golden" else "development",
                benchmark=f"{m}: " + ("the captain's checked minutes" if where == "golden" else
                                      "the captain's checked minutes, each left out in turn"),
                subject=("passes and passers learned (logistic regressions on the tracks, "
                         f"trained on {', '.join(r['train'])})" if who == "learned" else
                         "events stage rules (configs/events.yaml), same minutes"),
                date=r["created_at"],
                source=_source(path),
                git_commit=r.get("git_commit"),
                metrics={
                    "completed_pass_precision": p.get("precision"),
                    "completed_pass_recall": p.get("recall"),
                    "touch_player_right": k.get("right"),
                },
                notes=[f"{k.get('checked')} named touches"] if k else [],
            ))  # fmt: skip
    return out


def from_events_eval(path: Path) -> list[Entry]:
    """`saha events eval`: touches, passes and shots against the captain's touches."""
    r = json.loads(path.read_text())
    res = r["results"]
    t, p = res.get("touches") or {}, res["passes"]
    s, g, c = res.get("shots") or {}, res.get("goals") or {}, p.get("completed") or {}
    tol = r.get("tolerance_s") or {}
    if "claude" in (res.get("checked_by") or {}):
        what = "Claude's first pass at the touches (still frames)"
    elif p.get("labels") == "passes":
        what = "the captain's passes" + ("" if t.get("searched", True) else
                                         " (touches checked for team and name only)")  # fmt: skip
    else:
        what = "the captain's touches"
    if (r.get("stage") or {}).get("names") == "checked":
        what += ", the stage given the captain's names"
    return [
        entry(
            area="golden" if r["golden"] else "events",
            kind="test" if r["golden"] else "development",
            benchmark=f"{r['match_id']}: {what}",
            subject="events stage (rules on the ball path, configs/events.yaml)",
            date=r["created_at"],
            source=_source(path),
            git_commit=r.get("git_commit"),
            metrics={
                "touch_precision": t.get("precision"),
                "touch_recall": t.get("recall"),
                "touch_f1": t.get("f1"),
                "touch_team_right": t.get("team_right"),
                "touch_player_right": t.get("player_right"),
                "pass_precision": p.get("precision"),
                "pass_recall": p.get("recall"),
                "pass_outcome_right": p.get("outcome_right"),
                "pass_player_right": p.get("player_right"),
                "completed_pass_precision": c.get("precision"),
                "completed_pass_recall": c.get("recall"),
                "shot_precision": s.get("precision"),
                "shot_recall": s.get("recall"),
                "goal_precision": g.get("precision"),
                "goal_recall": g.get("recall"),
                "possession_error": res.get("possession", {}).get("error"),
            },
            labeled={
                "minutes": round((p.get("seconds") or res.get("seconds", 0)) / 60),
                "touches": t.get("labelled") or 0,
                "passes": p.get("labelled") or 0,
                "shots": s.get("labelled") or 0,
                **({"goals": g["labelled"]} if g else {}),
            },
            notes=[
                f"matched within {tol.get('touch')} s (touches), {tol.get('event')} s (passes, "
                "shots); the labels started from the stage's own touches, which favours it a little"
            ],
        )
    ]


def collect(log: Callable[[str], None] = print) -> list[Entry]:
    """Every result in the reports and training records on disk now."""
    from saha_ml.ingest.sampler import golden_matches

    golden = set(golden_matches())
    reports = data_dir() / "reports"
    readers: list[tuple[Path, Callable[[Path], list[Entry]]]] = [
        *((p, from_bakeoff) for p in sorted((reports / "detect").glob("*/results.json"))),
        *((p, from_ball_eval) for p in sorted((reports / "ball").glob("eval_*.json"))),
        *((p, from_ball_eval) for p in sorted((reports / "ball").glob("valid_*.json"))),
        *((p, from_training) for p in sorted(models_dir().glob("*/*/train.json"))),
        *((p, from_golden) for p in sorted((reports / "eval").glob("*/results.json"))),
        *((p, from_pitch_eval) for p in sorted((reports / "pitch").glob("*/results.json"))),
        *((p, from_fit_eval) for p in sorted((reports / "camera_fit").glob("*/results.json"))),
        *(
            (p, from_identity_bakeoff)
            for p in sorted((reports / "identity").glob("bakeoff_*/results.json"))
        ),
        *(
            (p, from_identity_grouping)
            for p in sorted((reports / "identity").glob("grouping_*/results.json"))
        ),
        *(
            (p, from_identity_eval)
            for p in sorted((reports / "identity").glob("eval_*/results.json"))
        ),
        *(
            (p, from_clips_eval)
            for p in sorted((reports / "identity").glob("clips_eval_*/results.json"))
        ),
        *((p, from_events_eval) for p in sorted((reports / "events").glob("eval_*/results.json"))),
        *((p, from_events_learn) for p in sorted((reports / "events").glob("learn*/results.json"))),
        *(
            (p, lambda q: from_track(q, golden))
            for p in sorted((data_dir() / "matches").glob("*/track/track.json"))
        ),
        *(
            (p, lambda q: from_positions(q, golden))
            for p in sorted((data_dir() / "matches").glob("*/positions/positions.json"))
        ),
        *(
            (p, lambda q: from_teams(q, golden))
            for p in sorted((data_dir() / "matches").glob("*/teams/teams.json"))
        ),
    ]
    out = []
    for path, read in readers:
        try:
            out += read(path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            log(f"warning: skipped {_source(path)}: {exc!r}")
    return out


def read_log(path: Path) -> list[Entry]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def add(entries: Sequence[Entry], log: Callable[[str], None] = print) -> list[Entry]:
    """Append the entries the log doesn't have yet (by id), then rewrite the page."""
    log_path, page_path = files()
    old = read_log(log_path)
    known = {e["id"] for e in old}
    new = []
    for e in sorted(entries, key=lambda e: e["date"]):
        if e["id"] not in known:
            known.add(e["id"])
            new.append(e)
    if new:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            for e in new:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(render(old + new), encoding="utf-8")
    return new


def sync(log: Callable[[str], None] = print) -> list[Entry]:
    """Add every result on disk that the log doesn't have yet; returns the new ones."""
    return add(collect(log), log)


# --- the page --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Col:
    key: str
    header: str
    fmt: str = "pct"  # pct (a share, shown x100), px, ms, int, num, num2
    better: str | None = "high"  # high or low: the best in a table is bold; None: not a score


def _pct(key: str, header: str, better: str | None = "high") -> Col:
    return Col(key, header, "pct", better)


BALL_TEST = [
    _pct("recall", "Recall %"),
    _pct("precision", "Precision %"),
    _pct("f1", "F1 %"),
    Col("error_px", "Error px", "px", "low"),
    _pct("fast_recall", "Fast clips recall %"),
    _pct("crowded_recall", "Crowded clips recall %"),
    _pct("open_recall", "Open clips recall %"),
    Col("threshold", "Threshold", "num2", None),
]

FIT_COLUMNS = [  # the camera fit (`saha pitch eval-fit`)
    Col("error_m_median", "Median position error m", "num2", "low"),
    Col("error_m_p90", "90th percentile position error m", "num2", "low"),
    Col("floor_m_median", "Floor: median m", "num2", "low"),
    _pct("match_fit_share", "Match frames fit on their own keypoints %"),
    _pct("match_flagged_share", "Match frames flagged %", "low"),
]

EVENTS_COLUMNS = [  # `saha events eval` on the captain's touches
    _pct("touch_precision", "Touch precision %"),
    _pct("touch_recall", "Touch recall %"),
    _pct("touch_f1", "Touch F1 %"),
    _pct("touch_team_right", "Touch team right %"),
    _pct("touch_player_right", "Touch player right %"),
    _pct("pass_precision", "Pass precision %"),
    _pct("pass_recall", "Pass recall %"),
    _pct("pass_outcome_right", "Pass outcome right %"),
    _pct("pass_player_right", "Pass player right %"),
    _pct("completed_pass_precision", "To a teammate: right %"),
    _pct("completed_pass_recall", "To a teammate: found %"),
    _pct("shot_precision", "Shot precision %"),
    _pct("shot_recall", "Shot recall %"),
    _pct("goal_precision", "Goal precision %"),
    _pct("goal_recall", "Goal recall %"),
    _pct("possession_error", "Possession error (points)", "low"),
]

IDENTITY_COLUMNS = [  # `saha identity eval` on the captain's identities
    _pct("identity_accuracy", "Identity accuracy %"),
    _pct("purity", "Group purity %"),
    _pct("completeness", "Person completeness %"),
    _pct("named_accuracy", "Our players named right %"),
]

COLUMNS: dict[tuple[str, str], list[Col]] = {
    # Two tables per golden match (`from_golden`): each shows only the columns it has.
    ("golden", "test"): [
        _pct("person_ap", "Person AP %"),
        _pct("person_recall", "Person recall %"),
        _pct("person_precision", "Person precision %"),
        _pct("player_ap", "Player AP %"),
        _pct("goalkeeper_ap", "Goalkeeper AP %"),
        _pct("referee_ap", "Referee AP %"),
        _pct("ball_ap", "Ball AP %"),
        _pct("ball_recall", "Ball recall %"),
        _pct("ball_precision", "Ball precision %"),
        *BALL_TEST[:4],
        Col("error_px_median", "Median error px", "px", "low"),  # pitch keypoints
        _pct("frames_2_share", "Frames with 2+ found %"),
        _pct("frames_4_share", "Frames with 4+ found %"),
        Col("threshold", "Threshold", "num2", None),
        *FIT_COLUMNS,
        *IDENTITY_COLUMNS,
        *EVENTS_COLUMNS,
    ],
    ("camera", "development"): FIT_COLUMNS,
    ("events", "development"): EVENTS_COLUMNS,
    ("detector", "test"): [
        _pct("ball_ap", "Ball AP %"),
        _pct("ball_recall", "Ball recall %"),
        _pct("ball_precision", "Ball precision %"),
        _pct("person_ap", "Person AP %"),
        _pct("person_recall", "Person recall %"),
        _pct("person_precision", "Person precision %"),
        _pct("player_ap", "Player AP %"),
        _pct("goalkeeper_ap", "Goalkeeper AP %"),
        _pct("referee_ap", "Referee AP %"),
        Col("ms_per_frame", "ms/frame", "ms", None),
    ],
    ("ball", "test"): BALL_TEST,
    ("detector", "validation"): [
        _pct("val_map50", "Best val mAP50 %"),
        _pct("val_map50_95", "Best val mAP50-95 %"),
    ],
    ("ball", "validation"): [c for c in BALL_TEST if c.key in ("recall", "precision", "f1")]
    + [c for c in BALL_TEST if c.key in ("error_px", "threshold")],
    ("pitch", "validation"): [
        _pct("recall", "Recall %"),
        _pct("precision", "Precision %"),
        _pct("f1", "F1 %"),
        Col("error_px", "Error px", "px", "low"),
        Col("error_px_median", "Median error px", "px", "low"),
        Col("threshold", "Threshold", "num2", None),
    ],
    ("tracking", "run"): [
        Col("tracklets", "Tracklets", "int", None),
        Col("tracklet_median_s", "Median tracklet s", "num", None),
        Col("people_per_frame_median", "People per frame (median)", "num", None),
        _pct("ball_seen_share", "Ball seen %", None),
        _pct("ball_placed_share", "Ball placed %", None),
        Col("new_tracks_still", "New tracks a second, camera still", "num2", None),
        Col("new_tracks_fast_pan", "New tracks a second, fast pan", "num2", None),
    ],
    ("visibility", "run"): [
        _pct("player_visibility", "Players seen %", None),
        _pct("player_visibility_good_camera", "Players seen, good camera %", None),
        _pct("pitch_in_picture", "Pitch in the picture %", None),
        _pct("least_seen_zone", "Least seen zone %", None),
        _pct("kept_share", "People kept on the turf %", None),
        _pct("frames_flagged_share", "Frames flagged %", None),
    ],
    ("teams", "development"): [
        _pct("team_right_share", "Team right %"),
        _pct("flagged_team_right_share", "Flagged crops: team right %"),
        _pct("keeper_right_share", "Keeper or not right %"),
        _pct("flagged_keeper_right_share", "Flagged crops: keeper or not right %"),
        Col("team_boxes", "Boxes with a team said", "int", None),
        Col("keeper_boxes", "Boxes with keeper or not said", "int", None),
    ],
    ("teams", "run"): [
        Col("pieces", "Pieces", "int", None),
        Col("kit_cuts", "Cuts: kit", "int", None),
        Col("role_cuts", "Cuts: detector's role", "int", None),
        Col("goalkeeper_pieces", "Keeper pieces", "int", None),
        Col("referee_pieces_by_detector", "Referee pieces from the detector", "int", None),
        _pct("boxes_with_team_share", "Kept boxes with a team %", None),
        Col("halftime_min", "Halftime (video min)", "num", None),
    ],
    ("identity", "development"): [
        _pct("auc", "AUC %"),
        _pct("tpr_at_fpr_1", "Same person found at 1% false %"),
        _pct("tpr_at_fpr_5", "Same person found at 5% false %"),
        _pct("rank1", "Rank-1 %"),
        _pct("rejoined", "Split pieces rejoined %"),
        _pct("wrongly_joined", "Two people joined %", "low"),
        Col("groups_a", "Groups, team A", "int", None),
        Col("groups_b", "Groups, team B", "int", None),
        *IDENTITY_COLUMNS,
        # `saha numbers train`: shirt numbers on a training match's boxes of named players
        Col("own_number_reads", "Own number read, boxes", "int", "high"),
        _pct("own_number_read_share", "Own number read %"),
        Col("other_number_reads", "Another number read, boxes", "int", None),
        Col("reads_on_players_without_a_number", "Read on players without one, boxes", "int", None),
        Col("groups_numbered_right", "Groups numbered right", "int", "high"),
        Col("groups_numbered_wrong", "Groups numbered wrong", "int", "low"),
        _pct("named_boxes_in_groups_numbered_right", "Named boxes in groups numbered right %"),
    ],
    ("labeling", "check"): [
        Col("dots", "Dots", "int", None),
        Col("right", "Right", "int", None),
        _pct("right_share", "Right %"),
        Col("median_error_px", "Median error px", "px", "low"),
        Col("unsure", "Left unsure", "int", None),
    ],
}

SECTIONS = [
    (
        "golden",
        "test",
        "Golden match, end to end",
        "The whole pipeline against the captain's labels of a match it never trained on "
        "(`saha eval`, and `saha pitch eval` for the pitch keypoints; configs/golden.yaml). Pitch "
        "keypoints are found within `match_px` (configs/keypoints.yaml) of their label; the "
        "camera fit needs 2 right ones in a frame once the mounting is known, 4 without it.",
    ),
    (
        "detector",
        "test",
        "Detector",
        "`saha detect bakeoff` on labeled frames no model trained on (configs/detect.yaml, "
        "`bakeoff` and `eval`). Recall and precision are at the operating score.",
    ),
    (
        "ball",
        "test",
        "Ball",
        "`saha ball eval` on the held-out clips, scored per frame (configs/ball.yaml). The path is "
        "the track stage's ball; the detector is its most confident ball box per frame. The path "
        "rebuilt around each clip is the same ball step run on a few seconds around each clip, "
        "and path + <model> that step with the model's dots as well.",
    ),
    (
        "detector",
        "validation",
        "Detector training: its own validation",
        "Each training run's best score on a slice of its own training labels, logged while "
        "training: a guide, not a test.",
    ),
    (
        "ball",
        "validation",
        "Ball model training: its own validation",
        "Each training run's score on clips set aside from its own training labels, at the "
        "threshold it chose there, and (`saha ball eval --on validation`) the ball path with and "
        "without the model's dots on the same clips, where the ball step's settings are chosen: "
        "a guide, not a test.",
    ),
    (
        "pitch",
        "validation",
        "Pitch keypoint training: its own validation",
        "Each `saha pitch train` run's score on frames set aside from its own training labels "
        "(configs/keypoints.yaml), per keypoint in each frame, at the threshold it chose there: a "
        "guide, not a test. A keypoint is found within `match_px` of its label.",
    ),
    (
        "camera",
        "development",
        "Camera fit on labeled training frames: a development check",
        "`saha pitch eval-fit <match> --dataset <labeled frames>` on a training match, where the "
        "camera fit's settings are chosen. Position error: a label's pixel through the fitted "
        "camera onto the turf, against its pitch spot. Floor: the same with the camera refitted "
        "to the frame's other labels. The keypoint model trained on some of these frames: a "
        "guide, not a test.",
    ),
    (
        "tracking",
        "run",
        "Tracking runs",
        "Counts from `saha run-match --stage track`. No labels are involved, so these are not "
        "accuracy: longer tracklets and more frames with a ball are only hints.",
    ),
    (
        "visibility",
        "run",
        "What the camera sees",
        "From the positions stage (`saha run-match --stage positions`), per match; no labels, so "
        "a measure, not accuracy. Players seen: each frame's players and goalkeepers kept on the "
        "turf, at most the 12 on the pitch, over 12: the average of the players' visibility "
        "(per player needs identities, M4); with a good camera, flagged frames count as unseen. "
        "Pitch in the picture: the share of the pitch's square metres in the picture, averaged "
        "over frames; least seen zone: the lowest of the six (thirds x halves). Kept: the track "
        "stage's people the stage keeps on the turf.",
    ),
    (
        "teams",
        "development",
        "Teams on the captain's crop-sheet answers: a development check",
        "The teams stage (`saha run-match <id> --stage teams`) on the boxes behind the crops the "
        "captain answered about, on training matches where its settings are chosen "
        "(data/matches/<id>/labels/teams.json, team/check.py): a guide, not a test. Flagged: the "
        "crops the captain said were wrong on an earlier sheet, the hard ones by construction. "
        "The rest were shown in a row whose team the captain named and left as they were, or "
        "read by eye where the captain passed a crop that was plainly wrong.",
    ),
    (
        "teams",
        "run",
        "Teams stage runs",
        "Counts from `saha run-match --stage teams`. No labels are involved, so these are a "
        "measure, not accuracy. Cuts: pieces cut where a tracker swap shows in the kit colour or "
        "in the detector's role.",
    ),
    (
        "identity",
        "development",
        "Who is who on training matches: development checks without labels",
        "Free checks (configs/identity.yaml), where the identity settings are chosen: a guide, "
        "not a test. Free check (`saha identity bakeoff`): crops of one piece 2 s or more apart "
        "are one person, pieces of one team seen together are two; AUC is the chance a same-"
        "person pair is more alike than a two-people pair, and rank-1 how often a piece's first "
        "third finds its last third among the pieces of its team seen together with it. Free "
        "grouping check (`saha identity check-grouping`): long pieces lose their middle third "
        "and are split in two (rejoined: the two parts end up in one group), and half the pairs "
        "seen together are hidden from the grouping (two people joined: they end up in one "
        "group anyway).",
    ),
    (
        "events",
        "development",
        "Touches, passes and shots on training matches",
        "`saha events eval` against the captain's touches in a few fixed minutes of a match "
        "(`saha review events`), where the events settings are chosen (configs/events.yaml): a "
        "guide, not a test. A touch is found if the stage has one within the tolerance; passes and "
        "shots by the kick's time; team and player on the touches found; a pass's outcome from "
        "the captain's next touch or out. Possession error: our share of the labelled minutes, "
        "the stage's against the captain's, in points.",
    ),
    (
        "labeling",
        "check",
        "Labeling helpers",
        "How often the dots placed before the captain's review were right, checked against the "
        "captain's labels.",
    ),
]

DISPLAY = {"path": "ball path", "detector": "detector alone"}


def _fmt(v: Any, fmt: str) -> str:
    if v is None:
        return "–"
    if fmt == "pct":
        return f"{100 * v:.1f}"
    if fmt in ("px", "num"):
        return f"{v:.1f}" if fmt == "px" or v != int(v) else f"{v:.0f}"
    if fmt in ("ms", "int"):
        return f"{v:.0f}"
    if fmt == "num2":
        return f"{v:.2f}"
    return str(v)


def _labeled(labeled: dict[str, int]) -> str:
    if {"balls", "frames"} <= labeled.keys() and len(labeled) == 2:
        return f"ball in {labeled['balls']} of {labeled['frames']} frames"
    return ", ".join(f"{v} {k}" for k, v in labeled.items())


def _shared(dicts: Sequence[dict[str, int]]) -> dict[str, int] | None:
    """The counts every row agrees on (a row may lack some, e.g. a ball-only model has no
    people), or None if two rows disagree."""
    out: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            if out.setdefault(k, v) != v:
                return None
    return out


def _model(e: Entry) -> str:
    name = DISPLAY.get(e["subject"], e["subject"]) if e["weights"] is None else e["subject"]
    if e["weights"] and e["weights"] != e["subject"]:
        name += f" (`{e['weights']}`)"
    return name


def _rows(entries: Sequence[Entry], cols: Sequence[Col]) -> list[tuple[Entry, int]]:
    """In date order; a result the same as the same model's previous one is counted, not
    repeated (the bakeoffs score the same models again)."""
    rows: list[list[Any]] = []
    last: dict[tuple[str, str | None], int] = {}
    for e in sorted(entries, key=lambda e: e["date"]):
        model = (e["subject"], e["weights"])
        same = (
            tuple(e["metrics"].get(c.key) for c in cols if c.fmt != "ms"),
            e["labeled"],
            e["notes"],
        )
        i = last.get(model)
        if i is not None and rows[i][2] == same:
            rows[i][1] += 1
            continue
        last[model] = len(rows)
        rows.append([e, 1, same])
    return [(e, n) for e, n, _ in rows]


def _table(entries: Sequence[Entry], cols: Sequence[Col], counted: str = "Labeled") -> list[str]:
    rows = _rows(entries, cols)
    cols = [c for c in cols if any(e["metrics"].get(c.key) is not None for e, _ in rows)]
    if not cols:  # a kind of result without its own columns yet: show whatever it has
        keys = sorted({k for e, _ in rows for k in e["metrics"]})
        cols = [Col(k, k, "num", None) for k in keys]
    shared = _shared([e["labeled"] for e, _ in rows])
    by_row = shared is None
    best = {}
    for c in cols:
        values = [e["metrics"][c.key] for e, _ in rows if e["metrics"].get(c.key) is not None]
        if c.better and len(set(values)) > 1:
            best[c.key] = max(values) if c.better == "high" else min(values)
    head = ["Date", "Model", *([counted] if by_row else []), *(c.header for c in cols), "Notes"]
    lines = [
        *([f"{counted}: {_labeled(shared)}.", ""] if shared else []),
        "| " + " | ".join(head) + " |",
        "|"
        + "|".join(["---", "---", *(["---"] if by_row else []), *("--:" for _ in cols), "---"])
        + "|",
    ]
    for e, n in rows:
        cells = [e["date"][:10], _model(e)]
        if by_row:
            cells.append(_labeled(e["labeled"]))
        for c in cols:
            v = e["metrics"].get(c.key)
            text = _fmt(v, c.fmt)
            cells.append(f"**{text}**" if v is not None and best.get(c.key) == v else text)
        notes = list(e["notes"])
        if n > 1:
            notes.append(f"the same {n} times")
        cells.append("; ".join(notes))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(entries: Sequence[Entry]) -> str:
    lines = [
        "# Accuracy over time",
        "",
        "Every measured result, oldest first. Numbers only compare within one table: each table "
        "is one set of labels. Written by `saha progress` from [metrics.jsonl](metrics.jsonl), "
        "one line per result (where it came from, and when); never edit either by hand. Bold is "
        "the best in its column; percentages are of the labeled ones; dates are UTC.",
        "",
    ]
    for area, kind, title, about in SECTIONS:
        mine = [e for e in entries if e["area"] == area and e["kind"] == kind]
        lines += [f"## {title}", "", about, ""]
        if not mine:
            lines += ["Nothing measured yet.", ""]
            continue
        first: dict[str, str] = {}
        for e in sorted(mine, key=lambda e: e["date"]):
            first.setdefault(e["benchmark"], e["date"])
        for bench in sorted(first, key=lambda b: first[b]):
            lines += [f"### {bench}", ""]
            cols = COLUMNS.get((area, kind), [])
            counted = "Processed" if kind == "run" else "Labeled"
            lines += [*_table([e for e in mine if e["benchmark"] == bench], cols, counted), ""]
    return "\n".join(lines).rstrip() + "\n"
