"""`saha eval <match>`: the pipeline against a golden match's labels (docs/evaluation.md).

Phase M2 scores what M2 builds, on the golden boxes (one frame every `label_every_s`, the
captain's review of a pre-fill; configs/golden.yaml, `eval`):

- detection: the pipeline's detector (track.yaml, `detect.candidate`) and the pretrained
  baselines (`eval.baselines`), run on the labeled frames as `saha detect bakeoff` runs them:
  AP, recall and precision for people and the ball, and per role;
- the people the track stage keeps (tracks.parquet at those frames): recall and precision, and
  then only those the positions stage keeps on the turf (positions/people.parquet, M3), if it ran;
- the ball the track stage places (ball.parquet, seen or filled in), against the match ball
  (`in_play`): recall, precision and F1. When the track stage used a ball model's dots, the
  same ball step with the detector alone and the model's dots alone are scored beside it.

Everything matches as configs/detect.yaml `eval` says: people by IoU, the ball by its centre.
Identities, people's positions in meters and events have no labels yet (M4 to M6): the report
says so. The camera fit's error in meters is `saha pitch eval-fit`'s.

Labels pulled before every CVAT job was marked completed are refused. Nothing here chooses a
setting: the golden match is never tuned on.

Writes data/reports/eval/<match>_<time>/: report.md, results.json (the accuracy history reads
it, saha_ml/progress.py) and overlays of the pipeline's detector on every labeled frame.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import pyarrow.parquet as pq

from saha_ml.detect.bakeoff import CandidateResult
from saha_ml.detect.base import Box, Detection
from saha_ml.detect.dataset import LabeledFrame, latest_export, load_labeled_frames
from saha_ml.detect.metrics import EvalConfig, ball_quality, match_frame, person_quality
from saha_ml.paths import data_dir, git_commit

FINISHED = "completed"  # a CVAT job's state once its labels are done
Position = tuple[float, float]


def check_finished(export: Path) -> dict[str, Any]:
    """The CVAT jobs recorded beside an export (`saha cvat pull`). Raises unless every one was
    marked completed when the labels were pulled."""
    from saha_ml.labeling.cvat import jobs_path

    dataset = export.parent.parent.name
    path = jobs_path(export)
    if not path.exists():
        raise RuntimeError(
            f"{export.name} has no record of its CVAT jobs: pull the labels again with "
            f"`saha cvat pull {dataset}`"
        )
    record = json.loads(path.read_text())
    unfinished = [j for j in record["jobs"] if j["state"] != FINISHED]
    if not record["jobs"] or unfinished:
        listed = ", ".join(f"job {j['id']} ({j['stage']}, {j['state']})" for j in unfinished)
        raise RuntimeError(
            f"{export.name} was pulled before the review was finished ({listed or 'no jobs'}): "
            f"mark every job completed in CVAT, then `saha cvat pull {dataset}` again"
        )
    return record


# --- scoring -------------------------------------------------------------------------------


@dataclass(frozen=True)
class PeopleScore:
    labeled: int  # people labeled (players, goalkeepers, referees)
    kept: int  # boxes the track stage kept
    right: int
    recall: float | None
    precision: float | None


def score_people(
    frames: Sequence[LabeledFrame], kept: dict[int, list[Detection]], cfg: EvalConfig
) -> PeopleScore:
    """The track stage's people (any role) against the labeled people, matched by IoU."""
    people = set(cfg.person_labels)
    quality = person_quality(cfg)
    labeled = n_kept = right = 0
    for f in frames:
        gts = [b.box for b in f.boxes if b.label in people]
        preds = kept.get(f.frame, []) if f.frame is not None else []
        labeled += len(gts)
        n_kept += len(preds)
        right += sum(match_frame(preds, gts, quality))
    return PeopleScore(
        labeled,
        n_kept,
        right,
        right / labeled if labeled else None,
        right / n_kept if n_kept else None,
    )


@dataclass(frozen=True)
class BallScore:
    name: str
    weights: str | None  # a ball model's folder under models/, when it took part
    about: str  # what the row is, for the report
    frames: int  # labeled frames
    labeled: int  # frames with the match ball labeled
    placed: int  # frames where the method placed a ball
    right: int  # placed on the match ball
    recall: float | None
    precision: float | None
    f1: float | None
    error_px: float | None  # median distance of the right ones to the labeled centre


def match_balls(frame: LabeledFrame) -> list[Box]:
    """The match ball's box (a spare ball, `in_play` off, is not the one the game is played
    with)."""
    return [b.box for b in frame.boxes if b.label == "ball" and b.in_play is not False]


def score_ball(
    name: str,
    about: str,
    frames: Sequence[LabeledFrame],
    positions: dict[int, Position],
    cfg: EvalConfig,
    weights: str | None = None,
) -> BallScore:
    """One ball position per frame (or none) against the match ball: right when its centre is
    within the ball's match radius (detect.yaml `eval`)."""
    quality = ball_quality(cfg)
    labeled = placed = right = 0
    errors: list[float] = []
    for f in frames:
        gts = match_balls(f)
        labeled += bool(gts)
        p = positions.get(f.frame if f.frame is not None else -1)
        if p is None:
            continue
        placed += 1
        hits = [q for g in gts if (q := quality(Box(p[0], p[1], p[0], p[1]), g)) is not None]
        if hits:
            right += 1
            errors.append(-max(hits))
    recall = right / labeled if labeled else None
    precision = right / placed if placed else None
    f1 = None
    if recall is not None and precision is not None:
        f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    return BallScore(
        name,
        weights,
        about,
        len(frames),
        labeled,
        placed,
        right,
        recall,
        precision,
        f1,
        statistics.median(errors) if errors else None,
    )


def path_positions(rows: Sequence[dict[str, Any]], wanted: set[int]) -> dict[int, Position]:
    """Where a ball path (BallRow rows) places the ball, seen or filled in, on these frames."""
    return {
        r["frame"]: (float(r["img_x"]), float(r["img_y"]))
        for r in rows
        if r["frame"] in wanted and r["img_x"] is not None and not r["in_gap"]
    }


# --- the pipeline's outputs ----------------------------------------------------------------


def kept_people(
    match_id: str, wanted: set[int], only: set[tuple[int, int]] | None = None
) -> dict[int, list[Detection]]:
    """The track stage's people at frames `wanted`; with `only`, just those (frame, track)."""
    from saha_ml.track.tracking import track_dir

    out: dict[int, list[Detection]] = defaultdict(list)
    for r in pq.read_table(track_dir(match_id) / "tracks.parquet").to_pylist():
        if r["frame"] in wanted and (only is None or (r["frame"], r["track_id"]) in only):
            box = Box(r["x1"], r["y1"], r["x2"], r["y2"])
            out[r["frame"]].append(Detection(box, "person", float(r["score"])))
    return out


def on_turf(match_id: str, wanted: set[int]) -> tuple[set[tuple[int, int]], dict[str, Any]] | None:
    """The (frame, track) pairs the positions stage keeps on the turf at frames `wanted`, and its
    positions.json; None if it hasn't run."""
    from saha_ml.pitch.positions import INFO, PEOPLE, positions_dir
    from saha_ml.track.tracking import track_dir

    folder = positions_dir(match_id)
    if not (folder / PEOPLE).exists():
        return None
    t = pq.read_table(folder / PEOPLE, columns=["frame", "track_id", "kept"]).to_pydict()
    n_tracks = pq.ParquetFile(track_dir(match_id) / "tracks.parquet").metadata.num_rows
    if len(t["frame"]) != n_tracks:
        raise RuntimeError(f"{match_id}: positions are older than the tracks; rerun the stage")
    keys = {
        (f, k)
        for f, k, keep in zip(t["frame"], t["track_id"], t["kept"], strict=True)
        if keep and f in wanted
    }
    return keys, json.loads((folder / INFO).read_text())


def ball_rows_scored(
    match_id: str, frames: Sequence[LabeledFrame], cfg: EvalConfig, log: Callable[[str], None]
) -> tuple[list[BallScore], str | None]:
    """The track stage's ball, and (when it used a ball model's dots) the detector alone and the
    model alone. Returns the scores and the model the track stage used."""
    from saha_ml.ball.evaluate import path_name
    from saha_ml.track.ball_model import load_ball_dots
    from saha_ml.track.config import load_track_config
    from saha_ml.track.tracking import ball_path, track_dir

    wanted = {f.frame for f in frames if f.frame is not None}
    folder = track_dir(match_id)
    info = json.loads((folder / "track.json").read_text())
    model = (info.get("ball") or {}).get("model")
    covered = (info.get("ball") or {}).get("model_frames")
    rows = pq.read_table(folder / "ball.parquet").to_pylist()
    about = "the track stage's ball (ball.parquet), seen or filled in"
    if model and covered is not None and covered < info.get("processed_frames", 0):
        about += f"; the model's dots covered {covered} of {info['processed_frames']} frames"
    scores = [
        score_ball(
            path_name({match_id: model}),
            about,
            frames,
            path_positions(rows, wanted),
            cfg,
            weights=model,
        )
    ]
    if model is None:
        return scores, None

    from saha_ml.track.detections import load_detections

    log("  rebuilding the ball path with the detector alone")
    stage = load_track_config().ball
    alone, _, _ = ball_path(load_detections(match_id), stage, None)
    scores.append(
        score_ball(
            "path",
            "the same ball step with the detector alone, rebuilt now",
            frames,
            path_positions(alone, wanted),
            cfg,
        )
    )
    saved = load_ball_dots(match_id, model)
    if saved is not None:
        tops = {
            f: max(saved.by_frame[f], key=lambda d: d[2])[:2]
            for f in wanted
            if saved.by_frame.get(f)
        }
        done = saved.covered(sorted(wanted))
        scores.append(
            score_ball(
                model,
                f"the model's most confident dot per frame, at its threshold {saved.threshold:g}"
                + (
                    f" (its dots cover {done} of {len(wanted)} labeled frames)"
                    if done < len(wanted)
                    else ""
                ),
                frames,
                tops,
                cfg,
                weights=model,
            )
        )
    return scores, model


# --- detectors -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectorRun:
    results: list[CandidateResult]
    predictions: dict[str, list[list[Detection]]]
    trained: dict[str, str]  # candidate -> its folder under models/
    device: str
    versions: dict[str, str | None]


def score_detectors(
    names: Sequence[str],
    dataset: str,
    frames: list[LabeledFrame],
    images: list[Any],
    log: Callable[[str], None],
) -> DetectorRun:
    """Each candidate (detect.yaml) run on the labeled frames, as the bakeoff runs it. A
    fine-tuned one must never have trained on these frames."""
    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.bakeoff import _predict_all, _versions, check_unseen, evaluate
    from saha_ml.detect.config import load_detect_config
    from saha_ml.detect.train import find_trained
    from saha_ml.paths import models_dir

    cfg = load_detect_config()
    by_name = {c.name: c for c in cfg.bakeoff.candidates}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"not candidates in detect.yaml: {', '.join(missing)}")
    candidates = [by_name[n] for n in names]
    trained = {}
    for c in candidates:
        if c.trained is not None:
            trained[c.name] = find_trained(c.trained)
            check_unseen(c.name, trained[c.name], [dataset], frames)
    device = pick_device(cfg.bakeoff.device)
    results, predictions = [], {}
    for cand in candidates:
        log(f"  {cand.name}: detecting")
        preds, ms = _predict_all(cand, cfg, device, frames, images, log, trained.get(cand.name))
        roles = cand.trained is not None
        person, ball, role_scores = evaluate(frames, preds, cfg.eval, roles)
        ball_only = cand.backend == "wasb"
        results.append(
            CandidateResult(cand.name, None if ball_only else person, ball, ms, role_scores)
        )
        predictions[cand.name] = preds
    return DetectorRun(
        results,
        predictions,
        {n: str(folder.relative_to(models_dir())) for n, (folder, _) in trained.items()},
        device,
        _versions(),
    )


# --- the report ----------------------------------------------------------------------------


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def render_report(r: dict[str, Any]) -> str:
    cfg = r["eval"]
    n = r["frames"]
    lab = r["labeled"]
    prefill = r.get("prefill")
    pipeline = r["pipeline"]["detector"]
    reviewed = (
        "every CVAT job completed when pulled"
        if r.get("jobs")
        else "**CVAT job states not checked: these labels may be unreviewed**"
    )
    lines = [
        f"# Golden match evaluation: {r['match_id']}",
        "",
        f"{n} labeled frames of `{r['match_id']}` (`{r['dataset']}`): {lab['people']} people "
        f"and {lab['balls']} balls; the match ball is labeled in {lab['match_ball_frames']} "
        f"frames. Labels: `{r['export']}`, {reviewed}. "
        + (f"They were pre-filled by `{prefill}` and corrected by the captain. " if prefill else "")
        + f"Commit `{r['git_commit']}`, device `{r['device']}`, {r['created_at']}.",
        "",
        "Nothing here chooses a setting: the golden match is never tuned on (docs/evaluation.md).",
        "",
        "## Detection",
        "",
        f"The pipeline's detector is `{pipeline}` (track.yaml); the others are baselines "
        "(golden.yaml). AP is all-point average precision; recall and precision are at "
        f'confidence {cfg["operating_score"]}, and "ball recall (any)" counts every detection '
        f"above {cfg['min_score']}. People match at IoU ≥ {cfg['person_iou']}, whatever their "
        f"role; a ball when its centre is within max({cfg['ball_center_px']:g} px, "
        f"{cfg['ball_center_rel']:g} × the labeled box's size) of the labeled one. Every labeled "
        "ball counts here, a spare one too.",
        "",
        "| Detector | Person AP | Person recall | Person precision | Ball AP | Ball recall (any) "
        "| Ball recall | Ball precision | ms / frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in r["detectors"]:
        p, b = d["person"] or {}, d["ball"]
        name = d["name"] + (" (the pipeline's)" if d["name"] == pipeline else "")
        lines.append(
            f"| {name} | {_pct(p.get('ap'))} | {_pct(p.get('recall'))} | "
            f"{_pct(p.get('precision'))} | {_pct(b['ap'])} | {_pct(b['recall_any'])} | "
            f"{_pct(b['recall'])} | {_pct(b['precision'])} | {d['ms_per_frame']:.0f} |"
        )
    roles = [d for d in r["detectors"] if d["roles"]]
    if roles:
        kinds = [s["kind"] for s in roles[0]["roles"]]
        counts = ", ".join(f"{s['labeled']} {s['kind']}s" for s in roles[0]["roles"])
        lines += [
            "",
            f"Per role ({counts}); a detection counts only with the right role:",
            "",
            "| Detector | "
            + " | ".join(f"{k.capitalize()} AP | {k.capitalize()} recall" for k in kinds)
            + " |",
            "|---|" + "---:|" * (2 * len(kinds)),
        ]
        for d in roles:
            cells = " | ".join(f"{_pct(s['ap'])} | {_pct(s['recall'])}" for s in d["roles"])
            lines.append(f"| {d['name']} | {cells} |")
    pe = r["people"]
    lines += [
        "",
        "## What the track stage keeps",
        "",
        f"**People:** {pe['kept']} boxes kept at the labeled frames, any role. Recall "
        f"{_pct(pe['recall'])} ({pe['right']} of {pe['labeled']} labeled people), precision "
        f"{_pct(pe['precision'])}. People outside the boards (bench, spectators) aren't labeled, "
        "so the ones the tracker keeps count as wrong: for our stats they are.",
        "",
    ]
    turf = r.get("people_on_turf")
    if turf:
        st = r["positions"]["settings"]
        lines += [
            f"**People on the turf** (the positions stage, M3): of those, the "
            f"{turf['kept']} boxes it keeps. Recall {_pct(turf['recall'])} ({turf['right']} of "
            f"{turf['labeled']}), precision {_pct(turf['precision'])}. Its settings were chosen "
            f"on a training match (configs/positions.yaml): heads at {st['head_height_m']:g} m, "
            f"{st['head_inside_m']:g} m or more in from the near boards.",
            "",
        ]
    else:
        lines += ["**People on the turf:** the positions stage hasn't run on this match.", ""]
    lines += [
        "**The ball, per frame:** the match ball only; a ball placed on a frame where it isn't "
        "labeled, or away from it, is wrong.",
        "",
        "| Method | Recall | Precision | F1 | Error px | Placed in | What it is |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for b in r["ball"]:
        err = "–" if b["error_px"] is None else f"{b['error_px']:.1f}"
        lines.append(
            f"| {b['name']} | {_pct(b['recall'])} | {_pct(b['precision'])} | {_pct(b['f1'])} | "
            f"{err} | {b['placed']} of {b['frames']} | {b['about']} |"
        )
    one_ball = _pct(1 / lab["match_ball_frames"]) if lab["match_ball_frames"] else "–"
    lines += [
        "",
        "## Not measured yet",
        "",
        "- Identities and tracking accuracy (IDF1, HOTA): they need identity labels (M4).",
        "- People's positions in meters: no labels (the camera fit's error on the pitch "
        "keypoints is `saha pitch eval-fit`'s).",
        "- Touches, passes, shots, duels and distance: M5 and M6.",
        "",
        "## Caveats",
        "",
    ]
    if prefill:
        lines.append(
            f"- The labels started from `{prefill}`'s boxes. A box it missed that the review "
            "also missed isn't counted against it, and a wrong box the review kept counts for "
            "it, so its score (and the ball path's, which starts from its balls) may be a "
            "little high. The baselines don't get that benefit."
        )
    lines += [
        f"- With the match ball in {lab['match_ball_frames']} frames, one frame is {one_ball} "
        "points of ball recall: differences of a frame or two are noise.",
        "- The ball's match radius here (detect.yaml `eval`) is stricter than `saha ball "
        "eval`'s, so these numbers don't compare with the held-out clips'.",
        "- One frame every few seconds: a ball path's misses come in runs, so frames are not "
        "independent.",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in r["versions"].items() if v) + ".",
        "",
    ]
    return "\n".join(lines)


# --- the run -------------------------------------------------------------------------------


def run_eval(
    match_id: str,
    *,
    log: Callable[[str], None] = print,
    out_root: Path | None = None,
    record: bool = True,
    require_finished: bool = True,
) -> Path:
    """Score the pipeline on a golden match's labels; returns the report folder. `out_root`,
    `record` and `require_finished` are for tests: the command always refuses unfinished
    labels and adds its results to the accuracy history."""
    from saha_ml.detect.bakeoff import draw_overlay
    from saha_ml.detect.config import load_detect_config
    from saha_ml.ingest.sampler import load_golden_config
    from saha_ml.track.config import load_track_config

    golden = load_golden_config()
    if match_id not in golden.matches:
        raise RuntimeError(f"{match_id} is not a golden match (configs/golden.yaml)")
    if golden.eval is None or match_id not in golden.eval.boxes:
        raise RuntimeError(f"configs/golden.yaml names no labeled boxes for {match_id}")
    name = golden.eval.boxes[match_id]
    dataset = data_dir() / "datasets" / name
    export = latest_export(dataset)
    jobs = check_finished(export) if require_finished else None
    frames = load_labeled_frames(name)
    if any(f.match_id != match_id or f.frame is None for f in frames):
        raise ValueError(f"{name}: every frame must come from {match_id} and name its frame")
    prefill_path = dataset / "prefill.json"
    prefill = (
        json.loads(prefill_path.read_text())["candidate"]["name"] if prefill_path.exists() else None
    )
    cfg = load_detect_config().eval
    pipeline = load_track_config().detect.candidate
    names = list(dict.fromkeys([*golden.eval.baselines, pipeline]))
    log(f"{match_id}: {len(frames)} labeled frames ({name}, {export.name})")

    images = [cv2.imread(str(f.image)) for f in frames]
    detectors = score_detectors(names, name, frames, images, log)
    wanted = {f.frame for f in frames if f.frame is not None}
    people = score_people(frames, kept_people(match_id, wanted), cfg)
    turf = on_turf(match_id, wanted)
    people_on_turf = (
        score_people(frames, kept_people(match_id, wanted, turf[0]), cfg) if turf else None
    )
    balls, model = ball_rows_scored(match_id, frames, cfg, log)

    now = datetime.now(UTC)
    labeled = {
        "people": sum(1 for f in frames for b in f.boxes if b.label in cfg.person_labels),
        "balls": sum(1 for f in frames for b in f.boxes if b.label == "ball"),
        "match_ball_frames": sum(1 for f in frames if match_balls(f)),
    }
    result = {
        "match_id": match_id,
        "dataset": name,
        "export": export.name,
        "jobs": jobs,
        "prefill": prefill,
        "frames": len(frames),
        "labeled": labeled,
        "eval": cfg.model_dump(),
        "pipeline": {"detector": pipeline, "ball_model": model},
        "trained": detectors.trained,
        "detectors": [asdict(d) for d in detectors.results],
        "people": asdict(people),
        "people_on_turf": asdict(people_on_turf) if people_on_turf else None,
        "positions": (
            {k: turf[1].get(k) for k in ("settings", "pitch", "camera_fit", "created_at")}
            if turf
            else None
        ),
        "ball": [asdict(b) for b in balls],
        "device": detectors.device,
        "versions": detectors.versions,
        "created_at": now.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    out = (out_root or data_dir() / "reports" / "eval") / f"{match_id}_{now:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_report(result), encoding="utf-8")
    overlays = out / "overlays" / pipeline
    overlays.mkdir(parents=True)
    for frame, image, preds in zip(frames, images, detectors.predictions[pipeline], strict=True):
        cv2.imwrite(
            str(overlays / frame.image.name),
            draw_overlay(image, frame, preds, cfg),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
    for d in detectors.results:
        log(
            f"  {d.name}: person AP {_pct(d.person.ap if d.person else None)}, "
            f"ball AP {_pct(d.ball.ap)}, ball recall {_pct(d.ball.recall)}"
        )
    log(f"  people kept: recall {_pct(people.recall)}, precision {_pct(people.precision)}")
    if people_on_turf:
        log(
            f"  people on the turf: recall {_pct(people_on_turf.recall)}, "
            f"precision {_pct(people_on_turf.precision)}"
        )
    for b in balls:
        log(f"  {b.name}: recall {_pct(b.recall)}, precision {_pct(b.precision)}, F1 {_pct(b.f1)}")
    log(f"report: {out / 'report.md'}")
    if record:
        from saha_ml.progress import sync

        new = sync(log)
        log(f"accuracy history: {len(new)} new results, docs/metrics.md")
    return out
