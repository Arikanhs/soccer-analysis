"""`saha pitch eval <run>/<folder>`: a pitch keypoint model on a golden match's keypoint labels
(docs/evaluation.md, "M3 pitch keypoints").

The model finds the keypoints in each labeled frame (configs/golden.yaml, `eval.pitch`), seen
whole as in its own validation, and keeps those that score at least the threshold it chose on
its validation frames: nothing is chosen on the golden frames. A keypoint is found when it lands
within `match_px` (configs/keypoints.yaml) of its label; farther, it is both wrong and missed,
and a keypoint placed where none is labeled is wrong. The camera fit needs a few right keypoints
per frame (two fix a frame once the mounting is known; a free homography needs four), so the
share of frames with at least that many found is reported too.

The golden keypoints were pre-filled by hand, not by a model, and checked by the captain: the
report says so. Labels pulled before every CVAT job was marked completed are refused, and so is a
model that trained on any frame of a golden or test match.

Positions in meters (the reprojection error) need the camera fit, which comes next.

Writes data/reports/pitch/<match>_<time>/: report.md, results.json (the accuracy history reads
it, saha_ml/progress.py) and every frame with its labels and the model's keypoints drawn on it.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.ball.metrics import Point, Scored, score
from saha_ml.paths import data_dir, git_commit
from saha_ml.pitch.train import (
    TASK,
    TRAIN_INFO,
    LabeledFrame,
    find_run_folder,
    keypoint_names,
    load_frames,
    predict,
)

REPORTS = "pitch"  # under data/reports/
ENOUGH = (2, 4)  # right keypoints a frame needs: the mounting known / a free homography
BATCH = 2  # frames per forward pass: whole frames, so small enough for a laptop GPU
Pair = tuple[Point | None, Scored | None]


@dataclass(frozen=True)
class KeypointScore:
    name: str
    labeled: int
    found: int
    wrong: int
    missed: int
    recall: float | None
    error_px_median: float | None


@dataclass(frozen=True)
class FrameScore:
    image: str
    labeled: int
    found: int
    wrong: int
    missed: int


def found_distance(pair: Pair, threshold: float, match_px: float) -> float | None:
    """How far a found keypoint is from its label; None if it isn't found."""
    label, pred = pair
    if label is None or pred is None or pred[2] < threshold:
        return None
    d = math.hypot(pred[0] - label[0], pred[1] - label[1])
    return d if d <= match_px else None


def _median(values: Sequence[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def score_keypoints(
    frames: Sequence[LabeledFrame],
    preds: Sequence[Sequence[Scored]],
    names: Sequence[str],
    threshold: float,
    match_px: float,
) -> dict[str, Any]:
    """All keypoints together, visible and occluded ones apart, per keypoint and per frame."""
    pairs: list[Pair] = []
    hidden: list[bool] = []
    for f, ps in zip(frames, preds, strict=True):
        for name, p in zip(names, ps, strict=True):
            lab = f.labels.get(name)
            pairs.append((None if lab is None else (lab.x, lab.y), p))
            hidden.append(lab is not None and lab.occluded)
    k = len(names)
    dist = [found_distance(p, threshold, match_px) for p in pairs]
    found = [d for d in dist if d is not None]
    total = score(pairs, threshold, match_px)

    def recall_of(occluded: bool) -> tuple[int, float | None]:
        mine = [p for p, h in zip(pairs, hidden, strict=True) if p[0] is not None and h == occluded]
        return len(mine), score(mine, threshold, match_px).recall

    per_kp = []
    for i, name in enumerate(names):
        s = score(pairs[i::k], threshold, match_px)
        ds = [d for d in dist[i::k] if d is not None]
        r = None if s.recall is None else round(s.recall, 4)
        per_kp.append(KeypointScore(name, s.labeled, s.found, s.wrong, s.missed, r, _median(ds)))
    per_frame = []
    for j, f in enumerate(frames):
        s = score(pairs[j * k : (j + 1) * k], threshold, match_px)
        per_frame.append(FrameScore(f.image.name, s.labeled, s.found, s.wrong, s.missed))
    n_visible, visible = recall_of(False)
    n_hidden, occluded = recall_of(True)
    return {
        **total.as_dict(),
        "error_px_median": _median(found),
        "error_px_p90": round(float(np.percentile(found, 90)), 2) if found else None,
        "visible": {"labeled": n_visible, "recall": visible and round(visible, 4)},
        "occluded": {"labeled": n_hidden, "recall": occluded and round(occluded, 4)},
        "frames_with_found": {str(n): sum(f.found >= n for f in per_frame) for n in ENOUGH},
        "frames_with_wrong": sum(f.wrong > 0 for f in per_frame),
        "per_keypoint": [asdict(s) for s in per_kp],
        "per_frame": [asdict(s) for s in per_frame],
    }


# --- the picture of each frame ---------------------------------------------------------------

GREEN, CYAN, RED = (60, 220, 60), (255, 220, 0), (40, 40, 240)  # BGR


def draw_frame(
    image: np.ndarray,
    frame: LabeledFrame,
    pred: Sequence[Scored],
    names: Sequence[str],
    threshold: float,
    match_px: float,
) -> np.ndarray:
    """Labels as green rings (filled cyan where the model found them, with a line to its point);
    the model's wrong keypoints as red crosses with their names."""
    out = image.copy()
    for name, p in zip(names, pred, strict=True):
        lab = frame.labels.get(name)
        label = None if lab is None else (lab.x, lab.y)
        d = found_distance((label, p), threshold, match_px)
        if label is not None:
            c = (round(label[0]), round(label[1]))
            cv2.circle(out, c, 9, GREEN, 2, cv2.LINE_AA)
            if d is not None:
                q = (round(p[0]), round(p[1]))
                cv2.line(out, c, q, CYAN, 2, cv2.LINE_AA)
                cv2.circle(out, q, 4, CYAN, -1, cv2.LINE_AA)
        if p[2] >= threshold and d is None:
            q = (round(p[0]), round(p[1]))
            cv2.drawMarker(out, q, RED, cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)
            cv2.putText(out, name, (q[0] + 10, q[1] - 10), 0, 0.6, RED, 2, cv2.LINE_AA)
    legend = "green: label   cyan: found   red: wrong (the model's place for that keypoint)"
    cv2.putText(out, legend, (20, 40), 0, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(out, legend, (20, 40), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --- the model -------------------------------------------------------------------------------


def load_model(folder: Path, device: str) -> tuple[Any, dict[str, Any]]:
    """A trained keypoint model and its train.json; refuses one trained on other keypoints or on
    a golden or test match."""
    import torch

    from saha_ml.ingest.sampler import untrainable_matches
    from saha_ml.pitch.config import KeypointRun
    from saha_ml.pitch.model import build_network

    path = folder / TRAIN_INFO
    if not path.exists():
        raise FileNotFoundError(f"{folder}: no {TRAIN_INFO}; is the training finished?")
    info = json.loads(path.read_text())
    if info.get("task") != TASK:
        raise RuntimeError(f"{folder} is not a pitch keypoint model")
    names = keypoint_names()
    if info["keypoints"] != names:
        raise RuntimeError(f"{folder} was trained on other keypoints than configs/pitch")
    forbidden = set(untrainable_matches())
    seen = info["train_frames"] + info["valid_frames"]
    if bad := [f for f in seen if Path(f).name.split("_f")[0] in forbidden]:
        raise RuntimeError(f"{folder} trained on golden or test frames, e.g. {bad[0]}")
    if info.get("threshold") is None:
        raise RuntimeError(f"{folder} chose no threshold (no validation frames)")
    run = KeypointRun.model_validate(info["run"])
    model = build_network(run.backbone, len(names), run.channels)
    state = torch.load(folder / info["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    return model.to(device), info


# --- the report ------------------------------------------------------------------------------


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def _px(v: float | None) -> str:
    return "–" if v is None else f"{v:.1f}"


def render_report(r: dict[str, Any]) -> str:
    s = r["score"]
    n = r["frames"]
    fw = s["frames_with_found"]
    lines = [
        f"# Pitch keypoints on golden match {r['match_id']}",
        "",
        f"Model `{r['model']}` (best epoch {r['best_epoch']}) on the {n} labeled frames of "
        f"`{r['dataset']}` ({r['export']}). It keeps keypoints scoring at least "
        f"{r['threshold']:.2f}, the threshold it chose on its own validation frames; nothing was "
        f"chosen on these. A keypoint is found within {r['match_px']:g} px (of the 1920×1080 "
        "video) of its label.",
        "",
        "| | |",
        "|---|--:|",
        f"| Keypoints labeled | {s['labeled']} ({r['score']['occluded']['labeled']} occluded) |",
        f"| Found | {s['found']} |",
        f"| Wrong (placed where none is labeled, or too far) | {s['wrong']} |",
        f"| Missed | {s['missed']} |",
        f"| Recall % | {_pct(s['recall'])} |",
        f"| Precision % | {_pct(s['precision'])} |",
        f"| F1 % | {_pct(s['f1'])} |",
        f"| Recall of visible points % | {_pct(s['visible']['recall'])} |",
        f"| Recall of occluded points % | {_pct(s['occluded']['recall'])} |",
        f"| Mean error of found points, px | {_px(s['error_px'])} |",
        f"| Median error, px | {_px(s['error_px_median'])} |",
        f"| 90th percentile error, px | {_px(s['error_px_p90'])} |",
        *(f"| Frames with {k}+ found | {v} of {n} |" for k, v in fw.items()),
        f"| Frames with a wrong keypoint | {s['frames_with_wrong']} of {n} |",
        "",
        "## Per keypoint",
        "",
        "| Keypoint | Labeled | Found | Wrong | Recall % | Median error px |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for k in s["per_keypoint"]:
        lines.append(
            f"| {k['name']} | {k['labeled']} | {k['found']} | {k['wrong']} | "
            f"{_pct(k['recall'])} | {_px(k['error_px_median'])} |"
        )
    worst = sorted(s["per_frame"], key=lambda f: (-(f["wrong"] + f["missed"]), f["image"]))
    worst = [f for f in worst if f["wrong"] + f["missed"]][:10]
    lines += ["", "## Frames with the most wrong or missed keypoints", ""]
    if worst:
        lines += ["| Frame | Labeled | Found | Wrong | Missed |", "|---|--:|--:|--:|--:|"]
        lines += [
            f"| {f['image']} | {f['labeled']} | {f['found']} | {f['wrong']} | {f['missed']} |"
            for f in worst
        ]
    else:
        lines.append("None.")
    lines += [
        "",
        "Every frame, drawn: `overlays/`.",
        "",
        "## How far these go",
        "",
        "- The labels were pre-filled by hand, not by a model, then reviewed by the captain"
        + (
            " (every CVAT job marked completed)."
            if r.get("jobs")
            else ". A dry run: the CVAT jobs weren't all marked completed, so this isn't recorded."
        )
        + " A point the review left slightly off stays off, so small errors here may be the "
        "label's as much as the model's.",
        "- The golden match is on the pitch without the flags. The model trained on frames of both "
        "pitches, never of this match.",
        "- Positions in meters (the reprojection error) need the camera fit: not measured yet.",
        "",
        f"- Device: {r['device']}; {r['minutes']} min. Git commit: {r['git_commit']}.",
        "",
    ]
    return "\n".join(lines)


# --- the run ---------------------------------------------------------------------------------


def run_pitch_eval(
    model_ref: str,
    *,
    match_id: str | None = None,
    device: str | None = None,
    log: Callable[[str], None] = print,
    out_root: Path | None = None,
    record: bool = True,
    require_finished: bool = True,
) -> list[Path]:
    """Score a trained keypoint model ("<run>/<folder>" under models/) on each golden match's
    keypoint labels (or `match_id`'s); returns the report folders. `out_root`, `record` and
    `require_finished` are for tests: the command always refuses unfinished labels and adds its
    results to the accuracy history."""
    import time

    from saha_ml.detect.backends import pick_device
    from saha_ml.detect.bakeoff import _versions
    from saha_ml.evaluation.golden import check_finished
    from saha_ml.ingest.sampler import load_golden_config
    from saha_ml.labeling.cvat import PITCH_KIND, dataset_info
    from saha_ml.pitch.config import KeypointRun, load_keypoints_config
    from saha_ml.pitch.labels import latest_export

    golden = load_golden_config()
    labeled = golden.eval.pitch if golden.eval else {}
    if match_id is not None:
        if match_id not in golden.matches:
            raise RuntimeError(f"{match_id} is not a golden match (configs/golden.yaml)")
        labeled = {match_id: labeled[match_id]} if match_id in labeled else {}
    if not labeled:
        raise RuntimeError("configs/golden.yaml names no pitch keypoint labels (eval.pitch)")
    folder = find_run_folder(model_ref)
    device = pick_device(device or "auto")
    model, info = load_model(folder, device)
    size = KeypointRun.model_validate(info["run"]).size
    names = info["keypoints"]
    threshold = float(info["threshold"])
    match_px = load_keypoints_config().train.match_px
    model_name = f"{folder.parent.name}/{folder.name}"
    outs = []
    for match, name in labeled.items():
        started = time.time()
        dataset = data_dir() / "datasets" / name
        meta = dataset_info(dataset)
        if meta.get("kind") != PITCH_KIND or not meta.get("golden"):
            raise RuntimeError(f"{name} is not a golden pitch-keypoints dataset")
        export = latest_export(dataset)
        jobs = check_finished(export) if require_finished else None
        frames = load_frames(dataset, names)
        if any(f.match_id != match for f in frames):
            raise ValueError(f"{name}: every frame must come from {match}")
        prefill_path = dataset / "prefill_points.json"
        prefill = json.loads(prefill_path.read_text()) if prefill_path.exists() else {}
        log(f"{match}: {len(frames)} frames ({name}, {export.name}); {model_name} on {device}")
        preds = predict(model, [f.image for f in frames], size, device, BATCH)
        result = {
            "match_id": match,
            "dataset": name,
            "export": export.name,
            "jobs": jobs,
            "prefill": prefill.get("note"),
            "model": model_name,
            "run": info["run"]["name"],
            "best_epoch": info.get("best_epoch"),
            "threshold": threshold,
            "match_px": match_px,
            "frames": len(frames),
            "score": score_keypoints(frames, preds, names, threshold, match_px),
            "device": device,
            "versions": _versions(),
            "minutes": round((time.time() - started) / 60, 1),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
        }
        stamp = datetime.fromisoformat(result["created_at"])
        out = (out_root or data_dir() / "reports" / REPORTS) / f"{match}_{stamp:%Y%m%dT%H%M%SZ}"
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        (out / "report.md").write_text(render_report(result), encoding="utf-8")
        (out / "overlays").mkdir()
        for f, p in zip(frames, preds, strict=True):
            image = cv2.imread(str(f.image))
            cv2.imwrite(
                str(out / "overlays" / f.image.name),
                draw_frame(image, f, p, names, threshold, match_px),
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
        s = result["score"]
        log(
            f"  {s['labeled']} keypoints: recall {_pct(s['recall'])}, precision "
            f"{_pct(s['precision'])}, F1 {_pct(s['f1'])}, error {_px(s['error_px'])} px (median "
            f"{_px(s['error_px_median'])}); frames with 2+ found: {s['frames_with_found']['2']} "
            f"of {len(frames)}, 4+: {s['frames_with_found']['4']}"
        )
        log(f"report: {out / 'report.md'}")
        outs.append(out)
    if record:
        from saha_ml.progress import sync

        sync(log)
    return outs
