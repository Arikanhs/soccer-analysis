"""`saha pitch eval-fit <match>`: how far the fitted cameras (camera-fit stage) put the labeled
pitch keypoints from where they are, in pixels and on the pitch in meters (docs/evaluation.md).

For every labeled frame, the camera the fit gave that frame (from the keypoint model, never from
these labels):
- reprojection error (px): each labeled keypoint's pitch spot, through the camera, against its
  label;
- position error (m): each label's pixel, through the camera onto the turf, against its pitch
  spot. This is what a player standing there would be off by.

Beside it, a floor: the camera of each frame refitted to that frame's other labels, with the
mounting kept, then the left-out label measured the same way. What remains there is the camera
model and the paced dimensions, not the keypoint model.

On a golden match (configs/golden.yaml, `eval.pitch`) the labels must be pulled with every CVAT
job completed, and the result goes to the accuracy history. On another match `--dataset` names
labeled frames to check against while developing; frames the keypoint model trained on flatter
it, so that check is a guide only.

Writes data/reports/camera_fit/<match>_<time>/: results.json, report.md and every labeled frame
with the fitted pitch lines drawn on it.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saha_ml.paths import data_dir, git_commit
from saha_ml.pitch.geometry import Mounting, Pitch, load_pitch_geometry, project, to_pitch

REPORTS = "camera_fit"  # under data/reports/


def _stats(v: np.ndarray, digits: int = 2) -> dict[str, float | int | None]:
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": None, "mean": None, "p90": None}
    return {
        "n": len(v),
        "median": round(float(np.median(v)), digits),
        "mean": round(float(np.mean(v)), digits),
        "p90": round(float(np.percentile(v, 90)), digits),
    }


def label_errors(
    labels: dict[str, Any], params: np.ndarray, m: Mounting, pitch: Pitch
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """For one frame's labels (name -> label with x, y): names, px errors, m errors."""
    names = sorted(labels)
    spots = np.array([[*pitch.keypoints[n], 0.0] for n in names])
    pix = np.array([[labels[n].x, labels[n].y] for n in names])
    proj, front = project(spots, params, m)
    px = np.where(front, np.hypot(*(proj - pix).T), np.inf)
    ground, hits = to_pitch(pix, params, m)
    meters = np.where(hits, np.hypot(*(ground - spots[:, :2]).T), np.inf)
    return names, px, meters


def floor_errors(
    labels: dict[str, Any], params: np.ndarray, m: Mounting, pitch: Pitch, loss_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each label measured with the camera refitted to the frame's other labels (mounting kept):
    px and m errors (nan where fewer than 3 others are left)."""
    from saha_ml.pitch.fit import fit_frames

    names = sorted(labels)
    n = len(names)
    px = np.full(n, np.nan)
    meters = np.full(n, np.nan)
    if n < 4:
        return px, meters
    spots = np.array([[*pitch.keypoints[k], 0.0] for k in names])
    pix = np.array([[labels[k].x, labels[k].y] for k in names])
    idx = np.concatenate([[i] * (n - 1) for i in range(n)])
    other = np.concatenate([[j for j in range(n) if j != i] for i in range(n)])
    p = fit_frames(np.tile(params, (n, 1)), m, idx, spots[other], pix[other], loss_px)
    for i in range(n):
        proj, front = project(spots[i : i + 1], p[i], m)
        px[i] = np.hypot(*(proj[0] - pix[i])) if front[0] else np.inf
        ground, hits = to_pitch(pix[i : i + 1], p[i], m)
        meters[i] = np.hypot(*(ground[0] - spots[i, :2])) if hits[0] else np.inf
    return px, meters


def draw_fit(
    image: np.ndarray,
    labels: dict[str, Any],
    params: np.ndarray,
    m: Mounting,
    pitch: Pitch,
    caption: str,
) -> np.ndarray:
    """The pitch lines where the camera puts them (yellow), labels (green) and where the camera
    puts their spots (magenta)."""
    out = image.copy()
    for line in pitch.markings():
        xyz = np.column_stack([line, np.zeros(len(line))])
        uv, front = project(xyz, params, m)
        for a, b, fa, fb in zip(uv[:-1], uv[1:], front[:-1], front[1:], strict=True):
            if fa and fb and np.all(np.abs(np.concatenate([a, b])) < 1e5):
                cv2.line(out, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                         (0, 220, 255), 2, cv2.LINE_AA)  # fmt: skip
    for name, lab in labels.items():
        spot = np.array([[*pitch.keypoints[name], 0.0]])
        uv, front = project(spot, params, m)
        c = (round(lab.x), round(lab.y))
        cv2.circle(out, c, 8, (60, 220, 60), 2, cv2.LINE_AA)
        if front[0]:
            q = tuple(np.round(uv[0]).astype(int))
            cv2.line(out, c, q, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(out, q, 3, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(out, caption, (20, 40), 0, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(out, caption, (20, 40), 0, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def _n(v: float | None, d: int = 2) -> str:
    return "–" if v is None else f"{v:.{d}f}"


def render_report(r: dict[str, Any]) -> str:
    s = r["score"]
    fl = r["floor"]
    golden = r["golden"]
    lines = [
        f"# Camera fit on {'golden match' if golden else 'match'} {r['match_id']}",
        "",
        f"The fitted cameras (`camera_fit/`, from `{r['keypoint_model']}`'s keypoints) on the "
        f"{r['frames']} labeled frames of `{r['dataset']}` ({r['export']}): "
        f"{s['m']['n']} labeled keypoints. Pitch `{r['pitch']}` (paced dimensions).",
        "",
        "| | Median | Mean | 90th percentile |",
        "|---|--:|--:|--:|",
        f"| Position error, m | {_n(s['m']['median'])} | {_n(s['m']['mean'])} | "
        f"{_n(s['m']['p90'])} |",
        f"| … near half (y < width / 2), m | {_n(s['m_near']['median'])} | "
        f"{_n(s['m_near']['mean'])} | {_n(s['m_near']['p90'])} |",
        f"| … far half, m | {_n(s['m_far']['median'])} | {_n(s['m_far']['mean'])} | "
        f"{_n(s['m_far']['p90'])} |",
        f"| Reprojection error, px | {_n(s['px']['median'], 1)} | {_n(s['px']['mean'], 1)} | "
        f"{_n(s['px']['p90'], 1)} |",
        f"| Floor: camera refitted to the frame's other labels, m | {_n(fl['m']['median'])} | "
        f"{_n(fl['m']['mean'])} | {_n(fl['m']['p90'])} |",
        f"| Floor, px | {_n(fl['px']['median'], 1)} | {_n(fl['px']['mean'], 1)} | "
        f"{_n(fl['px']['p90'], 1)} |",
        "",
        f"- Labeled frames flagged as unsure: {r['frames_flagged']} of {r['frames']}; "
        f"their keypoints' median position error {_n(s['m_flagged']['median'])} m, the others' "
        f"{_n(s['m_unflagged']['median'])} m.",
        f"- The whole match: {_pct(r['match']['status_share']['fit'])}% of frames fit on their own "
        f"keypoints, {_pct(r['match']['flagged_share'])}% flagged.",
        "",
        "## Per frame",
        "",
        "| Frame | Labeled | Median m | Max m | Median px | Confidence | Flagged |",
        "|---|--:|--:|--:|--:|--:|---|",
    ]
    for f in r["per_frame"]:
        lines.append(
            f"| {f['image']} | {f['labeled']} | {_n(f['m_median'])} | {_n(f['m_max'])} | "
            f"{_n(f['px_median'], 1)} | {f['confidence']:.2f} | {'yes' if f['flagged'] else ''} |"
        )
    lines += ["", "## The mountings", ""]
    for mt in r["mountings"]:
        pos = ", ".join(f"{v:.2f}" for v in mt["position"])
        lines.append(
            f"- Frames {mt['first']}–{mt['last']}: camera at ({pos}) m, lens k1 {mt['k1']:.3f}, "
            f"k2 {mt['k2']:.3f}; the near boards hide {mt.get('near_hidden_m', 0):.2f} m of turf"
            + "".join(f"; {d} fitted: {v:.2f} m" for d, v in mt.get("dims", {}).items())
            + f"; solve rms {mt['solve']['rms_px']} px."
        )
        if (c := mt.get("dimension_check")) is not None:
            changes = ", ".join(f"{d} {v:+.1f}%" for d, v in c["change_pct"].items())
            lines.append(f"  - Paced dimensions, checked (width fixed): {changes}.")
    lines += [
        "",
        "Every labeled frame, drawn (yellow: the pitch lines where the camera puts them; green: "
        "labels; magenta: where the camera puts their spots): `overlays/`.",
        "",
        "## How far these go",
        "",
        "- The cameras come from the keypoint model and the camera movement only; the labels are "
        "used for scoring and for the floor.",
        "- The pitch is paced, not taped: a dimension a few % off moves positions by about as "
        "much, and shows here as error.",
        "- Golden: the labels were pre-filled by hand, then reviewed by the captain."
        if golden
        else "- Not golden: the keypoint model trained on some of these frames, which flatters "
        "the fit. A guide while developing, not a test.",
        "",
        f"- {r['minutes']} min. Git commit: {r['git_commit']}.",
        "",
    ]
    return "\n".join(lines)


def run_fit_eval(
    match_id: str,
    *,
    dataset: str | None = None,
    log: Callable[[str], None] = print,
    out_root: Path | None = None,
    record: bool = True,
    require_finished: bool = True,
) -> Path:
    """Score match_id's camera fit on labeled frames: the golden match's own (`eval.pitch`), or
    `dataset`'s frames of the match. Returns the report folder."""
    import time

    from saha_ml.evaluation.golden import check_finished
    from saha_ml.ingest.sampler import load_golden_config
    from saha_ml.labeling.cvat import dataset_info
    from saha_ml.pitch.fit import INFO, camera_fit_dir, load_camera_fit, load_camera_fit_config
    from saha_ml.pitch.labels import latest_export, load_keypoint_labels

    started = time.time()
    golden_cfg = load_golden_config()
    golden = match_id in golden_cfg.matches
    if dataset is None:
        if not golden or golden_cfg.eval is None or match_id not in golden_cfg.eval.pitch:
            raise RuntimeError(f"{match_id} has no golden pitch labels: name a --dataset")
        dataset = golden_cfg.eval.pitch[match_id]
    folder = data_dir() / "datasets" / dataset
    meta = dataset_info(folder)
    if bool(meta.get("golden")) != golden:
        raise RuntimeError(f"{dataset} and {match_id}: golden labels only score golden matches")
    export = latest_export(folder)
    jobs = check_finished(export) if golden and require_finished else None
    fit = load_camera_fit(match_id)
    if fit is None:
        raise RuntimeError(f"{match_id}: no camera fit yet; run the camera-fit stage")
    fit_info = json.loads((camera_fit_dir(match_id) / INFO).read_text())
    pitch = load_pitch_geometry()
    if fit_info["pitch"]["config_id"] != pitch.config_id:
        raise RuntimeError(f"{match_id}'s camera fit used {fit_info['pitch']['config_id']}")
    labels = load_keypoint_labels(folder, list(pitch.keypoints))
    with (folder / "manifest.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["match_id"] == match_id]
    if not rows:
        raise RuntimeError(f"{dataset} has no frame of {match_id}")
    loss_px = load_camera_fit_config().frame.loss_px

    now = datetime.now(UTC)
    root = out_root or data_dir() / "reports" / REPORTS
    out = root / f"{match_id}_{now:%Y%m%dT%H%M%SZ}"
    n = 2
    while out.exists():  # two runs in the same second
        out = root / f"{match_id}_{now:%Y%m%dT%H%M%SZ}-{n}"
        n += 1
    (out / "overlays").mkdir(parents=True)
    per_frame = []
    all_px, all_m, near, flag_of, fl_px, fl_m = [], [], [], [], [], []
    for row in rows:
        image_name = Path(row["image"]).name
        frame = int(row["frame"])
        lab = labels.get(image_name, {})
        if not lab or fit.which[frame] < 0:
            continue
        m = fit.mountings[fit.which[frame]]
        params = fit.params[frame]
        seen = pitch.seen_from(m)
        names, px, meters = label_errors(lab, params, m, seen)
        fpx, fm = floor_errors(lab, params, m, seen, loss_px)
        all_px += list(px)
        all_m += list(meters)
        fl_px += list(fpx)
        fl_m += list(fm)
        near += [pitch.keypoints[n][1] < pitch.width / 2 for n in names]
        flag_of += [bool(fit.flagged[frame])] * len(names)
        per_frame.append(
            {
                "image": image_name,
                "frame": frame,
                "labeled": len(names),
                "m_median": round(float(np.median(meters)), 2),
                "m_max": round(float(np.max(meters)), 2),
                "px_median": round(float(np.median(px)), 1),
                "confidence": round(float(fit.confidence[frame]), 3),
                "flagged": bool(fit.flagged[frame]),
            }
        )
        image = cv2.imread(str(folder / row["image"]))
        caption = (
            f"{image_name}: median {np.median(meters):.2f} m, {np.median(px):.1f} px; "
            f"confidence {fit.confidence[frame]:.2f}"
        )
        cv2.imwrite(
            str(out / "overlays" / image_name),
            draw_fit(image, lab, params, m, seen, caption),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    px_a, m_a = np.array(all_px), np.array(all_m)
    near_a, flag_a = np.array(near, bool), np.array(flag_of, bool)
    result = {
        "match_id": match_id,
        "dataset": dataset,
        "golden": golden,
        "export": export.name,
        "jobs": jobs,
        "pitch": pitch.config_id,
        "keypoint_model": fit_info["keypoint_model"]["run"],
        "camera_fit": {k: fit_info[k] for k in ("created_at", "git_commit", "settings")},
        "frames": len(per_frame),
        "frames_flagged": sum(f["flagged"] for f in per_frame),
        "score": {
            "m": _stats(m_a),
            "px": _stats(px_a, 1),
            "m_near": _stats(m_a[near_a]),
            "m_far": _stats(m_a[~near_a]),
            "m_flagged": _stats(m_a[flag_a]),
            "m_unflagged": _stats(m_a[~flag_a]),
        },
        "floor": {"m": _stats(np.array(fl_m)), "px": _stats(np.array(fl_px), 1)},
        "match": fit_info["summary"],
        "mountings": fit_info["mountings"],
        "per_frame": per_frame,
        "minutes": round((time.time() - started) / 60, 1),
        "created_at": now.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (out / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_report(result), encoding="utf-8")
    s = result["score"]
    log(
        f"{match_id} ({dataset}): {s['m']['n']} keypoints in {len(per_frame)} frames: position "
        f"error median {_n(s['m']['median'])} m (p90 {_n(s['m']['p90'])}), reprojection "
        f"{_n(s['px']['median'], 1)} px; floor {_n(result['floor']['m']['median'])} m"
    )
    log(f"report: {out / 'report.md'}")
    if record:
        from saha_ml.progress import sync

        sync(log)
    return out
