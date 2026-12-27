"""`saha identity bakeoff`: the embedders in configs/identity.yaml on the free check
(identity/freecheck.py), per training match and over all of them. Report in
data/reports/identity/bakeoff_<time>/ (results.json, report.md); results in the accuracy
history. Training matches only: golden is never used to choose."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from saha_ml.identity.config import IdentityConfig, load_identity_config
from saha_ml.paths import data_dir, git_commit


def match_pairs(match_id: str, cfg: IdentityConfig) -> tuple[set, float]:
    """The match's pairs of pieces seen together (freecheck.together), and its fps."""
    from saha_ml.identity.freecheck import together
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.pitch.positions import load_people
    from saha_ml.team.assign import BOXES, teams_dir
    from saha_ml.track.tracking import track_dir

    meta = load_ingested(match_id)
    people = load_people(match_id)
    teams = pq.read_table(teams_dir(match_id) / BOXES)
    tracks = pq.read_table(track_dir(match_id) / "tracks.parquet", columns=["x1", "y1", "x2", "y2"])
    kept = people["kept"].to_numpy()
    boxes = np.column_stack([tracks[c].to_numpy() for c in ("x1", "y1", "x2", "y2")]).astype(float)
    team = np.asarray(teams["team"].to_pylist(), object)
    pairs = together(
        people["frame"].to_numpy()[kept],
        people["track_id"].to_numpy()[kept],
        teams["piece"].to_numpy()[kept].astype(np.int64),
        team[kept],
        boxes[kept],
        cfg.bakeoff.min_together_s * meta.video.fps_value,
        cfg.bakeoff.max_together_iou,
    )
    return pairs, meta.video.fps_value


def run_bakeoff(
    *,
    matches: Sequence[str] | None = None,
    only: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    from saha_ml.identity.crops import load_crops, run_crops
    from saha_ml.identity.embed import embed_match
    from saha_ml.identity.freecheck import free_check, pool
    from saha_ml.ingest.sampler import golden_matches

    cfg = load_identity_config()
    matches = list(matches or cfg.bakeoff.matches)
    if set(matches) & set(golden_matches()):
        raise RuntimeError("the bakeoff chooses an embedder: never on a golden match")
    names = list(only or cfg.embedders)
    results: dict[str, dict[str, dict[str, Any]]] = {n: {} for n in names}
    counts = {}
    for m in matches:
        crops = load_crops(m)
        if crops is None:
            run_crops(m, config=cfg, log=log)
            crops = load_crops(m)
        assert crops is not None
        pairs, fps = match_pairs(m, cfg)
        key = np.column_stack([crops["track_id"].to_numpy(), crops["piece"].to_numpy()])
        frame = crops["frame"].to_numpy()
        counts[m] = {"crops": crops.num_rows, "pieces_seen_together": len(pairs)}
        log(f"{m}: {crops.num_rows} crops, {len(pairs)} pairs of pieces of one team seen together")
        for name in names:
            emb = embed_match(m, name, cfg, log=log)
            results[name][m] = free_check(key, frame, emb, pairs, fps, cfg.bakeoff)
            r = results[name][m]
            log(
                f"  {name}: AUC {r['auc']:.3f}, TPR at 1% FPR {r['tpr_at_fpr_1']:.3f}, "
                f"rank-1 {r['rank1']:.3f} ({r['rank1_pieces']} pieces)"
            )
    pooled = {n: pool(results[n]) for n in names}
    stamp = datetime.now(UTC)
    folder = data_dir() / "reports" / "identity" / f"bakeoff_{stamp:%Y%m%dT%H%M%SZ}"
    folder.mkdir(parents=True, exist_ok=True)
    clean = {
        n: {m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in per.items()}
        for n, per in results.items()
    }
    report = {
        "matches": matches,
        "counts": counts,
        "embedders": {n: cfg.embedders[n].model_dump() for n in names},
        "settings": cfg.bakeoff.model_dump(),
        "results": {n: {"all": pooled[n], "per_match": clean[n]} for n in names},
        "created_at": stamp.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    (folder / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# Appearance embedders on the free check",
        "",
        f"Training matches: {', '.join(matches)}. Same person: crops of one piece "
        f"{cfg.bakeoff.min_gap_s:g} s or more apart. Two people: pieces of one team seen "
        "together. Rank-1: a piece's first third finds its last third among the pieces of its "
        "team seen together with it.",
        "",
        "| Embedder | AUC | TPR at 1% FPR | TPR at 5% FPR | Rank-1 | Pieces |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for n in sorted(names, key=lambda n: -(pooled[n]["auc"] or 0)):
        p = pooled[n]
        lines.append(
            f"| {n} | {p['auc']:.3f} | {100 * p['tpr_at_fpr_1']:.1f}% | "
            f"{100 * p['tpr_at_fpr_5']:.1f}% | {100 * p['rank1']:.1f}% | {p['rank1_pieces']} |"
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"report: {folder / 'report.md'}")
    from saha_ml.progress import sync

    sync(log)
    return folder
