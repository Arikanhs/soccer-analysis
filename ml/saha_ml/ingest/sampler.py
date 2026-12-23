"""`saha sample-frames`: pick varied frames for labeling and save them at full resolution.

data/datasets/<YYYY-MM-DD>_<name>/
    images/<match_id>_f<frame>.jpg
    manifest.csv   one row per image: where it comes from, its YouTube moment, its measures
    dataset.json   settings, matches, counts, git commit

With --golden, the golden matches are sampled on an even grid instead (one frame every
`label_every_s` in configs/golden.yaml, among the statuses in sampler.yaml): an evaluation set
should be a plain sample of the match, not tilted towards unusual frames.

With --holdout N, N more frames are picked in the same run and set aside at random, spread over
the matches, in data/datasets/<YYYY-MM-DD>_<name>-holdout/: labeled from scratch and never
trained on, they are the fair test of models trained on the rest (ADR 0007).

A new batch never picks a frame within min_gap_s of one already in a dataset, so nothing is
labeled twice and held-out frames have no near-copy in training.

Frames come from the coverage pass's samples (quality_samples.parquet), so a match must be
ingested and have run `saha run-match <id> --stage quality` first.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import Field, field_validator, model_validator

from saha_ml.config import ConfigModel, load_config
from saha_ml.ingest.pipeline import load_ingested, video_dir
from saha_ml.labeling.cvat import PITCH_KIND
from saha_ml.paths import data_dir, git_commit
from saha_ml.quality.run import load_samples, match_dir
from saha_ml.schemas.match import SegmentStatus

SCALARS = ("turf_fraction", "relative_sharpness", "player_blobs", "mean_value")


class SamplerConfig(ConfigModel):
    candidate_every_s: float = Field(gt=0)
    min_gap_s: float = Field(ge=0)
    seed: int
    status_share: dict[SegmentStatus, float]
    layout_size: tuple[int, int]
    layout_weight: float = Field(ge=0)
    scalar_weight: float = Field(ge=0)
    jpeg_quality: int = Field(ge=50, le=100)

    @model_validator(mode="after")
    def _shares(self) -> SamplerConfig:
        if not self.status_share or any(v <= 0 for v in self.status_share.values()):
            raise ValueError("status_share needs at least one status with a positive share")
        return self


class GoldenEval(ConfigModel):
    """`saha eval` (saha_ml/evaluation/golden.py) and `saha pitch eval` (pitch/evaluate.py)."""

    boxes: dict[str, str]  # golden match -> its dataset of labeled boxes (data/datasets/)
    baselines: list[str]  # detect.yaml candidates scored beside the pipeline's own detector
    # golden match -> its dataset of labeled pitch keypoints
    pitch: dict[str, str] = Field(default_factory=dict)

    @field_validator("boxes", "pitch", mode="before")
    @classmethod
    def _date_keys(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k.isoformat() if isinstance(k, date) else k: v for k, v in value.items()}
        return value


class GoldenConfig(ConfigModel):
    matches: list[str]
    label_every_s: float = Field(gt=0)  # M2 boxes: one frame every this many seconds
    # M3 pitch keypoints (`--pitch`): one frame every this many seconds, a multiple of
    # label_every_s so the keypoint frames are box frames too.
    pitch_label_every_s: float | None = Field(default=None, gt=0)
    # Matches that only give held-out labels: never trained on, so a held-out set can test a
    # match no model has seen. Unlike golden matches, they aren't labeled end to end.
    test_matches: list[str] = Field(default_factory=list)
    eval: GoldenEval | None = None

    @field_validator("matches", "test_matches", mode="before")
    @classmethod
    def _dates_as_ids(cls, value: Any) -> Any:
        # Match IDs look like dates, and YAML turns an unquoted 2026-10-21 into a date.
        if isinstance(value, list):
            return [v.isoformat() if isinstance(v, date) else v for v in value]
        return value


def load_sampler_config() -> SamplerConfig:
    return load_config("sampler", SamplerConfig)


def load_golden_config() -> GoldenConfig:
    return load_config("golden", GoldenConfig)


def golden_matches() -> list[str]:
    return load_golden_config().matches


def test_matches() -> list[str]:
    return load_golden_config().test_matches


def untrainable_matches() -> list[str]:
    """Matches no model may train on: the golden ones and the test ones."""
    cfg = load_golden_config()
    return [*cfg.matches, *cfg.test_matches]


def held_out_from(info: dict[str, Any]) -> str | None:
    """Why a dataset (its dataset.json) is never trained on or pre-filled, or None: it was
    held out from another dataset, or it comes from test matches."""
    if info.get("holdout_of"):
        return f"held out from {info['holdout_of']}"
    if info.get("test_matches"):
        return f"from the test match {', '.join(info['test_matches'])}"
    return None


@dataclass
class Candidate:
    match_id: str
    frame: int
    t: float
    status: str
    measures: dict[str, float]
    layout: np.ndarray = field(repr=False)


def candidates(match_id: str, cfg: SamplerConfig) -> list[Candidate]:
    """One candidate per `candidate_every_s` among samples whose status we sample from."""
    meta = load_ingested(match_id)
    if not (match_dir(match_id) / "quality_samples.parquet").exists():
        raise RuntimeError(f"{match_id}: run `saha run-match {match_id} --stage quality` first")
    fps = meta.proxy.fps_value
    step = max(1, round(cfg.candidate_every_s * fps))
    wanted = {s.value for s in cfg.status_share}
    picked: dict[int, dict[str, Any]] = {}
    seen_buckets: set[int] = set()
    for row in load_samples(match_id):
        bucket = row["frame"] // step
        if bucket in seen_buckets:
            continue
        seen_buckets.add(bucket)
        if row["status"] in wanted:
            picked[row["frame"]] = row
    layouts = _layouts(video_dir(match_id) / meta.proxy.path, sorted(picked), cfg.layout_size)
    return [
        Candidate(
            match_id=match_id,
            frame=frame,
            t=row["t"],
            status=row["status"],
            measures={k: float(row[k]) for k in SCALARS},
            layout=layouts[frame],
        )
        for frame, row in sorted(picked.items())
    ]


def _layouts(proxy: Path, frames: list[int], size: tuple[int, int]) -> dict[int, np.ndarray]:
    """Colour layout (tiny Lab image) of each wanted frame, decoding the proxy in order."""
    out: dict[int, np.ndarray] = {}
    if not frames:
        return out
    capture = cv2.VideoCapture(str(proxy))
    targets = iter(frames)
    target = next(targets)
    index = 0
    try:
        while capture.grab():
            if index == target:
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"{proxy}: cannot decode frame {index}")
                tiny = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                out[index] = cv2.cvtColor(tiny, cv2.COLOR_BGR2LAB).astype(np.float32).ravel()
                target = next(targets, None)
                if target is None:
                    break
            index += 1
    finally:
        capture.release()
    if len(out) != len(frames):
        raise RuntimeError(f"{proxy}: decoded {len(out)} of {len(frames)} wanted frames")
    return out


def features(cands: list[Candidate], cfg: SamplerConfig) -> np.ndarray:
    """Standardised features. layout_weight 1.0 = the layout block counts as much as all the
    scalar measures together."""
    scalars = np.array([[c.measures[k] for k in SCALARS] for c in cands], dtype=np.float64)
    layout = np.stack([c.layout for c in cands]).astype(np.float64)

    def z(a: np.ndarray) -> np.ndarray:
        std = a.std(axis=0)
        return (a - a.mean(axis=0)) / np.where(std > 0, std, 1.0)

    block = z(layout) * cfg.layout_weight * np.sqrt(len(SCALARS) / layout.shape[1])
    return np.hstack([z(scalars) * cfg.scalar_weight, block])


def quotas(cands: list[Candidate], count: int, cfg: SamplerConfig) -> dict[tuple[str, str], int]:
    """Picks per (match, status): equal per match, split by status_share, capped by supply."""
    matches = sorted({c.match_id for c in cands})
    supply = Counter((c.match_id, c.status) for c in cands)
    total_share = sum(cfg.status_share.values())
    out: dict[tuple[str, str], int] = {}
    for n, match in enumerate(matches):
        per_match = count // len(matches) + (1 if n < count % len(matches) else 0)
        shares = {s.value: v / total_share for s, v in cfg.status_share.items()}
        cells = {s: int(per_match * share) for s, share in shares.items()}
        main = max(shares, key=lambda s: shares[s])
        cells[main] += per_match - sum(cells.values())
        for status, want in cells.items():
            out[(match, status)] = min(want, supply[(match, status)])
    return out


def select(cands: list[Candidate], count: int, cfg: SamplerConfig) -> list[Candidate]:
    """Farthest-point sampling: each pick is the candidate least like anything picked so far,
    within the quotas and never within min_gap_s of another pick from the same match. If the
    quotas can't be filled, the rest is picked without them."""
    if count <= 0 or not cands:
        return []
    x = features(cands, cfg)
    rng = np.random.default_rng(cfg.seed)
    left = quotas(cands, count, cfg)
    cell = [(c.match_id, c.status) for c in cands]
    times = np.array([c.t for c in cands])
    match_of = np.array([c.match_id for c in cands])
    available = np.ones(len(cands), dtype=bool)
    nearest = np.full(len(cands), np.inf)
    chosen: list[int] = []
    use_quotas = True
    while len(chosen) < min(count, len(cands)):
        allowed = available.copy()
        if use_quotas:
            allowed &= np.array([left.get(k, 0) > 0 for k in cell])
        if not allowed.any():
            if use_quotas:
                use_quotas = False
                continue
            break
        if not chosen:
            pick = int(rng.choice(np.flatnonzero(allowed)))
        else:
            score = np.where(allowed, nearest, -1.0)
            pick = int(np.argmax(score))
        chosen.append(pick)
        if use_quotas:
            left[cell[pick]] -= 1
        available &= ~((match_of == match_of[pick]) & (np.abs(times - times[pick]) < cfg.min_gap_s))
        available[pick] = False
        nearest = np.minimum(nearest, np.sqrt(((x - x[pick]) ** 2).sum(axis=1)))
    return sorted((cands[i] for i in chosen), key=lambda c: (c.match_id, c.frame))


def read_frame(capture: cv2.VideoCapture, frame: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = capture.read()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame}")
    landed = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    if landed != frame:
        raise RuntimeError(f"seek to frame {frame} landed on {landed}")
    return image


_ANY_KIND = object()


def frames_in_datasets(root: Path, kind: Any = _ANY_KIND) -> dict[str, list[float]]:
    """Times (s) of the frames already in a dataset under `root`, per match. With `kind`, only
    datasets of that kind count (dataset.json "kind"; None for boxes)."""
    taken: dict[str, list[float]] = {}
    for manifest in sorted(root.glob("*/manifest.csv")):
        if kind is not _ANY_KIND:
            info = manifest.with_name("dataset.json")
            found = (
                json.loads(info.read_text(encoding="utf-8")).get("kind") if info.exists() else None
            )
            if found != kind:
                continue
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                taken.setdefault(row["match_id"], []).append(float(row["t_s"]))
    return taken


def drop_near(
    cands: list[Candidate], taken: dict[str, list[float]], gap_s: float
) -> list[Candidate]:
    """The candidates at least `gap_s` from every taken frame of their match."""
    return [c for c in cands if all(abs(c.t - t) >= gap_s for t in taken.get(c.match_id, ()))]


def split_holdout(
    picks: list[Candidate], n: int, seed: int
) -> tuple[list[Candidate], list[Candidate]]:
    """(kept, held out): `n` picks set aside at random, each match giving its share, so the
    held-out frames look like the rest of the batch."""
    if n <= 0:
        return picks, []
    if n >= len(picks):
        raise RuntimeError(f"only {len(picks)} frames picked: too few to hold out {n}")
    by_match: dict[str, list[int]] = {}
    for i, p in enumerate(picks):
        by_match.setdefault(p.match_id, []).append(i)
    exact = {m: n * len(ix) / len(picks) for m, ix in by_match.items()}
    share = {m: int(v) for m, v in exact.items()}
    for m in sorted(exact, key=lambda m: (share[m] - exact[m], m))[: n - sum(share.values())]:
        share[m] += 1  # largest remainders first
    rng = np.random.default_rng(seed)
    held: set[int] = set()
    for m, ix in sorted(by_match.items()):
        held.update(int(i) for i in rng.choice(ix, size=share[m], replace=False))
    return (
        [p for i, p in enumerate(picks) if i not in held],
        [p for i, p in enumerate(picks) if i in held],
    )


def _write_dataset(
    out: Path, picks: list[Candidate], info: dict[str, Any], cfg: SamplerConfig, log
) -> None:
    images = out / "images"
    images.mkdir(parents=True)
    rows = []
    for match in sorted({p.match_id for p in picks}):
        meta = load_ingested(match)
        capture = cv2.VideoCapture(str(video_dir(match) / meta.video.path))
        try:
            for p in (p for p in picks if p.match_id == match):
                image = read_frame(capture, p.frame)
                file = f"{match}_f{p.frame:06d}.jpg"
                cv2.imwrite(str(images / file), image, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                yt = meta.source.youtube_id
                rows.append(
                    {
                        "image": f"images/{file}",
                        "match_id": match,
                        "frame": p.frame,
                        "t_s": round(p.t, 2),
                        # video.mp4 is the YouTube video copied as-is, so video time = YouTube time
                        "youtube": f"https://youtu.be/{yt}?t={int(p.t)}" if yt else "",
                        "status": p.status,
                        **{k: round(v, 4) for k, v in p.measures.items()},
                    }
                )
        finally:
            capture.release()

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = {
        "name": out.name,
        **info,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_images": len(rows),
        "per_match": dict(Counter(r["match_id"] for r in rows)),
        "per_status": dict(Counter(r["status"] for r in rows)),
        "git_commit": git_commit(),
        "config": cfg.model_dump(mode="json"),
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {len(rows)} frames to {out} ({info['per_match']}, {info['per_status']})")


def sample_frames(
    name: str,
    *,
    count: int | None,
    holdout: int = 0,
    matches: list[str] | None = None,
    golden: bool = False,
    purpose: str = "",
    kind: str | None = None,
    config: SamplerConfig | None = None,
    log=print,
) -> Path:
    """Pick `count` frames over the given (or all ingested) matches and save the dataset, plus
    `holdout` more in a sibling <name>-holdout dataset. Golden matches take every frame on
    their grid instead, so `count` must be None. `kind` goes into dataset.json (e.g. pitch
    keypoints, which `saha cvat push` sends to their own project); None means boxes."""
    cfg = config or load_sampler_config()
    gold = set(golden_matches())
    if matches is None:
        root = data_dir() / "videos"
        matches = (
            sorted(p.name for p in root.iterdir() if (p / "video.json").exists())
            if root.exists()
            else []
        )
        matches = [m for m in matches if (m in gold) == golden and m not in test_matches()]
    if golden:
        outside = [m for m in matches if m not in gold]
        if outside:
            raise RuntimeError(f"not golden matches: {', '.join(outside)} (ml/configs/golden.yaml)")
        if holdout:
            raise ValueError("golden frames are all for evaluation: --holdout doesn't apply")
        if count is not None:
            raise ValueError(
                "golden frames follow the grid in configs/golden.yaml (label_every_s): "
                "leave out --count"
            )
        golden_cfg = load_golden_config()
        every = golden_cfg.label_every_s
        if kind == PITCH_KIND:
            if golden_cfg.pitch_label_every_s is None:
                raise RuntimeError("configs/golden.yaml has no pitch_label_every_s")
            every = golden_cfg.pitch_label_every_s
        cfg = cfg.model_copy(update={"candidate_every_s": every})
    else:
        leaked = [m for m in matches if m in gold]
        if leaked:
            raise RuntimeError(
                f"{', '.join(leaked)} is in the golden set: its frames are for evaluation only. "
                "Use --golden to make evaluation labels."
            )
        testing = [m for m in matches if m in test_matches()]
        if testing:
            raise RuntimeError(
                f"{', '.join(testing)} is a test match (configs/golden.yaml): only held-out ball "
                "clips come from it"
            )
    if not matches:
        raise RuntimeError("no matches to sample from: ingest some first")
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"bad dataset name {name!r}: letters, digits, - and _ only")
    if holdout < 0:
        raise ValueError("--holdout can't be negative")

    datasets = data_dir() / "datasets"
    out = datasets / f"{date.today().isoformat()}_{name}"
    held_out = out.with_name(f"{out.name}-holdout") if holdout else None
    for path in (out, held_out):
        if path is not None and path.exists():
            raise RuntimeError(
                f"{path} already exists; datasets are never overwritten, pick a new name"
            )

    if not golden and count is None:
        raise ValueError("--count is needed")

    # Golden frames skip only frames already labeled for the same thing, so keypoint frames
    # can be box frames too; other frames keep away from every dataset's frames.
    taken = (
        (frames_in_datasets(datasets, kind) if golden else frames_in_datasets(datasets))
        if datasets.exists()
        else {}
    )
    pool: list[Candidate] = []
    for match in matches:
        found = candidates(match, cfg)
        kept = drop_near(found, taken, cfg.min_gap_s)
        near = len(found) - len(kept)
        log(
            f"{match}: {len(kept)} candidate frames"
            + (f" ({near} skipped: too close to frames already in a dataset)" if near else "")
        )
        pool.extend(kept)
    # Golden: every frame on the grid. Otherwise varied frames, `count` + `holdout` of them.
    picks = pool if count is None else select(pool, count + holdout, cfg)
    if not picks:
        raise RuntimeError("no frames left to pick")
    picks, held = split_holdout(picks, holdout, cfg.seed)

    common = {"golden": golden, "matches": matches, **({"kind": kind} if kind else {})}
    _write_dataset(
        out,
        picks,
        {"purpose": purpose, **common, "holdout": held_out.name if held_out else None},
        cfg,
        log,
    )
    if held_out is not None:
        _write_dataset(
            held_out,
            held,
            {
                "purpose": f"held out from {out.name}: labeled from scratch, never pre-filled "
                "or trained on",
                **common,
                "holdout_of": out.name,
            },
            cfg,
            log,
        )
    return out
