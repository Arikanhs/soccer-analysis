"""Turn per-sample measures into labelled footage segments. No video here: pure logic."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from saha_ml.quality.measure import FrameMeasures
from saha_ml.quality.settings import QualityConfig
from saha_ml.schemas.internal import QualityRow
from saha_ml.schemas.match import SegmentStatus

GOOD = SegmentStatus.GOOD


@dataclass(frozen=True)
class Sample:
    frame: int
    t: float
    measures: FrameMeasures
    histogram_change: float


def relative_sharpness(samples: Sequence[Sample], config: QualityConfig) -> np.ndarray:
    """Each sample's sharpness divided by the match median over samples that show the pitch.
    Footage differs between matches and cameras, so blur is judged against the match itself."""
    sharp = np.array([s.measures.sharpness for s in samples], dtype=float)
    on_pitch = np.array(
        [s.measures.turf_fraction > config.off_pitch.max_turf_fraction for s in samples]
    )
    reference = np.median(sharp[on_pitch]) if on_pitch.any() else np.median(sharp)
    if not reference > 0:
        return np.ones_like(sharp)
    return sharp / reference


def cut_times(samples: Sequence[Sample], config: QualityConfig) -> list[float]:
    return [s.t for s in samples if s.histogram_change >= config.cut.min_histogram_change]


def classify(samples: Sequence[Sample], config: QualityConfig) -> list[SegmentStatus]:
    """One raw status per sample, before smoothing. First matching rule wins.

    M1 never says `ball_lost`: our camera keeps the pitch in view even when it has lost the
    ball, so only a ball detector (M2) can tell. Until then `good` means "the pitch is in
    view and the picture is clear", not "the ball is in view".
    """
    rel = relative_sharpness(samples, config)
    cuts = cut_times(samples, config)
    statuses: list[SegmentStatus] = []
    j = 0
    for i, s in enumerate(samples):
        m = s.measures
        while j < len(cuts) and cuts[j] < s.t - config.cut.window_s:
            j += 1
        near_cut = j < len(cuts) and abs(cuts[j] - s.t) <= config.cut.window_s
        if m.mean_value <= config.dark.max_mean_value or near_cut:
            statuses.append(SegmentStatus.REPLAY_OR_CUT)
        elif m.turf_fraction < config.off_pitch.max_turf_fraction:
            statuses.append(SegmentStatus.OFF_PITCH)
        elif rel[i] < config.blur.max_relative_sharpness:
            statuses.append(SegmentStatus.BLURRY)
        else:
            statuses.append(GOOD)
    return statuses


def majority_filter(statuses: Sequence[SegmentStatus], window: int) -> list[SegmentStatus]:
    """Most common status in a centred window (ties keep the sample's own status)."""
    if window <= 1:
        return list(statuses)
    half = window // 2
    out: list[SegmentStatus] = []
    for i, own in enumerate(statuses):
        counts = Counter(statuses[max(0, i - half) : i + half + 1])
        best = max(counts.values())
        out.append(own if counts[own] == best else counts.most_common(1)[0][0])
    return out


def _runs(statuses: Sequence[SegmentStatus]) -> list[list]:
    runs: list[list] = []  # [status, first index, last index]
    for i, status in enumerate(statuses):
        if runs and runs[-1][0] == status:
            runs[-1][2] = i
        else:
            runs.append([status, i, i])
    return runs


def merge_short(statuses: Sequence[SegmentStatus], min_len: int) -> list[SegmentStatus]:
    """Absorb runs shorter than min_len samples into the longer neighbouring run, shortest
    first, until none are left (or only one run remains)."""
    out = list(statuses)
    while True:
        runs = _runs(out)
        short = [r for r in runs if r[2] - r[1] + 1 < min_len]
        if not short or len(runs) == 1:
            return out
        target = min(short, key=lambda r: (r[2] - r[1], r[1]))
        k = runs.index(target)
        neighbours = [runs[x] for x in (k - 1, k + 1) if 0 <= x < len(runs)]
        into = max(neighbours, key=lambda r: r[2] - r[1])
        for i in range(target[1], target[2] + 1):
            out[i] = into[0]


def segments(
    samples: Sequence[Sample],
    raw: Sequence[SegmentStatus],
    smoothed: Sequence[SegmentStatus],
    duration_s: float,
) -> list[QualityRow]:
    """Contiguous segments covering [0, duration_s]. A segment starts at its first sample and
    ends where the next one starts. Confidence = share of its samples whose raw status agrees."""
    rows: list[QualityRow] = []
    runs = _runs(smoothed)
    for n, (status, first, last) in enumerate(runs):
        t_start = 0.0 if n == 0 else samples[first].t
        t_end = duration_s if n == len(runs) - 1 else samples[runs[n + 1][1]].t
        agree = sum(1 for i in range(first, last + 1) if raw[i] == status)
        rows.append(
            QualityRow(
                t_start=round(t_start, 3),
                t_end=round(t_end, 3),
                status=status,
                confidence=round(agree / (last - first + 1), 3),
            )
        )
    return rows


def coverage_summary(rows: Sequence[QualityRow]) -> dict[str, float]:
    """Seconds per status plus coverage_pct (share of time that is good)."""
    total = sum(r.t_end - r.t_start for r in rows)
    seconds = {status.value: 0.0 for status in SegmentStatus}
    for r in rows:
        seconds[r.status.value] += r.t_end - r.t_start
    summary = {f"{k}_s": round(v, 1) for k, v in seconds.items()}
    summary["coverage_pct"] = round(100 * seconds[GOOD.value] / total, 1) if total else 0.0
    return summary
