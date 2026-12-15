"""Scoring detections against labeled boxes: average precision, and recall and precision at
a working confidence. People match by IoU; the ball matches by centre distance, because a few
pixels of offset on a 13 px ball would sink its IoU (configs/detect.yaml, `eval`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from saha_ml.config import ConfigModel
from saha_ml.detect.base import Box, Detection, iou


class EvalConfig(ConfigModel):
    person_labels: list[str]
    person_iou: float = Field(gt=0, le=1)
    ball_center_px: float = Field(gt=0)
    ball_center_rel: float = Field(ge=0)
    min_score: float = Field(ge=0, lt=1)
    operating_score: float = Field(gt=0, lt=1)
    role_merge_iou: float = Field(gt=0, le=1)


# Match quality of a prediction against a labeled box: higher is better, None = no match.
Quality = Callable[[Box, Box], float | None]


def person_quality(cfg: EvalConfig) -> Quality:
    def quality(pred: Box, gt: Box) -> float | None:
        value = iou(pred, gt)
        return value if value >= cfg.person_iou else None

    return quality


def ball_quality(cfg: EvalConfig) -> Quality:
    def quality(pred: Box, gt: Box) -> float | None:
        radius = max(cfg.ball_center_px, cfg.ball_center_rel * max(gt.w, gt.h))
        distance = math.hypot(pred.cx - gt.cx, pred.cy - gt.cy)
        return -distance if distance <= radius else None

    return quality


@dataclass(frozen=True)
class ClassScore:
    kind: str
    labeled: int
    ap: float | None  # None when nothing is labeled
    recall_any: float | None  # recall over every detection above min_score
    recall: float | None  # at operating_score
    precision: float | None  # at operating_score; None when nothing is detected there
    detected: int  # detections at operating_score


def match_frame(preds: Sequence[Detection], gts: Sequence[Box], quality: Quality) -> list[bool]:
    """Greedy matching in one frame: each prediction, highest score first, takes the best
    still-free labeled box. Returns, for `preds` sorted by score (descending), true positives."""
    taken: set[int] = set()
    hits: list[bool] = []
    for p in sorted(preds, key=lambda d: d.score, reverse=True):
        best, best_q = None, -math.inf
        for j, g in enumerate(gts):
            if j in taken:
                continue
            q = quality(p.box, g)
            if q is not None and q > best_q:
                best, best_q = j, q
        if best is not None:
            taken.add(best)
        hits.append(best is not None)
    return hits


def average_precision(scores: Sequence[float], hits: Sequence[bool], labeled: int) -> float | None:
    """All-point interpolated AP (the area under the precision envelope)."""
    if labeled == 0:
        return None
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    tp = np.asarray(hits, dtype=float)[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1 - tp)
    recall = tp_cum / labeled
    precision = tp_cum / (tp_cum + fp_cum)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def score_kind(
    kind: str,
    frames: Sequence[tuple[Sequence[Detection], Sequence[Box]]],
    quality: Quality,
    cfg: EvalConfig,
) -> ClassScore:
    """Score one kind over frames of (detections of that kind, labeled boxes of that kind)."""
    scores: list[float] = []
    hits: list[bool] = []
    labeled = 0
    for preds, gts in frames:
        kept = [p for p in preds if p.score >= cfg.min_score]
        labeled += len(gts)
        scores += sorted((p.score for p in kept), reverse=True)
        hits += match_frame(kept, gts, quality)
    at_op = [h for s, h in zip(scores, hits, strict=True) if s >= cfg.operating_score]
    tp_op = sum(at_op)
    return ClassScore(
        kind=kind,
        labeled=labeled,
        ap=average_precision(scores, hits, labeled),
        recall_any=sum(hits) / labeled if labeled else None,
        recall=tp_op / labeled if labeled else None,
        precision=tp_op / len(at_op) if at_op else None,
        detected=len(at_op),
    )


def merge_roles(
    preds: Sequence[Detection], roles: Collection[str], iou_threshold: float
) -> list[Detection]:
    """One role per person: where boxes of different roles overlap at `iou_threshold` or more,
    only the most confident stays. Other kinds pass through."""
    kept: list[Detection] = []
    for d in sorted(preds, key=lambda d: d.score, reverse=True):
        if d.kind in roles and any(
            k.kind in roles and k.kind != d.kind and iou(k.box, d.box) >= iou_threshold
            for k in kept
        ):
            continue
        kept.append(d)
    return kept
