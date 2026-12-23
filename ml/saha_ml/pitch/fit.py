"""Camera-fit stage (`saha run-match <id> --stage camera-fit`, configs/camera_fit.yaml): from the
pitch keypoints the model found (pitch/keypoints.py) to the camera of every frame, so any pixel
on the turf has a place on the pitch in meters (pitch/geometry.py).

1. A first guess per frame: a homography from its keypoints, read as a camera.
2. Mountings: the phone stays put until it is remounted. The camera's position is solved per
   window of `mounting.window_s`; a jump of more than `remount_m` starts a new mounting. Each
   mounting's position and lens come from one solve over its frames with the most keypoints.
3. Each frame's own fit: pan, tilt, roll and zoom from its keypoints (a robust Gauss-Newton,
   all frames at once), wrong keypoints dropped.
4. A smoother over every video frame joins those fits (weighted by how precise each is) with the
   camera movement measured between frames (camera/), which carries the camera where too few
   keypoints show. Fits and movements that disagree with the rest count less.
5. Confidence: 1 on a frame whose camera fits its own keypoints well, falling with the time to
   the nearest such frame; frames under `confidence.flag_below` are flagged.

The phone stands behind the near boards, which hide a strip of turf along them from it: a line
that meets them seems to end where it passes behind their top edge, the same distance in all
along. Each mounting fits that strip, and the pitch dimensions nobody has measured
(`mounting.fitted_dims`); its keypoints are placed where it sees them (Pitch.seen_from).

With `dimension_check`, the mounting solve runs once more with the pitch's proportions free:
reported in camera_fit.json, never applied.

data/matches/<match_id>/camera_fit/
    cameras.parquet   one row per video frame: mounting, pan, tilt, roll (degrees), focal length
                      (pixels), its own keypoints kept, how far the camera is from them (rms px),
                      seconds carried, confidence, flagged, status (fit, weak or carried)
    camera_fit.json   the mountings (position, lens), the settings, the keypoint model, a summary
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field

from saha_ml.config import ConfigModel, load_config
from saha_ml.paths import git_commit
from saha_ml.pitch.geometry import (
    Mounting,
    Pitch,
    _distort,
    _undistort,
    angles,
    decompose_homography,
    load_pitch_geometry,
    project,
    rotation,
    to_pitch,
)
from saha_ml.quality.run import match_dir

INFO = "camera_fit.json"
TABLE = "cameras.parquet"
NEAR = "near_hidden_m"
BEHIND_PX = 500.0  # the residual of a keypoint behind the camera
EPS = 1e-5  # step of the numerical derivatives (radians, log focal length)


class KeypointChoice(ConfigModel):
    min_score: float | None = Field(default=None, gt=0, lt=1)


class MountingSettings(ConfigModel):
    frames: int = Field(ge=10)
    min_keypoints: int = Field(ge=4)
    window_s: float = Field(gt=0)
    remount_m: float = Field(gt=0)
    homography_px: float = Field(gt=0)
    near_hidden_max_m: float = Field(ge=0)
    fitted_dims: dict[str, tuple[float, float]] = Field(default_factory=dict)


class FrameSettings(ConfigModel):
    min_keypoints: int = Field(ge=2)
    loss_px: float = Field(gt=0)
    inlier_px: float = Field(gt=0)


class SmoothSettings(ConfigModel):
    motion_deg: float = Field(gt=0)
    motion_log_zoom: float = Field(gt=0)
    accel_deg: float = Field(gt=0)
    accel_log_zoom: float = Field(gt=0)
    min_sigma_px: float = Field(gt=0)
    outlier_sigma: float = Field(gt=0)
    iterations: int = Field(ge=1)


class ConfidenceSettings(ConfigModel):
    min_good_keypoints: int = Field(ge=2)
    max_rms_px: float = Field(gt=0)
    carry_scale_s: float = Field(gt=0)
    flag_below: float = Field(ge=0, le=1)


class CameraFitConfig(ConfigModel):
    keypoints: KeypointChoice
    mounting: MountingSettings
    frame: FrameSettings
    smooth: SmoothSettings
    confidence: ConfidenceSettings
    dimension_check: bool


def load_camera_fit_config() -> CameraFitConfig:
    return load_config("camera_fit", CameraFitConfig)


def camera_fit_dir(match_id: str) -> Path:
    return match_dir(match_id) / "camera_fit"


# --- the keypoints ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Observations:
    """The keypoints kept, one row each, grouped by frame."""

    frames: np.ndarray  # (F,) frames with at least one keypoint kept, ascending
    idx: np.ndarray  # (M,) each keypoint's frame, as an index into `frames`
    kp: np.ndarray  # (M,) keypoint index into `names`
    uv: np.ndarray  # (M, 2) pixels
    names: list[str]

    def xyz(self, pitch: Pitch) -> np.ndarray:
        pos = np.array([[*pitch.keypoints[n], 0.0] for n in self.names])
        return pos[self.kp]

    def take(self, keep: np.ndarray) -> Observations:
        """The keypoints where `keep` (M,) is true; frames left with none are dropped."""
        frames = np.unique(self.idx[keep])
        remap = np.full(len(self.frames), -1)
        remap[frames] = np.arange(len(frames))
        return Observations(
            self.frames[frames], remap[self.idx[keep]], self.kp[keep], self.uv[keep], self.names
        )

    def counts(self) -> np.ndarray:
        return np.bincount(self.idx, minlength=len(self.frames))


def load_observations(
    match_id: str, min_score: float | None
) -> tuple[Observations, np.ndarray, dict[str, Any]]:
    """The keypoints at or above `min_score` (default: the model's threshold), every frame the
    model ran on, and pitch_keypoints.json."""
    from saha_ml.pitch.keypoints import INFO as KP_INFO
    from saha_ml.pitch.keypoints import keypoints_dir

    folder = keypoints_dir(match_id)
    if not (folder / KP_INFO).exists():
        raise RuntimeError(f"{match_id}: no pitch keypoints yet; run the pitch-keypoints stage")
    info = json.loads((folder / KP_INFO).read_text())
    chunks = sorted(info["chunks"].values(), key=lambda c: c["start"])
    if not chunks:
        raise RuntimeError(f"{match_id}: the pitch-keypoints stage hasn't finished a chunk")
    t = pa.concat_tables([pq.read_table(folder / c["file"]) for c in chunks])
    frame = t["frame"].to_numpy().astype(np.int64)
    kp = t["keypoint"].to_numpy().astype(np.int64)
    uv = np.column_stack([t["x"].to_numpy(), t["y"].to_numpy()]).astype(np.float64)
    score = t["score"].to_numpy()
    threshold = float(info["model"]["threshold"]) if min_score is None else min_score
    keep = score >= threshold
    frames, idx = np.unique(frame[keep], return_inverse=True)
    obs = Observations(frames, idx, kp[keep], uv[keep], list(info["keypoints"]))
    return obs, np.unique(frame), {**info, "threshold_used": threshold}


# --- residuals and solvers -------------------------------------------------------------------


def residuals(params: np.ndarray, m: Mounting, idx: np.ndarray, xyz: np.ndarray, uv: np.ndarray):
    """(M, 2) pixels from each keypoint to where camera `params[idx]` puts its pitch spot."""
    proj, front = project(xyz[:, None, :], params[idx], m)
    r = proj[:, 0, :] - uv
    r[~front[:, 0]] = BEHIND_PX
    return r


def _cauchy(r2: np.ndarray, s: float) -> np.ndarray:
    return s * s * np.log1p(r2 / (s * s))


def fit_frames(
    params: np.ndarray,
    m: Mounting,
    idx: np.ndarray,
    xyz: np.ndarray,
    uv: np.ndarray,
    loss_px: float,
    use: np.ndarray | None = None,
    iterations: int = 25,
) -> np.ndarray:
    """Each frame's (pan, tilt, roll, log f) from its keypoints, all frames at once: a
    Levenberg-Marquardt per frame with a Cauchy loss. `use` (M,) leaves keypoints out."""
    p = params.copy()
    n = len(p)
    w_use = np.ones(len(idx)) if use is None else use.astype(float)
    lam = np.full(n, 1e-3)

    def cost(q: np.ndarray) -> np.ndarray:
        r = residuals(q, m, idx, xyz, uv)
        return np.bincount(idx, w_use * _cauchy((r**2).sum(1), loss_px), minlength=n)

    for _ in range(iterations):
        r = residuals(p, m, idx, xyz, uv)
        jac = np.empty((len(idx), 2, 4))
        for k in range(4):
            q = p.copy()
            q[:, k] += EPS
            jac[:, :, k] = (residuals(q, m, idx, xyz, uv) - r) / EPS
        w = w_use / (1 + (r**2).sum(1) / loss_px**2)  # IRLS weights of the Cauchy loss
        a = np.zeros((n, 4, 4))
        g = np.zeros((n, 4))
        np.add.at(a, idx, w[:, None, None] * np.einsum("mik,mil->mkl", jac, jac))
        np.add.at(g, idx, w[:, None] * np.einsum("mik,mi->mk", jac, r))
        before = cost(p)
        damped = a + lam[:, None, None] * (
            np.eye(4) * np.diagonal(a, 0, 1, 2)[:, None, :] + 1e-9 * np.eye(4)
        )
        step = -np.linalg.solve(damped, g[..., None])[..., 0]
        trial = p + step
        after = cost(trial)
        better = after < before
        p[better] = trial[better]
        lam = np.where(better, lam * 0.3, lam * 10)
    return p


def frame_covariance(
    params: np.ndarray,
    m: Mounting,
    idx: np.ndarray,
    xyz: np.ndarray,
    uv: np.ndarray,
    use: np.ndarray,
    min_sigma_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame: the information (inverse covariance) of its 4 numbers from its kept keypoints
    (F, 4, 4; singular where they don't pin some down), how many it kept, and their rms distance
    from the camera (px)."""
    n = len(params)
    r = residuals(params, m, idx, xyz, uv)
    jac = np.empty((len(idx), 2, 4))
    for k in range(4):
        q = params.copy()
        q[:, k] += EPS
        jac[:, :, k] = (residuals(q, m, idx, xyz, uv) - r) / EPS
    u = use.astype(float)
    count = np.bincount(idx, u, minlength=n)
    sq = np.bincount(idx, u * (r**2).sum(1), minlength=n)
    rms = np.sqrt(sq / np.maximum(count, 1) / 2)  # per coordinate
    a = np.zeros((n, 4, 4))
    np.add.at(a, idx, u[:, None, None] * np.einsum("mik,mil->mkl", jac, jac))
    sigma2 = np.maximum(rms, min_sigma_px) ** 2
    return a / sigma2[:, None, None], count.astype(int), np.sqrt(sq / np.maximum(count, 1))


def solve_mounting(
    params: np.ndarray,
    start: Mounting,
    obs: Observations,
    pitch: Pitch,
    loss_px: float,
    inlier_px: float,
    near_hidden_max_m: float = 0.0,
    fitted_dims: Mapping[str, tuple[float, float]] | None = None,
    free_dims: Sequence[str] = (),
    max_evaluations: int = 1000,
) -> tuple[Mounting, np.ndarray, dict[str, float], dict[str, Any]]:
    """Position, lens, the strip the near boards hide (up to `near_hidden_max_m`; Pitch.seen_from)
    and the pitch dimensions in `fitted_dims` (within their bounds) shared by the frames of
    `obs`, and each frame's camera: one robust least-squares solve, again without the keypoints
    it put farther than `inlier_px`, starting from `start`. `free_dims` are freed too (±30%),
    only to report them."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    n_f = len(obs.frames)
    size = start.size
    # Each frame's camera first, with the mounting held: the joint solve then starts near its
    # answer (from the raw first guesses it stops early).
    params = fit_frames(params, start, obs.idx, obs.xyz(pitch.seen_from(start)), obs.uv, loss_px)

    extra: dict[str, tuple[float, float, float]] = {}  # name -> start, lower, upper
    on_near = np.isin(obs.kp, [i for i, n in enumerate(obs.names) if pitch.keypoints[n][1] == 0])
    if near_hidden_max_m > 0 and on_near.any():
        w0 = start.near_hidden_m
        if not w0:  # where the frames' rays put the near-board keypoints on the turf
            ground, hits = to_pitch(obs.uv[on_near, None], params[obs.idx[on_near]], start)
            y = ground[:, 0, 1][hits[:, 0]]
            w0 = float(np.median(y)) if len(y) else 0.0
        extra[NEAR] = (float(np.clip(w0, 0.01, near_hidden_max_m - 0.01)), 0.0, near_hidden_max_m)
    had = dict(start.dims)
    for d, (lo, hi) in (fitted_dims or {}).items():
        extra[d] = (float(np.clip(had.get(d, pitch.dims[d]), lo + 0.01, hi - 0.01)), lo, hi)
    for d in free_dims:
        extra[d] = (pitch.dims[d], 0.7 * pitch.dims[d], 1.3 * pitch.dims[d])
    names = list(extra)
    n_g = 5 + len(names)
    mine = [d for d in names if d in (fitted_dims or {})]
    checked = [d for d in names if d in free_dims]

    def unpack(x: np.ndarray) -> tuple[Mounting, dict[str, float], np.ndarray]:
        v = dict(zip(names, map(float, x[5:n_g]), strict=True))
        m = Mounting(
            (float(x[0]), float(x[1]), float(x[2])), float(x[3]), float(x[4]), size,
            v.get(NEAR, 0.0), tuple((d, v[d]) for d in mine),
        )  # fmt: skip
        return m, {d: v[d] for d in checked}, x[n_g:].reshape(n_f, 4)

    def xyz_of(m: Mounting, dims: dict[str, float]) -> np.ndarray:
        return obs.xyz((pitch.with_dims(**dims) if dims else pitch).seen_from(m))

    keep = np.ones(len(obs.idx), bool)
    x = np.concatenate([
        start.position, [start.k1, start.k2], [e[0] for e in extra.values()], params.ravel()
    ])  # fmt: skip
    lower = np.full(len(x), -np.inf)
    upper = np.full(len(x), np.inf)
    lower[2], upper[2] = 0.2, 30.0
    lower[3:5], upper[3:5] = -1.0, 1.0
    lower[5:n_g] = [e[1] for e in extra.values()]
    upper[5:n_g] = [e[2] for e in extra.values()]
    x = np.clip(x, lower + 1e-9, upper - 1e-9)
    passes: list[Any] = []
    for _ in range(2):
        rows = np.flatnonzero(keep)
        sparsity = lil_matrix((2 * len(rows), len(x)), dtype=int)
        sparsity[:, :n_g] = 1
        for j, i in enumerate(rows):
            c = n_g + 4 * obs.idx[i]
            sparsity[2 * j : 2 * j + 2, c : c + 4] = 1

        def fun(x: np.ndarray, rows: np.ndarray = rows) -> np.ndarray:
            m, dims, p = unpack(x)
            return residuals(p, m, obs.idx[rows], xyz_of(m, dims)[rows], obs.uv[rows]).ravel()

        result = least_squares(
            fun, x, jac_sparsity=sparsity, loss="cauchy", f_scale=loss_px, x_scale="jac",
            bounds=(lower, upper), method="trf", max_nfev=max_evaluations, xtol=1e-10, ftol=1e-10,
        )  # fmt: skip
        passes.append(result)
        x = result.x
        m, dims, p = unpack(x)
        r = residuals(p, m, obs.idx, xyz_of(m, dims), obs.uv)
        keep = np.hypot(r[:, 0], r[:, 1]) <= inlier_px
    m, dims, p = unpack(x)
    r = residuals(p, m, obs.idx, xyz_of(m, dims), obs.uv)
    dist = np.hypot(r[:, 0], r[:, 1])
    stats = {
        "frames": int(n_f),
        "keypoints": len(dist),
        "inliers": int(keep.sum()),
        "rms_px": round(float(np.sqrt(np.mean(dist[keep] ** 2))), 2) if keep.any() else None,
        "median_px": round(float(np.median(dist[keep])), 2) if keep.any() else None,
        "converged": all(r.status > 0 for r in passes),
        "evaluations": sum(int(r.nfev) for r in passes),
    }
    return m, p, dims, stats


# --- first guesses and mountings -------------------------------------------------------------


@dataclass(frozen=True)
class Guesses:
    ok: np.ndarray  # (F,) the frame's keypoints gave a camera
    params: np.ndarray  # (F, 4)
    position: np.ndarray  # (F, 3), nan where not ok


def first_guesses(
    obs: Observations, pitch: Pitch, size: tuple[int, int], ransac_px: float
) -> Guesses:
    """A homography per frame with 4 or more keypoints not on one line, read as a camera."""
    n = len(obs.frames)
    ok = np.zeros(n, bool)
    params = np.zeros((n, 4))
    position = np.full((n, 3), np.nan)
    xyz = obs.xyz(pitch)
    order = np.argsort(obs.idx, kind="stable")
    bounds = np.searchsorted(obs.idx[order], np.arange(n + 1))
    centre = (size[0] / 2, size[1] / 2)
    for i in range(n):
        sel = order[bounds[i] : bounds[i + 1]]
        if len(sel) < 4:
            continue
        src = xyz[sel, :2]
        if np.linalg.svd(src - src.mean(0), compute_uv=False)[1] / math.sqrt(len(sel)) < 0.5:
            continue  # all on one line: no homography
        h, mask = cv2.findHomography(src, obs.uv[sel], cv2.RANSAC, ransac_px)
        if h is None or mask.sum() < 4:
            continue
        got = decompose_homography(h, centre)
        if got is None:
            continue
        r, f, c = got
        if not (200 < f < 30000 and 0.2 < c[2] < 30):
            continue
        if np.any((xyz[sel] - c) @ r[2] <= 0):  # a keypoint behind it: the camera turned away
            continue
        ok[i] = True
        params[i] = (*angles(r), math.log(f))
        position[i] = c
    return Guesses(ok, params, position)


def _spread(frames: np.ndarray, counts: np.ndarray, candidates: np.ndarray, n: int) -> np.ndarray:
    """Up to n of the candidate indices, spread in time: the one with most keypoints per bin."""
    if len(candidates) <= n:
        return candidates
    bins = np.linspace(frames[candidates[0]], frames[candidates[-1]] + 1, n + 1)
    which = np.digitize(frames[candidates], bins) - 1
    out = []
    for b in range(n):
        inside = candidates[which == b]
        if len(inside):
            out.append(inside[np.argmax(counts[inside])])
    return np.array(out)


def _sub(obs: Observations, chosen: np.ndarray) -> tuple[Observations, np.ndarray]:
    """The keypoints of the chosen frame indices only, and their new indices."""
    mask = np.zeros(len(obs.frames), bool)
    mask[chosen] = True
    return obs.take(mask[obs.idx]), np.sort(chosen)


def find_mountings(
    obs: Observations,
    guesses: Guesses,
    pitch: Pitch,
    size: tuple[int, int],
    fps: float,
    cfg: CameraFitConfig,
    covered: tuple[int, int],
    log: Callable[[str], None],
) -> list[tuple[int, int, Mounting | None]]:
    """[first, last] video frames of each mounting, within `covered` (the frames the keypoint
    stage went over), and where its solve starts (the median of its windows): the mounting is
    solved per window, and a jump of more than `remount_m` (confirmed by the next window) starts
    a new one."""
    mc, fc = cfg.mounting, cfg.frame
    counts = obs.counts()
    usable = np.flatnonzero(guesses.ok & (counts >= mc.min_keypoints))
    if not len(usable):
        raise RuntimeError("no frame shows enough keypoints to place the camera")
    window = max(1, round(mc.window_s * fps))
    starts = np.arange(obs.frames[0] - obs.frames[0] % window, obs.frames[-1] + 1, window)
    spots: list[tuple[int, np.ndarray]] = []
    solved: list[Mounting] = []
    for s in starts:
        inside = usable[(obs.frames[usable] >= s) & (obs.frames[usable] < s + window)]
        if len(inside) < 20:
            continue
        chosen = _spread(obs.frames, counts, inside, 60)
        sub, chosen = _sub(obs, chosen)
        pos0 = np.nanmedian(guesses.position[chosen], axis=0)
        m, _, _, _ = solve_mounting(
            guesses.params[chosen], Mounting(tuple(pos0), 0.0, 0.0, size), sub, pitch,
            fc.loss_px, fc.inlier_px, mc.near_hidden_max_m, mc.fitted_dims,
        )  # fmt: skip
        spots.append((int(s), np.array(m.position)))
        solved.append(m)
    log("  camera position per window: " + ", ".join(
        f"{s / fps / 60:.0f} min ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})" for s, p in spots
    ))  # fmt: skip
    edges = [covered[0], *remounts(spots, mc.remount_m), covered[1] + 1]
    out = []
    for a, b in pairwise(edges):
        ms = [m for (s, _), m in zip(spots, solved, strict=True) if a <= s < b]
        out.append((a, b - 1, _median_mounting(ms) if ms else None))
    return out


def remounts(spots: Sequence[tuple[int, np.ndarray]], remount_m: float) -> list[int]:
    """Where the camera moved, from each window's solved position (start frame, position): a
    window more than `remount_m` from the windows before it, with the next window close to it
    and away from them too. A window that only the window before or after it disagrees with is
    a bad solve: the first window when the second disagrees, and the last one (2026-12-09 and
    2026-12-02 split off a few minutes this way)."""
    cuts: list[int] = []
    ref = [spots[0][1]] if spots else []
    for k in range(1, len(spots)):
        here = spots[k][1]
        base = np.median(ref, axis=0)
        nxt = spots[k + 1][1] if k + 1 < len(spots) else None
        if (
            nxt is not None
            and np.linalg.norm(here - base) > remount_m
            and np.linalg.norm(nxt - base) > remount_m
            and np.linalg.norm(nxt - here) <= remount_m
        ):
            if len(ref) == 1:  # the run before is one window that nothing confirmed
                ref = [here]
                continue
            cuts.append(spots[k][0])
            ref = [here]
        else:
            ref.append(here)
    return cuts


def _median_mounting(ms: list[Mounting]) -> Mounting:
    dims = {d: float(np.median([dict(m.dims)[d] for m in ms])) for d, _ in ms[0].dims}
    return Mounting(
        tuple(np.median([m.position for m in ms], axis=0).tolist()),  # type: ignore[arg-type]
        float(np.median([m.k1 for m in ms])), float(np.median([m.k2 for m in ms])), ms[0].size,
        float(np.median([m.near_hidden_m for m in ms])), tuple(dims.items()),
    )  # fmt: skip


# --- the smoother ----------------------------------------------------------------------------


def motion_steps(traj: np.ndarray, steps: np.ndarray, m: Mounting) -> tuple[np.ndarray, np.ndarray]:
    """How (pan, tilt, roll, log f) change from each frame to the next to match the measured
    picture movement `steps` (T-1, 2, 3; frame t-1's pixels to frame t's) around `traj` (T, 4):
    (T-1, 4), and how far a turning, zooming camera is from that movement (rms px)."""
    w, h = m.size
    gx, gy = np.meshgrid([0.2 * w, 0.5 * w, 0.8 * w], [0.2 * h, 0.5 * h, 0.8 * h])
    grid = np.stack([gx.ravel(), gy.ravel()], 1)  # (9, 2)
    before = traj[:-1]
    f0 = np.exp(before[:, 3])[:, None, None]
    xy = _undistort((grid - np.asarray(m.centre)) / f0, m.k1, m.k2)
    ray = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
    r0 = rotation(before[:, 0], before[:, 1], before[:, 2])
    world = np.einsum("tji,tnj->tni", r0, ray)  # directions: the camera turns about its centre
    target = np.einsum("tij,nj->tni", steps[:, :, :2], grid) + steps[:, None, :, 2]

    def seen(p: np.ndarray) -> np.ndarray:
        r = rotation(p[:, 0], p[:, 1], p[:, 2])
        cam = np.einsum("tij,tnj->tni", r, world)
        xy = cam[..., :2] / np.maximum(cam[..., 2:3], 1e-6)
        return np.exp(p[:, 3])[:, None, None] * _distort(xy, m.k1, m.k2) + np.asarray(m.centre)

    r = seen(before) - target
    jac = np.empty((len(before), 9, 2, 4))
    for k in range(4):
        q = before.copy()
        q[:, k] += EPS
        jac[..., k] = (seen(q) - target - r) / EPS
    jac = jac.reshape(len(before), 18, 4)
    r = r.reshape(len(before), 18)
    a = np.einsum("tmk,tml->tkl", jac, jac) + 1e-9 * np.eye(4)
    g = np.einsum("tmk,tm->tk", jac, r)
    try:
        delta = -np.linalg.solve(a, g[..., None])[..., 0]
    except np.linalg.LinAlgError:  # a frame whose camera can't explain the movement at all
        delta = np.zeros_like(g)
        for t in np.flatnonzero(np.isfinite(a).all((1, 2)) & np.isfinite(g).all(1)):
            delta[t] = -np.linalg.lstsq(a[t], g[t], rcond=None)[0]
    left = r + np.einsum("tmk,tk->tm", jac, delta)
    return delta, np.sqrt((left**2).mean(1))


def smooth(
    frames: np.ndarray,
    fits: np.ndarray,
    info: np.ndarray,
    first: int,
    last: int,
    steps: np.ndarray,
    m: Mounting,
    cfg: SmoothSettings,
) -> np.ndarray:
    """(pan, tilt, roll, log f) of every frame in [first, last]: the frames' own fits (`frames`,
    `fits`, their information `info`) joined with the measured movement `steps` (indexed by video frame) and a
    little smoothness, robustly. Linear least squares over all frames at once."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    t_n = last - first + 1
    at = frames - first
    rad = math.radians
    s_mot = np.array([rad(cfg.motion_deg)] * 3 + [cfg.motion_log_zoom])
    s_acc = np.array([rad(cfg.accel_deg)] * 3 + [cfg.accel_log_zoom])
    traj = np.column_stack([np.interp(np.arange(t_n), at, fits[:, k]) for k in range(4)])
    alpha = np.ones(len(frames))
    beta = np.ones(t_n - 1)
    eye4 = sp.identity(4, format="csr")
    d1 = sp.kron(sp.diags([-1.0, 1.0], [0, 1], shape=(t_n - 1, t_n)), eye4, format="csr")
    d2 = sp.kron(
        sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(max(t_n - 2, 0), t_n)), eye4, format="csr"
    )
    acc = d2.T @ sp.diags(np.tile(1 / s_acc**2, max(t_n - 2, 0))) @ d2
    c2 = (2 * cfg.outlier_sigma) ** 2  # 4 numbers per term: about outlier_sigma each
    move = steps[first + 1 : last + 1]
    for _ in range(cfg.iterations):
        delta, _ = motion_steps(traj, move, m) if t_n > 1 else (np.zeros((0, 4)), None)
        wm = (beta[:, None] / s_mot**2).ravel()
        mot = d1.T @ sp.diags(wm) @ d1
        w_info = alpha[:, None, None] * info
        rows = (4 * at[:, None, None] + np.arange(4)[None, :, None]).repeat(4, 2)
        cols = (4 * at[:, None, None] + np.arange(4)[None, None, :]).repeat(4, 1)
        meas = sp.coo_matrix((w_info.ravel(), (rows.ravel(), cols.ravel())), shape=(4 * t_n,) * 2)
        b = np.zeros(4 * t_n)
        np.add.at(
            b,
            (4 * at[:, None] + np.arange(4)).ravel(),
            np.einsum("fkl,fl->fk", w_info, fits).ravel(),
        )
        b += d1.T @ (wm * delta.ravel())
        a = (meas.tocsr() + mot + acc).tocsc()
        traj = spsolve(a, b).reshape(t_n, 4)
        e = fits - traj[at]
        alpha = 1 / (1 + np.einsum("fk,fkl,fl->f", e, info, e) / c2)
        q = ((traj[1:] - traj[:-1] - delta) / s_mot) ** 2
        beta = 1 / (1 + q.sum(1) / c2)
    return traj


# --- the stage -------------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraFit:
    """A match's fitted cameras: `params[f]` (pan, tilt, roll, log f) and the mounting of every
    video frame f."""

    mountings: list[Mounting]
    which: np.ndarray  # (n_frames,) mounting index, -1 outside every mounting
    params: np.ndarray  # (n_frames, 4)
    confidence: np.ndarray  # (n_frames,)
    flagged: np.ndarray  # (n_frames,)

    def to_pitch(self, frame: int, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from saha_ml.pitch.geometry import to_pitch

        return to_pitch(
            np.asarray(pixels, float), self.params[frame], self.mountings[self.which[frame]]
        )

    def to_image(self, frame: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.column_stack([np.asarray(points, float), np.zeros(len(points))])
        return project(xyz, self.params[frame], self.mountings[self.which[frame]])


def load_camera_fit(match_id: str, folder: Path | None = None) -> CameraFit | None:
    folder = folder or camera_fit_dir(match_id)
    if not (folder / INFO).exists():
        return None
    info = json.loads((folder / INFO).read_text())
    t = pq.read_table(folder / TABLE).to_pydict()
    n = info["n_frames"]
    params = np.full((n, 4), np.nan)
    which = np.full(n, -1)
    conf = np.zeros(n)
    flagged = np.ones(n, bool)
    f = np.asarray(t["frame"])
    params[f] = np.column_stack(
        [
            np.radians(t["pan_deg"]),
            np.radians(t["tilt_deg"]),
            np.radians(t["roll_deg"]),
            np.log(t["focal_px"]),
        ]
    )
    which[f] = t["mounting"]
    conf[f] = t["confidence"]
    flagged[f] = t["flagged"]
    ms = [Mounting.from_dict(x) for x in info["mountings"]]
    return CameraFit(ms, which, params, conf, flagged)


def run_camera_fit(
    match_id: str,
    *,
    config: CameraFitConfig | None = None,
    withhold: np.ndarray | None = None,
    out: Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Fit the camera of every frame the keypoints cover; writes data/matches/<id>/camera_fit/
    (or `out`). `withhold` (frame numbers) leaves those frames' keypoints out of the fit: to
    measure how well the camera is carried where none show."""
    from saha_ml.ingest.pipeline import load_ingested
    from saha_ml.track.camera import camera_motion
    from saha_ml.track.config import load_track_config
    from saha_ml.track.detections import _write_json

    started = time.time()
    cfg = config or load_camera_fit_config()
    meta = load_ingested(match_id)
    size = (meta.video.width, meta.video.height)
    fps = meta.video.fps_value
    n_frames = meta.video.n_frames
    pitch = load_pitch_geometry()
    obs_all, run_frames, kp_info = load_observations(match_id, cfg.keypoints.min_score)
    unknown = sorted(set(obs_all.names) - set(pitch.keypoints))
    if unknown:
        raise RuntimeError(f"keypoints not in configs/pitch: {', '.join(unknown)}")
    if withhold is not None:
        obs_all = obs_all.take(~np.isin(obs_all.frames[obs_all.idx], withhold))
    counts = obs_all.counts()
    obs = obs_all.take(counts[obs_all.idx] >= cfg.frame.min_keypoints)
    log(
        f"{match_id}: {len(run_frames)} frames with keypoints run, {len(obs.frames)} with "
        f"{cfg.frame.min_keypoints}+ at score {kp_info['threshold_used']:.2f}"
    )
    steps = camera_motion(match_id, load_track_config().camera, log=log).steps
    guesses = first_guesses(obs, pitch, size, cfg.mounting.homography_px)
    log(f"  a first guess for {guesses.ok.sum()} frames")
    chunks = kp_info["chunks"].values()
    covered = (min(c["start"] for c in chunks), max(c["end"] for c in chunks) - 1)
    spans = find_mountings(obs, guesses, pitch, size, fps, cfg, covered, log)
    counts = obs.counts()

    out_frames: list[np.ndarray] = []
    out_cols: dict[str, list[np.ndarray]] = {}
    mountings_info = []
    fits_rms: list[np.ndarray] = []
    for mi, (first, last, seed) in enumerate(spans):
        inside = (obs.frames >= first) & (obs.frames <= last)
        usable = np.flatnonzero(inside & guesses.ok & (counts >= cfg.mounting.min_keypoints))
        chosen = _spread(obs.frames, counts, usable, cfg.mounting.frames)
        sub, chosen = _sub(obs, chosen)
        if seed is None:  # no window solved: from the first guesses
            pos0 = np.nanmedian(guesses.position[chosen], axis=0)
            seed = Mounting(tuple(pos0.tolist()), 0.0, 0.0, size)  # type: ignore[arg-type]
        mc = cfg.mounting
        m, _, _, stats = solve_mounting(
            guesses.params[chosen], seed, sub, pitch, cfg.frame.loss_px, cfg.frame.inlier_px,
            mc.near_hidden_max_m, mc.fitted_dims,
        )  # fmt: skip
        check = None
        if cfg.dimension_check:
            free = [d for d in pitch.used_dims() if d != "width_m" and d not in mc.fitted_dims]
            _, _, dims, dstats = solve_mounting(
                guesses.params[chosen], m, sub, pitch, cfg.frame.loss_px, cfg.frame.inlier_px,
                mc.near_hidden_max_m, mc.fitted_dims, free_dims=free, max_evaluations=200,
            )  # fmt: skip  # from the solved mounting: only the dimensions move much
            check = {
                "fixed": "width_m",
                "paced": {d: pitch.dims[d] for d in free},
                "fitted": {d: round(v, 3) for d, v in dims.items()},
                "change_pct": {d: round(100 * (v / pitch.dims[d] - 1), 1) for d, v in dims.items()},
                "solve": dstats,
            }
        log(
            f"  mounting {mi}: frames {first}-{last}, camera at ({m.position[0]:.2f}, "
            f"{m.position[1]:.2f}, {m.position[2]:.2f}) m, lens k1 {m.k1:.3f} k2 {m.k2:.3f}, "
            f"near boards hide {m.near_hidden_m:.2f} m"
            + "".join(f", {d} {v:.2f}" for d, v in m.dims)
            + f"; {stats['inliers']} of {stats['keypoints']} keypoints within "
            f"{cfg.frame.inlier_px:g} px, rms {stats['rms_px']} px"
        )

        # Each frame's own fit, from its first guess (or the nearest frame's).
        mine = np.flatnonzero(inside)
        seed = np.flatnonzero(inside & guesses.ok)
        if not len(seed):
            raise RuntimeError(f"mounting {mi}: no frame to start from")
        near = seed[np.clip(np.searchsorted(seed, mine), 0, len(seed) - 1)]
        start = np.where(guesses.ok[mine, None], guesses.params[mine], guesses.params[near])
        part, mine = _sub(obs, mine)
        xyz = part.xyz(pitch.seen_from(m))
        p = fit_frames(start, m, part.idx, xyz, part.uv, cfg.frame.loss_px)
        r = residuals(p, m, part.idx, xyz, part.uv)
        use = np.hypot(r[:, 0], r[:, 1]) <= cfg.frame.inlier_px
        p = fit_frames(p, m, part.idx, xyz, part.uv, cfg.frame.loss_px, use=use)
        r = residuals(p, m, part.idx, xyz, part.uv)
        use = np.hypot(r[:, 0], r[:, 1]) <= cfg.frame.inlier_px
        info_f, kept, _ = frame_covariance(
            p, m, part.idx, xyz, part.uv, use, cfg.smooth.min_sigma_px
        )
        has_fit = kept >= cfg.frame.min_keypoints
        traj = smooth(
            part.frames[has_fit], p[has_fit], info_f[has_fit], first, last, steps, m, cfg.smooth
        )

        # How far the smoothed camera is from each frame's own kept keypoints.
        at = part.frames - first
        r = residuals(traj[at], m, part.idx, xyz, part.uv)
        d2 = (r**2).sum(1)
        n_kept = np.bincount(part.idx, use, minlength=len(part.frames))
        rms = np.sqrt(
            np.bincount(part.idx, use * d2, minlength=len(part.frames)) / np.maximum(n_kept, 1)
        )
        good = (n_kept >= cfg.confidence.min_good_keypoints) & (rms <= cfg.confidence.max_rms_px)
        allf = np.arange(first, last + 1)
        gf = part.frames[good]
        if len(gf):
            pos = np.searchsorted(gf, allf)  # the first good frame at or after each frame
            after = gf[np.minimum(pos, len(gf) - 1)]
            before = gf[np.maximum(pos - 1, 0)]
            carry = np.minimum(np.abs(after - allf), np.abs(allf - before)) / fps
        else:
            carry = np.full(len(allf), np.inf)
        conf = np.exp(-carry / cfg.confidence.carry_scale_s)
        own_kept = np.zeros(len(allf), int)
        own_kept[at] = n_kept
        own_rms = np.full(len(allf), np.nan)
        own_rms[at[n_kept > 0]] = rms[n_kept > 0]
        status = np.full(len(allf), "carried", dtype=object)
        status[at[n_kept >= cfg.frame.min_keypoints]] = "weak"
        status[at[good]] = "fit"
        out_frames.append(allf)
        for key, val in (
            ("mounting", np.full(len(allf), mi)),
            ("pan_deg", np.degrees(traj[:, 0])),
            ("tilt_deg", np.degrees(traj[:, 1])),
            ("roll_deg", np.degrees(traj[:, 2])),
            ("focal_px", np.exp(traj[:, 3])),
            ("keypoints", own_kept),
            ("rms_px", own_rms),
            ("carry_s", np.minimum(carry, 1e6)),
            ("confidence", conf),
            ("flagged", conf < cfg.confidence.flag_below),
            ("status", status),
        ):
            out_cols.setdefault(key, []).append(val)
        fits_rms.append(rms[good])
        mountings_info.append(
            {"index": mi, "first": int(first), "last": int(last), **m.as_dict(),
             "solve": stats, "dimension_check": check}
        )  # fmt: skip

    folder = out or camera_fit_dir(match_id)
    folder.mkdir(parents=True, exist_ok=True)
    cols = {k: np.concatenate(v) for k, v in out_cols.items()}
    types = {
        "mounting": pa.int8(),
        "keypoints": pa.int16(),
        "flagged": pa.bool_(),
        "status": pa.string(),
    }
    table = {"frame": pa.array(np.concatenate(out_frames), pa.int32())}
    for k, v in cols.items():
        table[k] = pa.array(v.tolist() if k == "status" else v, types.get(k, pa.float32()))
    tmp = folder / f"{TABLE}.tmp"
    pq.write_table(pa.table(table), tmp)
    tmp.replace(folder / TABLE)
    covered = len(cols["confidence"])
    status = cols["status"]
    rms_good = np.concatenate(fits_rms) if fits_rms else np.zeros(0)
    summary = {
        "frames": covered,
        "share_of_match": round(covered / n_frames, 4),
        "status_share": {
            s: round(float(np.mean(status == s)), 4) for s in ("fit", "weak", "carried")
        },
        "flagged_share": round(float(np.mean(cols["flagged"])), 4),
        "confidence_median": round(float(np.median(cols["confidence"])), 3),
        "rms_px_median": round(float(np.median(rms_good)), 2) if len(rms_good) else None,
        "rms_px_p90": round(float(np.percentile(rms_good, 90)), 2) if len(rms_good) else None,
    }
    info = {
        "match_id": match_id,
        "n_frames": n_frames,
        "fps": fps,
        "pitch": {"config_id": pitch.config_id, "dims": pitch.dims},
        "keypoint_model": kp_info["model"],
        "keypoint_threshold": kp_info["threshold_used"],
        "settings": cfg.model_dump(mode="json"),
        "mountings": mountings_info,
        "summary": summary,
        "minutes": round((time.time() - started) / 60, 1),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    _write_json(folder / INFO, info)
    log(
        f"  {covered} frames: {summary['status_share']['fit']:.0%} fit on their own keypoints, "
        f"{summary['flagged_share']:.1%} flagged; rms {summary['rms_px_median']} px (median) on "
        f"the frames that fit; {info['minutes']} min"
    )
    return folder
