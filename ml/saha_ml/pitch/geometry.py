"""The pitch in meters and the camera that films it (Phase M3).

Pitch coordinates (configs/pitch): x along the length (0 at the goal on the camera's left), y
across (0 at the near boards), z up; the turf is z = 0.

The camera stands still on its gimbal for a whole mounting (a match, or a half after a remount):
its position C and its lens (radial distortion k1, k2 on normalised image coordinates, so the
same at any digital zoom) are fixed. Each frame only turns and zooms it: pan (about the vertical),
tilt (down is positive), roll (about the optical axis) and the focal length f in pixels. The
principal point is the image centre and pixels are square.

world -> camera: R = Rz(roll) @ Rx(tilt) @ R0 @ Rz(pan), with R0 turning the world's (x right,
y forward, z up) into the camera's (x right, y down, z forward). Everything here works on arrays,
one row per frame or per point.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# Farthest off the optical axis a point counts as seen (tan of the angle: about 63 degrees). The
# distortion polynomial folds far-off points back into the picture; they never are seen.
MAX_RADIUS = 2.0

# --- the pitch -------------------------------------------------------------------------------

_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def evaluate(expr: str | float, dims: dict[str, float]) -> float:
    """A keypoint coordinate from configs/pitch: arithmetic on dimension names."""

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int | float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in dims:
            return dims[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return float(_OPS[type(n.op)](ev(n.left), ev(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return float(_OPS[type(n.op)](ev(n.operand)))
        raise ValueError(f"not allowed in a pitch position: {expr!r}")

    return ev(ast.parse(str(expr), mode="eval"))


@dataclass(frozen=True)
class Pitch:
    config_id: str
    dims: dict[str, float]
    keypoints: dict[str, tuple[float, float]]  # name -> (x, y) in meters
    exprs: dict[str, tuple[str | float, str | float]]  # name -> its (x, y) in configs/pitch

    @property
    def length(self) -> float:
        return self.dims["length_m"]

    @property
    def width(self) -> float:
        return self.dims["width_m"]

    def with_dims(self, **changes: float) -> Pitch:
        """The same pitch with some dimensions changed (keypoints follow)."""
        return _pitch(self.config_id, self.exprs, {**self.dims, **changes})

    def seen_from(self, m: Mounting) -> Pitch:
        """The keypoints where mounting `m`'s camera sees them: with the dimensions it fitted, and
        the keypoints on the near boards (y = 0), where a line meets them, moved in by the strip
        of turf the boards hide from it. The phone stands behind those boards, so a line seems to
        end where it passes behind their top edge: the same distance in all along them."""
        p = self.with_dims(**dict(m.dims)) if m.dims else self
        if not m.near_hidden_m:
            return p
        w = m.near_hidden_m
        kps = {n: (x, w if y == 0 else y) for n, (x, y) in p.keypoints.items()}
        return replace(p, keypoints=kps)

    def used_dims(self) -> list[str]:
        """The dimensions some keypoint's position depends on."""
        names = {
            n.id
            for xy in self.exprs.values()
            for e in xy
            for n in ast.walk(ast.parse(str(e), mode="eval"))
            if isinstance(n, ast.Name)
        }
        return [d for d in self.dims if d in names]

    @property
    def corner_radius(self) -> float:
        """The radius of the rounded corners (quarter circles), 0 for square ones."""
        r = self.dims.get("corner_radius_m") or 0.0
        return float(min(r, self.length / 2, self.width / 2))

    def past_boards(self, x: Any, y: Any) -> np.ndarray:
        """How far (x, y) is past the boards' foot, in meters; negative on the turf, by its
        distance from them. The corners are rounded."""
        r = self.corner_radius
        qx = np.abs(np.asarray(x, float) - self.length / 2) - (self.length / 2 - r)
        qy = np.abs(np.asarray(y, float) - self.width / 2) - (self.width / 2 - r)
        out = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        return out + np.minimum(np.maximum(qx, qy), 0) - r

    def boards(self, step_m: float = 0.25) -> np.ndarray:
        """The boards' foot, rounded corners and all, as a closed (n, 2) polyline in meters."""
        L, W, r = self.length, self.width, self.corner_radius
        n = max(2, int(math.pi / 2 * r / step_m) + 1)
        parts = []
        for cx, cy, start in ((L - r, r, -90), (L - r, W - r, 0), (r, W - r, 90), (r, r, 180)):
            a = np.radians(np.linspace(start, start + 90, n))
            parts.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
        poly = np.concatenate([*parts, parts[0][:1]])
        return _densify(poly, step_m)

    def markings(self, step_m: float = 0.25) -> list[np.ndarray]:
        """The painted lines and the boards' foot, as (n, 2) polylines in meters."""
        d, L, W = self.dims, self.length, self.width
        lines = [self.boards(step_m)]
        lines.append(np.array([[L / 2, 0], [L / 2, W]]))
        r = d["center_circle_radius_m"]
        a = np.linspace(0, 2 * math.pi, max(16, int(2 * math.pi * r / step_m)))
        lines.append(np.stack([L / 2 + r * np.cos(a), W / 2 + r * np.sin(a)], 1))
        if (o := d.get("full_width_line_offset_m")) is not None:
            lines += [np.array([[o, 0], [o, W]]), np.array([[L - o, 0], [L - o, W]])]
        depth, bw = d.get("penalty_area_depth_m"), d.get("penalty_area_width_m")
        if depth is not None and bw is not None:
            y0, y1 = W / 2 - bw / 2, W / 2 + bw / 2
            lines.append(np.array([[0, y0], [depth, y0], [depth, y1], [0, y1]]))
            lines.append(np.array([[L, y0], [L - depth, y0], [L - depth, y1], [L, y1]]))
        return [_densify(p, step_m) for p in lines]


def _densify(poly: np.ndarray, step: float) -> np.ndarray:
    out = [poly[0]]
    for a, b in pairwise(poly):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


def _pitch(
    config_id: str, exprs: dict[str, tuple[str | float, str | float]], dims: dict[str, float]
) -> Pitch:
    kps = {name: (evaluate(x, dims), evaluate(y, dims)) for name, (x, y) in exprs.items()}
    return Pitch(config_id, dims, kps, exprs)


def load_pitch_geometry() -> Pitch:
    from saha_ml.config import load_pitch

    cfg = load_pitch()
    dims = {k: float(v.value) for k, v in cfg.dimensions.present().items()}
    return _pitch(cfg.config_id, {k.name: (k.x, k.y) for k in cfg.keypoints}, dims)


# --- the camera ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mounting:
    """What stays fixed while the camera is on its gimbal."""

    position: tuple[float, float, float]  # C, meters
    k1: float
    k2: float
    size: tuple[int, int]  # video width, height
    near_hidden_m: float = (
        0.0  # the strip of turf along the near boards they hide (Pitch.seen_from)
    )
    dims: tuple[tuple[str, float], ...] = ()  # unmeasured pitch dimensions, fitted to its frames

    @property
    def centre(self) -> tuple[float, float]:
        return self.size[0] / 2, self.size[1] / 2

    def as_dict(self) -> dict[str, Any]:
        return {"position": list(self.position), "k1": self.k1, "k2": self.k2,
                "size": list(self.size), "near_hidden_m": self.near_hidden_m,
                "dims": dict(self.dims)}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Mounting:
        return cls(
            tuple(d["position"]), d["k1"], d["k2"], tuple(d["size"]),  # type: ignore[arg-type]
            d.get("near_hidden_m", 0.0), tuple(d.get("dims", {}).items()),
        )  # fmt: skip


def _rz(a: np.ndarray) -> np.ndarray:
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack(
        [np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2
    )


def _rx(a: np.ndarray) -> np.ndarray:
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack(
        [np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2
    )


def rotation(pan: np.ndarray, tilt: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """(..., 3, 3) world -> camera."""
    return _rz(roll) @ _rx(tilt) @ R0 @ _rz(pan)


def angles(r: np.ndarray) -> tuple[float, float, float]:
    """(pan, tilt, roll) of one world -> camera rotation."""
    axis = r[2]  # the optical axis in the world: (cos t sin p, cos t cos p, -sin t)
    tilt = -math.asin(float(np.clip(axis[2], -1, 1)))
    pan = math.atan2(float(axis[0]), float(axis[1]))
    rest = r @ np.linalg.inv(_rx(np.array(tilt)) @ R0 @ _rz(np.array(pan)))
    return pan, tilt, math.atan2(float(rest[1, 0]), float(rest[0, 0]))


def _distort(xy: np.ndarray, k1: float, k2: float) -> np.ndarray:
    r2 = (xy**2).sum(-1, keepdims=True)
    return xy * (1 + k1 * r2 + k2 * r2**2)


def _undistort(xy: np.ndarray, k1: float, k2: float, steps: int = 12) -> np.ndarray:
    u = xy.copy()
    for _ in range(steps):
        r2 = (u**2).sum(-1, keepdims=True)
        u = xy / (1 + k1 * r2 + k2 * r2**2)
    return u


def project(points: np.ndarray, params: np.ndarray, m: Mounting) -> tuple[np.ndarray, np.ndarray]:
    """Pitch points (..., n, 3) seen by cameras `params` (..., 4: pan, tilt, roll, log f) ->
    pixels (..., n, 2), and whether the camera can see each point (..., n): in front of it,
    within MAX_RADIUS of the axis and where the lens's distortion still moves points outwards."""
    r = rotation(params[..., 0], params[..., 1], params[..., 2])
    rel = points - np.asarray(m.position)
    cam = np.einsum("...ij,...nj->...ni", r, rel)
    z = cam[..., 2]
    front = z > 1e-3
    xy = cam[..., :2] / np.where(front, z, 1.0)[..., None]
    r2 = (xy**2).sum(-1)
    seen = front & (r2 < MAX_RADIUS**2) & (1 + 3 * m.k1 * r2 + 5 * m.k2 * r2**2 > 0.05)
    xy = np.where(seen[..., None], xy, 0.0)
    f = np.exp(np.clip(params[..., 3], 0.0, 12.0))[..., None, None]
    return f * _distort(xy, m.k1, m.k2) + np.asarray(m.centre), seen


def rays(pixels: np.ndarray, params: np.ndarray, m: Mounting) -> np.ndarray:
    """Pixels (..., n, 2) seen by cameras `params` (..., 4) -> the directions (..., n, 3) of
    their rays from the camera's position, in pitch axes (not of unit length)."""
    f = np.exp(params[..., 3])[..., None, None]
    xy = _undistort((pixels - np.asarray(m.centre)) / f, m.k1, m.k2)
    ray = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
    r = rotation(params[..., 0], params[..., 1], params[..., 2])
    return np.einsum("...ji,...nj->...ni", r, ray)  # R^T @ ray


def to_pitch(
    pixels: np.ndarray, params: np.ndarray, m: Mounting, z: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (..., n, 2) -> where their rays meet the turf (or the level `z` m above it),
    (..., n, 2) meters, and whether they do (in front of the camera, going down)."""
    world = rays(pixels, params, m)
    c = np.asarray(m.position)
    hits = world[..., 2] < -1e-6
    t = (z - c[2]) / np.where(hits, world[..., 2], -1.0)
    return c[:2] + t[..., None] * world[..., :2], hits


def decompose_homography(
    h: np.ndarray, centre: tuple[float, float]
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """A turf -> image homography as a camera with square pixels and its principal point at
    `centre`: (world -> camera rotation, focal length, position), or None if it isn't one."""
    t = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1.0]])
    g = t @ h
    a = np.array(
        [
            g[0, 0] * g[0, 1] + g[1, 0] * g[1, 1],
            g[0, 0] ** 2 + g[1, 0] ** 2 - g[0, 1] ** 2 - g[1, 1] ** 2,
        ]
    )
    b = np.array([-g[2, 0] * g[2, 1], -(g[2, 0] ** 2 - g[2, 1] ** 2)])
    w = float(a @ b / (a @ a)) if a @ a > 0 else -1.0
    if w <= 0:
        return None
    f = 1 / math.sqrt(w)
    k = np.diag([1 / f, 1 / f, 1.0]) @ g
    lam = 2 / (np.linalg.norm(k[:, 0]) + np.linalg.norm(k[:, 1]))
    r1, r2, tr = lam * k[:, 0], lam * k[:, 1], lam * k[:, 2]
    r = np.stack([r1, r2, np.cross(r1, r2)], 1)
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    c = -r.T @ tr
    if c[2] < 0:  # the other sign: the camera above the turf
        r = r @ np.diag([-1.0, -1.0, 1.0])
        c = -r.T @ -tr
    if np.linalg.det(r) < 0:
        return None
    return r, f, c
