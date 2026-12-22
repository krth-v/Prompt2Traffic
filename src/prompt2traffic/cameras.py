"""Any camera, any view. The ten car cameras Cosmos was trained on, or one you describe yourself."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRONT = "camera_front_wide_120fov"
RIG = json.loads((Path(__file__).parent / "data" / "cameras.json").read_text())
WIDTH, HEIGHT = 1280, 720  # the size NVIDIA draws sketches at


@dataclass(frozen=True)
class Camera:
    """A lens and where it sits on the car. Camera axes: x right, y down, z forward."""

    name: str
    pose: np.ndarray  # camera to rear axle
    lens: tuple  # width, height, centre x, centre y
    poly: tuple | None = None  # pixels from the centre to angle, for a wide lens
    focal: float | None = None  # pixels, for an ordinary lens
    known: bool = True  # whether Cosmos was trained on this exact camera

    @property
    def intrinsics(self):
        w, h, cx, cy = self.lens
        if self.poly is None:
            return np.array([self.focal, self.focal, cx, cy, w, h], float)
        return np.array([cx, cy, w, h, *self.poly, 1.0, 1.0, 0.0, 0.0], float)

    @property
    def kind(self):
        return "pinhole" if self.poly is None else "ftheta"

    def project(self, points, size=(WIDTH, HEIGHT)):
        """Pixels and a mask of the points in front of the lens. points: [N, 3] in camera axes."""
        p = np.asarray(points, float)
        w, h, cx, cy = self.lens
        across, depth = np.hypot(p[:, 0], p[:, 1]), p[:, 2]
        if self.poly is None:
            seen = depth > 0.05
            pixels = p[:, :2] / np.where(seen, depth, 1.0)[:, None] * self.focal
        else:
            angle = np.arctan2(across, depth)
            radius = np.linspace(0, math.hypot(max(cx, w - cx), max(cy, h - cy)) * 1.15, 4000)
            bend = np.polynomial.polynomial.polyval(radius, self.poly)
            seen = angle < bend[-1]
            pixels = p[:, :2] / np.maximum(across, 1e-9)[:, None] * np.interp(angle, bend, radius)[:, None]
        return (pixels + [cx, cy]) * [size[0] / w, size[1] / h], seen


def trained(name):
    entry = RIG[name]
    v = entry["ftheta_intrinsics"]
    if v[10] != 1 or list(v[11:]) != [1.0, 0, 0]:
        raise ValueError(f"{name} uses a lens model this program does not support yet")
    w, h = int(v[2]), int(v[3])
    return Camera(name, np.array(entry["camera_to_vehicle"], float), (w, h, v[0], v[1]), tuple(v[4:10]))


def custom(spec):
    """A camera described in plain words: where it is, where it looks and how wide it sees."""
    yaw, pitch, roll = (math.radians(float(spec.get(k, 0))) for k in ("yaw_deg", "pitch_deg", "roll_deg"))
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    # yaw turns left, pitch looks up.
    turn = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    turn = turn @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    pose = np.eye(4)
    pose[:3, :3] = turn @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    pose[:3, 3] = [float(spec.get(k, d)) for k, d in (("forward_m", 1.7), ("left_m", 0), ("up_m", 1.45))]
    fov = float(spec.get("fov_deg", 90))
    if not 10 <= fov <= 150:
        raise ValueError("fov_deg must be between 10 and 150")
    focal = WIDTH / 2 / math.tan(math.radians(fov) / 2)
    return Camera(spec["name"], pose, (WIDTH, HEIGHT, WIDTH / 2, HEIGHT / 2), focal=focal, known=False)


def pick(names):
    """Cameras from a list of trained names and custom descriptions."""
    out = [custom(n) if isinstance(n, dict) else trained(n) for n in names or [FRONT]]
    if len({c.name for c in out}) != len(out):
        raise ValueError("Every camera needs its own name")
    return out


def nearest(camera):
    """The trained camera that looks most like this one. Cosmos must be told one of the names it knows."""
    if camera.known:
        return camera.name
    ahead = camera.pose[:3, 2]
    wide = math.degrees(2 * math.atan(WIDTH / 2 / camera.focal))

    def gap(name):
        span = float(name.rsplit("_", 1)[1].removesuffix("fov"))
        turn = math.degrees(math.acos(np.clip(ahead @ np.array(RIG[name]["camera_to_vehicle"])[:3, 2], -1, 1)))
        return turn + abs(span - wide) * 0.5

    return min(RIG, key=gap)
