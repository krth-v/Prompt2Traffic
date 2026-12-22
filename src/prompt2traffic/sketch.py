"""Draw the lane-and-box sketch that steers Cosmos: NVIDIA's World Scenario Map, version 4.

Colours, line widths, dashes and shading follow NVIDIA's own renderer. This needs no GPU.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from PIL import Image, ImageDraw

from prompt2traffic.cameras import HEIGHT, WIDTH

FAR_M = 200.0  # nothing is drawn beyond this, and lines get thinner towards it
SMOOTH = 2  # draw larger and shrink, for clean edges
DASH_M = (3.05, 9.15)
# Box colours at the front and the back of each class, and everything else on the map.
BOX = {
    "Car": ((0, 46, 136), (126, 206, 255)),
    "Truck": ((204, 55, 0), (255, 192, 64)),
    "Pedestrian": ((148, 0, 62), (255, 124, 171)),
    "Cyclist": ((0, 80, 66), (102, 208, 198)),
    "Others": ((53, 26, 20), (166, 136, 125)),
}
LINE = {"WHITE": (255, 255, 255), "YELLOW": (255, 255, 0)}
EDGE = {"curb": (207, 255, 191), "road_boundary": (0, 159, 96), "barrier": (253, 1, 232)}
EDGE |= {"fence": (253, 1, 232), "wall": (0, 128, 159)}
LAMP = {"red": (240, 50, 50), "yellow": (255, 200, 0), "green": (130, 240, 132)}
SIGN = {"stop": (220, 20, 20), "yield": (255, 140, 0), "no_entry": (200, 0, 100), "pedestrian_crossing": (255, 220, 0)}
CROSSING, STOP, POLE, RIM = (139, 93, 255), (108, 179, 59), (183, 69, 177), (200, 200, 200)


def dense(points, step):
    """The same line with a point at least every step metres."""
    points = np.asarray(points, float)
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:], strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


class Pen:
    """Collects shapes with their distance, then paints the far ones first."""

    def __init__(self, world, camera, index, size, base):
        self.into = np.linalg.inv(world.ego[index] @ camera.pose)
        self.camera, self.size = camera, (size[0] * SMOOTH, size[1] * SMOOTH)
        self.image = Image.new("RGB", self.size) if base is None else base.convert("RGB").resize(self.size)
        self.out, self.shapes = size, []

    def see(self, points):
        local = np.asarray(points, float) @ self.into[:3, :3].T + self.into[:3, 3]
        pixels, seen = self.camera.project(local, self.size)
        return pixels, seen & (local[:, 2] > 0.05) & (local[:, 2] < FAR_M), local[:, 2]

    def line(self, points, color, width, order=1, dash=None, step=0.4):
        fine = dense(points, 0.05 if dash else step)
        pieces = [fine]
        if dash:
            on, off = (round(v / 0.05) for v in dash)
            pieces = [fine[i : i + on + 1 : 8] for i in range(0, len(fine) - 1, on + off)]
        # A line is `width` pixels wide on a 1280 pixel picture, flatter where it runs across.
        reach = np.array([1.0, self.size[1] / self.size[0]]) * width * self.size[0] / WIDTH / 2
        for piece in pieces:
            if len(piece) < 2:
                continue
            pixels, seen, depth = self.see(piece)
            for i in np.flatnonzero(seen[:-1] & seen[1:]):
                a, b = pixels[i] / self.size, pixels[i + 1] / self.size
                if max(np.abs(a - 0.5).max(), np.abs(b - 0.5).max()) > 1.5:
                    continue
                way = b - a
                length = np.hypot(*way)
                if length < 1e-9:
                    continue
                r = reach * (1 - (depth[i] + depth[i + 1]) / 2 / FAR_M)
                side = np.array([-way[1], way[0]]) / length * r
                p, q = pixels[i], pixels[i + 1]
                self.shapes.append((order, depth[i], [p + side, p - side, q - side, q + side], color, (p, q, r)))

    def area(self, points, color, order, depth=None):
        pixels, seen, far = self.see(points)
        if seen.sum() > 2:
            self.shapes.append((order, far[seen].mean() if depth is None else depth, pixels[seen], color, None))

    def box(self, pose, size, front, back, rim, rim_width):
        a, b, c = (v / 2 for v in size)
        put = lambda p: np.asarray(p, float) @ pose[:3, :3].T + pose[:3, 3]  # noqa: E731
        eye = np.linalg.inv(pose) @ np.linalg.inv(self.into)[:, 3]
        if (np.abs(eye[:3]) < [a, b, c]).all():
            return
        _, _, depth = self.see(put([[0, 0, 0]]))
        faces = [(eye[0] < -a, 0, -a), (eye[0] > a, 0, a), (eye[1] > b, 1, b), (eye[1] < -b, 1, -b), (eye[2] > c, 2, c)]
        faces.append((eye[2] < -c, 2, -c))
        for visible, axis, at in faces:
            if not visible:
                continue
            other = {0: (1, b, 2, c), 1: (0, a, 2, c), 2: (0, a, 1, b)}[axis]

            def corner(u, v, axis=axis, at=at, other=other):
                p = [0.0, 0.0, 0.0]
                p[axis], p[other[0]], p[other[2]] = at, u * other[1], v * other[3]
                return p

            strips = 1 if axis == 0 or front == back else 16
            for k in range(strips):
                u, w = -1 + 2 * k / strips, -1 + 2 * (k + 1) / strips
                share = (at > 0) if axis == 0 else (u + w) / 4 + 0.5
                color = tuple(round(y + (x - y) * share) for x, y in zip(front, back, strict=True))
                ring = dense(put([corner(u, -1), corner(w, -1), corner(w, 1), corner(u, 1), corner(u, -1)]), 0.3)
                self.area(ring, color, 2, depth[0])
            if rim:
                ring = put([corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1), corner(-1, -1)])
                before = len(self.shapes)
                self.line(ring, rim, rim_width, 2, step=0.3)
                self.shapes[before:] = [(o, depth[0] - 1e-3, *rest) for o, _, *rest in self.shapes[before:]]

    def paint(self):
        pen = ImageDraw.Draw(self.image)
        for _, _, points, color, ends in sorted(self.shapes, key=lambda s: (s[0], -s[1])):
            pen.polygon([tuple(p) for p in points], color)
            for p in ends[:2] if ends else ():
                pen.ellipse([*(p - ends[2]), *(p + ends[2])], color)
        return self.image.resize(self.out, Image.Resampling.BOX)


def draw(world, camera, index, size=(WIDTH, HEIGHT), base=None):
    """One frame. Pass base to lay the sketch over a picture and check that they line up."""
    pen = Pen(world, camera, index, size, base)
    for ring in world.crossings:
        pen.area(dense(np.r_[ring, ring[:1]], 0.4), CROSSING, 0)
    for points, kind in world.edges:
        pen.line(points, EDGE[kind], 12)
    for points, color, style in world.lines:
        along = np.gradient(points[:, :2], axis=0)
        across = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.hypot(*along.T), 1e-9)[:, None]
        for shift in (-0.1, 0.1) if style == "SOLID_GROUP" else (0.0,):
            moved = points + np.c_[across * shift, np.zeros(len(points))]
            pen.line(moved, LINE[color], 12, dash=DASH_M if "DASHED" in style else None)
    for points in world.stops:
        pen.line(points, STOP, 12)
    for points in world.poles:
        pen.line(points, POLE, 5, order=2)
    for t in world.things:
        pen.box(t.poses[index], t.size, *BOX[t.sketch], RIM, 3)
    for _, _, pose, size_m, kind in world.signs:
        color = SIGN.get(kind, (8, 2, 255))
        pen.box(pose, size_m, color, color, None, 0)
    for _, states, pose, size_m in world.lights:
        color = LAMP.get(states[index].split("_")[0], (150, 150, 150))
        pen.box(pose, size_m, color, color, RIM, 2)
    return pen.paint()


def _bytes(world, camera, size, index):
    return draw(world, camera, index, size).tobytes()


def frames(world, camera, which=None, size=(WIDTH, HEIGHT)):
    """Raw RGB bytes of every frame, or of the frames in which, drawn on several processors at once."""
    work = partial(_bytes, world, camera, size)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        yield from pool.map(work, range(world.frames) if which is None else which, chunksize=8)
