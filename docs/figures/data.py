"""Numbers and frames for the figures, taken from the example scene. Writes plain text tables and PNG sketches."""

import json
import sys
from pathlib import Path

import numpy as np

from prompt2traffic import cameras, form, sketch
from prompt2traffic.world import OURS, footprint

scene = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
w, camera = form.build(scene), cameras.pick(scene["cameras"])[0]
road = w.road


def table(name, head, columns):
    np.savetxt(out / f"{name}.dat", np.column_stack(columns), fmt="%.4f", header=head, comments="")


# Road plan, in the world frame of the first ego pose.
s = np.arange(-6.0, 104.1, 1.0)
put = lambda left, part=s: (road.at(part, left) @ w.to_world[:3, :3].T + w.to_world[:3, 3])[:, :2]  # noqa: E731
half = {"left": road.left_m, "right": -road.right_m, "mid": 0.0, "l1": road.lane_m, "r1": -road.lane_m}
edge = np.r_[put(road.left_m), put(-road.right_m)[::-1]]
table("road-area", "x y", [edge])
table("road", " ".join(f"{k}x {k}y" for k in half), [put(v) for v in half.values()])
# Boxes at three moments, and paths.
names = {t.name: t for t in w.things}
ego_middle = w.ego.copy()
ego_middle[:, :3, 3] += w.ego[:, :3, 0] * 1.42
for tag, i in (("a", 0), ("b", 90), ("c", 180)):
    for short, pose, size in (("ego", ego_middle[i], OURS), ("taxi", names["taxi"].poses[i], names["taxi"].size)):
        ring = footprint(pose, size)
        table(f"{short}-{tag}", "x y", [np.r_[ring, ring[:1]]])
table("taxi-path", "x y", [names["taxi"].poses[:181:5, :2, 3]])
table("ego-path", "x y", [ego_middle[:181:5, :2, 3]])
# Motion.
taxi = names["taxi"]
speed = np.gradient(taxi.along, w.times)
table("motion", "t ego taxi off", [w.times[::3], w.speed[::3] * 3.6, speed[::3] * 3.6, taxi.left[::3]])
# Lens: angle from the axis against distance from the centre, in pixels of a 1280 wide picture.
angle = np.linspace(0, 60, 61)
rays = np.stack([np.sin(np.radians(angle)), np.zeros(61), np.cos(np.radians(angle))], 1)
pixels, _ = camera.project(rays)
r = pixels[:, 0] - pixels[0, 0]
focal = r[1] / np.tan(np.radians(1))
table("lens", "angle real pinhole", [angle, r, focal * np.tan(np.radians(angle))])
for i in (0, 60):
    sketch.draw(w, camera, i).save(out / f"sketch-{i:03d}.png")
# The four sketches of the results figure. The matching video stills are in stills/.
for n, (name, i) in enumerate((("taxi-in-the-rain", 100), ("taxi-in-the-rain", 185), ("red-light-at-night", 75),
                               ("red-light-at-night", 165)), 1):  # fmt: skip
    shown = json.loads((Path(sys.argv[1]).parent / f"{name}.json").read_text())
    sketch.draw(form.build(shown), camera, i).save(out / f"r{n}-s.png")
