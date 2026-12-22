"""Render the starting picture from the same 3D scene as the sketch, with Blender.

The picture has exact positions, sizes and lens, and simple but believable shapes and light.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from prompt2traffic import cameras

HERE = Path(__file__).parent


class PictureError(RuntimeError):
    pass


def outline(built, index, camera):
    """Everything Blender needs, as plain numbers in the world frame."""
    road, into = built.road, built.to_world
    s = np.arange(road.s[0], road.s[-1] + 1e-6, 2.0)
    put = lambda left, up=0.0: (road.at(s, left, up) @ into[:3, :3].T + into[:3, 3]).tolist()  # noqa: E731
    spec, look = built.form.get("road", {}), built.form.get("look", {})
    walk = float(spec.get("sidewalk_m", 3.0 if spec.get("edge", "curb") == "curb" else 0.0))
    offsets = dict(left=road.left_m, right=-road.right_m, median=road.median_m / 2)
    rows = {
        f"{k}_{n}": put(v + d)
        for k, v, sign in (("left", road.left_m, 1), ("right", -road.right_m, -1))
        for n, d in (
            ("edge", 0),
            ("curb", 0.18 * sign),
            ("walk", (0.18 + walk) * sign),
            ("front", (3 + walk) * sign),
            ("far", 150 * sign),
        )
    }
    return dict(
        rows=rows,
        offsets=offsets,
        walk=walk,
        edge=spec.get("edge", "curb"),
        median=[put(offsets["median"]), put(-offsets["median"])] if road.median_m else None,
        lines=[(p.tolist(), c, k) for p, c, k in built.lines],
        crossings=[p.tolist() for p in built.crossings],
        stops=[p.tolist() for p in built.stops],
        poles=[p.tolist() for p in built.poles],
        lamps=bool(spec.get("lamps_every_m")),
        signs=[(pose.tolist(), size, kind) for _, _, pose, size, kind in built.signs],
        lights=[(pose.tolist(), size, states[index]) for _, states, pose, size in built.lights],
        things=[
            dict(name=t.name, kind=t.kind, look=t.look, size=t.size, pose=t.poses[index].tolist()) for t in built.things
        ],
        look={k: str(v).lower() for k, v in look.items()},
        ego=built.ego[index].tolist(),
        camera=dict(
            pose=(built.ego[index] @ camera.pose).tolist(), lens=camera.lens, poly=camera.poly, focal=camera.focal
        ),
        size=[cameras.WIDTH, cameras.HEIGHT],
        seed=int(built.form.get("seed", 1)),
    )


def render(built, output, blender, index=0, camera=None, samples=96):
    from PIL import Image

    camera = camera or cameras.pick(built.form.get("cameras"))[0]
    output = Path(output).resolve()
    with tempfile.TemporaryDirectory() as temporary:
        plan, raw = Path(temporary) / "plan.json", Path(temporary) / "raw.png"
        data = outline(built, index, camera) | dict(samples=samples)
        # Render centred on the lens axis, then cut to the real sensor. This keeps the lens exact.
        w, h, cx, cy = camera.lens
        scale = cameras.WIDTH * 1.25 / w
        half = [math.ceil(max(cx, w - cx) * scale) + 1, math.ceil(max(cy, h - cy) * scale) + 1]
        data["render"] = dict(width=2 * half[0], height=2 * half[1], scale=scale)
        plan.write_text(json.dumps(data))
        command = [blender, "--background", "--factory-startup", "--python-exit-code", "3"]
        command += ["--python", str(HERE / "blender_scene.py"), "--", str(plan), str(raw)]
        try:
            done = subprocess.run(command, capture_output=True, text=True)
        except OSError as e:
            raise PictureError(f"Could not start Blender at {blender}: {e.strerror}.") from None
        if done.returncode or not raw.exists():
            raise PictureError("Blender failed:\n" + (done.stdout + done.stderr)[-3000:])
        image = Image.open(raw).convert("RGB")
        left, top = half[0] - cx * scale, half[1] - cy * scale
        box = (left, top, left + w * scale, top + h * scale)
        image = image.resize((cameras.WIDTH, cameras.HEIGHT), Image.Resampling.LANCZOS, box=box)
        image.save(output)
    return output
