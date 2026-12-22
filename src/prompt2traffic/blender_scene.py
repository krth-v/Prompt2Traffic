"""Runs inside Blender. Builds the street from plain numbers and renders one picture."""

import json
import math
import random
import sys

import bpy
import numpy as np
from mathutils import Matrix

plan, target = sys.argv[sys.argv.index("--") + 1 :][:2]
P = json.load(open(plan))
LOOK = " ".join(P["look"].values())
rng = random.Random(P["seed"])
has = lambda *words: any(w in LOOK for w in words)  # noqa: E731
NIGHT, DUSK = has("night", "midnight"), has("dusk", "dawn", "sunset", "sunrise", "evening", "twilight")
WET, SNOW = has("wet", "rain", "puddle"), has("snow")
CLOUD = has("rain", "overcast", "cloud", "fog", "snow", "mist", "storm") and not has("sunny", "clear")
FOG = 1.0 if has("fog") else 0.35 if has("rain", "snow", "mist", "haze") else 0.05
RURAL = has("country", "rural", "forest", "field", "desert", "mountain", "farm", "coast", "highway")
COLORS = {
    "white": (0.8, 0.8, 0.78),
    "black": (0.012, 0.012, 0.014),
    "silver": (0.5, 0.52, 0.54),
    "grey": (0.2, 0.21, 0.22),
    "gray": (0.2, 0.21, 0.22),
    "red": (0.5, 0.015, 0.012),
    "blue": (0.015, 0.07, 0.35),
    "yellow": (0.85, 0.5, 0.01),
    "green": (0.02, 0.2, 0.05),
    "orange": (0.8, 0.2, 0.01),
    "brown": (0.12, 0.05, 0.02),
    "beige": (0.5, 0.42, 0.3),
    "purple": (0.15, 0.02, 0.25),
    "pink": (0.7, 0.2, 0.3),
}

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, color, rough=0.6, metal=0.0, glow=0.0, coat=0.0, noise=0.0, scale=8.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if glow:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = glow
    if noise:
        place, tex, mix = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeMix")
        tex.inputs["Scale"].default_value, tex.inputs["Detail"].default_value = scale, 8
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (*[c * (1 - noise) for c in color], 1)
        mix.inputs["B"].default_value = (*[min(1, c * (1 + noise)) for c in color], 1)
        links.new(place.outputs["Object"], tex.inputs["Vector"])
        links.new(tex.outputs["Fac"], mix.inputs["Factor"])
        links.new(mix.outputs["Result"], b.inputs["Base Color"])
        ramp = nodes.new("ShaderNodeMapRange")
        ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = max(0.03, rough - 0.25), rough + 0.15
        links.new(tex.outputs["Fac"], ramp.inputs["Value"])
        links.new(ramp.outputs["Result"], b.inputs["Roughness"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.15, 0.02
        links.new(tex.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mesh(name, points, faces, mat, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata([tuple(p) for p in points], [], faces)
    data.update()
    for m in mat if isinstance(mat, list) else [mat]:
        data.materials.append(m)
    if smooth:
        data.shade_smooth()
    thing = bpy.data.objects.new(name, data)
    scene.collection.objects.link(thing)
    return thing


def ribbon(name, a, b, mat, up=0.0, down=0.0):
    """A strip between two lines along the road."""
    a, b = np.array(a) + [0, 0, up], np.array(b) + [0, 0, up - down]
    n = len(a)
    return mesh(name, np.r_[a, b], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], mat)


def box(name, size, pose, mat):
    x, y, z = (v / 2 for v in size)
    pts = [(sx * x, sy * y, sz * z) for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    out = mesh(name, pts, faces, mat)
    out.matrix_world = Matrix(pose)
    return out


HEAP = {}


def stack(size, pose, mat):
    """Add a box to a shared mesh. Thousands of windows as separate objects are slow."""
    x, y, z = (v / 2 for v in size)
    pts = np.array([(sx * x, sy * y, sz * z) for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pose = np.asarray(pose)
    points, faces = HEAP.setdefault(mat.name, ([], []))
    n = len(points) * 8
    points.append(pts @ pose[:3, :3].T + pose[:3, 3])
    faces += [
        tuple(n + i for i in f)
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    ]


def tube(name, a, b, radius, mat, sides=10):
    a, b = np.array(a, float), np.array(b, float)
    axis = (b - a) / np.linalg.norm(b - a)
    u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring = [math.cos(t) * u + math.sin(t) * v for t in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
    pts = [a + r * radius for r in ring] + [b + r * radius for r in ring]
    faces = [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
    return mesh(name, pts, [*faces, tuple(range(sides))[::-1], tuple(range(sides, 2 * sides))], mat, True)


# ---------------------------------------------------------------- ground
wet = 0.3 if WET else 0.85
asphalt = material("asphalt", (0.035, 0.036, 0.04) if WET else (0.075, 0.075, 0.078), wet, noise=0.35, scale=2.5)
paint_white = material("white paint", (0.7, 0.7, 0.68), 0.3 if WET else 0.6, noise=0.12, scale=6)
paint_yellow = material("yellow paint", (0.75, 0.42, 0.02), 0.3 if WET else 0.6, noise=0.12, scale=6)
stone = material("curb", (0.3, 0.3, 0.29), 0.4 if WET else 0.8, noise=0.2, scale=5)
paving = material("paving", (0.2, 0.195, 0.185), 0.3 if WET else 0.85, noise=0.25, scale=3)
soil = (0.7, 0.72, 0.75) if SNOW else (0.35, 0.26, 0.15) if has("desert") else (0.06, 0.1, 0.03)
grass = material("ground", tuple(c * 1.6 for c in soil) if RURAL else (0.16, 0.155, 0.15), 0.9, noise=0.4, scale=1.2)
R = P["rows"]
ribbon("road", R["left_edge"], R["right_edge"], asphalt)
rise = 0.14 if P["edge"] == "curb" else 0.0
for side in ("left", "right"):
    if rise:
        ribbon(side + " curb face", R[side + "_edge"], np.array(R[side + "_edge"]) + [0, 0, rise], stone)
        ribbon(side + " curb", R[side + "_edge"], R[side + "_curb"], stone, rise)
    if P["walk"]:
        ribbon(side + " sidewalk", R[side + "_curb"], R[side + "_walk"], paving, rise)
    inner = R[side + "_walk"] if rise or P["walk"] else R[side + "_edge"]
    ribbon(side + " verge", inner, R[side + "_front"], grass if RURAL else paving, rise)
    ribbon(side + " far", R[side + "_front"], R[side + "_far"], grass, rise)
    if P["edge"] in ("barrier", "wall", "fence"):
        line, high = np.array(R[side + "_edge"]), dict(barrier=0.8, wall=2.6, fence=1.8)[P["edge"]]
        ribbon(side + " barrier", line, line + [0, 0, high], stone)
if P["median"]:
    a, b = P["median"]
    ribbon("median", a, b, stone, 0.14)
    for line in (a, b):
        ribbon("median face", line, np.array(line) + [0, 0, 0.14], stone)


def stripe(points, width, mat, dash=None):
    p = np.array(points)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    spans = [(0, run[-1])] if not dash else [(t, t + dash[0]) for t in np.arange(0, run[-1] - dash[0], sum(dash))]
    for a, b in spans:
        at = np.unique(np.r_[a, run[(run > a) & (run < b)], b])
        q = np.stack([np.interp(at, run, p[:, k]) for k in range(3)], 1)
        way = np.gradient(q[:, :2], axis=0)
        across = np.stack([-way[:, 1], way[:, 0]], 1) / np.hypot(*way.T)[:, None] * width / 2
        ribbon("paint", q + np.c_[across, np.zeros(len(q))], q - np.c_[across, np.zeros(len(q))], mat, 0.006)


for points, color, style in P["lines"]:
    mat = paint_yellow if color == "YELLOW" else paint_white
    p = np.array(points)
    if style == "SOLID_GROUP":
        way = np.gradient(p[:, :2], axis=0)
        across = np.stack([-way[:, 1], way[:, 0]], 1) / np.hypot(*way.T)[:, None] * 0.12
        stripe(p + np.c_[across, np.zeros(len(p))], 0.11, mat)
        stripe(p - np.c_[across, np.zeros(len(p))], 0.11, mat)
    else:
        stripe(p, 0.13, mat, (3, 6) if "DASHED" in style else None)
for points in P["stops"]:
    stripe(points, 0.4, paint_white)
for q in (np.array(c) for c in P["crossings"]):
    n = max(2, int(np.linalg.norm(q[1] - q[0]) / 0.9))
    for i in range(0, n, 1):
        a, b = i / n, (i + 0.5) / n
        bar = [q[0] + (q[1] - q[0]) * a, q[0] + (q[1] - q[0]) * b, q[3] + (q[2] - q[3]) * b, q[3] + (q[2] - q[3]) * a]
        mesh("zebra", np.array(bar) + [0, 0, 0.007], [(0, 1, 2, 3)], paint_white)

# ---------------------------------------------------------------- surroundings
steel = material("steel", (0.06, 0.065, 0.07), 0.45, 0.7)
lamp_glow = material("lamp", (1.0, 0.72, 0.42), glow=40.0 if NIGHT or DUSK else 0.0)
bark, leaf = (
    material("bark", (0.05, 0.032, 0.02), 0.9),
    [
        material(f"leaf{i}", c, 0.7, noise=0.5, scale=4)
        for i, c in enumerate(((0.03, 0.09, 0.015), (0.05, 0.11, 0.02), (0.07, 0.1, 0.02)))
    ],
)
eye = np.array(P["ego"])[:3, 3]
for foot, top in P["poles"]:
    tube("pole", foot, top, 0.07, steel)
    tall = top[2] - foot[2]
    if P["lamps"] and tall > 7:
        k = int(np.argmin(np.linalg.norm(np.array(R["left_edge"]) - foot, axis=1)))
        inward = (np.array(R["left_edge"][k]) + R["right_edge"][k]) / 2 - foot
        inward = np.array([*inward[:2], 0]) / np.linalg.norm(inward[:2])
        end = np.array(top) + inward * 1.6
        tube("arm", top, end, 0.045, steel)
        head = np.eye(4)
        head[:3, 3] = end - [0, 0, 0.06]
        box("lamp", (0.5, 0.25, 0.08), head, lamp_glow)
        if (NIGHT or DUSK) and np.linalg.norm(end - eye) < 110:
            light = bpy.data.lights.new("lamp light", "POINT")
            light.energy, light.color, light.shadow_soft_size = (900 if NIGHT else 350), (1.0, 0.72, 0.42), 0.2
            spot = bpy.data.objects.new("lamp light", light)
            spot.location = end - [0, 0, 0.35]
            scene.collection.objects.link(spot)


def tree(at, height):
    tube("trunk", at, at + np.array([0, 0, height * 0.5]), 0.1 + height * 0.01, bark, 7)
    pts, faces = [], []
    lumps = [
        (
            rng.gauss(0, 0.13) * height,
            rng.gauss(0, 0.13) * height,
            height * rng.uniform(0.5, 0.88),
            height * rng.uniform(0.12, 0.2),
        )
        for _ in range(10)
    ]
    near = np.linalg.norm(at - eye)
    count, leaf_m = (5200, 0.12) if near < 35 else (1600, 0.24) if near < 90 else (500, 0.45)
    r = np.random.default_rng(rng.randrange(1 << 30))
    pick = r.integers(0, len(lumps), count)
    way = r.normal(size=(count, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    middle = (
        np.array(lumps)[pick, :3] + way * (np.array(lumps)[pick, 3] * r.uniform(0.55, 1.05, count) ** 0.5)[:, None] + at
    )
    u, v = r.normal(size=(2, count, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    v -= (v * u).sum(1)[:, None] * u
    v /= np.linalg.norm(v, axis=1)[:, None]
    size = (leaf_m * r.uniform(0.6, 1.3, count))[:, None]
    pts = np.stack(
        [middle - u * size, middle - v * size * 0.55, middle + u * size, middle + v * size * 0.55], 1
    ).reshape(-1, 3)
    faces = np.arange(count * 4).reshape(-1, 4).tolist()
    crown = mesh("leaves", pts, faces, leaf)
    crown.data.polygons.foreach_set("material_index", r.integers(0, 3, count).astype(np.int32))


BRICKS = [
    (0.23, 0.075, 0.045),
    (0.3, 0.13, 0.08),
    (0.35, 0.29, 0.22),
    (0.16, 0.06, 0.045),
    (0.42, 0.4, 0.36),
    (0.12, 0.11, 0.11),
]
if has("glass", "office", "downtown", "tower", "skyscraper"):
    BRICKS = [(0.1, 0.12, 0.14), (0.35, 0.36, 0.37), (0.2, 0.22, 0.24), (0.45, 0.43, 0.4)]
walls = [material(f"wall{i}", c, 0.8, noise=0.25, scale=1.5) for i, c in enumerate(BRICKS)]
glass_dark = material("window", (0.02, 0.026, 0.035), 0.05, 0.3)
glass_lit = [
    material(f"lit{i}", c, glow=g) for i, (c, g) in enumerate((((1.0, 0.55, 0.24), 0.75), ((1.0, 0.74, 0.45), 0.5)))
]
trim = material("trim", (0.4, 0.38, 0.35), 0.7)
tall = (6, 14) if has("tower", "skyscraper", "high-rise") else (3, 6)


def building(a, b, out, floors, kind):
    """A facade between two points on the front line. 'out' points away from the road."""
    a, b, out = (np.array(v, float) for v in (a, b, out))
    along = b - a
    width = np.linalg.norm(along[:2])
    along = np.array([*along[:2], 0]) / width
    base, high, deep = min(a[2], b[2]) - 0.5, floors * 3.4 + 1.6, 12.0
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1] = along, out
    pose[:3, 2] = [0, 0, 1]
    pose[:3, 3] = a + along * width / 2 + out * deep / 2
    pose[2, 3] = base + high / 2
    box("building", (width, deep, high), pose, walls[kind])
    pose[2, 3] = base + high + 0.15
    box("roof edge", (width + 0.3, deep + 0.3, 0.35), pose, trim)
    n = max(2, int(width / 2.6))
    for f in range(floors):
        for i in range(n):
            shop = f == 0
            w, h = (width / n - 0.35, 2.5) if shop else (1.25, 1.75)
            spot = np.array(pose)
            spot[:3, 3] = a + along * (i + 0.5) * width / n - out * 0.03
            spot[2, 3] = base + 0.5 + f * 3.4 + (1.55 if shop else 1.9)
            on = rng.random() < ((0.85 if shop else 0.35) if NIGHT or DUSK else 0.12 if shop else 0.0)
            stack((w, 0.1, h), spot, glass_lit[rng.randrange(2)] if on else glass_dark)
            if not shop:
                spot[2, 3] -= h / 2 + 0.08
                stack((w + 0.25, 0.3, 0.12), spot, trim)


for side in ("left", "right"):
    front, edge = np.array(R[side + "_front"]), np.array(R[side + "_edge"])
    i, gap = 0, 0
    while i < len(front) - 9:
        step = rng.randint(5, 9)
        j = min(i + step, len(front) - 1)
        out = front[i] - edge[i]
        out = np.array([*out[:2], 0]) / np.linalg.norm(out[:2])
        if not RURAL and np.linalg.norm((front[i] + front[j]) / 2 - eye) < 330:
            if rng.random() < 0.93:
                building(front[i], front[j], out, rng.randint(*tall), rng.randrange(len(walls)))
            else:
                tree(front[i] + out * 5, rng.uniform(6, 9))
        i = j
    walkway = (np.array(R[side + "_curb"]) * 0.65 + np.array(R[side + "_walk"]) * 0.35) if P["walk"] else front
    every = rng.randint(5, 7)
    if has("tree", "forest", "park", "rural", "country", "suburb", "avenue"):
        for k in range(rng.randrange(every), len(walkway), 2 if has("forest") else every):
            if np.linalg.norm(walkway[k] - eye) < 220:
                away = (front[k] - edge[k]) / np.linalg.norm(front[k] - edge[k]) * (rng.uniform(4, 25) if RURAL else 0)
                tree(walkway[k] + away + [0, 0, 0.1], rng.uniform(5, 7.5) if not RURAL else rng.uniform(6, 12))

for name, (points, faces) in HEAP.items():
    mesh("windows", np.concatenate(points), faces, bpy.data.materials[name])

# ---------------------------------------------------------------- vehicles and people
rubber, rim = material("tyre", (0.012, 0.012, 0.012), 0.8), material("rim", (0.35, 0.36, 0.38), 0.3, 0.9)
screen = material("car glass", (0.008, 0.01, 0.013), 0.04, 0.2)
tail = material("tail light", (0.8, 0.01, 0.01), 0.2, glow=6.0 if NIGHT or DUSK or CLOUD else 0.6)
head_on = material("headlight", (1.0, 0.93, 0.8), 0.1, glow=60.0 if NIGHT or DUSK or CLOUD else 1.5)
plate = material("plate", (0.7, 0.7, 0.66), 0.5)
dark = material("plastic", (0.02, 0.02, 0.022), 0.6)

# Side shapes as shares of length and height: (along from the back, bottom, waist, roof, roof half width)
SHAPES = {
    "car": [
        (0, 0.30, 0.60, 0.62, 0.80),
        (0.03, 0.20, 0.64, 0.67, 0.84),
        (0.16, 0.15, 0.66, 0.72, 0.80),
        (0.30, 0.14, 0.66, 0.97, 0.70),
        (0.42, 0.14, 0.65, 1.0, 0.71),
        (0.56, 0.14, 0.64, 0.97, 0.71),
        (0.72, 0.14, 0.62, 0.67, 0.78),
        (0.86, 0.15, 0.58, 0.61, 0.82),
        (0.97, 0.20, 0.50, 0.53, 0.80),
        (1, 0.28, 0.42, 0.45, 0.72),
    ],
    "suv": [
        (0, 0.28, 0.58, 0.70, 0.84),
        (0.02, 0.18, 0.60, 0.92, 0.80),
        (0.10, 0.16, 0.60, 0.99, 0.76),
        (0.30, 0.16, 0.60, 1.0, 0.77),
        (0.48, 0.16, 0.59, 0.99, 0.77),
        (0.60, 0.16, 0.58, 0.93, 0.77),
        (0.73, 0.16, 0.57, 0.62, 0.82),
        (0.88, 0.17, 0.54, 0.57, 0.86),
        (0.98, 0.20, 0.48, 0.50, 0.84),
        (1, 0.28, 0.40, 0.42, 0.78),
    ],
    "van": [
        (0, 0.16, 0.52, 0.95, 0.90),
        (0.02, 0.13, 0.52, 1.0, 0.88),
        (0.30, 0.12, 0.52, 1.0, 0.88),
        (0.62, 0.12, 0.52, 0.99, 0.87),
        (0.76, 0.12, 0.51, 0.93, 0.86),
        (0.88, 0.13, 0.47, 0.54, 0.88),
        (0.97, 0.15, 0.40, 0.44, 0.86),
        (1, 0.22, 0.34, 0.37, 0.80),
    ],
    "pickup": [
        (0, 0.30, 0.55, 0.56, 0.92),
        (0.02, 0.22, 0.57, 0.58, 0.92),
        (0.36, 0.20, 0.57, 0.58, 0.92),
        (0.40, 0.20, 0.57, 0.96, 0.78),
        (0.55, 0.20, 0.56, 1.0, 0.78),
        (0.66, 0.20, 0.56, 0.95, 0.78),
        (0.77, 0.20, 0.55, 0.60, 0.84),
        (0.90, 0.20, 0.53, 0.56, 0.88),
        (0.98, 0.22, 0.48, 0.50, 0.86),
        (1, 0.30, 0.40, 0.42, 0.80),
    ],
}


def paint(look):
    words = look.lower().replace("-", " ").split()
    base = next((COLORS[w] for w in words if w in COLORS), (0.25, 0.26, 0.28))
    return tuple(c * (0.35 if "dark" in words else 1.0) for c in base)


def car(t):
    length, width, height = t["size"]
    style = SHAPES.get(t["kind"], SHAPES["car"])
    body = material(t["name"] + " paint", paint(t["look"]), 0.25, 0.25, coat=1.0)
    rows = []
    for u, low, waist, roof, top in style:
        x, w = (u - 0.5) * length, width / 2 * (0.86 if u in (0, 1) else 0.97 if u < 0.05 or u > 0.95 else 1.0)
        z = [(v - 0.5) * height for v in (low, low + (waist - low) * 0.45, waist, roof - (roof - waist) * 0.12, roof)]
        half = [
            (w * 0.93, z[0]),
            (w, z[1]),
            (w * 0.97, z[2]),
            (max(width / 2 * top, 0), z[3]),
            (width / 2 * top * 0.82, z[4]),
        ]
        rows.append([(x, y, k) for y, k in half] + [(x, -y, k) for y, k in half[::-1]])
    n, faces, kinds = len(rows[0]), [], []
    for i in range(len(rows) - 1):
        cabin = style[i][3] - style[i][2] > 0.1 or style[i + 1][3] - style[i + 1][2] > 0.1
        slope = abs(style[i][3] - style[i + 1][3]) > 0.12
        for k in range(n):
            j = (k + 1) % n
            faces.append((i * n + k, i * n + j, (i + 1) * n + j, (i + 1) * n + k))
            is_side, is_top = k in (2, 6), k in (3, 4, 5)
            windows = cabin and (is_side or (is_top and slope))
            if t["kind"] == "van" and i < 2 and "delivery" in t["look"].lower():
                windows = False
            kinds.append(1 if windows else 0)
    faces += [tuple(range(n)), tuple(range((len(rows) - 1) * n, len(rows) * n))[::-1]]
    kinds += [0, 0]
    shell = mesh(t["name"], [p for r in rows for p in r], faces, [body, screen], True)
    for face, k in zip(shell.data.polygons, kinds, strict=True):
        face.material_index = k
    crease = shell.data.attributes.new("crease_edge", "FLOAT", "EDGE")
    for e in shell.data.edges:
        ring = {v % n for v in e.vertices}
        crease.data[e.index].value = 0.7 if len(ring) == 1 and ring & {2, 7} else 0.35 if len(ring) == 1 else 0.15
    shell.modifiers.new("round", "SUBSURF").render_levels = 3
    pose = Matrix(t["pose"])
    shell.matrix_world = pose
    part = lambda name, size, at, mat: box(name, size, np.array(pose) @ _move(at), mat)  # noqa: E731
    radius = min(0.36, height * 0.24)
    for x in (-0.31, 0.31):
        for y in (-1, 1):
            hub = np.array([x * length, y * (width / 2 - 0.11), radius - height / 2])
            a, b = ((np.array(pose) @ [*(hub + [0, y * d, 0]), 1])[:3] for d in (-0.11, 0.115))
            c = (np.array(pose) @ [*(hub + [0, y * 0.125, 0]), 1])[:3]
            tube("tyre", a, b, radius, rubber, 28)
            tube("rim", a, c, radius * 0.62, rim, 20)
    rear = 0.46 if t["kind"] in ("car", "pickup") else 0.5
    for y in (-1, 1):
        part(
            "tail",
            (0.06, width * 0.2, height * 0.09),
            (-length / 2 + 0.03, y * width * 0.33, (rear - 0.42) * height),
            tail,
        )
        part(
            "headlight",
            (0.08, width * 0.19, height * 0.08),
            (length / 2 - 0.05, y * width * 0.31, -0.08 * height),
            head_on,
        )
    part("plate", (0.03, 0.45, 0.12), (-length / 2 - 0.0, 0, -0.12 * height), plate)
    part("bumper", (0.1, width * 0.86, height * 0.12), (-length / 2 + 0.05, 0, -0.27 * height), dark)
    part("grille", (0.08, width * 0.5, height * 0.12), (length / 2 - 0.03, 0, -0.2 * height), dark)
    if "taxi" in (t["name"] + t["look"]).lower() or "cab" in t["look"].lower().split():
        part(
            "roof sign",
            (0.2, 0.5, 0.14),
            (-0.02 * length, 0, height / 2 + 0.02),
            material("sign", (1.0, 0.85, 0.5), glow=3.0),
        )


def _move(at):
    m = np.eye(4)
    m[:3, 3] = at
    return m


def big(t):
    """A bus or a truck: large boxes with rounded edges, windows, wheels and lights."""
    length, width, height = t["size"]
    body = material(t["name"] + " paint", paint(t["look"]), 0.35, 0.1, coat=0.6)
    pose = np.array(t["pose"])
    part = lambda name, size, at, mat: box(name, size, pose @ _move(at), mat)  # noqa: E731
    bus = t["kind"] == "bus"
    low = 0.35
    if bus:
        shell = part("body", (length, width, height - low), (0, 0, low / 2), body)
        part(
            "side glass",
            (length * 0.94, width + 0.02, height * 0.3),
            (0, 0, height * 0.16),
            glass_lit[1] if NIGHT or DUSK else screen,
        )
        part("windscreen", (0.04, width * 0.92, height * 0.42), (length / 2, 0, height * 0.12), screen)
        part("back glass", (0.04, width * 0.8, height * 0.24), (-length / 2, 0, height * 0.2), screen)
    else:
        cab = 2.2
        shell = part("load", (length - cab - 0.3, width, height - 0.9), (-(cab + 0.3) / 2, 0, 0.45), body)
        part(
            "cab",
            (cab, width * 0.94, height * 0.68),
            (length / 2 - cab / 2, 0, -height * 0.5 + 0.5 + height * 0.34),
            body,
        )
        part("windscreen", (0.05, width * 0.84, height * 0.24), (length / 2 + 0.005, 0, height * 0.08), screen)
        part("frame", (length * 0.95, width * 0.5, 0.25), (0, 0, -height / 2 + 0.65), dark)
    bevel = shell.modifiers.new("round", "BEVEL")
    bevel.width, bevel.segments = 0.14, 4
    for x in (-0.33, 0.34):
        for y in (-1, 1):
            hub = [x * length, y * (width / 2 - 0.16), 0.48 - height / 2]
            a, b = ((pose @ [hub[0], hub[1] + y * d, hub[2], 1])[:3] for d in (-0.16, 0.17))
            tube("tyre", a, b, 0.48, rubber, 28)
    for y in (-1, 1):
        part("tail", (0.05, 0.22, 0.4), (-length / 2, y * width * 0.42, -height * 0.24), tail)
        part("headlight", (0.06, 0.4, 0.2), (length / 2, y * width * 0.36, -height * 0.31), head_on)


def person(t):
    length, width, height = t["size"]
    pose, coat = np.array(t["pose"]), material(t["name"] + " coat", paint(t["look"]), 0.8)
    skin, legs = material("skin", (0.4, 0.22, 0.14), 0.6), material("trousers", (0.02, 0.022, 0.03), 0.9)
    at = lambda x, y, z: (pose @ [x, y, (z - 0.5) * height, 1])[:3]  # noqa: E731
    for y, x in ((-0.09, 0.12), (0.09, -0.1)):
        tube("leg", at(x, y, 0.02), at(0, y * 0.9, 0.5), 0.075, legs)
        tube("arm", at(-x * 0.6, y * 2.5, 0.5), at(0, y * 2.2, 0.8), 0.05, coat)
    tube("body", at(0, 0, 0.44), at(0, 0, 0.84), 0.19, coat, 16)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.115, location=at(0, 0, 0.93))
    bpy.context.object.data.materials.append(skin)
    bpy.context.object.data.shade_smooth()
    if "umbrella" in t["look"].lower():
        tube("handle", at(0.15, 0, 0.6), at(0.1, 0, 1.24), 0.012, dark)
        bpy.ops.mesh.primitive_cone_add(radius1=0.55, radius2=0.02, depth=0.24, vertices=16, location=at(0.1, 0, 1.18))
        bpy.context.object.data.materials.append(dark)


def other(t):
    if t["kind"] in ("bicycle", "motorcycle"):
        length, width, height = t["size"]
        pose = np.array(t["pose"])
        r = 0.33
        for x in (-1, 1):
            c = [x * (length / 2 - r), 0, r - height / 2]
            tube("wheel", (pose @ [c[0], -0.04, c[2], 1])[:3], (pose @ [c[0], 0.04, c[2], 1])[:3], r, rubber, 24)
        thick = 0.14 if t["kind"] == "motorcycle" else 0.03
        a, b = ((pose @ [x * (length / 2 - r), 0, z - height / 2, 1])[:3] for x, z in ((-1, 0.4), (1, 0.8)))
        tube("frame", a, b, thick, material("frame", paint(t["look"]), 0.3))
        rider = dict(t, size=[0.5, 0.5, 1.35], pose=(pose @ _move((-0.1, 0, height / 2 - 0.62))).tolist())
        person(rider)
        return
    if t["kind"] == "animal":
        length, width, height = t["size"]
        pose, coat = np.array(t["pose"]), material(t["name"], paint(t["look"]), 0.9, noise=0.3)
        at = lambda x, y, z: (pose @ [x * length, y * width, (z - 0.5) * height, 1])[:3]  # noqa: E731
        for x in (-0.3, 0.22):
            for y in (-0.22, 0.22):
                tube("leg", at(x, y, 0.0), at(x * 0.95, y, 0.5), 0.028 * height, coat, 8)
        for x, z, r in ((-0.3, 0.56, 0.15), (-0.12, 0.57, 0.16), (0.06, 0.57, 0.16), (0.2, 0.6, 0.14)):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=r * height, location=at(x, 0, z))
            bpy.context.object.data.materials.append(coat)
            bpy.context.object.data.shade_smooth()
        tube("neck", at(0.2, 0, 0.62), at(0.36, 0, 0.88), 0.06 * height, coat)
        tube("head", at(0.33, 0, 0.9), at(0.5, 0, 0.84), 0.05 * height, coat)
        return
    body = box(t["name"], t["size"], t["pose"], material(t["name"], paint(t["look"]), 0.8, noise=0.3))
    body.modifiers.new("round", "BEVEL").width = min(t["size"]) * 0.3
    body.modifiers["round"].segments = 4


for t in P["things"]:
    kind = t["kind"]
    (car if kind in SHAPES else big if kind in ("bus", "truck") else person if kind in ("person", "child") else other)(
        t
    )
SIGN = dict(
    stop=(0.6, 0.01, 0.01),
    no_entry=(0.6, 0.01, 0.01),
    pedestrian_crossing=(0.85, 0.55, 0.02),
    speed_limit=(0.8, 0.8, 0.8),
)
for pose, size, kind in P["signs"]:
    box("sign", size, pose, material("sign " + kind, SIGN.get(kind, (0.75, 0.75, 0.72)), 0.4))
GLOW = dict(red_solid=(1, 0.03, 0.02), yellow_solid=(1, 0.5, 0.02), green_solid=(0.05, 1, 0.35))
for pose, size, state in P["lights"]:
    box("light", size, pose, dark)
    for name, up in (("red_solid", 0.33), ("yellow_solid", 0.0), ("green_solid", -0.33)):
        a, b = ((np.array(pose) @ [x, 0, up * size[2] * 0.95, 1])[:3] for x in (size[0] / 2, size[0] / 2 + 0.03))
        color = GLOW[name]
        tube(
            "bulb",
            a,
            b,
            0.12,
            material(
                "bulb", color if state == name else tuple(c * 0.05 for c in color), glow=25.0 if state == name else 0
            ),
            16,
        )

# ---------------------------------------------------------------- light, air and camera
air = bpy.data.worlds.new("air")
scene.world = air
air.use_nodes = True
nodes, links = air.node_tree.nodes, air.node_tree.links
back = nodes["Background"]
if CLOUD or NIGHT:
    top, low, power = ((0.42, 0.47, 0.55), (0.72, 0.75, 0.78), 0.9)
    if DUSK:
        top, low, power = (0.1, 0.14, 0.24), (0.33, 0.33, 0.38), 0.55
    if NIGHT:
        top, low, power = (0.004, 0.006, 0.014), (0.03, 0.026, 0.026), 0.6
    place, split, ramp = (
        nodes.new("ShaderNodeTexCoord"),
        nodes.new("ShaderNodeSeparateXYZ"),
        nodes.new("ShaderNodeValToRGB"),
    )
    cloud, mix = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeMix")
    cloud.inputs["Scale"].default_value, cloud.inputs["Detail"].default_value = 2.2, 10
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*low, 1), (*top, 1)
    ramp.color_ramp.elements[1].position = 0.55
    mix.data_type, mix.blend_type = "RGBA", "OVERLAY"
    mix.inputs["Factor"].default_value = 0.55
    links.new(place.outputs["Generated"], split.inputs["Vector"])
    links.new(place.outputs["Generated"], cloud.inputs["Vector"])
    links.new(split.outputs["Z"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], mix.inputs["A"])
    links.new(cloud.outputs["Fac"], mix.inputs["B"])
    links.new(mix.outputs["Result"], back.inputs["Color"])
    back.inputs["Strength"].default_value = power
else:
    sky = nodes.new("ShaderNodeTexSky")
    sky.sun_elevation = math.radians(4 if DUSK else 38)
    sky.sun_rotation = math.radians(rng.uniform(100, 260))
    links.new(sky.outputs["Color"], back.inputs["Color"])
    back.inputs["Strength"].default_value = 0.25 if DUSK else 0.12

C, Z = P["camera"], P["render"]
lens = bpy.data.cameras.new("camera")
eye_object = bpy.data.objects.new("camera", lens)
scene.collection.objects.link(eye_object)
scene.camera = eye_object
pose = np.array(C["pose"])
pose[:3, 1:3] *= -1  # Blender looks along -z with y up
eye_object.matrix_world = Matrix(pose)
lens.clip_start, lens.clip_end = 0.05, 1500
lens.sensor_fit, lens.sensor_width = "HORIZONTAL", 36.0
per_mm = Z["width"] / Z["scale"] / 36.0  # sensor pixels per millimetre
if C["poly"]:
    lens.type = "PANO"
    owner = lens if hasattr(lens, "panorama_type") else lens.cycles
    owner.panorama_type = "FISHEYE_LENS_POLYNOMIAL"
    owner.fisheye_fov = math.radians(200)
    for k in range(5):
        setattr(owner, f"fisheye_polynomial_k{k}", -C["poly"][k] * per_mm**k)
else:
    lens.lens = C["focal"] / per_mm

r = scene.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y, r.resolution_percentage = Z["width"], Z["height"], 100
r.image_settings.file_format, r.filepath = "PNG", target
cy = scene.cycles
cy.samples, cy.use_denoising, cy.use_adaptive_sampling = P["samples"], True, True
cy.max_bounces, cy.sample_clamp_indirect = 6, 4.0
prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in ("OPTIX", "CUDA", "METAL"):
    try:
        prefs.compute_device_type = backend
    except TypeError:
        continue
    prefs.get_devices()
    if any(d.type == backend for d in prefs.devices):
        for d in prefs.devices:
            d.use = d.type == backend
        cy.device = "GPU"
        break
view = scene.view_settings
view.view_transform = "AgX"
view.look = "AgX - Medium High Contrast"
view.exposure = 1.1 if NIGHT else 0.7 if DUSK else 0.3
# Distance haze from the depth pass is exact and fast. Real volumes are slow and noisy.
scene.view_layers[0].use_pass_mist = True
air.mist_settings.start, air.mist_settings.depth = 15, 380 / max(FOG, 0.05) ** 0.5
bpy.ops.render.render(write_still=True)
print("RENDERED", target)
