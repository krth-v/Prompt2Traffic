"""Turn a scene form into exact 3D: the road, everything on it, and where it all is in every frame.

A form is plain JSON that a language model can write (see examples/ and form.py). It never holds coordinates.
Distances run along the road from our car's starting point. Lanes are counted from the middle of the
road: 1, 2, ... go our way (1 is nearest the middle), -1, -2, ... come towards us.

build(form) returns a World in one fixed frame: metres, x forward, y left, z up, with the origin on the
ground under our rear axle at time zero. Every renderer (sketch, starting picture) reads it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FPS = 30
STEP = 0.5  # metres between samples of the road
BEHIND_M = 80.0  # road drawn behind our starting point, for the rear cameras
BEYOND_M = 260.0  # road drawn beyond the furthest point we reach
AXLE_TO_CENTRE = 1.42  # our own car: rear axle to the middle of its box
OURS = (4.9, 2.0, 1.5)

# kind: (sketch class, length, width, height). Sketch classes are the only five that Cosmos knows.
KINDS = {
    "car": ("Car", 4.7, 1.88, 1.46),
    "suv": ("Car", 4.9, 1.98, 1.76),
    "pickup": ("Car", 5.7, 2.03, 1.90),
    "van": ("Car", 5.5, 2.05, 2.25),
    "truck": ("Truck", 9.0, 2.5, 3.4),
    "bus": ("Truck", 12.0, 2.55, 3.2),
    "motorcycle": ("Cyclist", 2.2, 0.85, 1.5),
    "bicycle": ("Cyclist", 1.8, 0.65, 1.7),
    "person": ("Pedestrian", 0.55, 0.6, 1.75),
    "child": ("Pedestrian", 0.45, 0.45, 1.2),
    "animal": ("Others", 1.0, 0.4, 0.7),
    "object": ("Others", 1.0, 1.0, 1.0),
}
MIDDLES = {
    "double_yellow": ("YELLOW", "SOLID_GROUP"),
    "yellow": ("YELLOW", "SOLID_SINGLE"),
    "dashed_yellow": ("YELLOW", "LONG_DASHED_SINGLE"),
    "white": ("WHITE", "SOLID_SINGLE"),
    "dashed_white": ("WHITE", "LONG_DASHED_SINGLE"),
}
EDGES = {"curb": "curb", "grass": "road_boundary", "barrier": "barrier", "fence": "fence", "wall": "wall"}
SIGNS = {
    "stop": "TRAFFIC_SIGN_REGULATORY_R1_STOP",
    "yield": "TRAFFIC_SIGN_REGULATORY_R1_YIELD",
    "no_entry": "TRAFFIC_SIGN_REGULATORY_R5_DO_NOT_ENTER",
    "speed_limit": "TRAFFIC_SIGN_REGULATORY_R2_SPEED_LIMIT",
    "pedestrian_crossing": "TRAFFIC_SIGN_WARNING_W11_PEDESTRIAN_CROSSING",
    "other": "OTHER",
}
LIGHTS = {"red": "red_solid", "yellow": "yellow_solid", "green": "green_solid", "off": "stateless"}


class SceneError(ValueError):
    """The form asks for something impossible. The message says what to change, for a person or a model."""


def need(ok, message):
    if not ok:
        raise SceneError(message)


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


class Road:
    """The middle line of the road as position, heading and height for any distance along it."""

    def __init__(self, form, reach):
        pieces = form.get("pieces") or [{"length_m": 400}]
        self.lane_m = float(form.get("lane_width_m", 3.5))
        self.ahead = int(form.get("lanes_ahead", 1))
        self.oncoming = int(form.get("lanes_oncoming", 1))
        self.median_m = float(form.get("median_m", 0.0))
        need(1 <= self.ahead <= 6 and 0 <= self.oncoming <= 6, "Use 1 to 6 lanes ahead and 0 to 6 oncoming lanes.")
        need(2.4 <= self.lane_m <= 5.0, "lane_width_m must be between 2.4 and 5.")
        ends, turns, climbs = [0.0], [], []
        for p in pieces:
            length, turn, climb = float(p["length_m"]), float(p.get("turn_deg", 0)), float(p.get("climb_m", 0))
            need(length >= 5, "Every road piece must be at least 5 m long.")
            radius = math.inf if turn == 0 else length / abs(math.radians(turn))
            need(
                radius > self.half_width + 3,
                f"A {abs(turn):g} degree bend over {length:g} m is too tight for this road. Make it longer.",
            )
            need(abs(climb) / length <= 0.2, "A road piece climbs more than 20 percent. Lower climb_m.")
            ends.append(ends[-1] + length)
            turns.append(turn)
            climbs.append(climb)
        self.s = np.arange(-BEHIND_M, max(reach, 0) + BEYOND_M + STEP, STEP)
        curve, slope = np.zeros_like(self.s), np.zeros_like(self.s)
        for a, b, turn, climb in zip(ends[:-1], ends[1:], turns, climbs, strict=True):
            inside = (self.s >= a) & (self.s < b)
            curve[inside], slope[inside] = math.radians(turn) / (b - a), climb / (b - a)
        # Real roads ease into a bend or a hill. A 12 m average keeps the total turn and climb.
        n = int(12 / STEP) | 1
        ease = lambda v: np.convolve(np.pad(v, n // 2, mode="edge"), np.ones(n) / n, mode="valid")  # noqa: E731
        curve, slope = ease(curve), ease(slope)
        run = lambda v: np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * STEP)]  # noqa: E731
        self.yaw, self.z = run(curve), run(slope)
        self.slope, self.curve = slope, curve
        self.x, self.y = run(np.cos(self.yaw)), run(np.sin(self.yaw))

    @property
    def half_width(self):
        return self.median_m / 2 + self.lane_m * max(self.ahead, self.oncoming)

    @property
    def left_m(self):
        return self.median_m / 2 + self.lane_m * self.oncoming

    @property
    def right_m(self):
        return self.median_m / 2 + self.lane_m * self.ahead

    def lane(self, number):
        """How far the middle of a lane lies to the left of the middle of the road."""
        n = int(number)
        need(n != 0 and -self.oncoming <= n <= self.ahead, f"Lane {n} does not exist on this road.")
        side = self.median_m / 2 + self.lane_m * (abs(n) - 0.5)
        return -side if n > 0 else side

    def at(self, s, left=0.0, up=0.0):
        """Points at distance s along the road and left of its middle. Accepts arrays."""
        s = np.asarray(s, float)
        need(s.min() >= self.s[0] - 1e-6 and s.max() <= self.s[-1] + 1e-6, "Something leaves the end of the road.")
        x, y, z, yaw = (np.interp(s, self.s, v) for v in (self.x, self.y, self.z, self.yaw))
        return np.stack([x - np.sin(yaw) * left, y + np.cos(yaw) * left, z + up], axis=-1)

    def heading(self, s):
        return np.interp(s, self.s, self.yaw), np.arctan(np.interp(s, self.s, self.slope))


def frame(position, yaw, pitch):
    """A 4x4 pose from a point, a heading and a climb angle. x points along the object."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    out = np.eye(4)
    out[:3, 0] = cy * cp, sy * cp, sp
    out[:3, 1] = -sy, cy, 0
    out[:3, 2] = -cy * sp, -sy * sp, cp
    out[:3, 3] = position
    return out


def drive(item, start_s, start_left, road, times, direction=1):
    """Distance and sideways position at each time, from a start speed and a list of moves."""
    v0 = float(item.get("speed_kmh", 0)) / 3.6
    need(0 <= v0 <= 60, "speed_kmh must be between 0 and 216.")
    speed, left, now_v, now_left = np.full_like(times, v0), np.full_like(times, start_left), v0, start_left
    busy = {"speed": -math.inf, "lane": -math.inf}
    for move in sorted(item.get("moves", []), key=lambda m: float(m["at_s"])):
        at = float(move["at_s"])
        for what in ("speed", "lane"):
            key = {"speed": "speed_kmh", "lane": "to_lane"}[what]
            if key not in move:
                continue
            need(at >= busy[what] - 1e-6, f"Two {what} moves overlap at {at:g} s. Start the second one later.")
            if what == "speed":
                goal = float(move[key]) / 3.6
                need(0 <= goal <= 60, "speed_kmh must be between 0 and 216.")
                over = float(move.get("over_s", max(abs(goal - now_v) / 2.5, 0.5)))
                need(over > 0, "over_s must be above zero.")
                hardest = 1.875 * abs(goal - now_v) / over  # peak of the smooth curve
                need(
                    hardest <= 11.5,
                    f"The speed change at {at:g} s needs {hardest:.0f} m/s2, more than tyres can give. "
                    f"Use over_s of at least {1.875 * abs(goal - now_v) / 9:.1f}.",
                )
                speed += (goal - now_v) * smooth((times - at) / over)
                now_v = goal
            else:
                goal = road.lane(move[key])
                over = float(move.get("over_s", 3.0))
                need(over >= 1, "A lane change needs over_s of at least 1.")
                left += (goal - now_left) * smooth((times - at) / over)
                now_left = goal
            busy[what] = at + over
    speed = np.maximum(speed, 0)
    gone = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2 / FPS)]
    return start_s + direction * gone, left, speed


@dataclass
class Thing:
    name: str
    kind: str
    look: str
    sketch: str
    size: tuple
    poses: np.ndarray  # [frames, 4, 4], middle of the box
    moving: bool
    along: np.ndarray = None
    left: np.ndarray = None


@dataclass
class World:
    form: dict
    road: Road
    times: np.ndarray
    ego: np.ndarray  # [frames, 4, 4], rear axle on the ground
    speed: np.ndarray
    things: list
    lines: list = field(default_factory=list)  # (points, colour, style)
    edges: list = field(default_factory=list)  # (points, type)
    crossings: list = field(default_factory=list)  # polygons
    stops: list = field(default_factory=list)  # lines across the road
    poles: list = field(default_factory=list)
    signs: list = field(default_factory=list)  # (corners, sign class, pose, size, kind)
    lights: list = field(default_factory=list)  # (corners, state per frame, pose, size)
    to_world: np.ndarray = None  # road frame to world frame

    @property
    def frames(self):
        return len(self.times)


def corners(pose, size):
    """Eight corners of a box in the order NVIDIA uses for signs and lights. Local x faces the viewer."""
    a, b, c = (v / 2 for v in size)
    local = [[-a, -b, -c], [-a, b, -c], [a, b, -c], [a, -b, -c], [-a, -b, c], [-a, b, c], [a, b, c], [a, -b, c]]
    return np.array(local) @ pose[:3, :3].T + pose[:3, 3]


def frame_count(seconds):
    """Cosmos draws one frame and then blocks of twelve."""
    return 1 + 12 * max(1, round(float(seconds) * FPS / 12))


def _states(plan, times):
    plan = plan if isinstance(plan, list) else [{"from_s": 0, "color": plan}]
    states = ["unknown"] * len(times)
    for part in sorted(plan, key=lambda p: float(p["from_s"])):
        need(part["color"] in LIGHTS, f"A traffic light can be {', '.join(LIGHTS)}, not {part['color']}.")
        for i, t in enumerate(times):
            if t >= float(part["from_s"]) - 1e-9:
                states[i] = LIGHTS[part["color"]]
    return states


def build(form):
    times = np.arange(frame_count(form.get("seconds", 10))) / FPS
    need(1 <= times[-1] <= 60, "seconds must be between 1 and 60.")
    me, spec = form.get("me", {}), form.get("road", {})
    draft = Road(spec, 0)
    # Our own path first, so that the road can be made long enough.
    s, left, speed = drive(me, 0.0, draft.lane(me.get("lane", 1)), draft, times)
    road = Road(spec, float(s[-1]))
    yaw, pitch = road.heading(s)
    drift = np.arctan2(np.gradient(left), np.maximum(np.gradient(s), 1e-3)) * (speed > 0.3)
    at = road.at(s, left)
    ego = np.stack([frame(p, a + d, c) for p, a, d, c in zip(at, yaw, drift, pitch, strict=True)])
    into = np.linalg.inv(ego[0])
    things, names = [], set()
    for item in form.get("others", []):
        things.append(_thing(item, road, times, names))
    world = World(form, road, times, into @ ego, speed, things, to_world=into)
    _road_paint(world, spec)
    _furniture(world, spec)
    for t in things:
        t.poses = into @ t.poses
    check(world, s, left)
    return world


def _thing(item, road, times, names):
    name, kind = str(item.get("name", "")), item.get("kind", "car")
    need(name and name not in names, f"Every item in others needs its own name (problem: '{name}').")
    names.add(name)
    need(kind in KINDS, f"{name}: kind must be one of {', '.join(KINDS)}.")
    sketch, *size = KINDS[kind]
    size = tuple(float(v) for v in item.get("size_m", size))
    need(len(size) == 3 and min(size) > 0.1 and max(size) < 30, f"{name}: size_m needs length, width and height.")
    ahead = float(item.get("ahead_m", 20))
    try:
        if "crosses_from" in item:
            along, left, yaw, pitch = _crossing(item, road, times, ahead)
        else:
            along, left, yaw, pitch = _along(item, road, times, ahead, size)
    except SceneError as e:
        raise SceneError(f"{name}: {e}") from None
    ground = road.at(along, left)
    poses = []
    for p, a, c in zip(ground, yaw, pitch, strict=True):
        pose = frame(p, a, c)
        pose[:3, 3] += pose[:3, 2] * size[2] / 2
        poses.append(pose)
    moved = float(np.ptp(along) + np.ptp(left)) > 0.05
    return Thing(name, kind, str(item.get("look", kind)), sketch, size, np.stack(poses), moved, along, left)


def _along(item, road, times, ahead, size):
    """Something that follows the road, or is parked beside it."""
    if "beside" in item:
        need(item["beside"] in ("left", "right"), "beside must be left or right.")
        gap = float(item.get("gap_m", 0.3)) + size[1] / 2
        inside = not item.get("off_road", False)
        side = road.left_m if item["beside"] == "left" else -road.right_m
        left0 = side - math.copysign(gap, side) if inside else side + math.copysign(gap, side)
        towards = item["beside"] == "left" and road.oncoming > 0
    else:
        lane = item.get("lane", 1)
        left0, towards = road.lane(lane), int(lane) < 0
    towards = bool(item.get("faces_us", towards))
    way = -1 if towards else 1
    along, left, speed = drive(item, ahead + AXLE_TO_CENTRE, left0, road, times, way)
    need(along.min() > -BEHIND_M + 5, "It ends up too far behind us. Start it closer or make it slower.")
    yaw, pitch = road.heading(along)
    drift = np.arctan2(np.gradient(left), np.maximum(np.abs(np.gradient(along)), 1e-3)) * (speed > 0.3)
    return (along, left, yaw + drift, pitch) if way > 0 else (along, left, yaw + math.pi - drift, -pitch)


def _crossing(item, road, times, ahead):
    """Something that crosses the road from one side to the other."""
    side = item["crosses_from"]
    need(side in ("left", "right"), "crosses_from must be left or right.")
    walk = float(item.get("speed_kmh", 5)) / 3.6
    start, stop = float(item.get("start_s", 0)), float(item.get("stop_after_m", 1e9))
    from_edge = float(item.get("from_edge_m", 1.5))
    begin = road.left_m + from_edge if side == "left" else -road.right_m - from_edge
    end = -road.right_m - from_edge if side == "left" else road.left_m + from_edge
    way = math.copysign(1.0, end - begin)
    gone = np.minimum(np.clip(times - start, 0, None) * walk, min(abs(end - begin), stop))
    along = np.full_like(times, ahead + AXLE_TO_CENTRE)
    yaw, _ = road.heading(along)
    return along, begin + way * gone, yaw + way * math.pi / 2, np.zeros_like(times)


def _road_paint(world, spec):
    road, into = world.road, world.to_world
    s = np.arange(road.s[0], road.s[-1] + 1e-6, 2.0)
    put = lambda left, up=0.0, part=s: road.at(part, left, up) @ into[:3, :3].T + into[:3, 3]  # noqa: E731
    white = (spec.get("lane_lines", "dashed") == "solid" and "SOLID_SINGLE") or "LONG_DASHED_SINGLE"
    half = road.median_m / 2
    if spec.get("lane_lines", "dashed") != "none":
        for n in range(1, road.ahead):
            world.lines.append((put(-half - n * road.lane_m), "WHITE", white))
        for n in range(1, road.oncoming):
            world.lines.append((put(half + n * road.lane_m), "WHITE", white))
    middle = spec.get("middle", "double_yellow" if road.oncoming else "none")
    need(middle in (*MIDDLES, "none", "median"), f"middle must be one of {', '.join(MIDDLES)}, median or none.")
    if road.median_m > 0:
        for left in (half, -half):
            world.edges.append((put(left, 0.12), "curb"))
    elif middle in MIDDLES and road.oncoming:
        world.lines.append((put(0.0), *MIDDLES[middle]))
    edge = spec.get("edge", "curb")
    need(edge in EDGES, f"edge must be one of {', '.join(EDGES)}.")
    up = {"curb": 0.12, "barrier": 0.7, "fence": 1.0, "wall": 1.0}.get(edge, 0.0)
    for left in (road.left_m, -road.right_m):
        inner = left - math.copysign(0.25, left)
        if spec.get("edge_lines", edge != "curb"):
            world.lines.append((put(inner), "WHITE", "SOLID_SINGLE"))
        world.edges.append((put(left, up), EDGES[edge]))
    for c in spec.get("crosswalks", []):
        at, wide = float(c["at_m"]) + AXLE_TO_CENTRE, float(c.get("width_m", 3.0))
        ends = [(at, road.left_m), (at, -road.right_m), (at + wide, -road.right_m), (at + wide, road.left_m)]
        world.crossings.append(np.array([put(left, 0.0, np.array([a]))[0] for a, left in ends]))
    for at in spec.get("stop_lines_at_m", []):
        a = np.array([float(at) + AXLE_TO_CENTRE])
        world.stops.append(np.array([put(-half, 0.0, a)[0], put(-road.right_m, 0.0, a)[0]]))


def _stand(world, at, left, up):
    """A pose facing traffic that comes our way."""
    yaw, _ = world.road.heading(at)
    point = world.road.at(np.array([at]), left, up)[0]
    return world.to_world @ frame(point, float(yaw) + math.pi, 0.0)


def _pole(world, at, left, height):
    foot, top = (world.road.at(np.array([at]), left, up)[0] for up in (0.0, height))
    turn = world.to_world
    world.poles.append(np.array([foot, top]) @ turn[:3, :3].T + turn[:3, 3])


def _furniture(world, spec):
    road = world.road
    side = lambda item, off: road.left_m + off if item.get("side", "right") == "left" else -road.right_m - off  # noqa: E731
    for item in spec.get("signs", []):
        need(item.get("kind") in SIGNS, f"A sign must be one of {', '.join(SIGNS)}.")
        at, left, size = float(item["at_m"]) + AXLE_TO_CENTRE, side(item, 0.7), (0.05, 0.75, 0.75)
        pose = _stand(world, at, left, 2.4)
        world.signs.append((corners(pose, size), SIGNS[item["kind"]], pose, size, item["kind"]))
        _pole(world, at + 0.08, left, 2.7)
    for item in spec.get("traffic_lights", []):
        at, states = float(item["at_m"]) + AXLE_TO_CENTRE, _states(item.get("states", "green"), world.times)
        size, pole = (0.3, 0.36, 1.05), side(item, 0.8)
        spots = [(pole, 3.0)] + ([(-road.right_m / 2, 5.6)] if item.get("overhead", True) else [])
        for left, up in spots:
            pose = _stand(world, at, left, up)
            world.lights.append((corners(pose, size), states, pose, size))
        _pole(world, at + 0.3, pole, 6.0)
    every = float(spec.get("lamps_every_m", 0))
    if every:
        need(every >= 10, "lamps_every_m must be at least 10.")
        for i, at in enumerate(np.arange(road.s[0] + 5, road.s[-1] - 5, every)):
            _pole(world, float(at), road.left_m + 0.8 if i % 2 else -road.right_m - 0.8, 8.0)


def footprint(pose, size):
    a, b = size[0] / 2, size[1] / 2
    local = np.array([[a, b], [a, -b], [-a, -b], [-a, b]])
    return local @ pose[:2, :2].T + pose[:2, 3]


def apart(p, q):
    """Whether two rectangles do not touch, and by how much at least."""
    best = -math.inf
    for shape in (p, q):
        for i in range(4):
            edge = shape[(i + 1) % 4] - shape[i]
            axis = np.array([-edge[1], edge[0]]) / max(np.hypot(*edge), 1e-9)
            a, b = p @ axis, q @ axis
            best = max(best, a.min() - b.max(), b.min() - a.max())
    return best


def check(world, s, left):
    """Refuse contacts nobody asked for, and items that start outside the road's length."""
    ours = world.ego.copy()
    ours[:, :3, 3] += world.ego[:, :3, 0] * AXLE_TO_CENTRE
    paths = [("our car", OURS, ours)] + [(t.name, t.size, t.poses) for t in world.things]
    allowed = {frozenset(pair) for pair in world.form.get("may_touch", [])}
    for i, (a, size_a, pa) in enumerate(paths):
        for b, size_b, pb in paths[i + 1 :]:
            if frozenset((a, b)) in allowed:
                continue
            reach = (math.hypot(*size_a[:2]) + math.hypot(*size_b[:2])) / 2
            near = np.linalg.norm(pa[:, :2, 3] - pb[:, :2, 3], axis=1) < reach
            for k in np.flatnonzero(near)[::1]:
                if abs(pa[k, 2, 3] - pb[k, 2, 3]) > (size_a[2] + size_b[2]) / 2 + 1:
                    continue
                if apart(footprint(pa[k], size_a), footprint(pb[k], size_b)) < 0:
                    raise SceneError(
                        f"{a} and {b} touch at {world.times[k]:.1f} s. Change a distance, speed or time, "
                        f'or add ["{a}", "{b}"] to may_touch if the crash is wanted.'
                    )
