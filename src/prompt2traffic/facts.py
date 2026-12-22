"""What a camera really sees, in words. This is what the prompt writer is allowed to talk about."""

from __future__ import annotations

import re

import numpy as np

from prompt2traffic.world import AXLE_TO_CENTRE

SIDES = ("far left", "left", "centre", "right", "far right")


def parts(world, about=3.3):
    """Equal time ranges of roughly three seconds, as Cosmos's own training captions use."""
    end = float(world.times[-1])
    n = max(1, round(end / about))
    return [(round(end * i / n, 1), round(end * (i + 1) / n, 1)) for i in range(n)]


def _seen(world, camera, thing, i):
    """Where the item is in the picture at frame i, or None when out of view."""
    into = np.linalg.inv(world.ego[i] @ camera.pose)
    a, b, c = (v / 2 for v in thing.size)
    box = np.array([[x, y, z] for x in (-a, 0, a) for y in (-b, b) for z in (-c, c)])
    local = (box @ thing.poses[i][:3, :3].T + thing.poses[i][:3, 3]) @ into[:3, :3].T + into[:3, 3]
    pixels, front = camera.project(local, (1.0, 1.0))
    inside = front & (pixels > 0).all(1) & (pixels < 1).all(1)
    if inside.sum() < 2:
        return None
    x = float(np.clip(pixels[front, 0].mean(), 0, 0.999))
    away = float(np.linalg.norm(thing.poses[i][:2, 3] - (world.ego[i] @ [AXLE_TO_CENTRE, 0, 0, 1])[:2]))
    return SIDES[int(x * 5)], away, float(np.ptp(pixels[front, 0]))


def _where(world, thing, i):
    road, left = world.road, thing.left[i]
    if left > road.left_m or left < -road.right_m:
        return "beside the road"
    side = road.median_m / 2
    lane = int((abs(left) - side) // road.lane_m) + 1 if abs(left) > side else 0
    if lane == 0:
        return "on the middle of the road"
    if left > 0:
        return "in the oncoming lanes" if road.oncoming > 1 else "in the oncoming lane"
    ours = world.form.get("me", {}).get("lane", 1)
    return "in our lane" if lane == ours else f"in the lane to our {'left' if lane < ours else 'right'}"


def _far(m):
    return "very close" if m < 9 else "close" if m < 18 else "some way off" if m < 45 else "far away"


def describe(world, camera):
    """Facts for one camera, as text blocks per time range."""
    out = []
    for start, end in parts(world):
        frames = np.flatnonzero((world.times >= start - 1e-6) & (world.times <= end + 1e-6))[::6]
        lines = []
        for t in world.things:
            views = [(i, _seen(world, camera, t, i)) for i in frames]
            views = [(i, v) for i, v in views if v and (v[2] > 0.008)]
            if not views:
                continue
            (i, a), (k, b) = views[0], views[-1]
            text = f"{t.look} ({t.name}): {_where(world, t, i)}, {_far(a[1])}, {a[0]} of the picture"
            now = f"{_where(world, t, k)}, {_far(b[1])}, {b[0]} of the picture"
            if now != text.split(": ", 1)[1]:
                text += f"; by the end {now}"
            grow = b[1] - a[1]
            text += "; getting closer" if grow < -2 else "; getting further away" if grow > 2 else "; same distance"
            if not t.moving:
                text += "; standing still"
            lines.append("- " + text)
        slower = world.speed[frames[-1]] - world.speed[frames[0]]
        pace = "slows down" if slower < -1 else "speeds up" if slower > 1 else "keeps a steady speed"
        if world.speed[frames].max() < 0.3:
            pace = "stands still"
        lines.insert(0, f"- the camera car {pace}")
        out.append(f"[{start:.1f}s-{end:.1f}s]\n" + "\n".join(lines))
    return "\n".join([_road(world), *out])


def _road(world):
    spec, road = world.form.get("road", {}), world.road
    turns = [float(p.get("turn_deg", 0)) for p in spec.get("pieces", [])]
    bends = ["left" if t > 0 else "right" for t in turns if abs(t) > 4]
    shape = f"it bends to the {' and then to the '.join(bends)} further on" if bends else "it runs straight"
    climb = sum(float(p.get("climb_m", 0)) for p in spec.get("pieces", []))
    shape += " and climbs" if climb > 2 else " and drops" if climb < -2 else ""
    middle = "a raised median" if road.median_m else spec.get("middle", "double_yellow").replace("_", " ") + " line"
    text = [
        f"ROAD: {road.ahead} lane(s) our way, {road.oncoming} oncoming, {shape}; {middle} in the middle; "
        f"{spec.get('edge', 'curb')} at the edge"
    ]
    for key, word in (
        ("crosswalks", "a painted crosswalk"),
        ("signs", "a road sign"),
        ("traffic_lights", "traffic lights"),
    ):
        for item in spec.get(key, []):
            kind = f" ({item['kind'].replace('_', ' ')})" if "kind" in item else ""
            text.append(f"- {word}{kind} further along the road")
    if spec.get("lamps_every_m"):
        text.append("- street lamps along both sides")
    return "\n".join(text)


def problems(text, world, camera):
    """Mechanical checks on a finished prompt. An empty list means it may be used."""
    out, ranges = [], parts(world)
    found = [(float(a), float(b)) for a, b in re.findall(r"\[(\d+\.\d)s-(\d+\.\d)s\]:", text)]
    if found != ranges:
        out.append(f"Use exactly these time ranges: {', '.join(f'[{a}s-{b}s]:' for a, b in ranges)}")
    words = len(re.sub(r"\[[^\]]*\]:", "", text).split())
    if not 200 <= words <= 420:
        out.append(f"Write 220 to 380 words. This has {words}.")
    lights = world.form.get("road", {}).get("traffic_lights")
    for word, allowed in ((r"traffic (light|signal)s?", bool(lights)), (r"roadworks?|construction", False)):
        if not allowed and re.search(word, text, re.I):
            out.append(f"Remove '{re.search(word, text, re.I)[0]}': it is not in the scene.")
    for word in ("sketch", "bounding box", "photorealistic", "4k", "stunning", "prompt", *RESERVED):
        if re.search(rf"\b{word}\b", text, re.I):
            out.append(f"Remove the word '{word}'.")
    facts, body = describe(world, camera), re.sub(r"camera car", "", text, flags=re.I)
    for t in world.things:
        if f"({t.name})" not in facts:
            continue
        words = [w for w in re.findall(r"[a-z]{3,}", f"{t.look} {t.name}".lower()) if w in NOUNS] or [t.kind]
        words += next((group for group in SAME if set(group) & set(words)), ())
        if not re.search(rf"\b({'|'.join(words)})s?\b", body, re.I):
            out.append(f"Mention the {t.name} ({t.look}).")
    return out


# NVIDIA's servers add these themselves and refuse a text that already has them.
RESERVED = ("camera_view", "the video is captured from", "this video is of", "seconds long and is of")
SAME = (("person", "pedestrian", "walker", "man", "woman"), ("child", "boy", "girl"), ("bicycle", "bike", "cyclist"))
SAME += (("taxi", "cab"), ("truck", "lorry"), ("bus", "coach"))
NOUNS = set(
    "taxi cab car sedan hatchback coupe suv jeep pickup truck lorry van bus coach tram motorcycle scooter bike "
    "bicycle cyclist rider person man woman child boy girl worker officer walker pedestrian dog cat deer horse cow "
    "sheep goose duck moose elk ball box sofa mattress ladder barrel tyre crate suitcase trailer tractor ambulance".split()
)
