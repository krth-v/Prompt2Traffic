"""The scene form: what a scene may contain, and a check that explains every mistake."""

from __future__ import annotations

from jsonschema import Draft202012Validator

from prompt2traffic import world


def _object(required=(), **properties):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def _list(items):
    return dict(type="array", items=items)


NUMBER, TEXT, YES_NO = {"type": "number"}, {"type": "string"}, {"type": "boolean"}
SIDE = {"enum": ["left", "right"]}
MOVE = _object(("at_s",), at_s=NUMBER, speed_kmh=NUMBER, to_lane={"type": "integer"}, over_s=NUMBER)
LIGHT = _object(("from_s", "color"), from_s=NUMBER, color={"enum": list(world.LIGHTS)})
ROAD = _object(
    ("lanes_ahead", "lanes_oncoming", "edge", "pieces"),
    lanes_ahead={"type": "integer", "minimum": 1, "maximum": 6},
    lanes_oncoming={"type": "integer", "minimum": 0, "maximum": 6},
    lane_width_m=NUMBER,
    median_m=NUMBER,
    middle={"enum": [*world.MIDDLES, "none"]},
    lane_lines={"enum": ["dashed", "solid", "none"]},
    edge={"enum": list(world.EDGES)},
    edge_lines=YES_NO,
    sidewalk_m=NUMBER,
    lamps_every_m=NUMBER,
    pieces=_list(_object(("length_m",), length_m=NUMBER, turn_deg=NUMBER, climb_m=NUMBER)),
    crosswalks=_list(_object(("at_m",), at_m=NUMBER, width_m=NUMBER)),
    stop_lines_at_m=_list(NUMBER),
    signs=_list(_object(("at_m", "kind"), at_m=NUMBER, kind={"enum": list(world.SIGNS)}, side=SIDE)),
    traffic_lights=_list(_object(("at_m", "states"), at_m=NUMBER, states=_list(LIGHT), side=SIDE, overhead=YES_NO)),
)
OTHER = _object(
    ("name", "kind", "look", "ahead_m"),
    name=TEXT,
    kind={"enum": list(world.KINDS)},
    look=TEXT,
    ahead_m=NUMBER,
    lane={"type": "integer"},
    speed_kmh=NUMBER,
    moves=_list(MOVE),
    beside=SIDE,
    gap_m=NUMBER,
    off_road=YES_NO,
    faces_us=YES_NO,
    crosses_from=SIDE,
    start_s=NUMBER,
    from_edge_m=NUMBER,
    stop_after_m=NUMBER,
    size_m=dict(type="array", items=NUMBER, minItems=3, maxItems=3),
)
LOOK = _object(
    ("time_of_day", "weather", "road_condition", "setting"),
    time_of_day=TEXT, weather=TEXT, road_condition=TEXT, setting=TEXT,
)  # fmt: skip
WRITTEN = _object(
    ("title", "seconds", "road", "me", "others", "look"),
    title=TEXT,
    seconds=dict(type="number", minimum=2, maximum=30),
    road=ROAD,
    me=_object(("lane", "speed_kmh"), lane={"type": "integer", "minimum": 1}, speed_kmh=NUMBER, moves=_list(MOVE)),
    others=_list(OTHER),
    look=LOOK,
    may_touch=_list(dict(type="array", items=TEXT, minItems=2, maxItems=2)),
)
CAMERA = _object(
    ("name",), name=TEXT, forward_m=NUMBER, left_m=NUMBER, up_m=NUMBER, yaw_deg=NUMBER, pitch_deg=NUMBER,
    roll_deg=NUMBER, fov_deg=NUMBER,
)  # fmt: skip
# The language model fills in WRITTEN. The program adds the cameras.
FULL = {**WRITTEN, "properties": {**WRITTEN["properties"], "cameras": _list({"anyOf": [TEXT, CAMERA]}), "seed": NUMBER}}


def build(form):
    """The scene as exact 3D, or a SceneError that says what to change."""
    wrong = sorted(Draft202012Validator(FULL).iter_errors(form), key=lambda e: list(map(str, e.absolute_path)))
    if wrong:
        lines = [f"{'.'.join(map(str, e.absolute_path)) or 'the form'}: {e.message}" for e in wrong[:6]]
        raise world.SceneError("The form has mistakes. " + " | ".join(line[:300] for line in lines))
    return world.build(form)
