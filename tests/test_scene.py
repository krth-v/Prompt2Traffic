"""The scene builder, cameras, sketch and prompt checks."""

import copy
import json
import math
import unittest
from pathlib import Path

import numpy as np

from prompt2traffic import cameras, facts, form, sketch, world

ROOT = Path(__file__).resolve().parents[1]
TAXI = json.loads((ROOT / "examples/taxi-in-the-rain.json").read_text())
PROMPT = (ROOT / "tests/taxi-prompt.txt").read_text()
PLAIN = {"seconds": 4, "road": {"lanes_ahead": 2, "lanes_oncoming": 1}, "me": {"lane": 1, "speed_kmh": 36}}


def scene(**changes):
    return {**copy.deepcopy(PLAIN), **changes}


class Builder(unittest.TestCase):
    def test_we_start_at_the_origin_and_drive_the_right_distance(self):
        w = world.build(scene())
        np.testing.assert_allclose(w.ego[0], np.eye(4), atol=1e-9)
        self.assertAlmostEqual(w.ego[-1][0, 3], 10 * w.times[-1], places=3)
        self.assertEqual((w.frames - 1) % 12, 0)

    def test_positive_turns_go_left_and_climbs_go_up(self):
        bend = [{"length_m": 20}, {"length_m": 60, "turn_deg": 45, "climb_m": 3}, {"length_m": 200}]
        w = world.build(scene(seconds=10, road={"pieces": bend}, me={"speed_kmh": 40}))
        self.assertGreater(w.ego[-1][1, 3], 20)
        self.assertAlmostEqual(math.degrees(math.atan2(w.ego[-1][1, 0], w.ego[-1][0, 0])), 45, delta=1.5)
        self.assertAlmostEqual(w.ego[-1][2, 3], 3, delta=0.2)

    def test_lanes_are_on_the_right_side(self):
        w = world.build(
            scene(others=[{"name": "r", "lane": 2, "ahead_m": 20}, {"name": "o", "lane": -1, "ahead_m": 40}])
        )
        right, oncoming = w.things
        self.assertAlmostEqual(right.poses[0][1, 3], -3.5, places=3)
        self.assertAlmostEqual(oncoming.poses[0][1, 3], 3.5, places=3)
        self.assertAlmostEqual(right.poses[0][0, 3], 20 + world.AXLE_TO_CENTRE, places=3)
        self.assertGreater(right.poses[0][0, 0], 0.99)
        self.assertLess(oncoming.poses[0][0, 0], -0.99)

    def test_oncoming_cars_come_closer(self):
        w = world.build(scene(others=[{"name": "o", "lane": -1, "ahead_m": 90, "speed_kmh": 36}]))
        self.assertAlmostEqual(w.things[0].poses[0][0, 3] - w.things[0].poses[-1][0, 3], 10 * w.times[-1], places=2)

    def test_moves_reach_their_goal(self):
        moves = [{"at_s": 0.5, "to_lane": 2, "over_s": 2}, {"at_s": 0.5, "speed_kmh": 18, "over_s": 2}]
        w = world.build(scene(others=[{"name": "c", "lane": 1, "ahead_m": 25, "speed_kmh": 36, "moves": moves}]))
        c = w.things[0]
        self.assertAlmostEqual(c.poses[-1][1, 3], -3.5, places=3)
        self.assertAlmostEqual(c.along[-1] - c.along[-31], 5.0, places=2)

    def test_boxes_stand_on_the_road_on_hills(self):
        hill = {"pieces": [{"length_m": 300, "climb_m": 24}]}
        w = world.build(scene(road=hill, others=[{"name": "c", "lane": 1, "ahead_m": 30, "speed_kmh": 36}]))
        c = w.things[0]
        for i in (0, w.frames - 1):
            bottom = c.poses[i][:3, 3] - c.poses[i][:3, 2] * c.size[2] / 2
            ground = w.road.at(c.along[i], c.left[i]) @ w.to_world[:3, :3].T + w.to_world[:3, 3]
            np.testing.assert_allclose(bottom, ground, atol=1e-6)

    def test_impossible_scenes_say_what_to_change(self):
        car = {"name": "c", "lane": 1, "ahead_m": 12, "speed_kmh": 36}
        for change, words in (
            (dict(others=[{**car, "speed_kmh": 0}]), "touch"),
            (dict(others=[{**car, "lane": 5}]), "Lane 5"),
            (dict(others=[car, car]), "own name"),
            (dict(others=[{**car, "kind": "ufo"}]), "kind must be"),
            (dict(others=[{**car, "moves": [{"at_s": 1, "speed_kmh": 0, "over_s": 0.5}]}]), "tyres"),
            (dict(road={"pieces": [{"length_m": 8, "turn_deg": 90}]}), "too tight"),
            (dict(others=[{**car, "moves": [{"at_s": 1, "to_lane": 2}, {"at_s": 2, "to_lane": 1}]}]), "overlap"),
        ):
            with self.subTest(words), self.assertRaisesRegex(world.SceneError, words):
                world.build(scene(**change))

    def test_the_form_check_names_the_wrong_field(self):
        good = json.loads((ROOT / "examples/taxi-in-the-rain.json").read_text())
        self.assertEqual(form.build(good).frames, 301)
        for change, words in (
            (dict(seconds="ten"), "seconds"),
            (dict(weather="rain"), "weather"),
            (dict(others=[{"name": "c", "kind": "car", "look": "red car"}]), "ahead_m"),
        ):
            with self.subTest(words), self.assertRaisesRegex(world.SceneError, words):
                form.build({**good, **change})

    def test_a_wanted_crash_is_allowed(self):
        car = {"name": "c", "lane": 1, "ahead_m": 12, "speed_kmh": 0}
        world.build(scene(others=[car], may_touch=[["our car", "c"]]))

    def test_people_cross_from_the_side_they_were_given(self):
        walk = {"name": "p", "kind": "person", "crosses_from": "right", "ahead_m": 60, "speed_kmh": 6}
        w = world.build(scene(others=[walk]))
        self.assertLess(w.things[0].left[0], -w.road.right_m)
        self.assertGreater(w.things[0].left[-1], w.things[0].left[0] + 5)

    def test_traffic_lights_change_on_time(self):
        plan = [{"from_s": 0, "color": "red"}, {"from_s": 2, "color": "green"}]
        w = world.build(scene(road={"traffic_lights": [{"at_m": 50, "states": plan}]}))
        states = w.lights[0][1]
        self.assertEqual((states[0], states[59], states[60]), ("red_solid", "red_solid", "green_solid"))


class Lenses(unittest.TestCase):
    def test_every_trained_camera_loads_and_sees_its_own_axis(self):
        for name in cameras.RIG:
            try:
                c = cameras.trained(name)
            except ValueError:
                self.assertIn("fisheye", name)
                continue
            pixel, seen = c.project([[0, 0, 10]], c.lens[:2])
            self.assertTrue(seen[0])
            np.testing.assert_allclose(pixel[0], c.lens[2:], atol=1e-6)

    def test_front_camera_sees_120_degrees(self):
        c = cameras.trained(cameras.FRONT)
        a = math.radians(59)
        pixel, seen = c.project([[math.sin(a), 0, math.cos(a)]], (1, 1))
        self.assertTrue(seen[0])
        self.assertAlmostEqual(pixel[0][0], 0.99, delta=0.03)

    def test_own_cameras_look_where_told(self):
        c = cameras.custom(dict(name="x", yaw_deg=90, pitch_deg=0, fov_deg=90))
        np.testing.assert_allclose(c.pose[:3, 2], [0, 1, 0], atol=1e-9)
        self.assertGreater(cameras.custom(dict(name="x", pitch_deg=20)).pose[2, 2], 0.3)
        self.assertEqual(cameras.nearest(c), "camera_cross_left_120fov")


class Sketch(unittest.TestCase):
    def test_the_taxi_is_drawn_where_it_should_be(self):
        w = world.build(TAXI)
        image = np.asarray(sketch.draw(w, cameras.trained(cameras.FRONT), 0))
        blue = (image == [126, 206, 255]).all(-1)
        self.assertGreater(blue[:, :640].sum(), 5000)


class Words(unittest.TestCase):
    def setUp(self):
        self.w, self.c = world.build(TAXI), cameras.trained(cameras.FRONT)
        self.good = PROMPT

    def test_a_good_prompt_passes(self):
        self.assertEqual(facts.problems(self.good, self.w, self.c), [])

    def test_broken_prompts_are_caught(self):
        for change, words in (
            (self.good.replace("taxi", "thing").replace("yellow", "grey"), "Mention the taxi"),
            (self.good + " A traffic light turns red.", "traffic light"),
            (self.good.replace("[3.3s-6.7s]", "[3.0s-6.0s]"), "time ranges"),
            ("[0.0s-3.3s]: Rain.", "words"),
        ):
            with self.subTest(words):
                self.assertIn(words, " ".join(facts.problems(change, self.w, self.c)))

    def test_facts_only_name_what_the_camera_sees(self):
        rear = facts.describe(self.w, cameras.trained("camera_rear_tele_30fov"))
        self.assertNotIn("(delivery van)", rear)
        self.assertIn("(taxi)", facts.describe(self.w, self.c))


if __name__ == "__main__":
    unittest.main()
