"""Regression tests for ARS lane following. No hardware or network."""
from math import pi, radians
import unittest

import numpy as np

from sim import scene
from sim.rl.course import A, B, LENGTH, R, Lap, clearance, distance, features
from sim.rl.drive import Car, INITIAL, MAX_ANGLE, SLEW, steer
from sim.rl.evaluate import POLICY, load_policy, run
from sim.rl.train import rollout
from sim.rl.vision import Localizer
from sim.track.build import BLACK, CENTER_Y, CHECKER_X, PITCH, START_Y
import mujoco as mj


class LaneTest(unittest.TestCase):
    def test_lane_and_footprint(self):
        self.assertAlmostEqual(R, .9225)
        self.assertAlmostEqual(LENGTH, 4*(2.4675 + .9675) + 2*pi*.9225, places=6)
        bottom = 2*CENTER_Y - START_Y
        self.assertAlmostEqual(distance(0, bottom), 0.)
        self.assertAlmostEqual(distance(0, bottom - PITCH), PITCH)
        self.assertLess(clearance((0, bottom - PITCH, 0)), 0.)
        self.assertGreater(clearance((0, START_Y, pi)), .05)
        self.assertLess(clearance((0, START_Y + .08, pi)), 0.)
        # Front overhang can leave the lane even if the rear axle is centred.
        self.assertLess(clearance((-A-.135, CENTER_Y + B + R, pi)), 0.)
        self.assertAlmostEqual(distance(-A-R, CENTER_Y), 0.)
        self.assertAlmostEqual(distance(0, START_Y + BLACK/2), BLACK/2)

    def test_directed_gates(self):
        lap = Lap()
        right = (CHECKER_X + .05, START_Y)
        left = (CHECKER_X - .05, START_Y)
        self.assertFalse(lap.update(left, right, 1))
        self.assertIsNone(lap.start)
        self.assertFalse(lap.update(right, left, 2))
        self.assertFalse(lap.update(right, left, 3))
        self.assertEqual(lap.gate, 1)
        self.assertFalse(lap.update((-3.39, .2), (-3.39, .1), 4))
        self.assertFalse(lap.update((-.1, -1.72), (.1, -1.72), 5))
        self.assertFalse(lap.update((3.39, .1), (3.39, .2), 6))
        self.assertTrue(lap.update(right, left, 7))
        self.assertEqual((lap.start, lap.finish), (2, 7))

    def test_observation_and_limits(self):
        np.testing.assert_allclose(features((0, START_Y, pi)), 0., atol=1e-12)
        pose = (-A, START_Y + .035, pi - radians(3))
        self.assertAlmostEqual(steer(INITIAL, pose, 0.), SLEW)
        self.assertAlmostEqual(steer((10, 0, 0, 0), pose, .40), MAX_ANGLE)

    def test_camera_loss_fails_closed(self):
        loc = Localizer()
        for _ in range(5):
            result = loc.observe(np.zeros((480, 640, 3), np.uint8))
        self.assertIsNone(result)


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = Car()
        cls.weights = load_policy(POLICY)

    @classmethod
    def tearDownClass(cls):
        cls.car.close()

    def test_training_reward_improves(self):
        before, _ = rollout(self.car, INITIAL, .01, .02)
        after, steps = rollout(self.car, self.weights, .01, .02)
        self.assertEqual(steps, 220)
        self.assertGreater(after, before)

    def test_state_lap(self):
        result, trace = run(self.car, self.weights, .03, -3)
        self.assertEqual(result['status'], 'complete')
        self.assertGreater(result['min_margin_m'], 0.)
        self.assertGreater(result['travel_m'], LENGTH)
        self.assertLess(result['lap_s'], result['total_s'])
        self.assertEqual({r['gate'] for r in trace}, set(range(6)))
        self.assertLessEqual(max(abs(r['steer_rad']) for r in trace), MAX_ANGLE)
        self.assertLessEqual(max(abs(np.diff([r['steer_rad'] for r in trace]))), SLEW + 1e-9)
        np.testing.assert_array_equal(self.car.data.ctrl, 0.)

    def test_rgb_lap(self):
        with mj.Renderer(self.car.model, height=480, width=640) as renderer:
            result, _ = run(self.car, self.weights, renderer=renderer)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['gates'], 5)
        self.assertGreater(result['min_margin_m'], 0.)
        self.assertEqual(len(scene.wheel_contacts(self.car.model, self.car.data)), 4)
