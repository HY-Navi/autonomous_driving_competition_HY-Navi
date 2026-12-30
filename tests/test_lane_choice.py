"""First-lap local observations, independent of map coordinates and hardware."""
import unittest
from unittest.mock import patch

import numpy as np

from sim.rl.fusion_policy import BASE_POLICY, read_policy
from sim.rl.lane_choice import FEATURES, KIND, LaneChoice, divider, hypotheses, outer_boundary
from sim.track.build import PITCH
from src.vehicle.mission_adapter import MissionAdapter


def residual(*weights):
    return dict(kind=KIND, features=list(FEATURES), weights=list(weights))


def paint(y):
    x = np.linspace(.62, .95, 12)
    return x, np.full_like(x, y), np.tile([255, 255, 225], (len(x), 1))


class LaneChoiceTest(unittest.TestCase):
    def test_white_and_bright_dash(self):
        rgb = np.array([[255,255,225], [255,244,152], [250,227,26], [255,255,249],
                        [224,245,251], [155,153,153], [255,102,12]], np.uint8)
        np.testing.assert_array_equal(divider(rgb), [1,1,1,0,0,0,0])

    def test_two_candidates_follow_measured_paint(self):
        a, b, _, _ = hypotheses(paint(-PITCH/2))
        self.assertAlmostEqual(a, 0.)
        self.assertLess(b, 0.)
        a, b, _, _ = hypotheses(paint(PITCH/2))
        self.assertAlmostEqual(b, 0.)
        self.assertGreater(a, 0.)

    def test_outer_white_identified_from_spacing_and_heading(self):
        u = np.linspace(.61, .99, 14)
        v = .15-.12*u
        marked = np.repeat([True, False, False], len(u))
        x = np.tile(u, 3)
        y = np.r_[v, v-PITCH, v+PITCH]
        np.testing.assert_array_equal(outer_boundary(x, y, marked),
                                      np.repeat([False, True, False], len(u)))
        y[5] += .10
        self.assertFalse(outer_boundary(x, y, marked).any())

    def test_no_residual_from_missing_lane_or_history_alone(self):
        lane = LaneChoice(residual(1,0,0,0,0,.5))
        self.assertGreater(lane.angle(paint(.12), 0., 0.), 0.)
        self.assertIsNone(lane.angle(paint(.12), None, .10))
        self.assertEqual(lane.recent, 0.)
        self.assertEqual(lane.angle(None, -.11, .10), -.11)
        self.assertEqual(LaneChoice(residual(*[0]*6)).angle(paint(.12), .42, 0.), .42)

    def test_checkpoint_optional_only_on_lap_one(self):
        self.assertIsNotNone(MissionAdapter.from_file().driver.choice)
        policy = read_policy(BASE_POLICY)
        self.assertIsNone(MissionAdapter(policy).driver.choice)
        policy['lane_policy'] = residual(1,0,0,0,0,0)
        driver = MissionAdapter(policy).driver
        driver.arc.paint = paint(.12)
        with patch.object(driver.arc, 'observe', return_value=0.):
            driver.change('lap_1')
            self.assertGreater(driver.lane_angle(None), 0.)
            driver.change('passing')
            self.assertEqual(driver.lane_angle(None), 0.)
        for invalid in (dict(), residual(1,2), residual(0,0,0,0,0,float('nan'))):
            with self.assertRaises(ValueError):
                MissionAdapter(dict(policy, lane_policy=invalid))
