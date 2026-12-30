"""Camera-only cone cues, including partial and missing views."""
import unittest
from math import radians

import cv2
import numpy as np

from sim.rl.cone_vision import observe


PITCH = radians(26.866)
GREEN = (138, 235, 31)
RED = (250, 25, 10)


def cone(rgb, x, base, colour=GREEN):
    vertices = np.array([(x, base-75), (x-17, base), (x+17, base)])
    cv2.fillConvexPoly(rgb, vertices, colour)


class ConeVisionTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((240, 320, 3), 84, np.uint8)

    def test_occlusion_and_signal_do_not_invent_turn(self):
        cv2.circle(self.rgb, (130, 75), 20, RED, -1)
        cone(self.rgb, 180, 256)
        cue = observe(self.rgb, PITCH, .3)
        self.assertFalse(cue['red'])
        self.assertEqual(cue['green'], 0)
        self.assertIsNone(cue['angle'])
        self.assertIsNone(cue['near_m'])

    def test_project_symmetric_gate(self):
        cone(self.rgb, 50, 110)
        cone(self.rgb, 269, 110)
        cue = observe(self.rgb, PITCH)
        self.assertEqual(cue['green'], 2)
        self.assertAlmostEqual(cue['near_m'], .96, delta=.025)
        self.assertAlmostEqual(cue['angle'], 0., places=4)
        self.assertAlmostEqual(abs(cue['points'][0][1]), .32, delta=.025)

    def test_single_visible_edge_uses_turn_history(self):
        cone(self.rgb, 160, 130)
        self.assertGreater(observe(self.rgb, PITCH, .2)['angle'], .1)
        self.assertLess(observe(self.rgb, PITCH, -.2)['angle'], -.1)

    def test_red_without_green_is_not_a_steering_target(self):
        cone(self.rgb, 160, 90, RED)
        cue = observe(self.rgb, PITCH)
        self.assertTrue(cue['red'])
        self.assertGreater(cue['red_m'], 1.)
        self.assertIsNone(cue['angle'])
