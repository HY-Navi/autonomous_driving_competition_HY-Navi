"""Colour-agnostic, rear-axle-relative cone observations."""
from math import pi, radians
import unittest

import cv2
import numpy as np

from sim import scene
from sim.rl.cone_vision import fused
from sim.rl.drive import Car
from sim.rl.mission_path import RED, corridor, positions
from sim.rl.mission_scene import activate, add_obstacles

PITCH = radians(26.866)


def spot(x, y):
    return [(x-.012, y+s) for s in (-.008, 0., .008)]


class ConeFusionTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((240, 320, 3), 95, np.uint8)

    def test_gate_midpoint_uses_observations(self):
        for w in (.52, .64, .76):
            for shift in (-.07, .07):
                xy = spot(1., w/2+shift)+spot(1., -w/2+shift)
                cue = fused(self.rgb, PITCH, .25, xy[::-1])
                self.assertEqual(cue['green'], 2)
                self.assertGreater(cue['angle']*shift, 0)
                self.assertAlmostEqual(cue['angle'], np.arctan(.54*shift/(1+shift**2)), delta=.005)

    def test_corridor_markers_do_not_become_blockers_by_colour(self):
        xy = spot(1.34, -.04)+spot(.96, .31)
        cues = []
        for colour in [(248, 22, 31), (31, 248, 22), (22, 31, 248), (70, 70, 70)]:
            image = self.rgb.copy()
            cv2.fillConvexPoly(image, np.array([(50, 5), (33, 110), (67, 110)]), colour)
            cues.append(fused(image, PITCH, 0., xy))
        self.assertEqual(cues[0], cues[1])
        self.assertEqual(cues[1], cues[2])
        for cue in cues:
            self.assertTrue(cue['red'])
            self.assertEqual(cue['green'], 1)
            self.assertAlmostEqual(cue['red_m'], 1.34, delta=.015)
        # A matched camera foot refines the laser estimate.
        self.assertNotEqual(cues[0]['points'], cues[3]['points'])

    def test_green_foot_on_approach_axis_cannot_be_the_red_blocker(self):
        xy = spot(1.34, 0.)+spot(.96, .31)
        for colour, blocked in [((68,215,46), False), ((255,95,73), True)]:
            image = self.rgb.copy()
            cv2.fillConvexPoly(image, np.array([(160, 0), (147, 74), (173, 74)]), colour)
            cue = fused(image, PITCH, 0., xy)
            self.assertEqual(cue['red'], blocked)
            self.assertEqual(cue['green'], 1 if blocked else 2)

    def test_no_visible_cones_on_missing_or_wide_returns(self):
        for points in ([], [(1.32, 0.)], [(1.3, i*.01) for i in range(-5, 6)],
                       spot(.47, 0.), spot(-1., 0.), spot(.75, .5)):
            cue = fused(self.rgb, PITCH, 0., points)
            self.assertFalse(cue['red'])
            self.assertEqual(cue['green'], 0)
            self.assertIsNone(cue['angle'])

    def test_laser_height_and_blocker_on_urdf(self):
        markers = [p for *_, pair in corridor()[1] for p in pair]
        car = Car(decorate=lambda root: add_obstacles(root, markers, RED, positions(11, True)))
        self.addCleanup(car.close)
        car.start(-.66)
        for active in (False, True):
            if active:
                activate(car.model, car.data)
            scan = scene.lidar_ranges(car.model, car.data, 1080)
            valid = np.isfinite(scan)
            a = np.flatnonzero(valid)*2*pi/1080+pi
            points = scan[valid, None]*np.column_stack((np.cos(a), np.sin(a)))+(.28, 0.)
            cue = fused(self.rgb, PITCH, 0., points)
            self.assertEqual(cue['red'], active)
            self.assertGreater(cue['green'], 0)
            if active:
                self.assertAlmostEqual(cue['red_m'], 1.945, delta=.02)
