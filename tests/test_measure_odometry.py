"""Synthetic /scan fixtures for fixed wall motion. No ROS or hardware."""
from math import cos, pi, radians, sin, tau
import unittest

import numpy as np

from src.measure.odometry import fit_wall, motion


def scan(rear, yaw, start=-pi, step=tau/360):
    theta = start + np.arange(360)*step - pi
    incidence = np.cos(theta+yaw)
    return np.where(incidence > .1, (rear-.28*cos(yaw))/incidence.clip(.1), np.inf)


class WallTest(unittest.TestCase):
    def test_angle_convention_offset_and_seam(self):
        for start, step in [(-pi, tau/360), (0., tau/360), (pi, -tau/360)]:
            yaw = radians(24)
            hit = fit_wall(scan(3, yaw, start, step), start, step)
            self.assertAlmostEqual(hit.yaw_rad, yaw)
            self.assertAlmostEqual(hit.rear_m, 3)
            self.assertAlmostEqual(hit.sensor_m, 3-.28*cos(yaw))
            self.assertGreater(hit.count, 50)

    def test_turning_arc_and_straight(self):
        a = fit_wall(scan(3., 0.), -pi, tau/360)
        for turn in [0., .35, -.35]:
            projected = .5 * sin(turn)/turn if turn else .5
            b = fit_wall(scan(3.-projected, turn), -pi, tau/360)
            np.testing.assert_allclose(motion(a, b), [.5, turn], atol=1e-9)
            np.testing.assert_allclose(motion(b, a), [-.5, -turn], atol=1e-9)
        c = fit_wall(scan(3., -.2), -pi, tau/360)
        d = fit_wall(scan(3.-.2*cos(.2), -.2), -pi, tau/360)
        self.assertAlmostEqual(motion(c, d)[0], .2)

    def test_noise_and_obstructions(self):
        d = scan(2., -.15)
        d += np.random.default_rng(6).normal(0, .005, d.shape)
        d[2:9] = .5
        d[-11:-6] = np.nan
        hit = fit_wall(d, -pi, tau/360)
        self.assertAlmostEqual(hit.yaw_rad, -.15, delta=.005)
        self.assertAlmostEqual(hit.rear_m, 2., delta=.005)

    def test_reject_partial_bad_or_inconsistent(self):
        half = scan(2., 0.)
        half[:180] = np.nan
        split = scan(2., 0.)
        split[:180] = scan(3., 0.)[:180]
        for readings in (half, split, scan(3., .85), scan(.6, 0.), np.ones(360)*3):
            with self.assertRaises(ValueError):
                fit_wall(readings, -pi, tau/360)
        with self.assertRaises(ValueError):
            fit_wall(scan(3., 0.), 0., 0.)
        with self.assertRaises(ValueError):
            motion(*(fit_wall(scan(2., angle), -pi, tau/360) for angle in (-.45, .45)))
