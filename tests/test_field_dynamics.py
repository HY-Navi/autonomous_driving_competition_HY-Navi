"""Synthetic tests for offline registration and lag estimation."""
import unittest

import numpy as np

from sim.rl.field_dynamics import WHEELBASE, fit, register


class FieldDynamicsTest(unittest.TestCase):
    def test_scan_alignment_in_rear_axle_coordinates(self):
        a = np.linspace(-np.pi, np.pi, 1080)
        ray = np.c_[np.cos(a), np.sin(a)]
        radius = 1/np.max(abs(ray)/[3., 2.], axis=1)
        reference = radius[:, None]*ray
        yaw = .023
        c, s = np.cos(yaw), np.sin(yaw)
        current = (reference-[.032, .001]) @ np.array([[c, -s], [s, c]])
        current[::10] = np.nan
        pose, count, residual = register(reference, current)
        self.assertGreater(count, 500)
        self.assertLess(residual, .001)
        np.testing.assert_allclose(pose, [.032, .001, yaw], atol=.001)

    def test_reject_single_wall_or_sparse_scan(self):
        points = np.c_[np.ones(500), np.linspace(-2., 2., 500)]
        for p in (points, points[:15]):
            with self.assertRaises(ValueError):
                register(p, p)

    def test_estimate_lag_with_held_serial_codes(self):
        writes = np.arange(0, 9, 1/30)
        codes = np.round(75+15*np.sin(writes*4))
        t = np.arange(1., 8., .135)
        dt = np.full_like(t, .135)
        offsets = t[:, None]+np.linspace(-.0675, .0675, 11)-.22
        commands = codes[np.searchsorted(writes, offsets, side='right')-1].mean(axis=1)
        k = np.tan((90-commands)*.008+.012)/WHEELBASE
        model, _ = fit(t, dt, k, writes, codes)
        self.assertEqual(model['lag_ms'], 220)
        self.assertAlmostEqual(model['gain_rad_per_code'], .008, places=4)
        self.assertAlmostEqual(model['intercept_rad'], .012, places=4)
        with self.assertRaises(ValueError):
            fit(t, dt, k, writes, np.ones_like(codes)*90)
