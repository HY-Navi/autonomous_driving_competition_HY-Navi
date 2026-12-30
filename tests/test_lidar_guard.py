"""Offline scan faults and distributed readings. No ROS or hardware."""
from math import pi
from types import SimpleNamespace
import unittest

import numpy as np

from src.measure.racing_check import ScanSummary
from src.vehicle.lidar_guard import LidarStop, assess, check_scan, clearance


def scan():
    # The archive starts at -pi, hence the car's front straddles the array seam.
    return SimpleNamespace(ranges=np.full(1080, 2.), angle_min=-pi,
                           angle_increment=2*pi/1080, range_min=.05, range_max=12.)


def sparse():
    msg = scan()
    msg.ranges[:] = np.inf
    msg.ranges[::5] = 2.
    return msg


class LidarGuardTest(unittest.TestCase):
    def test_sparse_but_distributed_front(self):
        result = assess(sparse())
        self.assertFalse(result.prior_count_ok)
        self.assertEqual(result.reason, 'distributed')
        self.assertLess(result.gap_deg, 2.)
        self.assertEqual(result.require(.14), 2.)

    def test_one_close_return_beats_every_other_reason(self):
        for msg in (scan(), sparse()):
            for direction in (-23, 18, 0):
                msg.ranges[:] = np.inf
                msg.ranges[direction] = .69
                msg.ranges[direction+1] = np.nan
                self.assertEqual(clearance(msg), .69)
                with self.assertRaisesRegex(LidarStop, 'near'):
                    assess(msg).require(.01)

    def test_all_infinite_is_unknown_even_after_good_scan(self):
        msg = scan()
        self.assertEqual(assess(msg).require(.1), 2.)
        msg.ranges[:] = np.inf
        self.assertIsNone(clearance(msg))
        with self.assertRaisesRegex(LidarStop, 'empty_front'):
            assess(msg).require(.1)

    def test_geometry_finite_and_scan_spans_front(self):
        for bad in (0., np.nan, np.inf, .04):
            msg = scan()
            msg.angle_increment = bad
            with self.assertRaises(ValueError):
                assess(msg)
        msg = scan()
        msg.angle_min = pi-pi/18
        msg.ranges = np.full(61, 2.)
        with self.assertRaisesRegex(LidarStop, 'partial_front'):
            assess(msg).require(.01)

    def test_holes_and_malformed_ranges(self):
        for value in (np.nan, -np.inf, 0., 13.):
            msg = scan()
            msg.ranges[0] = value
            with self.assertRaisesRegex(LidarStop, 'invalid_range'):
                assess(msg).require(0.)
        for indices, reason in ((range(-9, 10), 'blind_centre'),
                                (range(18, 39), 'blind_gap'),
                                (range(-54, -13), 'blind_side')):
            msg = scan()
            msg.ranges[list(indices)] = np.inf
            with self.assertRaisesRegex(LidarStop, reason):
                assess(msg).require(0.)
            self.assertIsNone(clearance(msg))

    def test_sparse_requires_wide_edges_and_finer_coverage(self):
        msg = sparse()
        msg.ranges[42:55] = np.inf
        self.assertEqual(assess(msg).reason, 'sparse')
        msg = sparse()
        msg.ranges[35] = np.inf
        self.assertEqual(assess(msg).reason, 'sparse')

    def test_diagnostics_match_guard_and_preserve_freshness_checks(self):
        report = ScanSummary()
        for i, msg in enumerate((scan(), sparse(), scan(), scan(), scan()), start=1):
            stamp = i*10**9
            if i == 3:
                msg.ranges[:] = np.inf
            if i == 4:
                msg.ranges[1] = .4
            report.receive(msg, stamp, stamp+(320_000_000 if i==5 else 1), stamp)
        report.receive(scan(), 6*10**9, 6*10**9, 4*10**9)
        self.assertEqual(report.summary()['reasons'], dict(
            dense=1, distributed=1, empty_front=1, near=1, timestamp=1, stale=1))
        self.assertEqual(report.summary()['prior_count_ok'], 1)
        self.assertEqual(report.summary()['current_ok'], 2)
        check_scan(.7, .3199)
        with self.assertRaisesRegex(LidarStop, 'stale'):
            check_scan(2., .32)
