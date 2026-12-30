"""Safety checks using synthetic scans and the vehicle footprint."""
from math import atan2, hypot, pi
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from sim.rl.fusion_policy import project, read_policy
from src.vehicle.lidar_guard import MISSION_WAIT_NS, LidarStop, assess, require_coverage
from src.vehicle.mission_adapter import MissionAdapter, NEUTRAL
from src.vehicle.path_guard import PathGuard, car_surfaces, footprint_gap


def scan(*points):
    # Input test points relative to the laser, positive left.
    rays = np.full(1080,3.)
    for x,y in points:
        index = round(atan2(y,x)*len(rays)/(2*pi)) % len(rays)
        rays[index] = hypot(x,y)
    return SimpleNamespace(ranges=rays,angle_min=-pi,angle_increment=2*pi/len(rays),
                           range_min=.05,range_max=12.,scan_time=.134)


def receive(guard,msg,stamp):
    xy = project(msg.ranges,msg.angle_min,msg.angle_increment)
    return guard.receive(msg,xy,stamp,stamp+135_000_000)


class PathGuardTest(unittest.TestCase):
    def setUp(self):
        self.guard = PathGuard(read_policy()['fit'])
        self.stamp = 2_000_000_000

    def test_speed_bound_validation_and_default_equivalence(self):
        g = self.guard
        receive(g, scan(), self.stamp)
        now = self.stamp+135_000_000
        self.assertEqual(g.speed_bound, .28)
        baseline = g.trajectory(now)
        np.testing.assert_array_equal(baseline, g.trajectory(now, speed=.28))
        g.set_speed_bound(.85)
        for bad in (.27999, .85001, np.inf, -np.inf, np.nan, None, '0.4'):
            with self.assertRaises(ValueError):
                g.set_speed_bound(bad)
            self.assertEqual(g.speed_bound, .85)
        g.set_speed_bound(.28)
        np.testing.assert_array_equal(baseline, g.trajectory(now))

    def test_speed_changes_braking_and_age_but_keeps_metric_sweep(self):
        g = self.guard
        receive(g, scan((.49, 0)), self.stamp)
        now = self.stamp+135_000_000
        aligned = g.align(g.points, now, .22)
        baseline = g.trajectory(now)
        self.assertTrue(g.admissible(now, 90))
        g.set_speed_bound(.85)
        np.testing.assert_array_equal(aligned, g.align(g.points, now, .22))

        def distance(poses):
            return np.linalg.norm(np.diff(poses[:,:2], axis=0), axis=1).sum()

        self.assertAlmostEqual(distance(g._sweep(g.middle)), .20)
        _, preview = g.preview(now, 90, .42)
        self.assertAlmostEqual(distance(preview), .42+.85*(now-g.middle)*1e-9)
        self.assertGreater(distance(g.trajectory(now)), distance(baseline))
        self.assertFalse(g.admissible(now, 90))
        with self.assertRaisesRegex(LidarStop, 'path_collision.*braking'):
            g.verify(now, 90)

    def test_speed_increase_rechecks_distant_points_and_last_obstacle(self):
        g = self.guard
        receive(g, scan((.88, 0)), self.stamp)
        self.assertEqual(len(g.points), 0)
        g.set_speed_bound(.85)
        self.assertEqual(len(g.points), 1)
        self.assertEqual(g.scans, 1)
        with self.assertRaisesRegex(LidarStop, 'path_collision.*braking'):
            g.verify(self.stamp+445_000_000)
        receive(g, scan((.68, 0)), self.stamp+500_000_000)
        empty = scan()
        empty.ranges[:] = np.inf
        with self.assertRaisesRegex(LidarStop, 'last_obstacle'):
            receive(g, empty, self.stamp+635_000_000)

    def test_sign_at_side_passes_and_single_direct_return_stops(self):
        side = scan((.65,.20))
        self.assertEqual(assess(side).reason,'near')
        self.assertLess(receive(self.guard,side,self.stamp),.7)
        with self.assertRaisesRegex(LidarStop,'path_collision'):
            receive(self.guard,scan((.23,0)),self.stamp+135_000_000)

    def test_twenty_centimetres_measured_from_the_bumper(self):
        # The laser is 11 cm behind the bumper. At the lateral edge of
        # the body the short-interval braking envelope alone is shorter.
        msg = scan((.309, .105))
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            receive(self.guard, msg, self.stamp)
        receive(self.guard, scan((.35, 0)), self.stamp+135_000_000)
        receive(self.guard, scan((.18, .26)), self.stamp+270_000_000)

    def test_fifteen_no_return_bins_are_bounded_by_sixteen_intervals(self):
        msg = scan()
        msg.angle_increment = 2*pi/(len(msg.ranges)-1)
        msg.ranges[13:28] = np.inf
        self.assertAlmostEqual(assess(msg).gap_deg, 5.34, places=2)
        self.assertEqual(require_coverage(msg).reason, 'partial_returns')
        msg.ranges[0] = .21
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            receive(self.guard, msg, self.stamp)

    def test_partial_returns_on_both_sides_and_at_front_seam(self):
        for indices, old_reason in [(range(19, 37), 'blind_gap'),
                                    (range(-36, -18), 'blind_gap'),
                                    (range(-6, 7), 'blind_centre')]:
            with self.subTest(indices=indices):
                msg = scan()
                msg.ranges[list(indices)] = np.inf
                self.assertEqual(assess(msg).reason, old_reason)
                self.assertEqual(require_coverage(msg).reason, 'partial_returns')
                # No fill-in or manufactured points, including on an inverted scan.
                msg.angle_increment *= -1
                self.assertEqual(require_coverage(msg).reason, 'partial_returns')
                self.assertEqual(np.isposinf(msg.ranges).sum(), len(indices))

    def test_partial_returns_do_not_mask_a_single_collision_or_rearm(self):
        adapter = MissionAdapter.from_file()
        msg = scan()
        msg.ranges[19:37] = np.inf
        with patch('src.vehicle.mission_adapter.time.monotonic_ns') as now:
            now.return_value = self.stamp+135_000_000
            self.assertEqual(adapter.scan(msg, self.stamp), 3.)
            self.assertEqual(adapter.guard.coverage_reason, 'partial_returns')
            self.assertEqual(len(adapter._points), len(msg.ranges)-18)
            now.return_value += 135_000_000
            msg.ranges[0] = .23
            with self.assertRaisesRegex(LidarStop, 'path_collision'):
                adapter.scan(msg, self.stamp+135_000_000)
            self.assertTrue(adapter.finished)
            self.assertIsNone(adapter.scan(scan(), self.stamp+270_000_000))
            self.assertEqual(adapter.update(None, 0), NEUTRAL)

    def test_gaps_do_not_stop_an_observed_front(self):
        for indices in (range(18, 41), range(-36, -18)):
            msg = scan()
            msg.angle_increment = 2*pi/(len(msg.ranges)-1)
            msg.ranges[19:37] = np.inf
            msg.ranges[list(indices)] = np.inf
            report = require_coverage(msg)
            self.assertEqual(report.reason, 'partial_returns')
            if indices.start == 18:
                self.assertAlmostEqual(report.gap_deg, 8.01, places=2)
            self.assertEqual(receive(self.guard, msg, self.stamp), 3.)
            msg.ranges[0] = .20
            with self.assertRaisesRegex(LidarStop, 'path_collision'):
                receive(self.guard, msg, self.stamp+135_000_000)

    def test_no_frontal_count_or_distribution_requirement_in_mission(self):
        for i, indices in enumerate((range(-55,56), range(-19,20), range(19,55))):
            msg = scan()
            msg.ranges[list(indices)] = np.inf
            self.assertIsNone(assess(msg).distance)
            front = receive(self.guard, msg, self.stamp+i*135_000_000)
            self.assertEqual(front, None if i == 0 else 3.)
            self.assertEqual(self.guard.coverage_reason,
                             'no_front_return' if i == 0 else 'partial_returns')
        self.assertEqual(self.guard.no_front_scans, 1)
        self.assertEqual(self.guard.close_scans, 0)

    def test_empty_front_does_not_hide_a_bend_or_single_return(self):
        msg = scan((.23,.20))
        msg.ranges[list(range(-55,56))] = np.inf
        self.assertIsNone(receive(self.guard, msg, self.stamp))
        self.guard.commands.append((self.stamp-600_000_000,50))
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            self.guard.verify(self.stamp+180_000_000)
        msg.ranges[0] = .22
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            receive(PathGuard(read_policy()['fit']), msg, self.stamp)

    def test_lost_echo_cannot_erase_approaching_obstacle(self):
        receive(self.guard, scan((.35, 0)), self.stamp)
        msg = scan()
        msg.ranges[list(range(-55,56))] = np.inf
        with self.assertRaisesRegex(LidarStop, 'last_obstacle'):
            receive(self.guard, msg, self.stamp+135_000_000)

    def test_range_overflow_discards_only_the_ray_and_keeps_real_hazards(self):
        msg = scan()
        msg.ranges[498:502] = 12.056  # Rear overflow in a recorded 1080-ray sweep.
        self.assertEqual(receive(self.guard, msg, self.stamp), 3.)
        msg.ranges[25] = 13.
        report = require_coverage(msg)
        self.assertEqual((report.reason, report.missing, report.invalid),
                         ('partial_returns', 1, 0))
        self.assertEqual(assess(msg).reason, 'invalid_range')
        msg.ranges[0] = .20
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            receive(self.guard, msg, self.stamp+135_000_000)

    def test_partial_returns_still_require_a_healthy_current_sweep(self):
        for value in (0., .01, -np.inf, np.nan):
            msg = scan()
            msg.ranges[19:37] = np.inf
            msg.ranges[25] = value
            with self.assertRaisesRegex(LidarStop, 'invalid_range'):
                require_coverage(msg)
        msg = scan()
        msg.ranges[498] = np.nan
        with self.assertRaisesRegex(LidarStop, 'invalid_range.*오류 1'):
            require_coverage(msg)
        msg = scan()
        msg.ranges[19:37] = np.inf
        msg.ranges = np.roll(msg.ranges, 90)[:181]
        msg.angle_min -= 90*msg.angle_increment
        with self.assertRaisesRegex(LidarStop, 'partial_scan'):
            require_coverage(msg)

    def test_does_not_require_a_wall_beyond_the_front_sector(self):
        msg = scan()
        msg.ranges[55:-55] = np.inf
        self.assertEqual(receive(self.guard, msg, self.stamp), 3.)

    def test_hazard_on_bend_outside_old_sector(self):
        for code,sign in [(50,1),(130,-1)]:
            msg = scan((.23,.20*sign))
            self.assertEqual(assess(msg).reason,'dense')
            guard = PathGuard(read_policy()['fit'])
            receive(guard,msg,self.stamp)
            guard.commands.append((self.stamp-600_000_000,code))
            with self.assertRaisesRegex(LidarStop,'path_collision'):
                guard.verify(self.stamp+180_000_000)

    def test_angle_change_rechecks_last_scan_and_accounts_for_slew(self):
        msg = scan((.228,.18))
        receive(self.guard,msg,self.stamp)
        self.guard.verify(self.stamp+135_000_000,130)
        with self.assertRaisesRegex(LidarStop,'path_collision'):
            self.guard.verify(self.stamp+185_000_000,50)

    def test_cone_foot_and_side_clearance(self):
        with self.assertRaisesRegex(LidarStop,'path_collision'):
            receive(self.guard,scan((.18,.152)),self.stamp)
        receive(self.guard,scan((.18,.255)),self.stamp)

    def test_complete_sweep_without_echo_and_actual_expiry_are_distinct(self):
        blank = scan()
        blank.ranges[:] = np.inf
        self.assertIsNone(receive(self.guard,blank,self.stamp))
        self.assertEqual(self.guard.points.shape, (0, 2))
        self.guard.verify(self.stamp+400_000_000)
        with self.assertRaisesRegex(LidarStop,'stale'):
            self.guard.verify(self.stamp+MISSION_WAIT_NS)

    def test_collision_does_not_rearm(self):
        adapter = MissionAdapter.from_file()
        with patch('src.vehicle.mission_adapter.time.monotonic_ns',return_value=self.stamp+135_000_000):
            with self.assertRaisesRegex(LidarStop,'path_collision'):
                adapter.scan(scan((.23,0)),self.stamp)
        self.assertTrue(adapter.finished)
        self.assertEqual(adapter.update(None,0),NEUTRAL)

    def test_projected_housing_covers_hidden_bumper(self):
        phi = np.linspace(-1.35,1.35,17)
        surface = np.column_stack((.83-.031*np.cos(phi), .031*np.sin(phi)))
        hull = car_surfaces(surface)
        self.assertAlmostEqual(float(hull[:,0].min()),.83-.344,places=3)
        poses = np.array([[.15,0.,0.]])
        self.assertGreater(footprint_gap(surface,poses),.06)
        self.assertEqual(footprint_gap(hull,poses),0.)

    def test_align_without_mutating_protection_points(self):
        receive(self.guard,scan((.65,.2)),self.stamp)
        points = self.guard.points.copy()
        new = self.guard.align(points,self.guard.middle+100_000_000,.22)
        self.assertAlmostEqual(points[0,0]-new[0,0],.022,delta=.001)
        np.testing.assert_equal(points,self.guard.points)
