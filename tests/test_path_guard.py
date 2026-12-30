"""Safety checks using only synthetic scans and the code-98 footprint."""
from math import atan2, hypot, pi
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from sim.rl.fusion_policy import project, read_policy
from src.vehicle.lidar_guard import LidarStop, assess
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

    def test_sign_at_side_passes_and_single_direct_return_stops(self):
        side = scan((.65,.20))
        self.assertEqual(assess(side).reason,'near')
        self.assertLess(receive(self.guard,side,self.stamp),.7)
        with self.assertRaisesRegex(LidarStop,'path_collision'):
            receive(self.guard,scan((.23,0)),self.stamp+135_000_000)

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

    def test_no_missing_or_stale_permission_and_no_automatic_restart(self):
        blank = scan()
        blank.ranges[:] = np.inf
        with self.assertRaisesRegex(LidarStop,'empty_front'):
            receive(self.guard,blank,self.stamp)
        receive(self.guard,scan(),self.stamp)
        with self.assertRaisesRegex(LidarStop,'stale'):
            self.guard.verify(self.stamp+320_000_000)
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
