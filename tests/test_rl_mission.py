"""Course, direction, lidar and interference checks for the simulated missions."""
from math import hypot, pi
import unittest

import mujoco as mj
import numpy as np

from sim import scene
from sim.rl.course import distance
from sim.rl.mission import obstacle_gap
from sim.rl.mission_path import (LOW, RED, corridor, passing, positions, rear,
                                 road_gap, scan_lanes)
from sim.rl.mission_scene import activate, add_obstacles, is_collision
from sim.track.build import PITCH, START_Y


class MissionTest(unittest.TestCase):
    def test_corridor(self):
        path, pairs = corridor()
        self.assertEqual(len(pairs), 7)
        self.assertLess(max(np.linalg.norm(np.diff(path, axis=0), axis=1)), .011)
        for x, y, yaw, ends in pairs:
            for u, v in ends:
                self.assertLess(distance(u, v), -.28)
                self.assertAlmostEqual(hypot(x-u, y-v), .315)
        self.assertAlmostEqual(rear((0., START_Y, pi))[0], .135)

    def test_bay_boundary_and_blockers(self):
        for first in (0, 1):
            path = passing(first)
            cars = positions(180001, first == 0)
            for x, y in cars:
                channel = np.interp(x, path[:,0], path[:,1])
                self.assertAlmostEqual(abs(channel-y), PITCH)
                self.assertGreater(road_gap((x,channel,0), True), 0)
                self.assertGreater(obstacle_gap((x,channel,0), [], cars), 0)
                self.assertLess(obstacle_gap((x,y,0), [], cars), 0)
            self.assertGreater(road_gap((0, LOW-PITCH/2, 0), True), 0)
            self.assertLess(road_gap((0, LOW-PITCH, 0), False), 0)
            self.assertLess(road_gap((0, LOW-PITCH-.10, 0), True), 0)
        with self.assertRaises(ValueError):
            passing(None)

    def test_lidar_uses_active_vehicles(self):
        for first in (0, 1):
            cars = positions(180001, first == 0)
            def setup(root):
                add_obstacles(root, [], RED, cars)
            pose = (-2.35, LOW, 0.)
            model, data = scene.load(*pose, decorate=setup)
            self.assertEqual(scan_lanes(model, data, pose), [None, None])
            activate(model, data)
            self.assertEqual(scan_lanes(model, data, pose), [first, 1-first])
            self.assertFalse(is_collision(model, data))
            data.joint('base').qpos[:2] = cars[0]
            mj.mj_forward(model, data)
            self.assertTrue(is_collision(model, data))
