"""Synthetic 20 Hz camera and 7.4 Hz scans, without ROS or motor access."""
from math import cos, pi, radians, sin, sqrt
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sim.rl.adaptive import HEIGHT
from sim.rl.fusion_policy import KIND, steering_code
from sim.rl.local_policy import INITIAL
from sim.track.build import LINE, PITCH
from src.vehicle.lidar_guard import MISSION_WAIT_NS
from src.vehicle.mission_adapter import MissionAdapter, NEUTRAL


def road():
    pitch = radians(26.866)
    rgb = np.full((480, 640, 3), 50, np.uint8)
    f = 240*sqrt(3)
    for side in (-1, 1):
        vertices = []
        for x, edge in ((.15,-1), (.15,1), (1.6,1), (1.6,-1)):
            z = x*cos(pitch)+HEIGHT*sin(pitch)
            y = (side*PITCH+edge*LINE)/2
            v = HEIGHT*cos(pitch)-x*sin(pitch)
            vertices.append((320-f*y/z, 240+f*v/z))
        cv2.fillConvexPoly(rgb, np.int32(vertices), (240, 240, 240))
    return rgb


class MissionAdapterTest(unittest.TestCase):
    def setUp(self):
        mock = patch('src.vehicle.mission_adapter.time.monotonic_ns')
        self.now = mock.start()
        self.addCleanup(mock.stop)
        self.policy = dict(kind=KIND, fps=5, width=320, speed_code=98, weights=[*INITIAL,.18],
                           profile=dict(pitch_deg=26.866), cruise_mps=.224,
                           fit=dict(gain_rad_per_code=.0085, intercept_rad=.0083))
        self.adapter = MissionAdapter(self.policy)
        self.rgb = road()
        self.msg = SimpleNamespace(ranges=[1.]*1080, angle_min=-pi, angle_increment=pi/540,
                                   range_min=.05, range_max=12., scan_time=.135)
        self.t = self.now.return_value = 3_000_000_000
        self.laser_ns = self.t-135_000_000

    def frame(self):
        self.now.return_value = self.t
        if self.t-self.laser_ns >= 135_000_000:
            self.adapter.scan(self.msg, self.laser_ns)
            self.laser_ns += 135_000_000
        result = self.adapter.update(self.rgb, self.t-30_000_000)
        self.t += 50_000_000
        return result

    def preflight(self):
        for i in range(20):
            self.assertEqual(self.frame(), NEUTRAL)
            self.assertEqual(self.adapter.ready, i == 19)
        self.assertEqual(self.adapter.driver.frames, 0)

    def test_interval_alignment_and_scan_direction(self):
        self.preflight()
        with patch.object(self.adapter.driver, 'update', return_value=(.09, True)) as infer:
            for _ in range(20):
                self.assertEqual(self.frame(), (steering_code(.09, self.policy['fit']), True))
            self.assertEqual(infer.call_count, 5)
            frame, points = infer.call_args.args
            self.assertEqual(frame.shape, (240, 320, 3))
            np.testing.assert_allclose(points[0], (1.28, 0.))
            np.testing.assert_allclose(points[540], (-.72, 0.), atol=1e-6)

    def test_reject_other_models(self):
        for key, value in (('fps', 20), ('speed_code', 99), ('weights', INITIAL), ('kind', 'manual')):
            with self.assertRaises(ValueError):
                MissionAdapter(dict(self.policy, **{key: value}))

    def test_bad_start_latched(self):
        self.rgb.fill(0)
        with self.assertRaisesRegex(RuntimeError, '대비'):
            self.frame()
        self.rgb = road()
        self.assertTrue(self.adapter.finished)
        self.assertEqual(self.frame(), NEUTRAL)

    def test_stale_camera_on_a_held_command(self):
        self.preflight()
        with patch.object(self.adapter.driver, 'update', return_value=(0., True)):
            self.assertTrue(self.frame()[1])
        self.now.return_value = self.t
        with self.assertRaisesRegex(RuntimeError, '카메라'):
            self.adapter.update(self.rgb, self.t-101_000_000)
        self.assertTrue(self.adapter.finished)
        self.assertEqual(self.frame(), NEUTRAL)

    def test_malformed_distance_is_terminal(self):
        self.msg.ranges[0] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'invalid_range'):
            self.adapter.scan(self.msg, self.laser_ns)
        self.assertTrue(self.adapter.finished)

    def test_no_front_return_keeps_camera_and_scan_deadlines(self):
        self.msg.ranges = np.full(1080, np.inf)
        self.preflight()
        self.adapter.driver.change('lap_1')
        for _ in range(12):
            self.assertTrue(self.frame()[1])
        self.assertEqual(self.adapter.guard.coverage_reason, 'no_front_return')
        self.assertFalse(self.adapter.finished)
        self.now.return_value = self.adapter.guard.stamp+MISSION_WAIT_NS
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            self.adapter.update(self.rgb, self.now.return_value)
        self.assertTrue(self.adapter.finished)

    def test_one_skipped_scan_does_not_supply_a_new_observation(self):
        self.preflight()
        self.adapter.driver.change('lap_1')
        stamp = self.adapter.guard.stamp
        with patch.object(self.adapter.driver, 'update', return_value=(0., True)) as infer:
            for _ in range(5):
                self.now.return_value = self.t
                self.adapter.update(self.rgb, self.t-30_000_000)
                self.t += 50_000_000
            self.assertEqual(infer.call_args.args[1].shape, (0, 2))
            self.assertEqual(self.adapter.guard.stamp, stamp)
            self.adapter.scan(self.msg, stamp+270_000_000)
        self.assertFalse(self.adapter.finished)

    def test_lidar_clock_and_skew(self):
        with self.assertRaisesRegex(RuntimeError, '만료'):
            self.adapter.scan(self.msg, self.t-320_000_000)
        a = MissionAdapter(self.policy)
        a.scan(self.msg, self.t-305_000_000)
        with self.assertRaisesRegex(RuntimeError, '동기'):
            a.update(self.rgb, self.t)
        a = MissionAdapter(self.policy)
        a.scan(self.msg, self.laser_ns)
        with self.assertRaisesRegex(RuntimeError, '중복'):
            a.scan(self.msg, self.laser_ns)

    def test_stale_after_inference(self):
        self.preflight()
        def late(*_):
            self.now.return_value += 80_000_000
            return 0., True
        with patch.object(self.adapter.driver, 'update', side_effect=late):
            with self.assertRaisesRegex(RuntimeError, '카메라'):
                self.frame()
        self.assertTrue(self.adapter.finished)

    def test_lane_lost(self):
        self.preflight()
        self.adapter.driver.change('lap_1')
        with patch.object(self.adapter.driver.arc, 'observe', return_value=None):
            with self.assertRaisesRegex(RuntimeError, '차선'):
                self.frame()
        self.assertTrue(self.adapter.finished)

    def test_no_blind_restart_after_green(self):
        self.preflight()
        self.adapter.driver.change('wait_green')
        self.adapter.driver.frames = 4
        light = dict(line_m=None, red=False, green=True)
        with patch('sim.rl.local_policy.signal_vision.observe', return_value=light):
            for _ in range(4):
                self.assertEqual(self.frame(), NEUTRAL)
            with self.assertRaisesRegex(RuntimeError, '차단물'):
                self.frame()
        self.assertTrue(self.adapter.finished)
        self.assertEqual(self.frame(), NEUTRAL)

    def test_alignment_waits_for_two_unambiguous_green_detections(self):
        self.preflight()
        light = dict(line_m=None, red=False, green=False)
        with patch('sim.rl.local_policy.signal_vision.observe', return_value=light):
            for red, green in ((False, False), (True, False), (False, True),
                               (True, True), (False, True)):
                light.update(red=red, green=green)
                for _ in range(4):  # Four camera frames per policy step.
                    self.assertEqual(self.frame(), NEUTRAL)
                    self.assertEqual(self.adapter.driver.phase, 'start')
            self.assertTrue(self.frame()[1])
            self.assertEqual(self.adapter.driver.phase, 'lap_1')

    def test_cone_corridor_lost(self):
        self.preflight()
        self.adapter.driver.change('cone_gates')
        with self.assertRaisesRegex(RuntimeError, '콘 통로'):
            for _ in range(10):
                self.frame()
        self.assertTrue(self.adapter.finished)

    def test_missing_reentry(self):
        self.preflight()
        self.adapter.driver.change('cone_gates')
        self.adapter.driver.distance = 2.7
        with self.assertRaisesRegex(RuntimeError, '복귀'):
            self.frame()
        self.assertTrue(self.adapter.finished)

    def test_phase_timeout(self):
        self.preflight()
        self.adapter._phase_ns -= 31_000_000_000
        with self.assertRaisesRegex(RuntimeError, '시간 초과'):
            self.frame()
        self.assertTrue(self.adapter.finished)

    def test_finish_latched(self):
        self.preflight()
        d = self.adapter.driver
        d.change('finish')
        d.velocity = d.cruise
        d.moving = True
        for _ in range(60):
            if self.adapter.finished:
                break
            self.frame()
        self.assertTrue(self.adapter.finished)
        self.assertGreaterEqual(d.distance, .66)
        self.assertLess(d.distance, .71)
        self.assertEqual(self.frame(), NEUTRAL)
