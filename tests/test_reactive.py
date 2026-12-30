"""Offline geometry and range checks with synthetic RGB images and scans."""
import csv
from math import atan, cos, pi, radians, sin
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from sim.rl.adaptive import HEIGHT, NOMINAL
from sim.rl.course import HALF_AXLE
from sim.rl.racing_vision import Arc
from sim.rl.reactive import steer_frame, steering_code
from sim.rl.reactive_test import outside
from sim.track.build import LANE_WIDTH, LINE, PITCH, START_Y
from src.vehicle.reactive import StopRequested, check_scan, clearance, operate, operator_input


WHITE = (240, 240, 240)
YELLOW = (255, 210, 20)
PITCH_RAD = radians(27.16)


def stripe(rgb, offset, curvature=0., color=WHITE, pitch=PITCH_RAD):
    """Project the edges of one painted arc from the rear axle into a pinhole camera."""
    h, w = rgb.shape[:2]
    f = h * np.sqrt(3) / 2
    s = np.linspace(.48, 1.5, 100)
    angle = s * curvature

    def project(y0):
        if curvature:
            radius = 1 / curvature - y0
            x, y = radius * np.sin(angle), y0 + radius * (1 - np.cos(angle))
        else:
            x, y = s, y0
        forward = x - HALF_AXLE - .252245
        depth = forward * cos(pitch) + HEIGHT * sin(pitch)
        down = HEIGHT * cos(pitch) - forward * sin(pitch)
        return np.column_stack((w/2 - f*y/depth, h/2 + f*down/depth))

    polygon = np.vstack((project(offset - LINE/2), project(offset + LINE/2)[::-1]))
    cv2.fillPoly(rgb, [np.rint(polygon).astype(np.int32)], color)


class SteeringTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((480, 640, 3), 25, np.uint8)

    def test_centered_at_field_and_nominal_pitch(self):
        for pitch in (PITCH_RAD, NOMINAL):
            with self.subTest(pitch=pitch):
                self.rgb.fill(25)
                for side in (-1, 1):
                    stripe(self.rgb, side * PITCH/2, pitch=pitch)
                angle = steer_frame(self.rgb, pitch)
                self.assertAlmostEqual(angle, 0., delta=.003)
                self.assertEqual(steering_code(angle, vehicle=True), 90)

    def test_one_visible_edge_on_mirrored_bends(self):
        # Only the outer stripe is visible. Mirror the camera to check steering sign.
        curvature = .7
        stripe(self.rgb, -PITCH/2, curvature)
        expected = atan(2 * HALF_AXLE * curvature)
        left = steer_frame(self.rgb)
        right = steer_frame(self.rgb[:, ::-1])
        self.assertAlmostEqual(left, expected, delta=.01)
        self.assertAlmostEqual(right, -expected, delta=.01)
        self.assertLess(steering_code(left, vehicle=True), 90)
        self.assertGreater(steering_code(right, vehicle=True), 90)

    def test_passing_lane_follows_yellow_over_white(self):
        stripe(self.rgb, PITCH/2)
        stripe(self.rgb, -PITCH/2, .5, YELLOW)
        self.assertAlmostEqual(steer_frame(self.rgb), atan(.27 * .5), delta=.01)

    def test_first_lap_recovery_from_outer_lane_with_saturated_paint(self):
        stripe(self.rgb, PITCH/2, color=(255, 255, 222))
        stripe(self.rgb, -PITCH/2)
        rgb = cv2.resize(self.rgb, (320, 240), interpolation=cv2.INTER_AREA)
        old = Arc(PITCH_RAD, robust=True).observe(rgb, 0.)
        new = Arc(PITCH_RAD, robust=True).observe(rgb, 0., first_lap=True)
        self.assertAlmostEqual(old, 0., delta=.01)
        self.assertGreater(new, .12)

    def test_no_lane_uniform_or_short_fragment(self):
        for value in (0, 255):
            self.rgb.fill(value)
            self.assertIsNone(steer_frame(self.rgb))
        self.rgb.fill(25)
        stripe(self.rgb, PITCH/2)
        self.rgb[:380] = self.rgb[395:] = 25
        self.assertIsNone(steer_frame(self.rgb))

    def test_steering_limits_direction_and_gain(self):
        for vehicle, expected in ((False, [100, 93, 90, 87, 80]),
                                  (True, [130, 105, 90, 75, 50])):
            with self.subTest(vehicle=vehicle):
                codes = [steering_code(a, vehicle=vehicle) for a in (-1., -.1, 0., .1, 1.)]
                self.assertEqual(codes, expected)
                for bad in (np.nan, np.inf, -np.inf):
                    with self.assertRaises((ValueError, OverflowError)):
                        steering_code(bad, vehicle=vehicle)


class FootprintTest(unittest.TestCase):
    def test_partial_overlap_with_paint_and_full_exit_on_both_sides(self):
        self.assertFalse(outside((0., START_Y, pi)))
        for direction in (-1, 1):
            # Outermost front tyre reaches 112 mm from the car centre.
            limit = LANE_WIDTH/2 + .112
            self.assertFalse(outside((0., START_Y + direction*(limit-.001), pi)))
            self.assertTrue(outside((0., START_Y + direction*(limit+.001), pi)))

    def test_perpendicular_overhang(self):
        y = START_Y + LANE_WIDTH/2 + .23
        self.assertFalse(outside((0., y, -pi/2)))  # Nose still over the paint.
        self.assertTrue(outside((0., y, pi/2)))    # Tail has cleared the paint.


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.scan = SimpleNamespace(ranges=np.full(360, 2.), angle_min=0.,
                                    angle_increment=pi/180, range_min=.12, range_max=12.)

    def test_forward_is_sensor_180_degrees_and_nearest_return_wins(self):
        d = self.scan.ranges
        d[[0, 161, 199]] = .2
        d[[168, 192]] = [.88, .62]
        d[178:182] = [np.nan, np.inf, .05, 13.]
        self.assertAlmostEqual(clearance(self.scan), .62)
        with self.assertRaises(RuntimeError):
            check_scan(clearance(self.scan), 0.)

    def test_forward_sector_can_straddle_scan_seam(self):
        self.scan.angle_min = pi
        self.scan.angle_increment = -pi/180
        self.scan.ranges[[180, 2, 358]] = [.2, .95, .83]
        self.assertAlmostEqual(clearance(self.scan), .83)

    def test_missing_or_sparse_forward_sector(self):
        self.scan.ranges[160:201] = np.inf
        self.assertIsNone(clearance(self.scan))
        self.scan.ranges[175:185] = 2.
        self.assertIsNone(clearance(self.scan))
        self.scan.ranges[170:190] = 2.
        self.assertEqual(clearance(self.scan), 2.)
        self.scan.angle_increment = 0.
        with self.assertRaises(ValueError):
            clearance(self.scan)

    def test_blind_centre_is_not_cleared_by_side_returns(self):
        self.scan.ranges[173:188] = np.inf
        self.scan.ranges[179:181] = 2.
        self.assertIsNone(clearance(self.scan))
        with self.assertRaises(RuntimeError):
            check_scan(clearance(self.scan), .01)

    def test_partial_scan_must_span_both_sides_of_front(self):
        for begin, end in ((175, 186), (162, 185), (175, 199)):
            with self.subTest(begin=begin, end=end):
                self.scan.angle_min = radians(begin)
                self.scan.ranges = np.full(end - begin, 3.)
                self.assertIsNone(clearance(self.scan))

    def test_thresholds_and_invalid_inputs(self):
        check_scan(.70, 0.)
        check_scan(.70, .3199)
        for distance in (None, np.nan, np.inf, -np.inf, .6999):
            with self.subTest(distance=distance), self.assertRaises(RuntimeError):
                check_scan(distance, 0.)
        for age in (-.01, .32, np.inf, np.nan):
            with self.subTest(age=age), self.assertRaises(RuntimeError):
                check_scan(1., age)


class OperatorInputTest(unittest.TestCase):
    def test_mission_speed_and_neutral_are_logged_and_forwarded(self):
        # Feed callbacks directly into a fake ROS loop. Never launch ROS or a motor thread.
        node, motor, launch, mission = Mock(), Mock(), Mock(), Mock()
        launch.poll.return_value = None
        node.count_publishers.return_value = 1
        callbacks = {}
        node.create_subscription.side_effect = lambda _, topic, fn, qos: callbacks.update({topic: fn})
        clock = node.get_clock.return_value.now.return_value
        mission.ready, mission.finished = True, False
        mission.driver.cues = {}
        mission.update.side_effect = [(91, True), (90, False)]
        mission.speed_code = 108  # Simulate a stale speed on the second callback.

        def deliver():
            for index, topic in enumerate(('/scan', '/camera/image_raw', '/camera/image_raw')):
                stamp = SimpleNamespace(sec=4, nanosec=index*10_000_000)
                clock.nanoseconds = 4_000_000_000+stamp.nanosec
                callbacks[topic](SimpleNamespace(header=SimpleNamespace(stamp=stamp),
                                                 width=640, height=480))

        ros = SimpleNamespace(ok=Mock(side_effect=[True, False]),
                              spin_once=lambda node, timeout_sec: deliver())
        modules = {'rclpy': ros, 'rclpy.qos': SimpleNamespace(QoSProfile=Mock(), ReliabilityPolicy=Mock()),
                   'sensor_msgs.msg': SimpleNamespace(Image=object, LaserScan=object)}
        image = np.zeros((480, 640, 3), np.uint8)
        with TemporaryDirectory() as folder, patch.dict(sys.modules, modules), \
                patch('src.debug.sensors.decode_image', return_value=image):
            root = Path(folder)
            with self.assertRaises(StopRequested):
                operate(node, motor, launch, root, False, lambda: False, mission=mission)
            with (root/'camera.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([row['speed_code'] for row in rows], ['108', '90'])
        self.assertEqual([call.kwargs for call in motor.update.call_args_list],
                         [dict(moving=True, speed_code=108), dict(moving=False, speed_code=90)])

    def receive(self, packet, onboard, elapsed=.05):
        readable = [0] if packet is not None else []
        with patch('src.vehicle.reactive.select.select', return_value=(readable, [], [])), \
                patch('src.vehicle.reactive.os.read', return_value=packet) as read:
            result = operator_input(1., 1. + elapsed, onboard=onboard)
            if packet is None:
                read.assert_not_called()
            return result

    def test_onboard_tolerates_silence_and_stops_on_any_input(self):
        self.assertEqual(self.receive(None, True, 60.), 1.)
        for data in (b'!', b'\n', b'.', b'H', b'G', b'other'):
            with self.subTest(data=data), self.assertRaises(StopRequested):
                self.receive(data, True, 60.)

    def test_supervised_needs_timely_dots_and_rejects_backlog(self):
        self.assertEqual(self.receive(None, False), 1.)
        self.assertEqual(self.receive(b'...', False), 1.05)
        for data, delay in ((None, .251), (b'...', .251), (b'.x', .02)):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                self.receive(data, False, delay)

    def test_stop_with_queued_bytes_and_eof_both_end_session(self):
        for onboard in (True, False):
            with self.subTest(onboard=onboard):
                with self.assertRaises(StopRequested):
                    self.receive(b'...!..', onboard)
                with self.assertRaises(RuntimeError):
                    self.receive(b'', onboard)
