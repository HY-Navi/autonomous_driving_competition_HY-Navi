"""Stationary shadow mode uses live observations and never opens a motor."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.measure import latency, shadow


def image(lanes=True):
    frame = np.zeros((240, 320, 3), np.uint8)
    if lanes:
        for side in (-1, 1):
            cv2.line(frame, (160 + side*56, 150), (160 + side*116, 239), (240, 240, 240), 9)
    return SimpleNamespace(height=240, width=320, step=960, encoding='bgr8', data=frame.tobytes())


class ShadowTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_blank_frames_never_count_as_lane_detections(self):
        for stationary in (True, False):
            probe = latency.Timing(stationary=stationary)
            for _ in range(20):
                probe.receive(image(False), time.monotonic_ns(), 0, 0)
                probe.tick()
            summary = probe.save(self.root)
            self.assertEqual(summary['matched'], 0)
            self.assertEqual(summary['valid_actions'], 0)
            self.assertEqual(summary['unobserved'], 20)
            if stationary:
                self.assertTrue(all(r['action_rad'] is None for r in probe.rows))

    def test_stationary_does_not_advance_or_predict_through_loss(self):
        probe = latency.Timing(stationary=True)
        with patch.object(probe.tracker, 'predict') as predict:
            probe.receive(image(), time.monotonic_ns(), 0, 0)
            probe.tick()
            probe.receive(image(False), time.monotonic_ns(), 0, 0)
            probe.tick()
            predict.assert_not_called()
        self.assertIsNone(probe.rows[-1]['action_rad'])
        self.assertEqual(probe.save(self.root)['matched'], 1)

    def test_requires_recent_observations_and_lidar_returns(self):
        probe = latency.Timing(stationary=True)
        for _ in range(10):
            probe.receive(image(), time.monotonic_ns(), 0, 0)
            probe.tick()
        end = time.monotonic_ns()
        scans = [dict(rx_ns=end-i, valid_points=1) for i in (200_000_000, 0)]
        for rows, finished, now in (([], True, end), (scans, False, end),
                                    (scans, True, end+1_000_000_000)):
            self.assertTrue(shadow.report(probe, rows, self.root, finished, now)['issues'])
        self.assertFalse(shadow.report(probe, scans, self.root, True, end)['issues'])
        probe.tracker.samples.clear()
        self.assertTrue(shadow.report(probe, scans, self.root, True, end)['issues'])

    def test_subscription_only_by_default(self):
        def stream(args, receive, tick, *, scan, drivers):
            self.assertIsNone(drivers)
            for _ in range(10):
                receive(image(), time.monotonic_ns(), 0, 0)
                tick()
                scan(SimpleNamespace(ranges=[1.]*360, angle_min=0., angle_increment=np.pi/180,
                                     range_min=.1, range_max=12.), time.monotonic_ns(), 0)
            return True, time.monotonic_ns()

        out = self.root/'run'
        with patch.object(shadow, 'subscribe', stream), patch.object(latency, 'serial_session') as serial, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            shadow.main(['--out', str(out)])
            for bad in (['--neutral-serial'], ['--drive'], ['--start-sensors', '--domain-id', '183']):
                with self.assertRaises(SystemExit):
                    shadow.main(bad)
            serial.assert_not_called()
        result = json.loads((out/'shadow.json').read_text())
        self.assertEqual(result['mode'], 'no_serial')
        self.assertEqual(result['lidar']['with_returns'], 10)
        self.assertEqual(result['matched'], 10)
        self.assertFalse((out/'motor.csv').exists())

    def test_selected_policy_is_checked_and_recorded_before_real_use(self):
        policy = self.root/'candidate.json'
        out = self.root/'check'
        args = ['--policy', str(policy), '--out', str(out)]
        with patch.object(shadow, 'subscribe', return_value=(True, 1)) as subscribe, \
                patch.object(shadow, 'report', return_value={'issues': []}), \
                patch.object(latency, 'serial_session') as serial, redirect_stdout(io.StringIO()):
            policy.write_text('{"weights":[1,2]}')
            with self.assertRaises(ValueError):
                shadow.main(args)
            subscribe.assert_not_called()
            weights = [0.2, 0.4, 0.1, 0.2, 4.1]
            policy.write_text(json.dumps({'weights': weights}))
            shadow.main(args)
            source = json.loads((out/'source.json').read_text())
            self.assertEqual(source['policy'], policy.name)
            self.assertEqual(source['weights'], weights)
            serial.assert_not_called()

    def test_colcon_editable_install_resolves_build_tree(self):
        from src.checks.ros_env import _python_paths
        prefix = self.root/'install/hanyang_finals'
        packages = prefix/'lib/python3.10/site-packages'
        packages.mkdir(parents=True)
        build = self.root/'build/hanyang_finals'
        build.mkdir(parents=True)
        (packages/'hanyang-finals.egg-link').write_text(f'{build}\n.')
        (packages/'stale.egg-link').write_text('missing\n.')
        self.assertEqual(list(_python_paths([prefix], '3.10')), [build.resolve(), packages])
        self.assertEqual(list(_python_paths([prefix], '3.12')), [])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Jetson launch is Linux only')
    def test_launch_sensor_nodes_only_and_reject_existing_publisher(self):
        from src.checks import check_vehicle as checks
        node = Mock()
        with patch.object(checks, 'device_lock', return_value=nullcontext()), \
                patch.object(shadow.time, 'sleep'), patch.object(checks, 'ros_environment'), \
                patch.object(checks, 'sensor_launch', return_value=nullcontext()) as launch:
            node.count_publishers.return_value = 1
            with self.assertRaises(RuntimeError), shadow.start_sensors(node):
                pass
            launch.assert_not_called()
            node.count_publishers.return_value = 0
            with shadow.start_sensors(node):
                pass
            self.assertEqual(launch.call_args.args, (str(checks.HERE/'single_sensor.launch.py'),
                             'camera_device:=/dev/video0', 'lidar_port:=/dev/ttyUSB0'))
