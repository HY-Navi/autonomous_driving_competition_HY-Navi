"""No network, motor or ROS hardware. Generate ideal /scan and motor logs."""
from math import cos, pi, radians, sin, tan
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.measure.capture import Recorder
from src.measure.common import write_csv
from src.measure.intrinsics import export_info
from src.measure.motion import analyze, check
from src.measure.motor import Log, moving_target
from src.measure.scans import ScanLog


class MotionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def generate(self, angle=5, speed=.4):
        scan = ScanLog(self.root)
        k = tan(radians(angle))/.27
        for i in range(30):
            t = i/10
            arc = speed*max(0., t-1.7)
            yaw = k*arc
            approach = sin(yaw)/k if k else arc
            d = 4 - min(t, 1.7)*speed - approach - .28*cos(yaw)
            offsets = np.arange(360)*pi/180 - pi
            ranges = d / np.maximum(.01, np.cos(offsets+yaw))
            header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0), frame_id='laser')
            msg = SimpleNamespace(ranges=ranges, angle_min=0, angle_increment=pi/180,
                                  range_min=.12, range_max=12., scan_time=.1,
                                  time_increment=.00028, header=header)
            scan.receive(msg, int(1e9*t), 0)
        scan.close()
        rows = [dict(event='write', before_ns=round(i*1e9/30),
                     steer=(85 if angle>0 else 95) if angle and 45<=i<90 else 90,
                     speed=94 if 0<=i<90 else 90) for i in range(-1,91)]
        write_csv(self.root/'motor.csv', rows)

    def test_stationary(self):
        self.generate(0., 0.)
        result = check(self.root)
        self.assertEqual(result['valid'], 30)
        self.assertAlmostEqual(result['period_ms'], 100)
        self.assertAlmostEqual(result['yaw_std_deg'], 0)
        with self.assertRaises(ValueError):
            analyze(self.root, self.root/'motor.csv', self.root)

    def test_left(self):
        self.generate()
        result = analyze(self.root, self.root/'motor.csv', self.root)
        self.assertAlmostEqual(result['straight']['mps'], .4, places=4)
        self.assertAlmostEqual(result['turn']['equivalent_deg'], 5., places=3)
        self.assertAlmostEqual(result['yaw_response_lag_ms'], 200., places=1)

    def test_right(self):
        self.generate(-5.)
        result = analyze(self.root, self.root/'motor.csv', self.root)
        self.assertAlmostEqual(result['delta_deg'], -5., places=3)

    def test_straight_and_clock_check(self):
        self.generate(0)
        result = analyze(self.root, self.root/'motor.csv', self.root)
        self.assertAlmostEqual(result['straight']['mps'], .4, places=4)
        self.assertIsNone(result['yaw_response_lag_ms'])
        other = self.root/'other'
        other.mkdir()
        (self.root/'boot.txt').write_text('first')
        (other/'boot.txt').write_text('second')
        with self.assertRaisesRegex(ValueError, '부팅'):
            analyze(self.root, other/'motor.csv', other)

    def test_only_explicit_arc(self):
        log = Log(lambda _: None, (85,94))
        self.assertEqual(moving_target((90,94), log.arc, 1.49), (90,94))
        self.assertEqual(moving_target((90,94), log.arc, 1.5), (85,94))
        self.assertEqual(moving_target((90,94), None, 3), (90,94))
        log.write((85,94))
        for target in [(95,94), (85,96), (80,94)]:
            with self.assertRaises(ValueError):
                log.write(target)
        with self.assertRaises(ValueError):
            Log(lambda _: None).write((85,94))

    def test_capture_info(self):
        camera = Recorder(self.root, 1)
        header = SimpleNamespace(frame_id='camera')
        roi = SimpleNamespace(x_offset=0, y_offset=0, width=0, height=0)
        info = SimpleNamespace(width=32, height=24, binning_x=0, binning_y=0, roi=roi,
                               k=[30,0,16,0,30,12,0,0,1], d=[-.1,0,0,0,0],
                               header=header, distortion_model='plumb_bob')
        camera.info(info)
        frame = SimpleNamespace(width=32, height=24, header=header, encoding='bgr8',
                                step=96, data=bytes(32*24*3))
        camera.receive(frame, 1, 2, 3)
        camera.close()
        report = export_info(self.root, self.root/'lens')
        self.assertEqual(report['dist'][0], -.1)
