"""Exercise the same analysis and logging path as the ROS callbacks without ROS."""
import contextlib
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.debug.sensor_metrics import Timing, camera_metrics, lidar_metrics
from src.debug.sensor_view import render
from src.checks.ros_env import _prefixes
from src.debug.sensors import Session, decode_image, receive_message, report


def make_scan():
    return SimpleNamespace(angle_min=0, angle_increment=math.pi / 180,
                           range_min=.15, range_max=8., ranges=[2.] * 360)


class TimingTest(unittest.TestCase):
    def test_transport_delay_and_source_gaps_are_independent(self):
        clock = Timing(100, .4)
        fields, events = clock.sample(.5, 1_010_000_000, 1_000_000_000)
        self.assertNotIn('arrival_ms', fields)
        self.assertEqual(events, [])
        fields, events = clock.sample(.65, 1_160_000_000, 1_050_000_000)
        self.assertEqual((fields['stamp_ms'], fields['age_ms'], fields['arrival_ms']),
                         (50, 110, 150))
        self.assertEqual(events, ['arrival_gap', 'old'])
        _, events = clock.sample(.7, 1_210_000_000, 1_200_000_000)
        self.assertEqual(events, ['source_gap'])

    def test_stamp_errors_and_stream_loss(self):
        clock = Timing(350, .5)
        self.assertEqual(clock.check_silence(.5), 'missing')
        self.assertIsNone(clock.check_silence(.8))
        for stamp, expected in [(0, 'no_stamp'), (2_000, 'future_stamp'), (500, 'stamp_reset')]:
            row, events = clock.sample(1, 1_000, stamp)
            self.assertIn(expected, events)
            if stamp != 500:
                self.assertNotIn('age_ms', row)
        self.assertEqual(clock.check_silence(1.5), 'stale')
        self.assertIsNone(clock.check_silence(2.5))
        _, events = clock.sample(3, 2_000, 1_500)
        self.assertIn('arrival_gap', events)
        self.assertFalse(clock.timed_out)


class SensorMetricsTest(unittest.TestCase):
    def test_ros_image_encodings_and_row_padding(self):
        formats = {'bgr8': ([3, 2, 1], [3, 2, 1]), 'rgb8': ([1, 2, 3], [3, 2, 1]),
                   'rgba8': ([1, 2, 3, 99], [3, 2, 1]), 'bgra8': ([3, 2, 1, 99], [3, 2, 1]),
                   'mono8': ([1], [1, 1, 1])}
        for encoding, (pixel, expected) in formats.items():
            with self.subTest(encoding=encoding):
                row = bytes(pixel * 4 + [111, 222])
                msg = SimpleNamespace(width=4, height=4, step=len(row), data=row * 4,
                                      encoding=encoding)
                frame = decode_image(msg)
                self.assertEqual(frame.shape, (4, 4, 3))
                self.assertTrue(np.all(frame == expected))
                msg.data = row
                with self.assertRaises(ValueError):
                    decode_image(msg)

    def test_unsupported_or_inconsistent_images(self):
        msg = SimpleNamespace(width=4, height=4, step=4, data=bytes(16), encoding='bgr8')
        with self.assertRaises(ValueError):
            decode_image(msg)
        msg.encoding = 'mono16'
        with self.assertRaises(ValueError):
            decode_image(msg)

    def test_camera_bottom_right_and_static(self):
        frame = np.full((48, 64, 3), 60, np.uint8)
        _, _, gray = camera_metrics(frame, None)
        self.assertEqual(camera_metrics(frame, gray)[1], ['repeat'])
        frame[33::3, 49::3] = 255
        fields, events, _ = camera_metrics(frame, gray)
        self.assertEqual(fields['hot_cell'], 'D3')
        self.assertIn('pixel_spikes', events)
        self.assertGreater(fields['change'], 0)
        self.assertIn('brightness_jump', camera_metrics(frame + 80, gray)[1])

    def test_lidar_direction_bad_returns_and_isolated_spike(self):
        scan = make_scan()
        scan.ranges[:4] = [float('inf'), float('nan'), .14, 9.]
        scan.ranges[170] = .6
        scan.ranges[210:230] = [1.] * 20  # Real edge, not an isolated beam.
        row, events, data = lidar_metrics(scan)
        self.assertEqual(row['front_m'], .6)
        self.assertEqual(row['invalid_pct'], 1.11)
        self.assertEqual(row['invalid_sector_deg'], -180)
        self.assertEqual(row['spikes'], 1)
        self.assertEqual(row['spike_deg'], -10)
        self.assertIn('range_spike', events)
        self.assertTrue(data[3][170])
        scan.ranges[:] = [float('nan')] * 360
        row, events, _ = lidar_metrics(scan)
        self.assertNotIn('front_m', row)
        self.assertEqual(events, ['low_returns'])

    def test_invalid_data(self):
        scan = make_scan()
        scan.ranges = []
        with self.assertRaises(ValueError):
            lidar_metrics(scan)
        with self.assertRaises(ValueError):
            camera_metrics(None, None)

    def test_lidar_seam_is_checked_only_for_full_scans(self):
        scan = make_scan()
        scan.angle_min = -math.pi
        for count in (360, 361, 180):
            scan.ranges = [.5] + [2.] * (count - 1)
            fields, events, _ = lidar_metrics(scan)
            if count == 180:
                self.assertNotIn('range_spike', events)
            else:
                self.assertEqual(fields['spike_deg'], 0.)
                self.assertEqual(fields['front_m'], .5)


class SessionTest(unittest.TestCase):
    def test_recovery_during_poll_records_timeout_once(self):
        stream = io.StringIO()
        run = Session(stream)
        frame = np.full((48, 64, 3), 60, np.uint8)
        run.receive('camera', 0., 100, 100, lambda: frame)
        run.check(.39)
        with contextlib.redirect_stdout(io.StringIO()):
            run.receive('camera', .41, 410_000_100, 410_000_100, lambda: frame)
            run.check(.42)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[1]['sensor'], rows[1]['events']), ('camera', 'stale'))
        self.assertIn('arrival_gap', rows[2]['events'])
        self.assertFalse(run.clocks['camera'].timed_out)

    def test_snapshot_failure_keeps_csv_and_disables_further_images(self):
        for error in (None, cv2.error('encoder failed')):
            stream = io.StringIO()
            run = Session(stream, Path('unused'))
            with patch.object(cv2, 'imwrite', return_value=False, side_effect=error) as save, \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                run.receive('lidar', 0., 100, 0, make_scan)
                run.receive('lidar', 3., 3_000_000_100, 3_000_000_100, make_scan)
            save.assert_called_once()
            stream.seek(0)
            samples = [r for r in csv.DictReader(stream) if r['seq']]
            self.assertEqual(samples[0]['events'], 'no_stamp|snapshot_error')
            self.assertEqual(samples[0]['snapshot'], '')
            self.assertEqual(samples[1]['front_m'], '2.0')

    def test_message_header_and_record_time(self):
        stream = io.StringIO()
        msg = make_scan()
        msg.header = SimpleNamespace(stamp=SimpleNamespace(sec=3, nanosec=20_000_000))
        with contextlib.redirect_stdout(io.StringIO()):
            receive_message(Session(stream), 'lidar', msg, .5, 4_020_000_000)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual([r['events'] for r in rows[:-1]], ['missing', 'missing'])
        row = rows[-1]
        self.assertEqual(row['events'], 'old')
        self.assertEqual(float(row['age_ms']), 1000.)
        self.assertEqual(float(row['elapsed_s']), .5)

    def test_python_report_does_not_bootstrap_ros(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path / 'metrics.csv').open('w', newline='') as stream:
                Session(stream).receive('lidar', 0., 1000, 900, make_scan)
            cmd = [sys.executable, '-m', 'src.debug.sensors', 'report', tmp]
            result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1],
                                    env=dict(os.environ, ROS_DISTRO='unavailable'),
                                    capture_output=True, text=True, check=True)
            self.assertIn('lidar · 1건', result.stdout)
            self.assertTrue((path / 'report.html').is_file())

    def test_merged_and_isolated_workspace_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(RuntimeError):
                _prefixes(root)
            for pkg in ('a', 'b'):
                (root / pkg / 'share/ament_index').mkdir(parents=True)
            self.assertEqual(_prefixes(root), [root / 'a', root / 'b'])
            (root / 'share/ament_index').mkdir(parents=True)
            self.assertEqual(_prefixes(root), [root])

    def test_log_images_timeouts_and_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(tmp)
            with (path / 'metrics.csv').open('w', newline='') as stream:
                run = Session(stream, path)
                frame = np.full((480, 640, 3), 90, np.uint8)
                scan = make_scan()
                scan.ranges[180] = 1.
                run.receive('camera', 0, 100_000_000, 100_000_000, lambda: frame)
                run.receive('lidar', .01, 110_000_000, 100_000_000, lambda: scan)
                run.check(.55)
                run.mark(.56)
                run.receive('camera', .6, 700_000_000, 680_000_000, lambda: frame)
                run.receive('lidar', .7, 800_000_000, 780_000_000, lambda: scan)
                combined = render(.7, run.latest, run.clocks)
                self.assertEqual(combined.shape, (580, 1120, 3))
                self.assertGreater(combined[120, 120, 0], 60)
                self.assertEqual(combined[60 + 170, 640 + 240].tolist(), [50, 140, 255])
                run.status(.7)
            with (path / 'metrics.csv').open() as stream:
                recorded = list(csv.DictReader(stream))
            self.assertEqual([r['events'] for r in recorded[2:4]], ['stale', 'stale'])
            self.assertEqual(len(list(path.glob('*.jpg'))), 2)
            self.assertEqual(recorded[4]['sensor'], 'marker')
            self.assertEqual(recorded[5]['marker'], '1')
            snapshot = cv2.imread(str(path / recorded[5]['snapshot']))
            self.assertEqual(snapshot.shape, combined.shape)
            report(path)
            page = (path / 'report.html').read_text()
            self.assertNotIn('/*DATA*/', page)
            self.assertIn(recorded[5]['snapshot'], page)
            for expected in ('camera · 2건', 'lidar · 2건', 'range_spike', 'repeat', 'stale',
                             'arrival_ms · p95 600.00', '구간 1 시작 · 0.56s', 'M0 1회, M1 1회'):
                self.assertIn(expected, out.getvalue())

    def test_intentionally_disabled_snapshots_and_bad_message(self):
        stream = io.StringIO()
        run = Session(stream)
        with contextlib.redirect_stderr(io.StringIO()):
            run.receive('camera', .1, 100, 50, lambda: None)
        run.receive('lidar', .2, 200, 80, make_scan)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]['events'], 'invalid_message')
        self.assertFalse(rows[1]['snapshot'])
        self.assertEqual(rows[1]['front_m'], '2.0')


if __name__ == '__main__':
    unittest.main()
