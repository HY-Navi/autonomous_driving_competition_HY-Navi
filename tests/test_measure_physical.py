"""External measurements from synthetic video readings. No hardware or ROS."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.measure import physical as p


def steering(trial='A', steer=80, wheel='left', error='5', sign=1):
    return [dict(zip(p.STEERING, map(str, (trial, wheel, steer, 100, error, t, a*sign))))
            for t, a in [(0, 179), (30, 179), (60, 179), (110, 179), (120, -179),
                         (140, -174), (150, -171), (170, -171), (200, -171)]]


class PhysicalTest(TestCase):
    def test_angles_and_intervals(self):
        self.assertAlmostEqual(p.wheel_heading((50, 50), (0, 0)), 135)
        with self.assertRaises(ValueError):
            p.wheel_heading((5, 5), (5, 8))
        r = p.steering_result(steering())
        self.assertEqual(r['delta_deg'], 10)
        self.assertEqual(r['t10_ms'], 20)
        self.assertEqual(r['t90_ms'], 50)
        self.assertEqual(r['t10_interval_ms'], [5, 25])
        self.assertEqual(r['t90_interval_ms'], [35, 55])
        self.assertEqual(p.steering_result(steering(steer=100, sign=-1))['delta_deg'], -10)

    def test_bad_sync_or_plateau(self):
        estimate = p.steering_result(steering(error=''))
        self.assertIsNone(estimate['t90_ms'])
        self.assertEqual(estimate['delta_deg'], 10)
        self.assertIsNone(p.steering_result(steering(steer=100))['t10_ms'])
        bad = steering()
        bad[-1]['angle_deg'] = '-179'
        self.assertIn('unstable_baseline_or_plateau', p.steering_result(bad)['warnings'])
        with self.assertRaises(ValueError):
            p.steering_result(bad[:5])
        with self.assertRaises(ValueError):
            p.steering_result(bad + bad[:1])

    def test_motor_interval_and_gate_sync(self):
        from src.measure.physical import gates, speed_window
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        log = self.root/'motor.csv'
        values = [90] + [96]*11 + [90]
        log.write_text('event,before_ns,steer,speed\n' + ''.join(
            f'write,{i*33_000_000},90,{v}\n' for i, v in enumerate(values)))
        self.assertEqual(speed_window(log, 96), (33, 396))
        with self.assertRaises(ValueError):
            speed_window(log, 95)
        args = SimpleNamespace(root=self.root, trial='S', motor=log, speed=96,
                               entry_frame=10, exit_frame=30, fps=100., distance_m=.1,
                               sync_frame=0, clock_ms=0, sync_error_ms=8)
        gates(args)
        args.exit_frame = 39
        args.trial = 'S2'
        with self.assertRaises(ValueError):
            gates(args)

    def test_actual_step(self):
        with TemporaryDirectory() as name:
            path = Path(name)/'motor.csv'
            path.write_text('event,before_ns,steer,speed\nwrite,1000000,90,90\n'
                            'write,50000000,80,90\nwrite,80000000,80,90\n'
                            'write,110000000,90,90\n')
            self.assertEqual(p.step_window(path, 80), (50, 110))
            with self.assertRaises(ValueError):
                p.step_window(path, 100)
            path.write_text(path.read_text().replace('80,90', '80,98'))
            with self.assertRaises(ValueError):
                p.step_window(path, 80)

    def test_summary_and_non_overwrite(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            p.init(root)
            for trial, speed, n in [('S1', 96, 240), ('S2', 96, 120), ('S3', 98, 60)]:
                args = SimpleNamespace(root=root, speed=speed, trial=trial, distance_m=1.,
                                       entry_frame=120, exit_frame=120+n, fps=120)
                p.gates(args)
            p.init(root)
            with self.assertRaises(ValueError):
                p.gates(args)
            for t in ('A', 'B'):
                p.append(root, 'steering.csv', p.STEERING, [list(r.values()) for r in steering(t)])
            report = p.analyze(root)
            self.assertEqual(report['by_speed'][0]['mps']['median'], .75)
            self.assertEqual(report['by_steer'][0]['t90_ms']['count'], 2)
            self.assertEqual(report['speed'][2]['mps'], 2.)
            self.assertTrue((root/'physical.json').exists())

    def test_video_marks_with_scripted_clicks(self):
        import cv2
        import numpy as np

        with TemporaryDirectory() as folder, patch('cv2.VideoCapture') as cap:
            root = Path(folder)
            path = root/'motor.csv'
            path.write_text('event,before_ns,steer,speed\nwrite,1000000,90,90\n'
                            'write,150000000,80,90\nwrite,600000000,90,90\n')
            args = SimpleNamespace(root=root, motor=path, steer=80, trial='L1', wheel='left',
                                   video='fake', clock_ms=0, sync_frame=0, fps=20, sync_error_ms=5)
            cap.return_value.read.return_value = True, np.zeros((80, 240, 3), np.uint8)
            clicks = iter((0, 0, 0, 0, 10, 15, 15, 15, None))

            def input_key(_):
                step = next(clicks)
                if step is None:
                    return ord('s')
                callback = mouse.call_args.args[1]
                callback(cv2.EVENT_LBUTTONDOWN, 50, 60, 0, None)
                callback(cv2.EVENT_LBUTTONDOWN, 150, 60-step, 0, None)
                return ord(' ')

            with patch('cv2.setMouseCallback') as mouse, patch('cv2.waitKey', input_key), \
                    patch('cv2.namedWindow'), patch('cv2.imshow'), patch('cv2.destroyAllWindows'), \
                    patch('cv2.getWindowProperty', return_value=1):
                p.mark(args)
            result = p.analyze(root)['steering'][0]
            self.assertAlmostEqual(result['delta_deg'], 8.53, places=2)
            self.assertEqual(result['t10_ms'], 50)
            self.assertEqual(result['t90_ms'], 100)

    def test_invalid_gate_times(self):
        for distance, end in [(0, 10), (1, 0), (1, -1), (1, 'NaN')]:
            with self.assertRaises(ValueError):
                p.speed_result(dict(trial='1', speed=98, entry_ms=0, exit_ms=end,
                                    distance_m=distance))
