"""Offline measurement path, no ROS installation, SSH, display or physical serial."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout
import sys
import time

import cv2
import numpy as np

from src.measure.capture import Recorder
from src.measure.latency import Timing
from src.measure import latency, motor
from src.measure.preview import preview


def sample():
    image = np.zeros((240, 320, 3), np.uint8)
    image[:] = 25
    for sign in (1, -1):
        cv2.line(image, (160 + sign*56, 150), (160 + sign*116, 239), (240, 240, 240), 9)
    return SimpleNamespace(height=240, width=320, step=960,
                           encoding='bgr8', data=image.tobytes())


class LiveTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_sequence_and_review(self):
        camera = Recorder(self.root, 2)
        for i in range(5):
            camera.receive(sample(), 33_333_333*i, i, i-1)
        camera.close()
        with (self.root/'frames.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['seq'] for r in rows if r['file']], ['0', '2', '4'])
        np.testing.assert_array_equal(cv2.imread(str(self.root/rows[0]['file'])),
                                      np.frombuffer(sample().data, np.uint8).reshape(240, 320, 3))
        cap = cv2.VideoCapture(str(preview(self.root)))
        self.assertTrue(cap.read()[0])
        cap.release()

    def test_invalid_camera(self):
        camera = Recorder(self.root, 1)
        msg = sample()
        msg.data = b'bad'
        camera.receive(msg, 0, 0, 0)
        with self.assertRaises(RuntimeError):
            camera.close()
        self.assertEqual(json.loads((self.root/'capture.json').read_text())['error'], 1)

    def test_same_frame_to_serial_and_overwrite(self):
        calls = []
        log = motor.Log(calls.append)
        probe = Timing(log)
        for i in range(2):
            probe.receive(sample(), time.monotonic_ns(), i, i)
        probe.tick()
        probe.tick()
        result = probe.save(self.root)
        self.assertEqual(calls, [(90, 90), (90, 90)])
        self.assertEqual(result['matched'], 1)
        self.assertEqual(probe.rows[0]['status'], 'superseded')
        self.assertIsNone(probe.rows[0]['before_ns'])
        self.assertEqual(probe.rows[1]['before_ns'], log.rows[0]['before_ns'])
        self.assertEqual(probe.rows[1]['motor_seq'], 0)
        for a, b in zip(('rx_ns', 'decision_ns', 'slot_ns', 'before_ns'),
                        ('decision_ns', 'slot_ns', 'before_ns', 'after_ns')):
            self.assertLessEqual(probe.rows[1][a], probe.rows[1][b])

    def test_dry_and_calibration(self):
        path = self.root/'calibration.json'
        path.write_text(json.dumps(dict(width=320, height=240, dist=[0.]*5,
                             K=[[210, 0, 160], [0, 210, 120], [0, 0, 1]])))
        probe = Timing(calibration=path)
        probe.receive(sample(), time.monotonic_ns(), 0, 0)
        probe.tick()
        self.assertIsNone(probe.save(self.root)['tx_end_ms'])
        probe.size = (640, 480)
        with self.assertRaises(ValueError):
            probe.receive(sample(), time.monotonic_ns(), 0, 0)

    def test_shadow_policy_selection_without_hardware(self):
        folder = Path(__file__).resolve().parents[1]/'sim/rl'

        def stream(args, receive, tick):
            receive(sample(), time.monotonic_ns(), 0, 0)
            tick()

        for name in ('policy_surface.json', 'policy_stress.json'):
            policy = folder/name
            metadata = json.loads(policy.read_text(encoding='utf-8'))
            argv = ['latency', '--out', str(self.root/name)]
            if name == 'policy_stress.json':
                argv += ['--policy', str(policy)]
            else:
                self.assertEqual(metadata['epoch'], 46)
            with patch.object(latency, 'subscribe', stream), patch.object(latency, 'serial_session') as serial, \
                    patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                latency.main()
                serial.assert_not_called()
            source = json.loads((self.root/name/'source.json').read_text(encoding='utf-8'))
            self.assertEqual(source['policy'], name)
            self.assertEqual(source['weights'], metadata['weights'])

    def test_invalid_weights(self):
        path = self.root/'policy.json'
        for weights in ([1, 2, 3, 4], [0.]*4+[float('inf')], [2, 1, 3, '0', 1], [[1]]*5):
            path.write_text(json.dumps(dict(weights=weights)), encoding='utf-8')
            with self.assertRaises(ValueError):
                Timing(weights_path=path)

    def test_deadman_latches_and_envelope(self):
        for last, key in ((.21, b'w'), (.1, b'x'), (.25, None)):
            gate = motor.Deadman()
            self.assertFalse(gate.update(b'w', 0))
            self.assertTrue(gate.update(b'w', .04))
            self.assertFalse(gate.update(key, last))
            self.assertFalse(gate.update(b'w', last+.01))
        log = motor.Log(lambda _: None)
        for bad in ((90, 99), (74, 90), (80, 98)):
            with self.assertRaises(ValueError):
                log.write(bad)
        log.write((75, 90))
        with self.assertRaises(ValueError):
            log.write((105, 90))

    def test_neutral_on_exception(self):
        from contextlib import nullcontext
        calls = []
        fake = SimpleNamespace(NEUTRAL=(90,90), ARDUINO_PORT='fake',
                               open_arduino=lambda _: nullcontext(object()),
                               wait_for_arduino=lambda _: None,
                               write_motor_command=lambda port, value: calls.append(value))
        def once(write, cmd, duration):
            write(cmd)
        with patch.dict(sys.modules, {'hanyang_finals': SimpleNamespace(motor=fake),
                        'src.checks.runtime': SimpleNamespace(motor_lock=nullcontext)}), \
                patch.object(motor, 'hold', once), patch.object(motor, 'signal') as sig:
            sig.SIGINT, sig.SIGTERM, sig.SIGHUP = 2, 15, 1
            with self.assertRaises(KeyboardInterrupt):
                with motor.serial_session(self.root) as log:
                    log.write((80,90))
                    raise KeyboardInterrupt
        self.assertEqual(calls, [(90,90), (80,90), (90,90)])
        self.assertTrue((self.root/'motor.csv').exists())

    def test_no_implicit_motor(self):
        with patch.object(motor, 'serial_session') as serial, redirect_stderr(io.StringIO()), \
                redirect_stdout(io.StringIO()):
            with patch.object(sys, 'argv', ['motor', '--speed', '94']):
                motor.main()
            for args in (['--speed', '94', '--live'], ['--steer', '106'], ['--speed', '119']):
                with patch.object(sys, 'argv', ['motor', *args]), self.assertRaises(SystemExit):
                    motor.main()
            serial.assert_not_called()
