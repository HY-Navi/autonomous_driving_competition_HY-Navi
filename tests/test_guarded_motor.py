"""Offline tests using a fake competition port. No ROS or device access."""
from contextlib import contextmanager, nullcontext
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.vehicle import guarded_motor as guarded


class GuardedMotorTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.calls = []
        self.locked = False
        self.port = Mock()
        self.driver = SimpleNamespace(NEUTRAL=(90, 90), ARDUINO_PORT='fake',
            open_arduino=Mock(return_value=nullcontext(self.port)), wait_for_arduino=Mock(),
            write_motor_command=self.write)
        self.fake = patch.dict(sys.modules, {
            'hanyang_finals': SimpleNamespace(motor=self.driver),
            'src.checks.runtime': SimpleNamespace(motor_lock=self.lock)})
        self.fake.start()
        self.addCleanup(self.fake.stop)

    @contextmanager
    def lock(self):
        self.locked = True
        try:
            yield
        finally:
            self.locked = False

    def write(self, port, command):
        self.assertTrue(self.locked)
        self.assertIs(port, self.port)
        self.calls.append(command)

    def rows(self):
        with (self.root / 'motor.csv').open(newline='') as stream:
            return list(csv.DictReader(stream))

    def test_speed_requests_are_bounded_and_neutral_has_priority(self):
        with self.assertRaises(ValueError):
            guarded.GuardedMotor(self.root, straight_code=99)
        motor = guarded.GuardedMotor(self.root, straight_code=110, verified_speed_bound=.80)
        motor._ready.set()
        with patch.object(guarded.time, 'monotonic_ns', return_value=1_000_000_000):
            motor.update(85, 990_000_000, speed_code=110)
            self.assertEqual(motor._target, (85, 990_000_000, 110))
            motor.update(75, 991_000_000, moving=False, speed_code=110)
            self.assertEqual(motor._target, (90, 991_000_000, 90))
            motor.update(90, 992_000_000)
            self.assertEqual(motor._target, (90, 992_000_000, 98))
        self.driver.open_arduino.assert_not_called()

    def test_unverified_and_out_of_range_acceleration_latch_stop(self):
        for limit, request in ((98, 99), (104, 105), (110, 97), (110, 110.), (110, 90)):
            with self.subTest(limit=limit, request=request):
                motor = guarded.GuardedMotor(self.root, straight_code=limit,
                                            verified_speed_bound=.80 if limit > 98 else None)
                motor._ready.set()
                with self.assertRaisesRegex(RuntimeError, '전진 명령'):
                    motor.update(90, time.monotonic_ns(), speed_code=request)
                self.assertTrue(motor._stopped.is_set())
                with self.assertRaises(RuntimeError):
                    motor.update(90, time.monotonic_ns())
        self.driver.open_arduino.assert_not_called()

    def test_startup_slew_and_latched_stop(self):
        left, right = Event(), Event()

        def write(port, cmd):
            self.write(port, cmd)
            if cmd == (50, 98):
                left.set()
            if cmd == (130, 98):
                right.set()

        self.driver.write_motor_command = write
        with guarded.GuardedMotor(self.root, live=True) as motor:
            self.assertTrue(self.calls and all(c == (90, 90) for c in self.calls))
            self.driver.wait_for_arduino.assert_called_once_with(self.port)
            for code, reached in ((50, left), (130, right)):
                deadline = time.monotonic() + 1
                while not reached.is_set():
                    self.assertLess(time.monotonic(), deadline)
                    motor.update(code, time.monotonic_ns())
                    reached.wait(.05)
            motor.stop()
            with self.assertRaises(RuntimeError):
                motor.update(90, time.monotonic_ns())
        self.assertFalse(self.locked)
        self.assertEqual(self.calls[-17:], [(115, 90), (100, 90)] + [(90, 90)] * 15)
        self.assertTrue(all(abs(b[0] - a[0]) <= 15 for a, b in zip(self.calls, self.calls[1:])))
        rows = self.rows()
        self.assertEqual([(int(r['steer']), int(r['speed'])) for r in rows], self.calls)
        self.assertGreaterEqual(int(next(r for r in rows if r['speed'] == '98')['before_ns'])
                                - int(rows[0]['before_ns']), 1_000_000_000)
        self.assertTrue(all(int(r['duration_ns']) == int(r['after_ns']) - int(r['before_ns'])
                            for r in rows))
        self.assertTrue(all(0 <= int(r['before_ns']) - int(r['captured_ns']) <= 120_000_000
                            for r in rows if r['speed'] == '98'))

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_signal_hold_is_neutral_but_emergency_stop_is_terminal(self):
        received = Event()
        def write(port, command):
            self.write(port, command)
            received.set()
        self.driver.write_motor_command = write
        with guarded.GuardedMotor(self.root, live=True) as motor:
            for moving, expected in [(True,(80,98)), (False,(90,90)), (True,(80,98))]:
                motor.update(80, time.monotonic_ns(), moving=moving)
                received.clear()
                self.assertTrue(received.wait(.1))
                self.assertEqual(self.calls[-1], expected)
            motor.stop()
            with self.assertRaises(RuntimeError):
                motor.update(80, time.monotonic_ns())
        self.assertEqual(self.calls[-3:], [(90,90)]*3)

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_dry_run_never_opens_device_and_stops_on_body_error(self):
        with self.assertRaisesRegex(ValueError, 'perception'):
            with guarded.GuardedMotor(self.root) as motor:
                motor.update(75, time.monotonic_ns())
                time.sleep(.04)
                raise ValueError('perception')
        self.driver.open_arduino.assert_not_called()
        self.assertFalse(self.calls)
        rows = self.rows()
        self.assertTrue(any(r['speed'] == '98' and r['live'] == 'False' for r in rows))
        self.assertEqual(rows[-1]['speed'], '90')
        with self.assertRaises(ValueError):
            guarded.GuardedMotor(self.root, live='yes')

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_lidar_expires_independently_of_camera(self):
        with self.assertRaisesRegex(RuntimeError, '라이다 stale'):
            with guarded.GuardedMotor(self.root, live=True) as motor:
                motor.scan(time.monotonic_ns()-275_000_000)
                motor.update(75, time.monotonic_ns())
                deadline = time.monotonic()+.6
                while not motor._stopped.wait(.04):
                    self.assertLess(time.monotonic(), deadline)
                    motor.update(75, time.monotonic_ns())
                motor.check()
        self.assertIn((75,98),self.calls)
        self.assertEqual(self.calls[-3:],[(90,90)]*3)

    def test_one_missed_sweep_and_late_replacement(self):
        motor = guarded.GuardedMotor(self.root)
        motor._ready.set()
        stamp = 2_000_000_000
        with patch.object(guarded.time, 'monotonic_ns') as clock:
            clock.return_value = stamp+133_000_000
            motor.scan(stamp)
            clock.return_value = stamp+400_000_000
            second = stamp+267_000_000
            motor.scan(second)
            clock.return_value = second+449_999_999
            motor.check()
            clock.return_value += 1
            with self.assertRaisesRegex(RuntimeError, '라이다 stale'):
                motor.scan(second+267_000_000)
            self.assertEqual(motor._scan_ns, second)
            self.assertTrue(motor._stopped.is_set())

    def test_mission_wait_never_extends_new_scan_age(self):
        motor = guarded.GuardedMotor(self.root)
        motor._ready.set()
        with patch.object(guarded.time, 'monotonic_ns', return_value=2_000_000_000):
            with self.assertRaisesRegex(RuntimeError, '라이다 timestamp'):
                motor.scan(1_680_000_000)
        self.assertTrue(motor._stopped.is_set())

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_bad_inputs_cannot_be_replaced_by_a_fresh_update(self):
        for i, (steer, age) in enumerate([(49, 0), (131, 0), (90., 0),
                                           (90, 121_000_000), (90, -1_000_000_000)]):
            root = self.root / str(i)
            root.mkdir()
            with self.subTest(steer=steer, age=age), self.assertRaises(RuntimeError):
                with guarded.GuardedMotor(root, live=True) as motor:
                    with self.assertRaises(RuntimeError):
                        motor.update(steer, time.monotonic_ns() - age)
                    with self.assertRaises(RuntimeError):
                        motor.update(90, time.monotonic_ns())
        self.assertTrue(all(c == (90, 90) for c in self.calls))

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_replayed_frame_is_not_a_heartbeat(self):
        with self.assertRaisesRegex(RuntimeError, '시각 오류'):
            with guarded.GuardedMotor(self.root, live=True) as motor:
                stamp = time.monotonic_ns()
                motor.update(90, stamp)
                motor.update(90, stamp)
        self.assertEqual(self.calls[-3:], [(90, 90)] * 3)

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_camera_stall_stops_without_main_loop_or_ros(self):
        stopped = Event()

        def write(port, cmd):
            self.write(port, cmd)
            if cmd[1] == 90 and (75, 98) in self.calls:
                stopped.set()

        self.driver.write_motor_command = write
        with self.assertRaisesRegex(RuntimeError, '카메라 입력 만료'):
            with guarded.GuardedMotor(self.root, live=True) as motor:
                motor.update(75, time.monotonic_ns())
                self.assertTrue(stopped.wait(1))
                with self.assertRaises(RuntimeError):
                    motor.update(90, time.monotonic_ns())
                motor.check()
        self.assertEqual(self.calls[-3:], [(90, 90)] * 3)

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_serial_error_retries_neutral_and_latches(self):
        retried = Event()

        def write(port, cmd):
            self.write(port, cmd)
            if cmd[1] == 98:
                raise OSError('write failed')
            if len(self.calls) >= 2 and self.calls[-2][1] == 98:
                raise OSError('neutral failed')
            if (105, 98) in self.calls:
                retried.set()

        self.driver.write_motor_command = write
        with self.assertRaisesRegex(RuntimeError, 'write failed'):
            with guarded.GuardedMotor(self.root, live=True) as motor:
                motor.update(111, time.monotonic_ns())
                self.assertTrue(retried.wait(1))
        self.assertEqual(self.calls[-3:], [(90, 90)] * 3)

    @patch.multiple(guarded, STARTUP_NS=0, STOP_PACKETS=3, PERIOD=.005)
    def test_overrun_does_not_send_another_forward_command(self):
        stopped = Event()

        def write(port, cmd):
            self.write(port, cmd)
            if cmd[1] == 98:
                time.sleep(.14)
            elif (90, 98) in self.calls:
                stopped.set()

        self.driver.write_motor_command = write
        with self.assertRaisesRegex(RuntimeError, '송신 주기 초과'):
            with guarded.GuardedMotor(self.root, live=True) as motor:
                motor.update(90, time.monotonic_ns())
                self.assertTrue(stopped.wait(1))
        self.assertEqual(self.calls.count((90, 98)), 1)

    def test_log_collision_fails_before_serial(self):
        (self.root / 'motor.csv').write_text('previous')
        with self.assertRaises(RuntimeError):
            with guarded.GuardedMotor(self.root, live=True):
                self.fail('must not start')
        self.driver.open_arduino.assert_not_called()
        self.assertEqual((self.root / 'motor.csv').read_text(), 'previous')
