"""Real-control logic, using only local pipes. Never connects to SSH or a device."""
import contextlib
import io
import shlex
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.control import wasd
from src.vehicle import wasd_receiver as receiver


class RealKeysTest(unittest.TestCase):
    def setUp(self):
        self.keys = wasd.Keys()

    def arm(self):
        self.keys.press('return')
        self.keys.release('return')

    def test_neutral_start_no_arming_while_held(self):
        self.keys.press('w')
        self.arm()
        self.assertEqual(self.keys.token(), b'.')
        self.keys.release('w')
        self.arm()
        self.assertTrue(self.keys.armed)
        self.assertEqual(self.keys.token(), b'.')

    def test_steering_and_release(self):
        self.arm()
        for method, key, result in [
            ('press', 'a', (69, 90)), ('press', 'w', (69, 98)),
            ('press', 'd', (90, 98)), ('release', 'a', (111, 98)),
            ('release', 'w', (111, 90)), ('release', 'd', (90, 90)),
        ]:
            getattr(self.keys, method)(key)
            self.assertEqual(receiver.COMMANDS[self.keys.token()], result)

    def test_stop_and_focus_loss_latch(self):
        for key in ('s', 'space', 'focus'):
            self.arm()
            self.keys.press('w')
            self.assertEqual(self.keys.token(), b'w')
            if key == 'focus':
                self.keys.clear()
            else:
                self.keys.press(key)
                self.keys.release(key)
            self.keys.press('w')
            self.assertFalse(self.keys.armed)
            self.assertEqual(self.keys.token(), b'.')
            self.keys.release('w')

    def test_release_tracks_physical_key_and_focus_cancels_repeat(self):
        root = Mock()
        bindings = wasd.KeyBindings(root, self.keys)
        bindings.focus(SimpleNamespace(type=wasd.tk.EventType.FocusIn))
        self.arm()
        w = SimpleNamespace(keycode=25, keysym='w')
        other_layout = SimpleNamespace(keycode=25, keysym='Other')
        bindings.press(w)
        bindings.release(other_layout)
        finish = root.after.call_args.args[1]
        finish()
        self.assertEqual(self.keys.token(), b'.')
        bindings.press(w)
        bindings.release(w)
        bindings.press(w)
        root.after_cancel.assert_called_once()
        self.assertEqual(self.keys.token(), b'w')
        bindings.focus(SimpleNamespace(type=wasd.tk.EventType.FocusOut))
        self.assertEqual(self.keys.token(), b'.')
        self.assertFalse(self.keys.armed)

    def test_receiver_must_echo_the_previous_command_before_next_input(self):
        root = Mock()
        with patch.object(wasd.tk, 'Label'):
            panel = wasd.Panel(root, '192.0.2.1')
        panel.output = io.BytesIO()
        panel.last = time.monotonic()
        panel.keys.press('return')
        panel.keys.press('w')
        panel.exchange(io.BytesIO(b'.'), None)
        self.assertEqual(panel.output.getvalue(), b'w')
        panel.exchange(io.BytesIO(b'd'), None)
        root.quit.assert_called_once()
        self.assertIsInstance(panel.failure, ConnectionError)
        self.assertEqual(panel.output.getvalue(), b'w')

    @patch('subprocess.Popen')
    def test_no_ssh_without_explicit_confirmation(self, popen):
        with patch.object(sys.stdin, 'isatty', return_value=True), patch('builtins.input', return_value=''), \
                contextlib.redirect_stdout(io.StringIO()):
            wasd.main(['--drive'])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            wasd.main([])
        popen.assert_not_called()

    def test_remote_command_is_self_contained(self):
        cmd = wasd.vehicle_command('192.0.2.3')
        self.assertIn('huins@192.0.2.3', cmd)
        self.assertIn('-oStrictHostKeyChecking=yes', cmd)
        self.assertIn('-T', cmd)
        bash, option, line = shlex.split(cmd[-1])
        self.assertEqual((bash, option), ('bash', '-c'))
        self.assertNotIn('drive.launch', line)
        code, marker, speed = shlex.split(line)[-3:]
        self.assertEqual(marker, '--wasd-ssh')
        self.assertEqual(speed, str(receiver.DRIVE_BYTE))
        compile(code, '<receiver>', 'exec')

    def test_remote_command_carries_the_drive_byte(self):
        line = shlex.split(wasd.vehicle_command('192.0.2.3', 96)[-1])[-1]
        self.assertEqual(shlex.split(line)[-2:], ['--wasd-ssh', '96'])


class MotorTest(unittest.TestCase):
    def setUp(self):
        self.packets = []
        packets = self.packets

        class MotorSerial:
            def stop(self):
                packets.append((90, 90))
                self.serial.close()

        motor = SimpleNamespace(MotorSerial=MotorSerial, NEUTRAL=(90, 90), MOTOR_PERIOD_S=0,
                                write_motor_command=lambda port, cmd: packets.append(cmd))
        self.motor = motor
        self.bridge = receiver.limited_motor(motor)()
        self.bridge.serial = Mock()

    def drive(self, tokens):
        for token in tokens:
            self.bridge.command = receiver.COMMANDS[bytes([token])]
            self.bridge.command_at = time.monotonic()
            self.bridge.send_command()

    def test_full_reversal_and_release(self):
        self.drive(b'llrrrww')
        self.assertEqual(self.packets, [(s, 98) for s in (75, 69, 84, 99, 111, 96, 90)])
        self.drive(b'ddaaa..')
        self.assertEqual(self.packets[7:], [(s, 90) for s in (105, 111, 96, 81, 69, 84, 90)])

    def test_a_custom_byte_replaces_what_the_bridge_will_send(self):
        """limited_motor's table is the allowlist, so 98 stops being drivable."""
        self.bridge = receiver.limited_motor(self.motor, receiver.commands(96))()
        self.bridge.serial = Mock()
        for command in [(90, 96), (90, 98)]:
            self.bridge.command = command
            self.bridge.command_at = time.monotonic()
            self.bridge.send_command()
        self.assertEqual(self.packets[-2:], [(90, 96), (90, 90)])

    def test_other_ros_targets_cannot_raise_speed_or_turn_limit(self):
        self.drive(b'll')
        for command in [(90, 119), (135, 98), (45, 98)]:
            self.bridge.command = command
            self.bridge.send_command()
        self.assertEqual(self.packets[-3:], [(84, 90), (90, 90), (90, 90)])

    def test_stop_speed_is_immediate_on_key_release_timeout_and_exit(self):
        for event in ('stop', 'expired', 'exit'):
            with self.subTest(event=event):
                self.drive(b'rr')
                if event == 'stop':
                    self.drive(b'..')
                elif event == 'expired':
                    self.bridge.command_at -= 1
                    self.bridge.send_command()
                    self.bridge.send_command()
                else:
                    self.bridge.stop()
                    self.bridge.serial.close.assert_called_once()
                self.assertEqual(self.packets[-3:], [(111, 98), (96, 90), (90, 90)])


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.commands = []
        self.errors = []
        self.pc, peer = socket.socketpair()
        self.addCleanup(peer.close)
        self.addCleanup(self.pc.close)
        self.pc.settimeout(1)

        def run():
            try:
                receiver.session(self.commands.append, peer.fileno(), peer.fileno())
            except Exception as error:
                self.errors.append(error)

        self.worker = threading.Thread(target=run)
        self.worker.start()
        self.assertEqual(self.pc.recv(1), b'.')
        self.pc.sendall(b'.')
        self.assertEqual(self.pc.recv(1), b'.')
        self.pc.sendall(b'w')
        self.assertEqual(self.pc.recv(1), b'w')

    def stopped(self):
        self.worker.join(1)
        self.assertFalse(self.worker.is_alive())
        self.assertEqual(self.commands[0], (90, 90))
        self.assertEqual(self.commands[-2:], [(90, 98), (90, 90)])

    def test_eof(self):
        self.pc.shutdown(socket.SHUT_WR)
        self.stopped()
        self.assertFalse(self.errors)

    def test_stalled_peer_never_resumes(self):
        self.stopped()
        self.assertIsInstance(self.errors[0], TimeoutError)
        self.pc.sendall(b'w')
        self.assertEqual(self.commands[-1], (90, 90))

    def test_invalid_and_queued_input(self):
        self.pc.sendall(b'ww')
        self.stopped()
        self.assertIsInstance(self.errors[0], ValueError)

    def test_late_response_rejected_even_if_readable(self):
        with patch.object(receiver.os, 'read', side_effect=lambda *_: time.sleep(receiver.TIMEOUT) or b'r'):
            self.pc.sendall(b'r')
            self.stopped()
        self.assertIsInstance(self.errors[0], TimeoutError)


if __name__ == '__main__':
    unittest.main()


class DriveByteTest(unittest.TestCase):
    """The drive byte is a setting, and the table it builds is the allowlist."""

    def test_only_the_drive_tokens_carry_the_byte(self):
        table = receiver.commands(96)
        self.assertEqual(table[b'w'], (90, 96))
        self.assertEqual(table[b'l'], (90 - receiver.TURN, 96))
        self.assertEqual(table[b'r'], (90 + receiver.TURN, 96))
        for token in (b'.', b'a', b'd'):
            self.assertEqual(table[token][1], receiver.SPEED_STOP)
        self.assertEqual(receiver.commands(), receiver.COMMANDS)

    def test_a_byte_outside_the_range_never_builds_a_table(self):
        for bad in (receiver.SPEED_STOP - 1, receiver.SPEED_MAX + 1):
            with self.assertRaises(ValueError):
                receiver.commands(bad)


class DriveLogTest(unittest.TestCase):
    """How long W actually commanded a drive byte, which is the speed measurement."""

    def setUp(self):
        self.lines = []
        self.log = receiver.DriveLog(self.lines.append)

    def test_one_hold_is_one_line_with_its_seconds_and_frames(self):
        self.log.update(98, 0.0)
        for frame in range(1, 475):
            self.log.update(98, frame / 30)
        self.assertEqual(self.lines, [])      # nothing until the key goes up
        self.log.update(90, 15.83)
        self.assertEqual(self.lines, ['구동 98 · 15.83초 · 475프레임'])

    def test_neutral_alone_records_nothing(self):
        self.log.update(90, 0.0)
        self.log.update(90, 1.0)
        self.assertEqual(self.lines, [])

    def test_a_changed_byte_closes_the_hold_and_opens_another(self):
        self.log.update(98, 0.0)
        self.log.update(96, 1.0)
        self.log.update(90, 2.0)
        self.assertEqual(self.lines, ['구동 98 · 1.00초 · 1프레임',
                                      '구동 96 · 1.00초 · 1프레임'])

    def test_a_hold_still_open_at_the_end_is_written_out(self):
        self.log.update(98, 0.0)
        self.log.finish(2.5)
        self.assertEqual(self.lines, ['구동 98 · 2.50초 · 1프레임'])
        self.log.finish(3.0)
        self.assertEqual(len(self.lines), 1)  # and only once

