"""Exercise Jetson dispatch locally, without opening devices or starting ROS."""
import contextlib
import fcntl
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.checks import check_vehicle as checks
from src.checks import check_wheel
from src.checks.runtime import motor_lock
from src.checks.vnc_display import setup_vnc_display
from src.vehicle import wasd_receiver


class ChecksTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(Path, 'home', return_value=root))
        stack.enter_context(patch.object(checks, 'HERE', root))
        stack.enter_context(patch.object(checks, 'ros_environment',
                                        side_effect=lambda **kw: {'ROS_DISTRO': 'humble'}))
        self.execute = stack.enter_context(patch('os.execve'))
        self.cli = stack.enter_context(patch('os.execvpe'))
        self.launch = stack.enter_context(patch('subprocess.Popen'))
        self.launch.return_value.poll.return_value = None
        self.run = stack.enter_context(patch('subprocess.run'))
        self.run.return_value.returncode = 0

    def test_devices_reports_permissions_and_isolated_installs(self):
        def access(path, mode):
            if mode == os.R_OK | os.W_OK:
                return path.name != 'arduino'
            return 'sllidar_ros2' not in path.parts or path.parts.count('sllidar_ros2') == 2

        out = io.StringIO()
        with patch.object(Path, 'is_char_device', return_value=True), \
                patch.object(Path, 'resolve', lambda p: p), patch('os.access', access), \
                contextlib.redirect_stdout(out):
            self.assertEqual(checks.main(['devices']), 1)
        self.assertIn('권한 확인 필요  /dev/arduino', out.getvalue())
        self.assertIn('설치 확인  sllidar_ros2', out.getvalue())
        self.launch.assert_not_called()

    def test_single_sensor_uses_only_selected_device(self):
        for mode, arg in [('camera', 'camera_device:=/dev/video0'), ('lidar', 'lidar_port:=/dev/ttyUSB0')]:
            with self.subTest(mode=mode):
                self.assertEqual(checks.main([mode]), 0)
                self.assertEqual(self.launch.call_args.args[0], ['ros2', 'launch',
                                 str(checks.HERE / 'single_sensor.launch.py'), arg])
                env = self.launch.call_args.kwargs['env']
                self.assertEqual((env['ROS_DOMAIN_ID'], env['ROS_LOCALHOST_ONLY']), ('83', '1'))
                self.run.assert_called_with([sys.executable, '-m', 'src.checks.check_sensor', mode],
                                            env=env, timeout=25)
                self.launch.return_value.send_signal.assert_called_with(signal.SIGINT)

    def test_timeout_stops_remaining_processes(self):
        self.run.side_effect = subprocess.TimeoutExpired('probe', 25)
        launch = self.launch.return_value
        launch.wait.side_effect = [subprocess.TimeoutExpired('launch', 4), 0]
        with patch('os.killpg') as kill, self.assertRaisesRegex(RuntimeError, '25초'):
            checks.main(['camera'])
        kill.assert_called_once_with(launch.pid, signal.SIGKILL)

    def test_competing_sensor_check_fails_before_launch(self):
        with (checks.HERE / '.sensor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, '이미 실행'):
                checks.main(['lidar'])
        self.launch.assert_not_called()

    def test_vnc_falls_back_to_gdm_and_viewer_keeps_sensor_lock(self):
        self.run.side_effect = [Mock(returncode=1), Mock(returncode=0)]
        with patch.dict(os.environ, XAUTHORITY='/old', XDG_RUNTIME_DIR='/run/test'), \
                patch('shutil.which', return_value='/bin/xdpyinfo'), patch('os.access', return_value=True):
            setup_vnc_display()
            self.assertEqual(os.environ['DISPLAY'], ':2')
            self.assertEqual(os.environ['XAUTHORITY'], '/run/test/gdm/Xauthority')
        with patch.object(checks, 'setup_vnc_display') as display, patch('os.set_inheritable') as inherit:
            checks.main(['view'])
        display.assert_called_once()
        self.assertTrue(inherit.call_args.args[1])
        self.assertEqual(self.execute.call_args.args[1], [sys.executable, '-m', 'src.checks.view_sensors'])

    def test_wheel_requires_explicit_confirmation_and_tty(self):
        for tty, flags in [(True, []), (True, ['--conf']), (False, ['--confirmed'])]:
            with patch.object(sys.stdin, 'isatty', return_value=tty), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                checks.main(['wheel', 'left', *flags])
            with patch.object(sys.stdin, 'isatty', return_value=tty), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                check_wheel.main(['left', *flags])
        self.execute.assert_not_called()
        with patch.object(sys.stdin, 'isatty', return_value=True):
            checks.main(['wheel', 'left', '--confirmed'])
        self.assertEqual(self.execute.call_args.args[1],
                         [sys.executable, '-m', 'src.checks.check_wheel', 'left', '--confirmed'])
        checks.main(['neutral'])
        self.assertEqual(self.cli.call_args.args[1],
                         ['ros2', 'run', 'hanyang_finals', 'motor_check', '--port', '/dev/arduino'])

    def test_wasd_and_motor_checks_share_exclusive_lock(self):
        with motor_lock(), patch.object(sys.stdin, 'isatty', return_value=True), \
                patch('signal.signal'), patch.object(check_wheel, 'check_wheel') as wheel, \
                patch.object(wasd_receiver, 'motor_bridge') as bridge:
            with self.assertRaisesRegex(RuntimeError, '이미 실행'):
                checks.main(['neutral'])
            with self.assertRaisesRegex(RuntimeError, '이미 실행'):
                check_wheel.main(['forward', '--confirmed'])
            with self.assertRaisesRegex(RuntimeError, '실행 중'):
                wasd_receiver.run()
        self.cli.assert_not_called()
        wheel.assert_not_called()
        bridge.assert_not_called()


if __name__ == '__main__':
    unittest.main()
