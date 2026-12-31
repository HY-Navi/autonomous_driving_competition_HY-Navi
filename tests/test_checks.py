"""Exercise Jetson dispatch locally, without opening devices or starting ROS."""
import contextlib
import fcntl
import io
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.checks import check_vehicle as checks
from src.checks import check_wheel
from src.checks import ros_env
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


class WheelReportTest(unittest.TestCase):
    """The held time is the measurement, so check_wheel has to print it.

    The 5.00 m of yellow dashes is the only measured distance on the mat. Running
    forward and stopping at the far end turns that into the speed of a byte, so
    the number has to come out of the run itself rather than off a stopwatch.
    """

    def fake_motor(self):
        writes = self.writes = []

        class Arduino:
            def read(self, _n):
                return b''

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        return SimpleNamespace(
            ARDUINO_PORT='/dev/arduino', MOTOR_PERIOD_S=0, NEUTRAL=(90, 90),
            open_arduino=lambda _port: Arduino(),
            wait_for_arduino=lambda _a: None,
            write_motor_command=lambda _a, cmd: writes.append(cmd))

    def run_wheel(self, *args, **kwargs):
        module = SimpleNamespace(motor=self.fake_motor())
        with patch.dict(sys.modules, {'hanyang_finals': module,
                                      'hanyang_finals.motor': module.motor}), \
                patch('signal.signal'), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = check_wheel.check_wheel(*args, **kwargs)
        return code, out.getvalue()

    def test_a_forward_run_reports_the_byte_its_seconds_and_its_frames(self):
        code, out = self.run_wheel('forward', duration=0.2, speed=96)
        self.assertEqual(code, 0)
        self.assertRegex(out, r'구동 96 · \d+\.\d\d초 · \d+프레임')
        self.assertIn((90, 96), self.writes)

    def test_a_steering_run_reports_no_drive_because_it_never_rolls(self):
        code, out = self.run_wheel('left', steer=80, duration=0.2)
        self.assertEqual(code, 0)
        self.assertNotIn('구동', out)
        self.assertNotIn((80, 96), self.writes)
        self.assertIn((80, 90), self.writes)

    def test_the_held_time_is_measured_not_the_time_that_was_asked_for(self):
        code, out = self.run_wheel('forward', duration=0.2, speed=98)
        held = float(re.search(r'구동 98 · ([\d.]+)초', out).group(1))
        self.assertGreaterEqual(held, 0.2)
        self.assertLess(held, 1.0)


class DevelopPathTest(unittest.TestCase):
    """`colcon build --symlink-install` keeps the module outside the install tree.

    Built that way, nothing under the install prefix holds the package: on the
    car hanyang_finals.motor sits at build/hanyang_finals/hanyang_finals/motor.py
    and only the hook colcon writes says so. Walking the prefix found the
    package in the ament index while the import still failed, which is what this
    guards against.
    """

    def layout(self, *, develop=True):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        pkg, install = 'hanyang_finals', None
        install = root / 'install' / pkg
        (install / 'share' / pkg / 'hook').mkdir(parents=True)
        lines = [f'source;share/{pkg}/hook/pythonpath.ps1',
                 f'source;share/{pkg}/hook/pythonpath.dsv',
                 f'source;share/{pkg}/hook/pythonpath.sh']
        (install / 'share' / pkg / 'hook' / 'pythonpath.dsv').write_text(
            'prepend-non-duplicate;PYTHONPATH;lib/python3.10/site-packages\n',
            encoding='utf-8')
        if develop:
            hook = root / 'build' / pkg / 'share' / pkg / 'hook'
            hook.mkdir(parents=True)
            (hook / 'pythonpath_develop.dsv').write_text(
                'prepend-non-duplicate;PYTHONPATH;\n', encoding='utf-8')
            lines.append(
                f'source;../../build/{pkg}/share/{pkg}/hook/pythonpath_develop.dsv')
        (install / 'share' / pkg / 'package.dsv').write_text(
            '\n'.join(lines) + '\n', encoding='utf-8')
        return root, install

    def test_the_build_tree_comes_first_as_setup_bash_orders_it(self):
        root, install = self.layout()
        found = [p.relative_to(root).as_posix() for p in ros_env.develop_paths(install)]
        self.assertEqual(found, ['build/hanyang_finals',
                                 'install/hanyang_finals/lib/python3.10/site-packages'])

    def test_a_plain_install_has_no_hook_outside_its_prefix(self):
        root, install = self.layout(develop=False)
        found = [p.relative_to(root).as_posix() for p in ros_env.develop_paths(install)]
        self.assertEqual(found,
                         ['install/hanyang_finals/lib/python3.10/site-packages'])

    def test_a_prefix_without_any_dsv_is_not_an_error(self):
        self.assertEqual(ros_env.develop_paths(Path(tempfile.mkdtemp())), [])

    def test_a_dsv_that_points_at_itself_does_not_loop(self):
        root, install = self.layout(develop=False)
        (install / 'share' / 'hanyang_finals' / 'package.dsv').write_text(
            'source;share/hanyang_finals/package.dsv\n'
            'prepend-non-duplicate;PYTHONPATH;lib\n', encoding='utf-8')
        self.assertEqual(ros_env.develop_paths(install), [install / 'lib'])


class SourceOverlayTest(unittest.TestCase):
    """`source_overlays` stands in for the setup.bash lines nobody sourced.

    src/vehicle/finals.launch.py has to `import hanyang_finals` while it is
    being loaded, so the paths have to be there before the import, not in an
    environment handed to a child. The run died at ModuleNotFoundError for
    exactly that reason until 2026-12-31.
    """

    def setUp(self):
        # Both are process-wide, and this is what the function is for.
        environment = patch.dict(os.environ, clear=False)
        environment.start()
        self.addCleanup(environment.stop)
        path = list(sys.path)

        def restore():
            sys.path[:] = path

        self.addCleanup(restore)

    def workspace(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        install = root / 'install'
        (install / 'share/ament_index/resource_index/packages').mkdir(parents=True)
        version = f'python{sys.version_info.major}.{sys.version_info.minor}'
        (install / 'lib' / version / 'site-packages').mkdir(parents=True)
        (install / 'bin').mkdir()
        return install

    def test_the_packages_are_importable_from_this_process(self):
        install = self.workspace()
        ros_env.source_overlays(str(install))
        packages = [p for p in sys.path if p.startswith(str(install))]
        self.assertTrue(packages, sys.path[:4])
        self.assertTrue(packages[0].endswith('site-packages'), packages)

    def test_the_children_inherit_what_a_shell_would_have_exported(self):
        install = self.workspace()
        ros_env.source_overlays(str(install))
        self.assertIn(str(install), os.environ['AMENT_PREFIX_PATH'])
        self.assertIn(str(install / 'bin'), os.environ['PATH'])
        self.assertIn(str(install), os.environ['PYTHONPATH'])

    def test_a_workspace_that_is_not_on_this_machine_is_skipped(self):
        before = dict(os.environ)
        self.assertEqual(ros_env.source_overlays('~/no-such-workspace/install'), [])
        self.assertEqual(dict(os.environ), before)

    def test_a_workspace_that_was_never_built_is_an_error_worth_seeing(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        with self.assertRaises(RuntimeError):
            ros_env.source_overlays(str(root))

    def test_sourcing_twice_does_not_stack_the_paths_up(self):
        install = self.workspace()
        ros_env.source_overlays(str(install))
        ros_env.source_overlays(str(install))
        self.assertEqual(os.environ['AMENT_PREFIX_PATH'].count(str(install)), 1)
        self.assertEqual(len([p for p in sys.path if p.startswith(str(install))]), 1)

    def test_later_overlays_win_as_they_would_when_sourced_in_order(self):
        first, second = self.workspace(), self.workspace()
        ros_env.source_overlays(str(first), str(second))
        prefixes = os.environ['AMENT_PREFIX_PATH'].split(os.pathsep)
        self.assertLess(prefixes.index(str(second)), prefixes.index(str(first)))

