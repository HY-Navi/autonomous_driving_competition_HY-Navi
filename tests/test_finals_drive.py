"""Both laps from one command, and the launch file's argv for it."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.vehicle import lap_drive
from src.vehicle.finals_drive import (
    FrameSaver, build_parser, lap1_outcome, lap_arguments, runner_command)

LAUNCH = dict(camera_topic='/camera/image_raw', lidar_topic='/scan',
              mode='preview', confirmed='false', no_signal='false',
              lap1_speed='', lap2_speed='', cone_speed='',
              bay_speed='', log='', save='', save_every='')
RUN_ID = '20270102-153045'


class RunnerCommandTest(unittest.TestCase):
    """What finals.launch.py hands to ExecuteProcess."""

    def test_nothing_empty_gets_through(self):
        """An unset LaunchConfiguration substitutes to an empty string, and
        an empty string is still an argv element. argparse would stop on it
        after the sensors had already come up."""
        for values in (LAUNCH, dict(LAUNCH, mode='drive', confirmed='true')):
            self.assertTrue(all(runner_command(values, python='py')))

    def test_the_command_it_builds_is_one_this_module_accepts(self):
        """The whole point: the launch file cannot be run here, so the two
        halves are checked against each other instead."""
        for values in (LAUNCH,
                       dict(LAUNCH, mode='drive', confirmed='true'),
                       dict(LAUNCH, lap1_speed='105', lap2_speed='106',
                            cone_speed='99', bay_speed='102',
                            log='results/finals'),
                       dict(LAUNCH, no_signal='true')):
            command = runner_command(values, python='py')
            self.assertEqual(command[1:3], ['-m', 'src.vehicle.finals_drive'])
            build_parser().parse_args(command[3:])

    def test_preview_unless_drive_is_asked_for(self):
        """Opening the motor should be something somebody typed."""
        self.assertIn('--preview', runner_command(LAUNCH, python='py'))
        self.assertIn('--drive',
                      runner_command(dict(LAUNCH, mode='drive'), python='py'))

    def test_values_that_are_set_are_passed_on(self):
        command = runner_command(dict(LAUNCH, lap1_speed='105',
                                      log='results/finals'), python='py')
        self.assertIn('--lap1-speed', command)
        self.assertEqual(command[command.index('--lap1-speed') + 1], '105')
        self.assertNotIn('--lap2-speed', command)


class LapArgumentsTest(unittest.TestCase):
    """One namespace per lap, each from that lap's own parser."""

    def split(self, argv):
        return lap_arguments(build_parser().parse_args(argv))

    def test_each_lap_keeps_its_own_default_speed(self):
        one, two = self.split(['--preview'])
        self.assertNotEqual(one.speed, two.speed)

    def test_the_speeds_go_to_the_lap_they_name(self):
        one, two = self.split(['--preview', '--lap1-speed', '105',
                               '--lap2-speed', '106'])
        self.assertEqual((one.speed, two.speed), (105, 106))

    def test_lap_one_gets_a_time_guard_from_its_speed(self):
        """Lap 1's parser leaves --seconds None and the guard is a distance
        the car cannot have exceeded, so a faster byte is a shorter guard."""
        slow, _ = self.split(['--preview', '--lap1-speed', '100'])
        fast, _ = self.split(['--preview', '--lap1-speed', '115'])
        self.assertGreater(slow.seconds, fast.seconds)

    def test_one_log_name_becomes_two(self):
        command = runner_command(dict(LAUNCH, log='results/finals',
                                      run_id=RUN_ID), python='py')
        one, two = self.split(command[3:])
        self.assertEqual(one.log, f'results/finals-lap1-{RUN_ID}.csv')
        self.assertEqual(two.log, f'results/finals-lap2-{RUN_ID}.csv')

    def test_the_mode_reaches_both_laps(self):
        one, two = self.split(['--drive', '--confirmed'])
        self.assertTrue(one.drive and two.drive)
        self.assertTrue(one.confirmed and two.confirmed)

    def test_lap_one_stops_at_the_line(self):
        """Lap 1 must carry --finish. Without it build_controller makes no
        FinishLine, LapRun.stopped is False for ever, and run_loop can never
        call lap 1 well ended - so lap 1 drives past the line and round again
        until its time guard and lap 2 is refused. This was the state of the
        file on 2026-12-31 and no test here looked at it."""
        for argv in (['--preview'], ['--drive', '--confirmed']):
            one, _ = self.split(argv)
            self.assertTrue(one.finish, argv)
            self.assertIsNotNone(lap_drive.build_controller(one)[3], argv)

    def test_lap_two_does_not_brake_at_the_line(self):
        """Lap 2 ends by crossing the finish, not by stopping on it, so its
        own parser has no --finish to gain. Guards the pair: --finish is lap
        1's and must not be copied into `shared`."""
        _, two = self.split(['--preview'])
        self.assertFalse(getattr(two, 'finish', False))
        self.assertFalse(two.no_finish)

    def test_the_light_is_waited_for_unless_waived(self):
        _, two = self.split(['--preview'])
        self.assertFalse(two.no_signal)
        _, waived = self.split(['--preview', '--no-signal'])
        self.assertTrue(waived.no_signal)


class Lap1OutcomeTest(unittest.TestCase):
    def test_false_checkerboard_near_the_first_corner_cannot_end_the_lap(self):
        one, _ = lap_arguments(build_parser().parse_args(['--preview']))
        _, _, _, finish = lap_drive.build_controller(one)
        checker = [dict(forward=0.8, length=0.10, fill=0.51)]
        finish.travelled = 6.1
        for _ in range(90):
            self.assertEqual(finish.update(checker, 1 / 30, 0.2563), (None, 'lap'))
        self.assertEqual(finish.run, 0)

        finish.travelled = 19.0
        for _ in range(finish.confirm_frames):
            _, state = finish.update(checker, 1 / 30, 0.2563)
        self.assertEqual(state, 'approach')

    def test_only_a_finish_line_stop_allows_lap_two(self):
        one, _ = lap_arguments(build_parser().parse_args(['--preview']))
        finder, _, driver, finish = lap_drive.build_controller(one)
        run = lap_drive.LapRun(finder, driver, finish=finish)
        self.assertIsNone(lap1_outcome(run))

        finish.travelled = finish.lap_distance + finish.overrun
        for _ in range(2):
            speed, run.state = finish.update([], 1 / 30, 0.2563)
            self.assertEqual(speed, lap_drive.SPEED_STOP)
            self.assertEqual(run.state, 'distance_limit')
            self.assertFalse(lap1_outcome(run)[1])

        run.state = 'stopped'
        self.assertTrue(lap1_outcome(run)[1])


class ParserTest(unittest.TestCase):
    def test_driving_needs_a_mode(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])

    def test_drive_and_preview_are_exclusive(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(['--drive', '--preview'])


class BaySpeedTest(unittest.TestCase):
    """The two lane cap is the one knob the day is most likely to need.

    It is lap 2's alone: lap 1 never sees the two lane section, and its parser
    would reject the flag, so routing it to both would break the launch after
    the sensors had already come up.
    """

    def test_it_reaches_lap_two_only(self):
        args = build_parser().parse_args(['--preview', '--bay-speed', '102'])
        one, two = lap_arguments(args)
        self.assertEqual(two.bay_speed, 102)
        self.assertFalse(hasattr(one, 'bay_speed'))

    def test_unset_leaves_lap_two_on_its_own_default(self):
        from src.vehicle.lap2_drive import BAY_SPEED
        _, two = lap_arguments(build_parser().parse_args(['--preview']))
        self.assertEqual(two.bay_speed, BAY_SPEED)

    def test_the_launch_file_passes_it_through(self):
        command = runner_command(dict(LAUNCH, bay_speed='102'), python='py')
        self.assertIn('--bay-speed', command)
        self.assertEqual(command[command.index('--bay-speed') + 1], '102')
        build_parser().parse_args(command[3:])


class LaunchFileImportTest(unittest.TestCase):
    """finals.launch.py has to find `src` before it imports from it.

    Read as text, not imported: the launch file needs `launch` and the
    competition package, which only exist on the car. `ros2` is a console
    script, so sys.path[0] is /opt/ros/<distro>/bin, and a launch file is
    loaded by importlib from its own path, which adds nothing either. The
    repository root is on neither, whatever directory the command was typed
    in, so without this the run died on ModuleNotFoundError before the
    sensors came up, let alone before Enter.
    """

    @classmethod
    def setUpClass(cls):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        cls.lines = (root / 'src/vehicle/finals.launch.py').read_text(
            encoding='utf-8').splitlines()

    def index_of(self, needle):
        for n, line in enumerate(self.lines):
            if needle in line and not line.lstrip().startswith('#'):
                return n
        self.fail(f'찾지 못함 · {needle}')

    def test_the_root_goes_on_the_path_before_src_is_imported(self):
        self.assertLess(self.index_of('sys.path.insert'),
                        self.index_of('from src.'))

    def test_the_path_it_inserts_is_the_repository_root(self):
        """parents[2] of src/vehicle/finals.launch.py, and nothing nearer."""
        self.assertLess(self.index_of('parents[2]'),
                        self.index_of('sys.path.insert'))

    def test_the_overlays_are_sourced_before_the_package_is_imported(self):
        """`import hanyang_finals` is what the overlays are there for.

        It has to work while this file is being loaded, so an environment
        handed to a child is no use. Sourcing after the import would read as
        if it worked and fail every time.
        """
        self.assertLess(self.index_of('source_overlays('),
                        self.index_of('from hanyang_finals'))

    def test_the_workspaces_it_sources_are_the_ones_on_the_car(self):
        overlays = self.lines[self.index_of('OVERLAYS = ')]
        self.assertIn('ros2_ws', overlays)
        self.assertIn('hanyang_finals', overlays)

    def test_the_sensor_devices_are_supplied_and_not_left_empty(self):
        """An empty device path means `start_sensors` starts nothing at all.

        It returns an empty action list for it, so the launch came up with no
        camera, no lidar, and nothing in the log saying so. Declaring the
        package's arguments is not enough; the paths have to be given.
        """
        devices = self.lines[self.index_of('DEVICES = ')]
        self.assertIn('/dev/video0', devices)
        self.assertIn('/dev/ttyUSB0', devices)
        # The launch description takes the defaulted copies, not the bare ones.
        source = '\n'.join(self.lines)
        self.assertIn('*sensor_devices(),', source)
        self.assertNotIn('*sensor_arguments(),', source)

    def test_the_interpreter_is_resolved_rather_than_assumed(self):
        """A conda python that cannot import rclpy must not win by default.

        Guessing wrong turns a run that works into ModuleNotFoundError at the
        start line, so `interpreter` probes before it returns the environment.
        """
        source = '\n'.join(self.lines)
        self.assertIn('import rclpy, numpy, cv2', source)
        self.assertLess(self.index_of('def interpreter'),
                        self.index_of("DeclareLaunchArgument('python'"))
        self.assertIn('interpreter()',
                      self.lines[self.index_of("DeclareLaunchArgument('python'")])


class FrameSaverTest(unittest.TestCase):
    """A run that rides a line is only diagnosable from the pictures.

    The log says the lane went to one line and the error grew; it cannot say
    whether the other line was off the grid, gated out, or dropped as a
    duplicate. Those want different fixes.
    """

    class Run:
        """Just the two things the saver reads off a lap."""

        def __init__(self, lane, finder):
            self.last_lane, self.finder = lane, finder

    def run_for(self, blank=False):
        finder, _, _, _ = lap_drive.build_controller(
            lap_drive.build_parser().parse_args(['--preview']))
        lane = finder.find(np.zeros((480, 640, 3), np.uint8))
        return self.Run(None if blank else lane, finder)

    def test_it_writes_a_camera_and_a_bev_picture(self):
        run = self.run_for()
        frame = np.zeros((480, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            saver = FrameSaver(folder, 0.5, RUN_ID)
            saver('lap1', frame, run, 0.0)
            written = sorted(p.name for p in Path(folder).iterdir())
        self.assertEqual(written, [f'lap1-000-bev-{RUN_ID}.png',
                                   f'lap1-000-camera-{RUN_ID}.png'])

    def test_the_lap_is_in_the_name(self):
        """Both laps write into one folder, so the tag is what tells them
        apart when the pictures are read back."""
        run = self.run_for()
        frame = np.zeros((480, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            saver = FrameSaver(folder, 0.0, RUN_ID)
            saver('lap1', frame, run, 0.0)
            saver('lap2', frame, run, 1.0)
            written = sorted(p.name for p in Path(folder).iterdir())
        self.assertIn(f'lap1-000-camera-{RUN_ID}.png', written)
        self.assertIn(f'lap2-001-camera-{RUN_ID}.png', written)

    def test_it_keeps_to_its_interval(self):
        """A drive loop has 33 ms a tick. Saving every tick would eat it."""
        run = self.run_for()
        frame = np.zeros((480, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            saver = FrameSaver(folder, 0.5, RUN_ID)
            for tick in np.arange(0.0, 1.0, 1 / 30):
                saver('lap1', frame, run, float(tick))
            self.assertEqual(saver.saved, 2)

    def test_a_lap_that_has_not_stepped_yet_writes_nothing(self):
        """run_loop saves right after the first step, but a lap held at the
        light steps nothing at all."""
        with tempfile.TemporaryDirectory() as folder:
            saver = FrameSaver(folder, 0.0, RUN_ID)
            saver('lap2', np.zeros((480, 640, 3), np.uint8),
                  self.run_for(blank=True), 0.0)
            saver('lap1', None, self.run_for(), 0.0)
            self.assertEqual(saver.saved, 0)
            self.assertFalse(list(Path(folder).iterdir()))


if __name__ == '__main__':
    unittest.main()
