"""The second lap in the bytes the car takes.

No ROS and no MuJoCo here: Lap2Run is pure, so the composition can be driven
frame by frame with stubs. The simulator covers the course itself through
sim/lap2.py, and through Lap2Run in the byte path.
"""
import math
import unittest

from src.control.command import (
    MAX_STEP, SPEED_MAX, SPEED_STOP, STEER_LEFT, STEER_RIGHT, STEER_STRAIGHT,
    steer_angle)
from src.control.cone_run import Drive
from src.vehicle.lap2_drive import BAY_SPEED, BAY_TUNING, Lap2Run, build_parser


def lane(valid=True, error=0.0, curvature=0.0, grid='grid',
         across=None, heading=0.0):
    """`across` is where the car sits, `error` the command a lookahead ahead.

    Square to the lane the two agree, and these frames are square unless
    `heading` says otherwise, so `across` follows `error` by default.
    """
    return dict(valid=valid, error=error, forward=0.78, curvature=curvature,
                across=error if across is None else across, heading=heading,
                fits={'left', 'right'}, grid=grid)


class StubFinder:
    def __init__(self, result=None):
        self.result, self.speeds = result or lane(), []
        self.bands, self.offsets = [], []

    def follow_speed(self, velocity):
        self.speeds.append(velocity)

    def expect_offset(self, shift):
        self.offsets.append(shift)

    def find(self, bgr):
        return self.result

    def crossings(self, grid, fits):
        return self.bands


class StubDriver:
    """Returns a fixed angle and speed, and records what it was told."""

    def __init__(self, angle=0.0, speed=98):
        self.angle, self.speed = angle, speed
        self.output, self.seen = 0.0, []

    def update(self, lane, dt, yaw_rate=0.0, velocity=0.0):
        self.seen.append(dict(yaw_rate=yaw_rate, velocity=velocity, lane=lane))
        return self.angle, self.speed


class StubCones:
    def __init__(self, want=None, state='off'):
        self.want = want or Drive(None, None, 0.0, 'off')
        self.state, self.way, self.seen = state, [], []

    def update(self, ranges, lane, dt, velocity, yaw_rate=0.0):
        self.seen.append(dict(ranges=ranges, yaw_rate=yaw_rate, velocity=velocity))
        return self.want

    def report(self):
        return 'cones'


class StubChange:
    def __init__(self, shift=0.0, cap=None, state='off', changes=0, seen=()):
        self.shift_out, self.cap, self.state = shift, cap, state
        # The log reads `shift` straight off the controller every frame.
        self.shift = shift
        self.changes, self.aim = changes, None
        # What the lane changer has placed beside the car this frame. Empty on
        # an open straight, which is where the finish board is.
        self.seen = list(seen)

    def update(self, lane, ranges, dt, velocity):
        return self.shift_out, self.cap, self.state

    def report(self):
        return 'change'


class StubSignal:
    """Refuses the first `hold` frames it is shown, then says go."""

    def __init__(self, hold=0):
        self.hold, self.frames = hold, 0

    @property
    def go(self):
        return self.frames > self.hold

    def update(self, bgr):
        self.frames += 1
        return self.go

    def report(self):
        return 'signal'


def make(cones=None, change=None, driver=None, finder=None, **kw):
    return Lap2Run(finder or StubFinder(), driver or StubDriver(),
                   cones or StubCones(), change or StubChange(), **kw)


class CommandsTest(unittest.TestCase):
    def test_it_returns_bytes_the_car_accepts(self):
        run = make()
        steer, speed = run.step(None, [1.0] * 360, 0.0)
        self.assertTrue(STEER_LEFT <= steer <= STEER_RIGHT, steer)
        self.assertTrue(SPEED_STOP <= speed <= SPEED_MAX, speed)

    def test_the_cone_run_owns_both_bytes_while_it_is_driving(self):
        """`Drive.steer` set means the corridor has the car: the lane follower
        is not consulted at all, which is the point of the lidar mission."""
        driver = StubDriver()
        run = make(cones=StubCones(Drive(0.30, 95, 0.0, 'inside')), driver=driver)
        run.step(None, [], 0.0)
        self.assertEqual(driver.seen, [])
        self.assertEqual(run.rows[-1]['speed'], 95)
        self.assertEqual(run.state, 'inside')

    def test_the_follower_drives_when_the_cone_run_is_not(self):
        driver = StubDriver(angle=0.0, speed=98)
        run = make(driver=driver)
        run.step(None, [], 0.0)
        self.assertEqual(len(driver.seen), 1)
        self.assertEqual(run.rows[-1]['steer'], STEER_STRAIGHT)

    def test_no_single_write_moves_the_wheel_more_than_the_bridge_allows(self):
        """A held turn asks for the stop from straight ahead in one frame."""
        run = make(cones=StubCones(Drive(-0.45, 96, 0.0, 'enter')))
        steer, _ = run.step(None, [], 0.0)
        self.assertEqual(steer, STEER_STRAIGHT + MAX_STEP)

    def test_every_speed_cap_is_taken(self):
        """The lane change's cap and the cone run's approach cap both apply to
        the follower's own choice, and the lowest wins. Here that is the cone
        run's, which is how the car reaches the mouth slow enough to turn in."""
        run = make(driver=StubDriver(speed=110),
                   change=StubChange(cap=103, state='off'),
                   cones=StubCones(Drive(None, 101, 0.0, 'approach')))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, 101)

    def test_the_bay_speed_is_a_cap_like_any_other(self):
        """In the two lane section it stacks with the rest, lowest first."""
        run = make(driver=StubDriver(speed=110),
                   change=StubChange(cap=103, state='changing'),
                   cones=StubCones(Drive(None, 102, 0.0, 'approach')))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, BAY_SPEED)
        self.assertLess(BAY_SPEED, 102)

    def test_the_bay_speed_applies_in_the_two_lane_section(self):
        run = make(driver=StubDriver(speed=119), change=StubChange(state='waiting'))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, BAY_SPEED)

    def test_the_bay_speed_does_not_apply_outside_it(self):
        run = make(driver=StubDriver(speed=119), change=StubChange(state='off'))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, 119)

    def test_the_cap_is_a_command_line_knob(self):
        """So it can be swept on the car without editing the module."""
        self.assertEqual(
            build_parser().parse_args(['--preview']).bay_speed, BAY_SPEED)
        self.assertEqual(
            build_parser().parse_args(['--preview', '--bay-speed', '102']
                                      ).bay_speed, 102)

    def test_a_raised_cap_is_what_the_run_uses(self):
        run = make(driver=StubDriver(speed=119), change=StubChange(state='changing'),
                   bay_speed=102)
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, 102)


class EstimatesTest(unittest.TestCase):
    """There is no encoder and no IMU, so both come from the bytes."""

    def test_the_first_frame_believes_the_car_is_standing_still(self):
        cones = StubCones()
        run = make(cones=cones)
        run.step(None, [], 0.0)
        self.assertEqual(cones.seen[0]['velocity'], 0.0)
        self.assertEqual(cones.seen[0]['yaw_rate'], 0.0)

    def test_the_yaw_rate_comes_from_the_byte_that_was_sent(self):
        """Not from the angle the controller wished for. The limiter moves the
        wheel at most MAX_STEP a write, so on the way to the steering stop the
        two differ for several frames, and the wheels are where the byte put
        them. ConeRun integrates this to decide when each held turn may end,
        so an optimistic reading here would end the turn early.
        """
        cones = StubCones(Drive(-0.45, 96, 0.0, 'enter'))
        run = make(cones=cones, speed=98)
        steer, _ = run.step(None, [], 0.0)        # wheel reaches 90 + MAX_STEP
        run.step(None, [], 1 / 30)
        wanted = 0.45
        reached = abs(steer_angle(steer))
        self.assertLess(reached, wanted)
        # Second frame's estimate is built on the first frame's byte.
        velocity = cones.seen[1]['velocity']
        expected = velocity * math.tan(steer_angle(steer)) / run.wheelbase
        self.assertAlmostEqual(cones.seen[1]['yaw_rate'], expected, places=6)

    def test_a_blind_frame_is_counted_only_when_the_lane_is_lost(self):
        run = make(finder=StubFinder(lane(valid=False)))
        run.step(None, [], 0.0)
        run.step(None, [], 1 / 30)
        self.assertEqual(run.blind, 2)
        run.finder.result = lane(valid=True)
        run.step(None, [], 2 / 30)
        self.assertEqual(run.blind, 0)


class MissionsDoneTest(unittest.TestCase):
    """`missions_done` is both missions behind the car, not the end of the lap:
    the car is on the bottom straight there and the finish is most of a loop
    away. `finished` is the end."""

    def test_not_done_while_the_corridor_still_has_the_car(self):
        run = make(cones=StubCones(state='inside'), change=StubChange(changes=2))
        self.assertFalse(run.missions_done)

    def test_not_done_before_a_change_has_been_made(self):
        run = make(cones=StubCones(state='done'), change=StubChange(changes=0))
        self.assertFalse(run.missions_done)

    def test_not_done_while_a_change_is_still_running(self):
        run = make(cones=StubCones(state='done'),
                   change=StubChange(changes=1, state='changing'))
        self.assertFalse(run.missions_done)

    def test_done_once_both_missions_are_behind_the_car(self):
        run = make(cones=StubCones(state='done'),
                   change=StubChange(changes=1, state='off'))
        self.assertTrue(run.missions_done)


class CheckerPassTest(unittest.TestCase):
    """The lap ends by crossing the finish, not by stopping on it."""

    def band(self):
        return dict(forward=1.0, length=0.10, fill=0.51)

    def make(self, cone_state='done', change=None, **kw):
        from src.control.finish import FinishLine
        finder = StubFinder()
        run = Lap2Run(finder, StubDriver(), StubCones(state=cone_state),
                      change or StubChange(), checker=FinishLine(), **kw)
        return run, finder

    def feed(self, run, finder, pattern, start=0.0):
        """pattern: True for a frame holding the board, False for one without."""
        for index, seen in enumerate(pattern):
            finder.bands = [self.band()] if seen else []
            run.step(None, [], start + index / 30)

    def test_it_is_not_armed_until_the_corridor_is_behind_the_car(self):
        """The lap starts in the gap with the board 0.346 m ahead, inside
        BirdsEye.near and so invisible, but only by 10 cm. Waiting for the
        corridor costs nothing because it is the first thing on the lap."""
        run, finder = self.make(cone_state='off')
        self.feed(run, finder, [True] * 30 + [False] * 30)
        self.assertIsNone(run.passed_at)

    def test_it_is_not_armed_while_the_overtake_is_going_on(self):
        """The bottom left junction passes the checkerboard test, and with the
        corridor's west exit pair taken off the car meets it at an angle that
        held it for the six frames the test asks for. The car is beside a
        parked car there and on an open straight at the board, so the lane
        changer tells the two apart."""
        run, finder = self.make(change=StubChange(state='hold'))
        self.feed(run, finder, [True] * 10 + [False] * (run.gone_frames + 1))
        self.assertIsNone(run.passed_at)

    def test_it_is_not_armed_while_a_car_is_still_beside_it(self):
        run, finder = self.make(change=StubChange(seen=[(0.0, 1.0)]))
        self.feed(run, finder, [True] * 10 + [False] * (run.gone_frames + 1))
        self.assertIsNone(run.passed_at)

    def test_a_confirmed_run_then_a_long_gap_is_a_pass(self):
        run, finder = self.make()
        self.feed(run, finder, [True] * 10 + [False] * (run.gone_frames + 1))
        self.assertIsNotNone(run.passed_at)

    def test_a_short_burst_is_not_a_pass(self):
        """One and two frame bands are the junction and the right straight's
        white bar, not the finish."""
        run, finder = self.make()
        self.feed(run, finder, [True, True, False] * 10)
        self.assertIsNone(run.passed_at)

    def test_a_gap_inside_a_real_approach_does_not_end_it_early(self):
        """A real approach comes in bursts with gaps between them, the widest
        measured 9 frames. At gone_frames 3 the pass fired on one of those,
        with the board still 0.78 m ahead."""
        run, finder = self.make()
        self.assertGreater(run.gone_frames, 9)
        self.feed(run, finder, [True] * 10 + [False] * 9 + [True] * 5)
        self.assertIsNone(run.passed_at)

    def test_it_stops_once_the_run_on_has_elapsed(self):
        run, finder = self.make(run_on=0.2)
        self.feed(run, finder, [True] * 10 + [False] * (run.gone_frames + 1))
        self.assertFalse(run.finished)
        passed = run.passed_at
        finder.bands = []
        run.step(None, [], passed + 0.19)
        self.assertFalse(run.finished)
        self.assertEqual(run.state, 'run-on')
        steer, speed = run.step(None, [], passed + 0.21)
        self.assertTrue(run.finished)
        self.assertEqual(speed, SPEED_STOP)
        self.assertEqual(run.state, 'finished')

    def test_no_checker_means_it_never_finishes_on_its_own(self):
        run = Lap2Run(StubFinder(), StubDriver(), StubCones(state='done'),
                      StubChange(), checker=None)
        for index in range(40):
            run.step(None, [], index / 30)
        self.assertIsNone(run.passed_at)
        self.assertFalse(run.finished)

    def test_the_run_on_is_short_enough_for_the_red_cone(self):
        """The cone that blocks the lane stands 1.54 m past the checkerboard
        and is still there at the end of the lap. At byte 98 the car ran
        0.632 m in 2.0 s and 1.476 m in 5.0 s, and 5.0 hit it."""
        from src.vehicle.lap2_drive import RUN_ON
        self.assertLessEqual(RUN_ON, 3.0)
        self.assertGreater(RUN_ON, 0.5)


class CameraTest(unittest.TestCase):
    """The camera the car's lap 2 actually looks through.

    Everything else in this file drives a StubFinder, and the simulator builds
    its camera from the MJCF through car.camera_model(), so NOTHING exercised
    build_controller's camera until 2026-12-31 - when it was found converting
    --camera-fovy from degrees twice. The field of view came out 1.047 degrees
    instead of 60, the focal length 26262 px instead of 416, and not one cell
    of the BEV grid landed inside the frame. Lap 2 was blind on the car while
    every lap in the simulator and every test here passed.
    """

    def build(self, module, argv=('--preview',)):
        return module.build_controller(module.build_parser().parse_args(list(argv)))[1]

    def test_both_laps_look_through_the_same_camera(self):
        """The two build their own, from parsers with the same defaults."""
        from src.vehicle import lap2_drive, lap_drive
        one, two = self.build(lap_drive), self.build(lap2_drive)
        self.assertAlmostEqual(one.camera.fovy, two.camera.fovy)
        self.assertAlmostEqual(one.camera.focal, two.camera.focal)
        self.assertAlmostEqual(one.camera.ground_limit(), two.camera.ground_limit())

    def test_the_field_of_view_is_the_degrees_the_flag_names(self):
        from src.vehicle import lap2_drive
        bev = self.build(lap2_drive, ['--preview', '--camera-fovy', '60'])
        self.assertAlmostEqual(math.degrees(bev.camera.fovy), 60.0)

    def test_the_grid_the_car_steers_on_is_in_frame(self):
        """A grid that maps nowhere inside the image is a blind lap, and it
        reads as a lane that is simply never valid rather than as an error."""
        from src.vehicle import lap2_drive
        bev = self.build(lap2_drive)
        self.assertGreater(bev.inside.mean(), 0.5)
        self.assertLessEqual(bev.camera.ground_limit(), bev.near)


class TuningTest(unittest.TestCase):
    def test_the_bay_tuning_still_matches_the_simulator(self):
        """Both were measured in sim/lap2.py. Tuning one and not the other
        would leave the car driving something nobody has run."""
        from sim.lap2 import BAY_SPEED as SIM_SPEED, BAY_TUNING as SIM_TUNING
        self.assertEqual(BAY_TUNING, SIM_TUNING)
        self.assertEqual(BAY_SPEED, SIM_SPEED)


class ParserTest(unittest.TestCase):
    def test_preview_does_not_need_confirmation(self):
        args = build_parser().parse_args(['--preview'])
        self.assertTrue(args.preview)
        self.assertFalse(args.confirmed)

    def test_preview_and_drive_are_exclusive(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(['--preview', '--drive'])

    def test_a_mode_is_required(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])

    def test_the_cone_speed_is_its_own_byte(self):
        """The corridor is driven slower than the straights, and until the
        speed calibration is measured it is the one to keep down: ConeRun's
        held turns end on an integral of an estimated yaw rate."""
        args = build_parser().parse_args(['--preview'])
        self.assertLessEqual(args.cone_speed, args.speed)
        self.assertGreater(args.cone_speed, SPEED_STOP)

    def test_the_lidar_has_its_own_topic_and_timeout(self):
        args = build_parser().parse_args(['--preview'])
        self.assertEqual(args.lidar_topic, '/scan')
        self.assertGreater(args.scan_timeout, 0.0)


class SignalStartTest(unittest.TestCase):
    """Lap 2 begins on the light, not on the operator's key press.

    The car is already standing on the stop line when lap 1 ends, and the
    light is against it. Measured in the simulator on 2026-12-30: from that
    pose the red lens is clipped off the top of the frame and only the green
    one is in shot, so green coming on is the whole trigger. See
    src/perception/signal.py.
    """

    def test_no_signal_drives_away_at_once(self):
        """Every test that is not about the light passes none."""
        run = make()
        self.assertIsNone(run.signal)
        self.assertNotEqual(run.step(None, [1.0] * 360, 0.0)[1], SPEED_STOP)

    def test_it_stands_still_while_the_light_is_against_it(self):
        signal = StubSignal(hold=5)
        cones = StubCones()
        run = make(cones=cones, signal=signal)
        for frame in range(5):
            steer, speed = run.step(None, [1.0] * 360, frame / 30)
            self.assertEqual(speed, SPEED_STOP)
            self.assertEqual(run.state, 'signal')
        # Nothing downstream is stepped while waiting: a lane finder fed the
        # same standing frame for seconds learns a speed the car is not doing.
        self.assertEqual(cones.seen, [])

    def test_it_goes_once_the_light_does(self):
        run = make(signal=StubSignal(hold=3))
        for frame in range(3):
            run.step(None, [1.0] * 360, frame / 30)
        self.assertNotEqual(run.step(None, [1.0] * 360, 0.1)[1], SPEED_STOP)
        self.assertNotEqual(run.state, 'signal')

    def test_the_wait_is_logged_as_whole_rows(self):
        """--preview and --drive both print rows[-1] twice a second, and
        --log takes the CSV's columns from rows[0]. A wait that logged
        nothing raised IndexError before the light ever changed; a wait that
        logged a short row cut every later row down to its fields."""
        run = make(signal=StubSignal(hold=3))
        for frame in range(8):
            run.step(None, [1.0] * 360, frame / 30)
        self.assertEqual([row['state'] for row in run.rows][:3],
                         ['signal'] * 3)
        self.assertEqual(len(run.rows), run.frames)
        self.assertEqual(len({tuple(row) for row in run.rows}), 1)

    def test_the_report_names_the_light(self):
        self.assertIn('signal', make(signal=StubSignal()).report())



if __name__ == '__main__':
    unittest.main()
