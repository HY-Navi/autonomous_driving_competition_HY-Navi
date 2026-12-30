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


def lane(valid=True, error=0.0, curvature=0.0):
    return dict(valid=valid, error=error, forward=0.78, curvature=curvature,
                fits={'left', 'right'}, grid=None)


class StubFinder:
    def __init__(self, result=None):
        self.result, self.speeds = result or lane(), []

    def follow_speed(self, velocity):
        self.speeds.append(velocity)

    def find(self, bgr):
        return self.result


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
    def __init__(self, shift=0.0, cap=None, state='off', changes=0):
        self.shift_out, self.cap, self.state = shift, cap, state
        self.changes, self.aim = changes, None

    def update(self, lane, ranges, dt, velocity):
        return self.shift_out, self.cap, self.state

    def report(self):
        return 'change'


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
                   cones=StubCones(Drive(None, 101, 0.0, 'approach')))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, BAY_SPEED)
        self.assertLess(BAY_SPEED, 101)

    def test_the_bay_speed_applies_in_the_two_lane_section(self):
        run = make(driver=StubDriver(speed=119), change=StubChange(state='waiting'))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, BAY_SPEED)

    def test_the_bay_speed_does_not_apply_outside_it(self):
        run = make(driver=StubDriver(speed=119), change=StubChange(state='off'))
        _, speed = run.step(None, [], 0.0)
        self.assertEqual(speed, 119)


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


class DoneTest(unittest.TestCase):
    def test_not_done_while_the_corridor_still_has_the_car(self):
        run = make(cones=StubCones(state='inside'), change=StubChange(changes=2))
        self.assertFalse(run.done)

    def test_not_done_before_a_change_has_been_made(self):
        run = make(cones=StubCones(state='done'), change=StubChange(changes=0))
        self.assertFalse(run.done)

    def test_not_done_while_a_change_is_still_running(self):
        run = make(cones=StubCones(state='done'),
                   change=StubChange(changes=1, state='changing'))
        self.assertFalse(run.done)

    def test_done_once_both_missions_are_behind_the_car(self):
        run = make(cones=StubCones(state='done'),
                   change=StubChange(changes=1, state='off'))
        self.assertTrue(run.done)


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


if __name__ == '__main__':
    unittest.main()
