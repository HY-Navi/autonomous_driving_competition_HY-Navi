"""The real car lap drive: byte conversion, the write limit, and a simulated lap.

Nothing here opens a serial port or starts ROS. The simulated lap drives the
MuJoCo car through the same LapRun the Jetson uses, so the byte path itself is
what gets exercised, not a copy of it.
"""
import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from src.control import command
from src.control.command import (
    MAX_STEP, STEER_LEFT, STEER_RIGHT, STEER_STRAIGHT, CommandLimiter,
    RAD_PER_STEER_UNIT, speed_mps, steer_angle, steer_byte,
)
from src.control.pursuit import SPEED_MAX, SPEED_STOP, PurePursuit
from src.perception.lane import BirdsEye
from src.vehicle.lap_drive import (
    CAMERA, LapRun, apply_distortion, build_controller, build_parser,
    decode_image, main, time_guard,
)


class SteeringBytesTest(unittest.TestCase):
    def test_straight_is_ninety(self):
        self.assertEqual(steer_byte(0.0), STEER_STRAIGHT)

    def test_positive_angle_steers_left(self):
        # src/control/wasd.py sends 69 for left, so left is below 90.
        self.assertLess(steer_byte(+0.2), STEER_STRAIGHT)
        self.assertGreater(steer_byte(-0.2), STEER_STRAIGHT)

    def test_clipped_to_the_range_the_car_accepts(self):
        self.assertEqual(steer_byte(+9.9), STEER_LEFT)
        self.assertEqual(steer_byte(-9.9), STEER_RIGHT)

    def test_round_trips_within_half_a_unit(self):
        for angle in (-0.34, -0.1, 0.0, 0.07, 0.273, 0.35):
            byte = steer_byte(angle)
            self.assertLessEqual(abs(steer_angle(byte) - angle),
                                 RAD_PER_STEER_UNIT / 2 + 1e-12)

    def test_one_byte_is_half_a_degree(self):
        # Measured on the lifted car with a folded sheet of A4: byte 45 is 45
        # units from centre and gave 22.5 degrees, byte 70 is 20 units and gave
        # 11.25. Half a degree per unit, so the car's whole range is +-22.5.
        self.assertAlmostEqual(math.degrees(RAD_PER_STEER_UNIT), 0.5)
        self.assertEqual(steer_byte(math.radians(20)), 50)
        self.assertEqual(steer_byte(math.radians(-20)), 130)
        self.assertEqual(steer_byte(math.radians(22.5)), STEER_LEFT)
        self.assertAlmostEqual(math.degrees(steer_angle(70)), 10)

    def test_the_car_cannot_steer_past_what_was_measured(self):
        # 22.5 degrees is the whole of it, and asking for more is not an error,
        # it just saturates. Anything in the controller that assumes it can have
        # 45 degrees is wrong about this car, so pin the ceiling.
        self.assertAlmostEqual(steer_angle(STEER_LEFT), math.radians(22.5))
        self.assertEqual(steer_byte(math.radians(45)), STEER_LEFT)
        self.assertEqual(steer_byte(math.radians(90)), STEER_LEFT)
        # The lane follower's own cap still fits inside it, with 2.4 degrees spare.
        self.assertLess(0.35, steer_angle(STEER_LEFT))

    def test_the_corner_angle_reaches_the_wheels(self):
        # pursuit holds 0.307 rad to trace this track's 0.905 m corner. Both
        # earlier scales sent that angle as a byte the wheels under-delivered:
        # 0.039 rad per unit made it byte 82 and eight degrees, one degree per
        # unit made it byte 72 and ten. On the measured scale it is byte 55.
        self.assertEqual(steer_byte(0.307), 55)
        self.assertGreater(abs(steer_angle(55)), 0.30)
        # Byte 72 is what the car was actually sent on the first field run, and
        # it is half the corner, which is why the car ran wide.
        self.assertLess(abs(steer_angle(72)), 0.17)

    def test_the_simulator_shares_this_mapping(self):
        # Not merely equal: the same object, so no copy can drift again. This is
        # what makes RAD_PER_STEER_UNIT a one place change once it is measured.
        import sim.manual
        self.assertIs(sim.manual.steer_angle, steer_angle)
        self.assertIs(sim.manual.wheel_rate, command.wheel_rate)

    def test_the_whole_range_the_car_accepts_now_means_something(self):
        # Under the old scale every byte from 45 to 80 saturated at the joint
        # limit, so four fifths of the range the car takes did nothing new.
        angles = [steer_angle(byte) for byte in range(STEER_LEFT, STEER_STRAIGHT)]
        self.assertEqual(len(set(angles)), len(angles))
        self.assertAlmostEqual(max(angles), math.radians(22.5))

    def test_the_practice_window_keeps_the_arc_it_was_tuned_for(self):
        # sim/wasd.py's A and D have to keep tracing the 0.905 m corner that
        # tests/test_wasd.py checks, so the byte count moved with the scale.
        from sim.manual import PRACTICE_TURN
        self.assertAlmostEqual(steer_angle(STEER_STRAIGHT - PRACTICE_TURN), 0.279,
                               places=3)


class CameraGeometryTest(unittest.TestCase):
    """The mount the car drives on, against the URDF the simulator still uses.

    The URDF says 0.1847 rad of down tilt. The RL branch measured the real mount
    at 26.87 degrees and drove on 27.16, following lanes with it, using a camera
    model otherwise identical to this one. A pitch that is 2.6 times too shallow
    does not fail loudly: it reads every lane at the wrong ground distance, so
    the lateral error fed to pure pursuit is wrong in metres.
    """
    STEP_PITCH = 0.184729565     # the CAD lens axis the URDF used to carry
    URDF_PITCH = STEP_PITCH

    def camera(self, pitch):
        from src.perception.lane import Camera
        return Camera(CAMERA['forward'], CAMERA['above_ground'], pitch,
                      CAMERA['fovy'], CAMERA['size'])

    def test_the_default_is_the_measured_mount(self):
        self.assertAlmostEqual(math.degrees(CAMERA['pitch']), 27.16, places=2)

    def test_the_lane_window_lands_in_frame(self):
        # BirdsEye samples 0.55 .. 1.60 m ahead of base_link.
        camera = self.camera(CAMERA['pitch'])
        self.assertLess(camera.ground_limit(), 0.55)
        _, _, inside = camera.project(np.array([0.55, 1.60]), np.zeros(2))
        self.assertTrue(inside.all())

    def test_the_two_pitches_disagree_by_most_of_the_frame(self):
        # Where 0.55 m ahead lands. Same point, same lens, 0.14 rad apart in
        # mounting angle, and a third of the frame's height between the answers.
        rows = []
        for pitch in (CAMERA['pitch'], self.URDF_PITCH):
            _, y, _ = self.camera(pitch).project(np.array([0.55]), np.zeros(1))
            rows.append(y[0])
        self.assertGreater(abs(rows[0] - rows[1]), 100)

    def test_the_simulator_sees_the_same_ground(self):
        """sim/vehicle/orda_car.urdf now carries the measured tilt too.

        PracticeCar reads the pose out of the MJCF rather than copying numbers,
        so this is the URDF's value arriving by a different route. It settles a
        fraction of a degree off nominal because the car rests on its tires.
        """
        from sim.manual import PracticeCar
        car = PracticeCar()
        self.addCleanup(car.close)
        model = car.camera_model()
        self.assertAlmostEqual(model.pitch, CAMERA['pitch'], places=2)
        self.assertNotAlmostEqual(model.pitch, self.URDF_PITCH, places=2)
        # Height is the loaded one: 0.19 above base_link plus the wheel puts the
        # lens at 0.232 unloaded, and the tires squash about 2 mm under the car.
        self.assertAlmostEqual(model.above_ground, CAMERA['above_ground'], places=3)
        self.assertAlmostEqual(model.forward, CAMERA['forward'], places=3)


class SpeedBytesTest(unittest.TestCase):
    def test_stop_byte_is_zero_speed(self):
        self.assertEqual(speed_mps(SPEED_STOP), 0.0)
        self.assertEqual(speed_mps(SPEED_STOP - 5), 0.0)

    def test_the_single_calibration_point(self):
        from sim.manual import DRIVE_SPEED
        self.assertAlmostEqual(command.wheel_rate(98), DRIVE_SPEED)
        self.assertAlmostEqual(speed_mps(98), DRIVE_SPEED * command.WHEEL_RADIUS)

    def test_capped_at_the_maximum_byte(self):
        self.assertEqual(speed_mps(130), speed_mps(SPEED_MAX))

    def test_the_rest_of_the_repository_agrees_on_the_rolling_radius(self):
        # src/control/finish.py measured it and speed_zone.py plans the 20 s
        # section around the m/s per unit it gives. One number, or the braking
        # distance and the lap time are computed from different cars. That is
        # not hypothetical: speed_zone.py kept its own 1.148 / 29 = 0.0396 and
        # went on disagreeing by 19 percent after RAD_PER_SPEED_UNIT was
        # measured over the yellow dashes on 2026-12-30.
        from src.control import speed_zone
        from src.control.finish import WHEEL_RADIUS as BRAKING_RADIUS
        self.assertEqual(command.WHEEL_RADIUS, BRAKING_RADIUS)
        self.assertFalse(hasattr(speed_zone, 'MPS_PER_UNIT'),
                         'speed_zone grew its own copy of the speed model again')
        # The two timed runs over the 5.00 m of yellow dashes, which is every
        # measurement the model has. Reproducing both to a millimetre per second
        # is the whole claim; the constants are stored rounded, so it is not
        # exact.
        fast, slow = 5.00 / 3.73, 5.00 / 19.51
        self.assertAlmostEqual(speed_mps(98), slow, delta=0.001)
        self.assertAlmostEqual(speed_mps(110), fast, delta=0.001)
        # Those two points are not on a line through SPEED_STOP, and where the
        # fitted line crosses zero is a deadband the car had already shown:
        # byte 94 held for 20 s on 2026-12-29 moved it 0 mm.
        ratio = fast / slow
        self.assertAlmostEqual(command.SPEED_DEADBAND,
                               (110 - ratio * 98) / (1 - ratio), delta=0.001)
        self.assertEqual(speed_mps(94), 0.0)
        self.assertEqual(speed_mps(95), 0.0)
        self.assertGreater(speed_mps(96), 0.0)

    def test_yaw_rate_follows_the_steering_sign(self):
        rate = command.yaw_rate(0.2, 0.32, 0.27)
        self.assertGreater(rate, 0)
        self.assertAlmostEqual(rate, 0.32 * math.tan(0.2) / 0.27)
        self.assertEqual(command.yaw_rate(0.2, 0.0, 0.27), 0.0)


class CommandLimiterTest(unittest.TestCase):
    def test_one_write_never_moves_more_than_the_limit(self):
        limiter = CommandLimiter()
        steer, _ = limiter.step(+9.9, 98)       # asks for full left lock at once
        self.assertEqual(steer, STEER_STRAIGHT - MAX_STEP)
        steer, _ = limiter.step(+9.9, 98)
        self.assertEqual(steer, STEER_STRAIGHT - 2 * MAX_STEP)

    def test_speed_is_clipped_and_whole(self):
        limiter = CommandLimiter()
        self.assertEqual(limiter.step(0.0, 97.6)[1], 98)
        self.assertEqual(limiter.step(0.0, 5)[1], SPEED_STOP)
        self.assertEqual(limiter.step(0.0, 400)[1], SPEED_MAX)

    def test_neutral_steps_centre_the_wheels_and_stop(self):
        limiter = CommandLimiter(STEER_LEFT)
        steps = list(limiter.neutral_steps())
        self.assertTrue(steps)
        self.assertEqual(steps[-1], (STEER_STRAIGHT, SPEED_STOP))
        self.assertTrue(all(speed == SPEED_STOP for _, speed in steps))
        previous = STEER_LEFT
        for steer, _ in steps:
            self.assertLessEqual(abs(steer - previous), MAX_STEP)
            previous = steer

    def test_neutral_steps_always_send_at_least_one_stop(self):
        self.assertEqual(list(CommandLimiter().neutral_steps()),
                         [(STEER_STRAIGHT, SPEED_STOP)])


def image_message(bgr, encoding='bgr8', pad=0):
    rows = [row.tobytes() + b'\x00' * pad for row in bgr]
    return SimpleNamespace(width=bgr.shape[1], height=bgr.shape[0], encoding=encoding,
                           step=bgr.shape[1] * bgr.shape[2] + pad, data=b''.join(rows))


class DecodeImageTest(unittest.TestCase):
    def setUp(self):
        self.bgr = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(3, 4, 3)

    def test_bgr8_round_trips(self):
        np.testing.assert_array_equal(decode_image(image_message(self.bgr)), self.bgr)

    def test_row_padding_is_skipped(self):
        np.testing.assert_array_equal(decode_image(image_message(self.bgr, pad=7)),
                                      self.bgr)

    def test_rgb8_is_converted(self):
        decoded = decode_image(image_message(self.bgr, 'rgb8'))
        np.testing.assert_array_equal(decoded, self.bgr[:, :, ::-1])

    def test_rejects_unknown_encoding_and_short_buffer(self):
        with self.assertRaises(ValueError):
            decode_image(image_message(self.bgr, 'yuv422'))
        short = image_message(self.bgr)
        short.data = short.data[:-5]
        with self.assertRaises(ValueError):
            decode_image(short)


class DistortionTest(unittest.TestCase):
    def bev(self):
        from src.perception.lane import Camera
        return BirdsEye(Camera(0.2522, 0.232, 0.1847, math.radians(60), (640, 480)))

    def test_zero_coefficients_change_nothing(self):
        plain, same = self.bev(), self.bev()
        apply_distortion(same, 0.0, 0.0)
        np.testing.assert_array_equal(plain.map_x, same.map_x)
        np.testing.assert_array_equal(plain.map_y, same.map_y)

    def test_barrel_pushes_samples_away_from_the_centre(self):
        plain, bent = self.bev(), self.bev()
        apply_distortion(bent, 0.2, 0.0)
        inside = plain.map_x >= 0
        centre = np.array([(640 - 1) / 2, (480 - 1) / 2])
        before = np.hypot(plain.map_x[inside] - centre[0], plain.map_y[inside] - centre[1])
        after = np.hypot(bent.map_x[inside] - centre[0], bent.map_y[inside] - centre[1])
        self.assertTrue((after >= before - 1e-6).all())
        self.assertGreater(after.max(), before.max())

    def test_out_of_frame_cells_stay_out(self):
        bent = self.bev()
        outside = bent.map_x < 0
        apply_distortion(bent, 0.2, 0.05)
        self.assertTrue((bent.map_x[outside] < 0).all())
        self.assertTrue((bent.map_y[outside] < 0).all())


class CornerHoldExitTest(unittest.TestCase):
    """The hold hands back on what the camera reads, not on an odometry guess.

    This car has no encoder and no IMU, so the yaw rate the hold used to
    integrate was computed from the commanded steering and an assumed speed. A
    gate on that integral opens at the wrong time by exactly the factor
    RAD_PER_SPEED_UNIT is wrong by, and nothing in the loop can tell. A straight
    reading from the camera does the same job out of something measured.
    """

    def lane(self, valid, curvature):
        return dict(valid=valid, error=0.0, forward=0.78, curvature=curvature,
                    across=0.0, heading=0.0)

    def driver(self):
        car = PurePursuit(0.270, corner_hold=True)
        # Arm on a corner, then lose the lane with the wheel over: that is the
        # only way in, and it is what the finder does halfway round a corner.
        for _ in range(3):
            car.update(self.lane(True, 1.5), 1 / 30)
            car.steering = 0.30
        car.update(self.lane(False, 0.0), 1 / 30)
        self.assertIsNotNone(car.hold)
        return car

    def test_a_misread_line_does_not_release_the_hold(self):
        """Mid-corner the finder throws valid frames off a single line in the
        wrong place. Measured inside one hold: 18 valid frames out of 31, with
        curvature up to 4.614 where the frames that really end it read 0.003."""
        car = self.driver()
        for _ in range(40):
            car.update(self.lane(True, 4.6), 1 / 30)
        self.assertIsNotNone(car.hold)

    def test_a_straight_reading_releases_it(self):
        car = self.driver()
        for _ in range(car.recover_frames):
            car.update(self.lane(True, 0.02), 1 / 30)
        self.assertIsNone(car.hold)

    def test_hold_needs_distinct_frames_of_the_confirmed_boundary(self):
        car = self.driver()
        lane = dict(self.lane(True, 0.02), boundary_confirmed=False)
        for frame in range(car.recover_frames):
            car.update(dict(lane, frame_id=frame), 1 / 30)
        self.assertEqual(car.hold['seen'], 0)

        lane['boundary_confirmed'] = True
        for _ in range(car.recover_frames):
            car.update(dict(lane, frame_id=10), 1 / 30)
        self.assertEqual(car.hold['seen'], 1)
        for frame in range(11, 10 + car.recover_frames):
            car.update(dict(lane, frame_id=frame), 1 / 30)
        self.assertIsNone(car.hold)

    def test_unconfirmed_boundary_at_hold_limit_commands_a_stop(self):
        car = self.driver()
        car.hold['distance'] = car.corner_distance
        lane = dict(self.lane(True, 0.02), boundary_confirmed=False, frame_id=1)
        self.assertEqual(car.update(lane, 1 / 30), (0.0, SPEED_STOP))
        self.assertTrue(car.hold_exhausted)

    def test_blind_lap_one_keeps_the_applied_angle_without_a_corner_hold(self):
        car = PurePursuit(0.270, corner_hold=False, lost_speed=96)
        car.steering, car.output = -0.20, 0.12
        lost = dict(self.lane(False, 0.0), boundary_confirmed=False)
        for _ in range(5):
            self.assertEqual(car.update(lost, 1 / 30), (0.12, 96))

    def test_the_threshold_sits_between_two_populations(self):
        """0.05 to 2.50 all gave the same lap to three decimals, because the
        good and bad readings are a hundred times apart. Pin that the default
        has room on both sides rather than pinning the number itself."""
        car = PurePursuit(0.270)
        self.assertGreater(car.straight_curvature, 0.03)
        self.assertLess(car.straight_curvature, 4.0)

    def test_nothing_reads_the_yaw_integral_to_end_the_hold(self):
        """corner_angle and corner_distance stay as backstops, but neither may
        be what normally ends a hold: changing both changed nothing measurable,
        because the camera always got there first."""
        self.assertFalse(hasattr(PurePursuit(0.270), 'corner_min_turn'))


class FinishEntryGateTest(unittest.TestCase):
    """Only a run of consecutive sightings may start the approach.

    Logging a whole lap against the car's true position, bands that pass the
    checkerboard test turn up in four places, and the false ones are told apart
    by how long they last, not by where they are:

        0.03 .. 1.15 m   the start pass, real          up to 13 frames
        6.45 .. 7.21 m   the bottom left junction      1 to 2
       13.91 ..14.04 m   the other white bar, right    1, five separate times
       19.41 ..20.53 m   the finish pass, real         up to 17

    Driven in the simulator with the run gate weakened to one frame, the car
    stopped at x -2.961 y -1.562 at the junction, 7.38 m in. At three and at six
    it stopped at x -0.654, dead on the target.
    """

    def band(self, forward):
        return dict(forward=forward, length=0.10, fill=0.51)

    def gate(self, **kw):
        from src.control.finish import FinishLine
        return FinishLine(arm_distance=0.0, **kw)

    def feed(self, gate, forwards):
        for forward in forwards:
            gate.update([] if forward is None else [self.band(forward)], 1 / 30, 0.3)

    def test_a_short_burst_does_not_enter(self):
        gate = self.gate()
        self.feed(gate, [1.0, 0.99])
        self.assertEqual(gate.state, 'lap')
        self.assertIsNone(gate.to_checker)

    def test_a_confirmed_run_enters(self):
        gate = self.gate()
        self.feed(gate, [1.0] * gate.confirm_frames)
        self.assertEqual(gate.state, 'approach')
        self.assertAlmostEqual(gate.to_checker, 1.0, places=2)

    def test_bursts_broken_by_a_miss_never_add_up(self):
        """The right straight's white bar read once, five separate times."""
        gate = self.gate()
        self.feed(gate, [1.0, 0.99, None] * 6)
        self.assertEqual(gate.state, 'lap')

    def test_one_frame_still_corrects_an_approach_already_under_way(self):
        """Confirmation gates entry only. Requiring it throughout would drop
        every reading between 19.78 and 20.36 m of the measured lap and leave
        0.58 m of the approach on odometry."""
        gate = self.gate()
        self.feed(gate, [1.0] * gate.confirm_frames)
        before = gate.to_checker
        self.feed(gate, [None, 0.90])
        self.assertEqual(gate.state, 'approach')
        self.assertAlmostEqual(gate.to_checker, 0.90, places=2)
        self.assertLess(gate.to_checker, before)

    def test_the_arm_distance_only_has_to_clear_the_start_pass(self):
        """With the gate in place the window is 1.0 to 19.7 m rather than the
        14.04 to 19.41 m it was, so the default sits where the speed
        calibration can be out by a factor of four either way. travelled is
        odometry and inherits that error in full, which is the whole point."""
        from src.control.finish import FinishLine
        default = FinishLine()
        self.assertGreater(default.arm_distance, 1.0)
        self.assertLess(default.arm_distance, 19.7)
        self.assertLess(default.arm_distance, 14.04)
        self.assertGreaterEqual(default.confirm_frames, 3)


class ParserTest(unittest.TestCase):
    def test_drive_needs_confirmation(self):
        with self.assertRaises(SystemExit):
            main(['--drive'])

    def test_speed_outside_the_byte_range_is_refused(self):
        with self.assertRaises(SystemExit):
            main(['--preview', '--speed', '150'])
        with self.assertRaises(SystemExit):
            main(['--preview', '--speed', '80'])

    def test_a_mode_is_required(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])

    def test_corners_are_flat_unless_asked_for(self):
        """build_controller must not leave corner_speed below base_speed."""
        flat = build_controller(build_parser().parse_args(['--preview']))[2]
        self.assertEqual(flat.corner_speed, flat.base_speed)
        slow = build_controller(
            build_parser().parse_args(['--preview', '--slow-corners']))[2]
        self.assertLess(slow.corner_speed, slow.base_speed)
        # Why flat is the default: the ramp's own corner byte is below the
        # deadband measured on the car, which did not roll at 94 and did at 98.
        self.assertLess(slow.corner_speed, 98)

    def test_preview_defaults_do_not_move_the_car(self):
        args = build_parser().parse_args(['--preview'])
        self.assertTrue(args.preview)
        self.assertFalse(args.drive)
        self.assertEqual(args.speed, 100)
        # Corners are flat by default. The slowdown was not needed -- flat out,
        # every byte from 100 to 119 finishes the lap and stops in the zone,
        # and the worst distance from the lane centre stays near 80 mm because
        # lookahead_max caps the target before the geometry gives up. The
        # slowdown was also harmful: at speed 98 it commanded byte 94 for 46%
        # of the lap, and byte 94 does not move the real car.
        self.assertFalse(args.slow_corners)
        self.assertTrue(
            build_parser().parse_args(['--preview', '--slow-corners']).slow_corners)
        # corner_hold is on by default now. Without it the byte path loses the
        # lane at the bottom left corner at both 95 and 98, at the same place;
        # with it both laps finish and the hold fires exactly once. At 101, where
        # the lap already finished, it never fires and the drive is unchanged.
        # PurePursuit has defaulted it on all along and sim/avoid.py has always
        # used it; only this parser turned it off.
        self.assertTrue(args.hold)
        self.assertFalse(build_parser().parse_args(['--preview', '--no-hold']).hold)


class SimulatedLapTest(unittest.TestCase):
    """Drive the MuJoCo car with the bytes the Jetson would send.

    This is the only check available until the constants in src/control/command.py
    are measured: it cannot tell whether a byte means what it claims, only that
    quantising to bytes and limiting the write rate still keeps the lane.
    """

    SECONDS = 8.0
    STRAIGHT_X = -2.485      # where the top straight meets the first corner

    @classmethod
    def setUpClass(cls):
        from sim.manual import PracticeCar, WHEELBASE
        from src.control.pursuit import PurePursuit
        from src.perception.lane import LaneFinder

        cls.car = PracticeCar()
        finder = LaneFinder(BirdsEye(cls.car.camera_model()))
        driver = PurePursuit(WHEELBASE, base_speed=98,
                             corner_speed=SPEED_STOP + 8 * 0.5625,
                             lost_speed=SPEED_STOP + 2, corner_hold=False)
        cls.lap = LapRun(finder, driver, speed=98, wheelbase=WHEELBASE)
        cls.track = []
        for frame in range(int(cls.SECONDS * 30)):
            bgr = cv2.cvtColor(cls.car.camera_rgb(), cv2.COLOR_RGB2BGR)
            steer, speed = cls.lap.step(bgr, frame / 30)
            cls.car.step(steer, speed)
            cls.track.append(cls.car.pose())

    @classmethod
    def tearDownClass(cls):
        cls.car.close()

    def test_every_command_is_inside_the_byte_range(self):
        for row in self.lap.rows:
            self.assertTrue(STEER_LEFT <= row['steer'] <= STEER_RIGHT, row)
            self.assertTrue(SPEED_STOP <= row['speed'] <= SPEED_MAX, row)

    def test_no_write_exceeds_the_steering_step_limit(self):
        previous = STEER_STRAIGHT
        for row in self.lap.rows:
            self.assertLessEqual(abs(row['steer'] - previous), MAX_STEP, row)
            previous = row['steer']

    def test_the_car_moved_forward_down_the_straight(self):
        # It starts at x = 0.6 facing -x, so the lap runs the x axis downwards.
        self.assertLess(self.track[-1][0], self.track[0][0] - 1.0)

    def test_the_lane_is_seen_for_most_of_the_run(self):
        valid = sum(row['valid'] for row in self.lap.rows)
        self.assertGreater(valid, 0.8 * len(self.lap.rows))

    def test_it_holds_the_lane_centre_on_the_straight(self):
        from sim.track.build import START_Y
        drifts = [abs(y - START_Y) for x, y, _ in self.track if x > self.STRAIGHT_X]
        self.assertTrue(drifts)
        self.assertLess(max(drifts), 0.10)


class NameMemoryTest(unittest.TestCase):
    """A lone line may carry the name memory, but not jump it.

    `name_single` names the only line in sight by whichever name keeps the lane
    centre nearest `named_centre`, and the centre it then stores was computed
    from that name. Letting one line write the memory freely closes the loop:
    on the 191 hand pushed frames of 2026-12-31 a wrong name held for runs of
    five to eight frames and only broke when both lines returned, with 0.281 m
    of error against 0.060 m on the frames that had both.
    """

    def finder(self):
        from src.perception.lane import BirdsEye, Camera, LaneFinder
        bev = BirdsEye(Camera(CAMERA['forward'], CAMERA['above_ground'],
                              CAMERA['pitch'], CAMERA['fovy'], CAMERA['size']))
        return LaneFinder(bev), bev

    def test_two_lines_set_the_memory_outright(self):
        finder, bev = self.finder()
        finder.named_centre = 10.0
        finder.remember_centre(200.0, 2)
        self.assertEqual(finder.named_centre, 200.0)

    def test_the_first_reading_is_taken_whatever_it_came_from(self):
        """With nothing remembered there is no name to protect yet."""
        finder, _ = self.finder()
        self.assertIsNone(finder.named_centre)
        finder.remember_centre(123.0, 1)
        self.assertEqual(finder.named_centre, 123.0)

    def test_a_lone_line_cannot_move_it_a_half_lane(self):
        finder, bev = self.finder()
        middle = bev.width_px / 2
        finder.named_centre = middle
        half = finder.lane_width / 2 * bev.scale      # what a wrong name is worth
        finder.remember_centre(middle + half, 1)
        moved = finder.named_centre - middle
        self.assertAlmostEqual(moved, finder.name_drift * bev.scale)
        self.assertLess(moved, half / 4, '한 프레임에 이름을 뒤집을 만큼 움직였다')

    def test_and_the_right_name_is_still_the_nearer_one_after_it(self):
        """The point of the cap: one wrong frame must not decide the next.

        A line sitting half a lane left of the remembered centre is the right
        hand line of a lane half a lane further left. After one frame of the
        memory creeping the wrong way, naming it the other way round must still
        be the worse fit.
        """
        finder, bev = self.finder()
        middle = bev.width_px / 2
        finder.named_centre = middle
        half = finder.lane_width / 2 * bev.scale
        finder.remember_centre(middle + half, 1)
        self.assertLess(abs(middle - finder.named_centre),
                        abs(middle + half - finder.named_centre))

    def test_it_still_follows_a_lane_change(self):
        """A whole lane, a frame at a time, is a manoeuvre and not a mistake."""
        finder, bev = self.finder()
        middle = bev.width_px / 2
        finder.named_centre = middle
        target = middle + finder.lane_width * bev.scale
        for _ in range(40):                           # about 1.3 s at 30 Hz
            finder.remember_centre(target, 1)
        self.assertAlmostEqual(finder.named_centre, target, places=6)


class LoneLineNameTest(unittest.TestCase):
    """Some names for a lone line are geometry, not memory.

    Naming a line `right` puts the lane centre half a lane to its left. If the
    line is already more than half a lane left of where the centre should be,
    that name puts the centre a whole lane out and the car outside its lane: on
    a lap round the loop it cannot be true. The memory alone kept such a name on
    10 of the 28 lone line frames of the 2026-12-31 98 run and 6 of 60 on the
    push, which is the +0.22 to +0.38 m the car reported as `right` for 266 of
    800 rows while the line it could see was to its left.

    `expected_offset` is where that centre should be. It is zero on a plain lap
    and the lane change sets it, so the rule moves with the manoeuvre instead of
    firing all the way through it.
    """

    def finder(self):
        from src.perception.lane import BirdsEye, Camera, LaneFinder
        bev = BirdsEye(Camera(CAMERA['forward'], CAMERA['above_ground'],
                              CAMERA['pitch'], CAMERA['fovy'], CAMERA['size']))
        return LaneFinder(bev), bev

    def line_at(self, column):
        """A fit for a straight line standing at one column."""
        return np.array([0.0, 0.0, float(column)])

    def test_a_line_well_left_of_the_car_is_the_left_line(self):
        finder, bev = self.finder()
        middle = (bev.width_px - 1) / 2
        half = finder.lane_width / 2 * bev.scale
        finder.named_centre = middle + 10 * half      # memory says otherwise
        self.assertEqual(finder.name_single(self.line_at(middle - 2 * half)), 'left')

    def test_a_line_well_right_of_the_car_is_the_right_line(self):
        finder, bev = self.finder()
        middle = (bev.width_px - 1) / 2
        half = finder.lane_width / 2 * bev.scale
        finder.named_centre = middle - 10 * half
        self.assertEqual(finder.name_single(self.line_at(middle + 2 * half)), 'right')

    def test_inside_half_a_lane_the_memory_still_decides(self):
        """Both names stay open there, and continuity is the better guide."""
        finder, bev = self.finder()
        middle = (bev.width_px - 1) / 2
        half = finder.lane_width / 2 * bev.scale
        at = middle - half / 3
        finder.named_centre = at - half               # the line is the right one
        self.assertEqual(finder.name_single(self.line_at(at)), 'right')
        finder.named_centre = at + half               # the line is the left one
        self.assertEqual(finder.name_single(self.line_at(at)), 'left')

    def test_the_rule_moves_with_a_lane_change(self):
        """The same line, the same memory, named either way by the offset alone.

        Mid manoeuvre the car sits a lane off the centre on purpose, so a line
        that far out is ordinary there and the memory must keep deciding it. On
        a plain lap the same line is ruled out.
        """
        finder, bev = self.finder()
        middle = (bev.width_px - 1) / 2
        half = finder.lane_width / 2 * bev.scale
        at = middle - 1.5 * half
        fit = self.line_at(at)
        finder.named_centre = at - half               # memory: it is the right line

        self.assertEqual(finder.name_single(fit), 'left',
                         '평범한 랩에서는 위치가 이름을 정해야 한다')
        finder.expect_offset(finder.lane_width)       # car a lane right of centre
        self.assertEqual(finder.name_single(fit), 'right',
                         '차선 변경 중에는 기억이 정해야 한다')

    def test_with_no_memory_the_car_s_own_side_names_it(self):
        finder, bev = self.finder()
        middle = (bev.width_px - 1) / 2
        self.assertIsNone(finder.named_centre)
        self.assertEqual(finder.name_single(self.line_at(middle - 1)), 'left')
        self.assertEqual(finder.name_single(self.line_at(middle + 1)), 'right')

    def test_a_matching_corner_boundary_keeps_its_name_across_the_cutoff(self):
        finder, bev = self.finder()
        row = 0.8 * bev.height_px
        cutoff = (bev.width_px - 1) / 2 - finder.lane_width * bev.scale / 2
        curve = np.array([0.002, -0.004 * row, 0.002 * row**2 + cutoff + 6])
        shifted = curve - [0, 0, 12]
        span = (0.45 * bev.height_px, bev.height_px - 1)
        finder.last_lone_line = 'right', curve, span, True

        self.assertEqual(finder.name_single(shifted), 'left')
        self.assertEqual(finder.continuing_corner_line(shifted, span), 'right')
        self.assertIsNone(finder.continuing_corner_line(curve - [0, 0, 40], span))
        # The shortened fit can look straight while still overlapping the corner line.
        straight = np.array([0.0, 0.0, cutoff + 6])
        self.assertEqual(finder.continuing_corner_line(straight, (row - 70, row + 30)),
                         'right')
        finder.divider = True
        self.assertIsNone(finder.continuing_corner_line(shifted, span))

    def test_tracked_left_line_rejects_an_incompatible_right_partner(self):
        finder, bev = self.finder()
        span = (200.0, 390.0)
        left = self.line_at(50)
        right = self.line_at(50 + finder.lane_width * bev.scale)
        spans = {'left': span, 'right': span}
        finder.tracked_boundaries = {'left': (left, span)}
        fits, _, confirmed = finder.checked_boundaries(dict(left=left, right=right), spans)
        self.assertTrue(confirmed)
        self.assertEqual(set(fits), {'left', 'right'})

        for border in (right + [0, 0, 50], right + [0, 0.5, -150]):
            fits, _, confirmed = finder.checked_boundaries(dict(left=left, right=border), spans)
            self.assertTrue(confirmed)
            self.assertEqual(set(fits), {'left'})
            fits, _, confirmed = finder.checked_boundaries({'right': border}, {'right': span})
            self.assertFalse(confirmed)
            self.assertFalse(fits)

    def test_short_paint_only_updates_a_matching_tracked_curve(self):
        finder, _ = self.finder()
        previous = np.array([0.001, -0.2, 82.0])
        rows = np.repeat(np.arange(300, 344), 5)
        cols = np.polyval(previous, rows) + np.tile(np.arange(-2, 3), 44)
        finder.tracked_boundaries = {'right': (previous, (250, 390))}
        fits, spans = finder.tracked_fragments([(rows, cols + 4)])
        np.testing.assert_allclose(fits['right'], previous + [0, 0, 4])
        self.assertEqual(spans['right'], (300, 343))
        self.assertFalse(finder.tracked_fragments([(rows, cols + 60)])[0])
        self.assertFalse(finder.tracked_fragments([(rows, cols + rows - 322)])[0])


class PaintMaskTest(unittest.TestCase):
    """The mat the lane is painted on must not read as paint.

    On the 2026-12-31 drive the white floor of 150 took the mat itself once it
    brightened toward the far end of the grid, the windows fitted the blob,
    and the stop line watcher counted a checkerboard in it 6.79 m into a
    19.3 m lap.
    """

    def patch(self, value, saturation=0):
        """A BGR frame of one flat HSV value, as a band of mat or paint is."""
        hsv = np.zeros((20, 20, 3), np.uint8)
        hsv[:, :, 1], hsv[:, :, 2] = saturation, value
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def taken(self, value, saturation=0):
        from src.perception.lane import paint_masks
        white, _ = paint_masks(self.patch(value, saturation))
        return white.sum() / 255 / white.size

    def test_paint_is_taken(self):
        """Measured at 255 across the frame, near and far alike."""
        self.assertEqual(self.taken(255), 1.0)

    def test_the_mat_is_not_taken_at_either_end_of_the_grid(self):
        """113 to 119 near the car, 136 to 148 at the far end of the grid."""
        for value in (113, 119, 136, 148):
            self.assertEqual(self.taken(value), 0.0, f'매트 V={value}를 차선으로 봤다')

    def test_the_hall_floor_is_not_taken(self):
        """Grey, and brighter than the mat: 121 to 140 by the frame."""
        for value in (121, 134, 140):
            self.assertEqual(self.taken(value), 0.0, f'바닥 V={value}를 차선으로 봤다')

    def scene(self, paint=255, mat=118):
        """Two painted lines on bare mat, which is what a band of the grid is."""
        hsv = np.zeros((20, 20, 3), np.uint8)
        hsv[:, :, 2] = mat
        hsv[:, 4, 2] = hsv[:, 15, 2] = paint
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def lit(self, k, mat=118):
        """The same scene under k times the light, as a longer exposure gives."""
        from src.perception.lane import paint_masks
        scene = self.scene(min(int(255 * k), 255), min(int(mat * k), 255))
        white, _ = paint_masks(scene)
        return white

    def test_the_floor_sits_between_the_mat_and_the_paint_of_a_dimmer_hall(self):
        """The mat tops out at 148 at the far end of the grid, so the floor must
        clear it. It must also stay under the 153 paint reads once the hall is
        a third dimmer, or a dimmer hall is a blind one."""
        from src.perception.lane import WHITE_FLOOR
        self.assertGreater(WHITE_FLOOR, 148)
        self.assertLessEqual(WHITE_FLOOR, 153)

    def test_the_same_lines_are_taken_whatever_the_hall_is_lit_to(self):
        """A floor that follows the frame finds the paint and nothing else from a
        third dimmer to half again brighter. Measured on both sets of frames, a
        fixed 200 found no lane at all at 0.6 and took in mat and hall floor at
        1.5, where the grid went from 4503 px to 48037."""
        for k in (0.6, 0.8, 1.0, 1.25, 1.5):
            taken = self.lit(k)
            columns = sorted(set(taken.nonzero()[1]))
            self.assertEqual(columns, [4, 15], f'빛 ×{k}에서 잡은 열이 다르다')

    def test_a_brighter_mat_is_still_not_paint(self):
        """At 1.5 the far mat reads 222, past any fixed floor that leaves room
        for a dimmer hall. The frame's own brightest pixels settle it instead."""
        taken = self.lit(1.5, mat=148)
        self.assertEqual(sorted(set(taken.nonzero()[1])), [4, 15])

    def test_the_mask_takes_about_what_it_is_asked_for(self):
        """WHITE_KEEP is the share of the frame the floor aims to leave, so a
        frame of nothing but mat yields nothing rather than its brightest few."""
        from src.perception.lane import WHITE_KEEP
        self.assertLess(WHITE_KEEP, 10)
        self.assertEqual(self.taken(140), 0.0)


if __name__ == '__main__':
    unittest.main()


# --------------------------------------------------------------------------
# The destination stop. Stubs stand in for perception so the wiring can be
# checked a frame at a time; SimulatedFinishTest then drives the real thing.


class StubFinder:
    def __init__(self, **lane):
        self.lane = dict(valid=True, error=0.0, forward=0.78, curvature=0.0,
                         across=0.0, heading=0.0,
                         grid=None, fits={}, spans={}, **lane)
        self.velocities = []

    def follow_speed(self, velocity):
        self.velocities.append(velocity)

    def find(self, _bgr):
        return self.lane

    def crossings(self, _grid, _fits):
        return []


class StubDriver:
    output = 0.0

    def __init__(self, angle=0.0, speed=98):
        self.angle, self.speed, self.seen = angle, speed, []

    def update(self, _lane, _dt, yaw_rate=0.0, velocity=0.0):
        self.seen.append((yaw_rate, velocity))
        return self.angle, self.speed


class StubFinish:
    """Returns a scripted (allowed, state) per call, like FinishLine.update."""

    def __init__(self, *script):
        self.script, self.travelled, self.velocities = list(script), 0.0, []

    def update(self, _crossings, dt, velocity):
        self.velocities.append(velocity)
        self.travelled += abs(velocity) * dt
        return self.script.pop(0) if self.script else (None, 'lap')


class TimeGuardTest(unittest.TestCase):
    def test_a_slower_byte_gets_a_longer_guard(self):
        self.assertGreater(time_guard(96), time_guard(98))
        self.assertGreater(time_guard(96), 374.5)    # the simulated byte 96 lap
        self.assertGreater(time_guard(98), 88.5)

    def test_a_stopped_byte_does_not_divide_by_zero(self):
        self.assertEqual(time_guard(SPEED_STOP), 60.0)

    def test_a_byte_under_the_deadband_is_stopped_not_slow(self):
        """94 used to be the slow end of this test. It is a standstill.

        Two timed runs over the yellow dashes put the deadband at byte 95.16,
        and the car had already shown it on 2026-12-29: byte 94 held for 20 s
        moved it 0 mm. A guard measured off a pace of zero is meaningless, so
        the floor applies.
        """
        self.assertEqual(time_guard(94), 60.0)
        self.assertEqual(time_guard(95), 60.0)
        self.assertGreater(time_guard(96), 60.0)

    def test_the_parser_leaves_it_unset_so_main_can_compute_it(self):
        self.assertIsNone(build_parser().parse_args(['--preview']).seconds)


class LapRunFinishTest(unittest.TestCase):
    def run_frames(self, count, **kwargs):
        finder, driver = StubFinder(), StubDriver()
        lap = LapRun(finder, driver, speed=98, **kwargs)
        pairs = [lap.step(None, frame / 30) for frame in range(count)]
        return lap, finder, driver, pairs

    def test_velocity_comes_from_the_byte_sent_last_frame(self):
        lap, finder, driver, _ = self.run_frames(3)
        # Frame one knows only that the car was stopped; after that it is byte 98.
        self.assertEqual(finder.velocities[0], 0.0)
        self.assertAlmostEqual(finder.velocities[1], speed_mps(98))
        self.assertAlmostEqual(driver.seen[1][1], speed_mps(98))

    def test_without_a_finish_line_nothing_clamps_and_it_never_stops(self):
        lap, _, _, pairs = self.run_frames(5)
        self.assertEqual(lap.state, 'free')
        self.assertFalse(lap.stopped)
        self.assertEqual(lap.travelled, 0.0)
        self.assertTrue(all(speed == 98 for _, speed in pairs))

    def test_the_finish_line_can_only_slow_the_car(self):
        lap, _, _, pairs = self.run_frames(
            3, finish=StubFinish((None, 'lap'), (SPEED_STOP, 'approach'),
                                 (119, 'approach')))
        self.assertEqual([speed for _, speed in pairs], [98, SPEED_STOP, 98])

    def test_stopping_propagates_and_reports(self):
        lap, _, _, _ = self.run_frames(
            2, finish=StubFinish((None, 'lap'), (SPEED_STOP, 'stopped')))
        self.assertTrue(lap.stopped)
        self.assertEqual(lap.rows[-1]['state'], 'stopped')
        self.assertEqual(lap.rows[-1]['speed'], SPEED_STOP)

    def test_travelled_is_logged_so_the_arm_distance_can_be_checked(self):
        lap, _, _, _ = self.run_frames(4, finish=StubFinish())
        self.assertIn('travelled', lap.rows[-1])
        self.assertGreater(lap.travelled, 0.0)
        self.assertAlmostEqual(lap.travelled, 3 * speed_mps(98) / 30)


class SimulatedFinishTest(unittest.TestCase):
    """Approach the real checkerboard in MuJoCo and stop between the markings.

    Starts 2 m short of it rather than driving a whole lap, so the finish line is
    armed from the first frame. sim/lap.py covers the full lap at each speed.
    """

    ZONE = (-0.950, -0.3585)       # sim/lap.py, the clear gap in metres of x

    @classmethod
    def setUpClass(cls):
        from src.control.finish import FinishLine
        from src.control.pursuit import PurePursuit
        from src.perception.lane import LaneFinder
        from sim.manual import PracticeCar, WHEELBASE
        from sim.track.build import START_Y

        cls.car = PracticeCar(signal='off', x=1.0, y=START_Y, yaw=math.pi)
        finder = LaneFinder(BirdsEye(cls.car.camera_model()))
        driver = PurePursuit(WHEELBASE, base_speed=98,
                             corner_speed=SPEED_STOP + 8 * 0.5625,
                             lost_speed=SPEED_STOP + 2, corner_hold=False)
        cls.lap = LapRun(finder, driver, speed=98, wheelbase=WHEELBASE,
                         finish=FinishLine(arm_distance=0.0))
        for frame in range(int(20 * 30)):
            bgr = cv2.cvtColor(cls.car.camera_rgb(), cv2.COLOR_RGB2BGR)
            cls.car.step(*cls.lap.step(bgr, frame / 30))
            if cls.lap.stopped:
                break

    @classmethod
    def tearDownClass(cls):
        cls.car.close()

    def test_it_stopped_on_its_own(self):
        self.assertTrue(self.lap.stopped, self.lap.rows[-1])

    def test_it_saw_the_checkerboard_rather_than_running_out_of_lap(self):
        self.assertIn('approach', [row['state'] for row in self.lap.rows])

    def test_it_came_to_rest_inside_the_gap(self):
        x = self.car.pose()[0]
        self.assertTrue(self.ZONE[0] < x < self.ZONE[1], f'base_link at x {x:+.3f}')

    def test_the_last_command_is_a_stop(self):
        self.assertEqual(self.lap.rows[-1]['speed'], SPEED_STOP)


class FreePathTest(unittest.TestCase):
    """A run's log is the only copy of what the car saw that day."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'lap-drive.csv'

    def free(self):
        from src.vehicle.lap_drive import free_path
        return free_path(self.path)

    def test_a_free_name_is_used_as_it_is(self):
        self.assertEqual(self.free(), self.path)

    def test_a_log_that_is_already_there_is_not_written_over(self):
        self.path.write_text('먼저 돈 랩', encoding='utf-8')
        self.assertNotEqual(self.free(), self.path)
        self.assertEqual(self.path.read_text(encoding='utf-8'), '먼저 돈 랩')

    def test_run_after_run_each_gets_its_own_file(self):
        names = []
        for _ in range(4):
            spot = self.free()
            spot.write_text('랩', encoding='utf-8')
            names.append(spot.name)
        self.assertEqual(names, ['lap-drive.csv', 'lap-drive-2.csv',
                                 'lap-drive-3.csv', 'lap-drive-4.csv'])

    def test_the_suffix_goes_before_the_extension(self):
        self.path.write_text('랩', encoding='utf-8')
        self.assertEqual(self.free().suffix, '.csv')


class DividerGateTest(unittest.TestCase):
    """Only paint-width yellow is the divider, and it never hides the lane.

    Measured on three real frames 2026-12-31: a painted line is 0.035 m wide in
    the grid, the same on every line of every frame. What the orange cones beside
    the start line put in the yellow mask was 0.005 m - 144 lone pixels over 216
    rows, speckle off their edges. It cleared the count and the length gate, a
    parabola went through it, and 97% of the white paint was erased as "past the
    divider". The car then saw no lane at all and stopped where it stood.
    """

    def finder(self):
        from src.perception.lane import BirdsEye, Camera, LaneFinder
        bev = BirdsEye(Camera(CAMERA['forward'], CAMERA['above_ground'],
                              CAMERA['pitch'], CAMERA['fovy'], CAMERA['size']))
        return LaneFinder(bev), bev

    def lines(self, bev, *centres, width=0.035):
        """White paint at the given metre offsets, the width real paint has."""
        grid = np.zeros((bev.height_px, bev.width_px), np.uint8)
        for centre in centres:
            column = int(bev.width_px / 2 + centre * bev.scale)
            half = max(1, int(width * bev.scale / 2))
            grid[:, column - half:column + half + 1] = 255
        return grid

    def speckle(self, bev, centre, rows=220):
        """One stray pixel per row, which is what a cone edge leaves behind."""
        grid = np.zeros((bev.height_px, bev.width_px), np.uint8)
        column = int(bev.width_px / 2 + centre * bev.scale)
        grid[:rows:2, column] = 255
        return grid

    def test_speckle_off_a_cone_is_not_a_divider(self):
        finder, bev = self.finder()
        white = self.lines(bev, -0.18, +0.18)
        kept = finder.keep_inside_yellow(white, self.speckle(bev, -0.33))
        self.assertFalse(finder.divider)
        # The speckle itself is joined in, as any paint is; the lane must survive.
        self.assertEqual(cv2.bitwise_and(kept, white).sum(), white.sum(),
                         '흰 선이 지워졌다')

    def test_divider_shape_needs_repeated_strips_and_a_continuous_boundary(self):
        finder, bev = self.finder()
        strips = np.zeros((bev.height_px, bev.width_px), np.uint8)
        x = bev.width_px // 2
        for row in (40, 95, 150, 205):
            strips[row:row + 32, x-3:x+4] = 255
        edge = self.lines(bev, -finder.lane_width)
        self.assertFalse(finder.dashed_divider(strips).any())
        self.assertFalse(finder.dashed_divider(self.lines(bev, 0, finder.lane_width)).any())
        found = finder.dashed_divider(strips | edge)
        np.testing.assert_array_equal(found, strips)

    def test_a_painted_yellow_line_still_hides_the_bay(self):
        finder, bev = self.finder()
        # Loop lane on the left of the divider, passing bay beyond it.
        white = self.lines(bev, -0.30, +0.07, +0.44)
        yellow = self.lines(bev, +0.25)
        kept = finder.keep_inside_yellow(white, yellow)
        self.assertTrue(finder.divider)
        self.assertLess(kept.sum(), white.sum() + yellow.sum())
        beyond = kept[:, int(bev.width_px / 2 + 0.35 * bev.scale):]
        self.assertEqual(beyond.sum(), 0, '정지선 바깥 페인트가 남았다')

    def test_out_in_the_bay_it_does_erase_nearly_everything(self):
        """Which is the point: what is left is the loop lane to steer back to.

        Guarding against erasing "too much" white reads as sensible and is
        wrong. It cost one of the simulator's two lane changes when tried.
        """
        finder, bev = self.finder()
        white = self.lines(bev, +0.10, +0.46)       # the bay, car sitting in it
        kept = finder.keep_inside_yellow(white, self.lines(bev, -0.45))
        self.assertTrue(finder.divider)
        self.assertLess(cv2.bitwise_and(kept, white).sum(), 0.05 * white.sum())

    def test_the_width_it_measures_is_the_width_of_the_paint(self):
        finder, bev = self.finder()
        self.assertAlmostEqual(finder.row_width(self.lines(bev, 0.0)), 0.035,
                               delta=0.006)
        self.assertLess(finder.row_width(self.speckle(bev, 0.0)), 0.010)


class CornerHoldArmingTest(unittest.TestCase):
    """What may start an odometry hold, after one started on the passing bay.

    2026-12-31, 5.77 m into the first real lap: entering the two lane section
    the finder read the bay as a bend, a right hand angle went in as the peak,
    and the hold took 0.345 rad of right lock - steering byte 130, which is
    what the log shows - and drove off the mat. Every corner on this loop is a
    left turn, and nothing bends where the divider is painted, so both of those
    were answerable before the wheel moved.
    """

    def lane(self, valid, curvature, *, divider=False):
        return dict(valid=valid, error=0.0, forward=0.78, curvature=curvature,
                    across=0.0, heading=0.0, divider=divider)

    def arm(self, car, steering, *, divider=False):
        """Round a corner with the wheel over, then lose the lane."""
        for _ in range(3):
            car.update(self.lane(True, 1.5, divider=divider), 1 / 30)
            car.steering = steering
        car.update(self.lane(False, 0.0, divider=divider), 1 / 30)
        return car.hold

    def test_a_left_corner_still_holds(self):
        car = PurePursuit(0.270, corner_hold=True)
        self.assertIsNotNone(self.arm(car, +0.30))
        self.assertGreater(car.hold['steer'], 0, '좌회전인데 우측으로 물었다')

    def test_a_right_hand_reading_never_starts_one(self):
        car = PurePursuit(0.270, corner_hold=True)
        self.assertIsNone(self.arm(car, -0.30))

    def test_a_track_that_turns_both_ways_still_holds_either_side(self):
        car = PurePursuit(0.270, corner_hold=True, turn_sign=0)
        self.assertIsNotNone(self.arm(car, -0.30))
        self.assertLess(car.hold['steer'], 0)

    def test_the_divider_keeps_the_two_lane_section_from_arming(self):
        car = PurePursuit(0.270, corner_hold=True)
        self.assertIsNone(self.arm(car, +0.30, divider=True))

    def test_a_hold_under_way_is_left_to_finish(self):
        """Blocking the start is the fix; killing a live hold mid corner is not."""
        car = PurePursuit(0.270, corner_hold=True)
        self.assertIsNotNone(self.arm(car, +0.30))
        car.update(self.lane(False, 0.0, divider=True), 1 / 30)
        self.assertIsNotNone(car.hold)

    def test_the_bay_curvature_that_caused_it_arms_nothing_now(self):
        """Curvature 1.2 to 5.0 reads as valid and used to arm from the bay."""
        car = PurePursuit(0.270, corner_hold=True)
        for _ in range(3):
            car.update(self.lane(True, 4.0, divider=True), 1 / 30)
            car.steering = -0.30
        car.update(self.lane(False, 0.0, divider=True), 1 / 30)
        self.assertIsNone(car.hold)
        self.assertEqual(car.peak_steer, 0.0)
