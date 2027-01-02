"""Drive the second lap on the real car: the cone corridor, then the parked cars.

This is to sim/lap2.py what src/vehicle/lap_drive.py is to sim/lap.py. The
controllers are the same objects and are not touched here: src/control/cone_run.py
takes the car through the corridor on the lidar, src/control/lane_change.py gets
it past the two parked cars, and src/perception/lane.py with
src/control/pursuit.py drives everything in between, exactly as on the first lap.

Run on the Jetson, from the repository root, with the overlays sourced:

    source ~/ros2_ws/install/setup.bash
    source ~/hanyang_finals/install/setup.bash
    conda run -n mujoco python -m src.vehicle.lap2_drive --preview
    conda run -n mujoco python -m src.vehicle.lap2_drive --drive --confirmed

--preview subscribes to the camera and the lidar and prints what the two
missions see, without opening the motor. Run it first, parked in front of the
corridor: it is the only way to find out whether the real cones cluster the way
sim/fixtures/build.py says they do, and nothing below that line can be trusted
until they do.

What this file has to supply that the simulator did not
-------------------------------------------------------
sim/lap2.py drives with `car.drive(radians, wheel_rate(byte))` and reads
`car.twist()` for the car's speed and yaw rate. Neither is available here, and
both substitutions change what the controllers see:

    the byte path   The wheels take a byte, 45 to 135, half a degree each
                    (src/control/command.py). Every angle the controllers ask
                    for is rounded to one, and CommandLimiter will not move it
                    more than MAX_STEP in a single write. sim/lap2.py never
                    exercises this, in the same way sim/lap.py never did, so a
                    corridor that clears 44 mm there is not promised 44 mm
                    here. Driven through this class, the same course keeps both
                    missions and touches nothing, but 1027 frames hold 287 on
                    the steering stop and the margins fall:

                        clearest cone   44 mm radians   12 mm bytes
                        off the mat      0 mm radians   70 mm bytes

                    ConeRun is tuned to max_steer 0.45 rad, a 0.559 m circle.
                    The car's measured stop is 22.5 degrees, 0.3927 rad, which
                    is 0.652 m: 17 percent wider. Raising turn_in to 0.82 wins
                    the cone back to 27 mm and saturates there; the mat does
                    not improve, because the exit turn never had the room.
                    See docs/04-lap2-drive.md.

    speed and yaw   There is no encoder and no IMU. Speed is what the sent byte
                    is believed to give, and yaw rate is computed from it and
                    from the angle the wheels were actually commanded to, which
                    is the sent byte rather than the controller's wish: the
                    limiter may not have got there yet.

That second one has a consequence worth knowing before the car moves.
ConeRun._enter and ConeRun._leave both integrate the yaw rate, in the same shape
pursuit.corner_hold used to: the integral is a floor and the real end of each
turn is a measurement, the lidar seeing a cone abeam either side on the way in
and the camera seeing the lane on the way out. So an error in
RAD_PER_SPEED_UNIT does not point the car anywhere different, it only moves the
earliest moment each turn is allowed to end. The exit is where that matters,
because the mat runs out 0.40 m past the mouth and the turn needs 0.56, so
there is no room to finish late. Measure the speed over the 5 m of yellow dashes
before trusting the corridor on the car, and until then keep --cone-speed low.
"""
import argparse
import time

import cv2

from src.control import command
from src.control.command import (
    CommandLimiter, SPEED_MAX, SPEED_STOP, STEER_STRAIGHT, steer_angle)
from src.control.cone_run import CONE_SPEED, CORRIDOR_CRUISE_MPS, ConeRun
from src.control.finish import FinishLine
from src.control.lane_change import LaneChange, shifted
from src.control.pursuit import PurePursuit
from src.perception.lane import BirdsEye, LaneFinder
from src.perception.signal import SignalWatch
from src.vehicle.lap_drive import (
    CAMERA, CAMERA_TIMEOUT, HZ, WHEELBASE, build_camera, decode_image,
    motor_bridge, pressed_enter)


# Both mirror sim/lap2.py, which is where they were measured; tests/test_lap2_drive.py
# asserts the two still agree so that tuning one cannot silently leave the other
# behind. The bay gives the car 1.49 m between where the passing lane starts
# being painted and where the first parked car can stand, and the change has to
# be finished inside it, which is most of a default lookahead.
# `rejoin` 0.60 instead of LaneChange's own 0.90, measured 2026-12-31 across
# the five parked car draws of sim/avoid.py driven as whole laps by
# sim/layouts.py. Coming back needs the car's own length to get the overtaken
# car out of the forward window, plus `rejoin` of clear reading on top, and the
# bay's paint ends at x 2.605:
#
#     draw         last car in the loop lane   room to rejoin
#     drawn        x -1.12                     3.73 m
#     swapped      x +1.17                     1.44 m
#     same lane    x +0.90                     1.71 m
#
# At 0.90 that sum is 1.44 m and `same lane` ran out of lap: the car was still
# in the bay when the divider went and never finished. 0.60 finishes it in
# 40.63 s with its clearances unmoved. Lower is worse, not better: coming back
# sooner means coming back closer, and `one only` fell from +148 mm to +111 at
# 0.45 and +63 at 0.30.
BAY_TUNING = dict(lookahead=0.35, slope=1.4, rejoin=0.60)
# Byte to hold through the two lane section while there is a change to make.
# The bay gives the car 1.49 m between where the passing lane starts being
# painted and where the first parked car can stand, and the change has to be
# finished inside it. Swept on the drawn layout, 2026-12-31:
#
#     byte 100   0.437 m/s   40.67 s      near car  +86 mm
#     byte 101   0.527 m/s   38.63 s      near car  +62 mm
#     byte 102   0.618 m/s   37.23 s      near car  +57 mm
#     byte 103   0.708 m/s   never ends   near car  -20 mm
#     byte 104   0.798 m/s   never ends   near car  -42 mm, CONTACT
#
# Above 102 the car does not merely scrape. It starts rejoining the loop lane
# with the parked car 0.13 m ahead, wedges against it and sits there for the
# rest of the run, which is why the lap never ends. Cruise is byte 104, so
# there is no version of this section with no cap at all: the cap is the only
# room there is, exactly as the first measurement said. --bay-speed is here to
# sweep it again on the car, where the real lane width decides.
BAY_SPEED = 101

# Seconds to keep driving after the checkerboard has gone by. The lap ends by
# crossing the finish, not by stopping on it, so the car has to carry its whole
# body over the sensor and then stand still somewhere sensible.
#
# What decides this is not the sensor, it is the red cone. The one that blocks
# the lane for the corridor mission stands 1.54 m past the checkerboard and is
# still there at the end of the lap, and the pass is detected with the board
# about 0.27 m ahead, so there are only about 1.47 m to spend. Driven in the
# simulator at byte 98:
#
#     run_on 2.0 s   ran 0.632 m   stopped x -1.358   nothing touched
#     run_on 5.0 s   ran 1.476 m   stopped x -2.202   HIT the red cone
#
# 2.0 uses 43 percent of the room, so the car's real speed can be twice what
# the byte is believed to give and it still stops short. 5.0 does not fit even
# at the assumed pace. The whole car is over the line either way: base_link
# stops 0.358 m past the board at 2.0 and the rear axle is 0.135 m behind that.
RUN_ON = 2.0


class Lap2Run:
    """One frame of the second lap, in the bytes the car takes.

    Pure: no ROS and no MuJoCo, so the simulator and the car run the identical
    object and tests can drive it frame by frame. `step` takes the camera frame
    and one lidar scan and returns the (steering byte, speed byte) to write.

    The composition is sim/lap2.py's, unchanged. While ConeRun is driving it
    owns both bytes. Otherwise the lane follower steers, ConeRun may still move
    its aim point sideways and cap its speed on the approach, and LaneChange
    does the same around the parked cars.
    """

    def __init__(self, finder, driver, cones, change, *, speed=98,
                 wheelbase=WHEELBASE, hz=HZ, bay_speed=BAY_SPEED,
                 checker=None, run_on=RUN_ON, gone_frames=12, signal=None):
        self.finder, self.driver = finder, driver
        self.cones, self.change = cones, change
        # The light that starts the lap. None drives away at once, which is
        # what every test that is not about the light wants.
        self.signal = signal
        self.speed, self.wheelbase, self.hz = speed, wheelbase, hz
        self.bay_speed = bay_speed
        # The lap ends by going PAST the checkerboard, not by stopping on it,
        # so FinishLine is used here only for its detector: `sighting` and the
        # consecutive run that tells a real pass from the junction's and the
        # right straight's one and two frame misreads. None of its braking
        # runs. See src/control/finish.py for where those misreads are.
        self.checker, self.run_on, self.gone_frames = checker, run_on, gone_frames
        self.checker_run, self.checker_gone, self.checker_seen = 0, 0, False
        self.passed_at, self.finished = None, False
        # What shifted() was last asked to hold. The finder needs it to know
        # where the lane centre should be before it names a lone line, and the
        # figure is only settled after find() has run, so it lags one frame.
        # At 30 Hz the manoeuvre moves it about 12 mm in that frame.
        self.aimed_shift = 0.0
        self.limiter = CommandLimiter()
        # Starts stopped, so the first lookahead is the floor and the first yaw
        # rate is zero, which is what the car is actually doing.
        self.sent_speed = SPEED_STOP
        self.frames, self.blind = 0, 0
        self.rows, self.last_lane = [], None
        self.state = 'lane'

    @property
    def missions_done(self):
        """Both missions behind the car: the corridor driven, and the car back
        in its own lane after passing the parked cars.

        This is NOT the end of the lap: the car is on the bottom straight here
        and the finish is most of a loop away. `finished` is the end.

        `changes >= 1` rather than 2 so that a single parked car, or a layout
        that only asks for one change, still counts; with no parked car at all
        it never becomes true, which costs nothing because nothing depends on
        it except the report.
        """
        return (self.cones.state == 'done' and self.change.changes >= 1
                and self.change.state == 'off')

    @property
    def checker_armed(self):
        """Whether the finish is worth looking for yet.

        The corridor behind the car was the whole test until 2026-12-30, and
        it was not enough. Taking the two cones off the corridor's west exit,
        which is how the real course is laid out, lets the car out of the
        corridor about 0.35 m earlier and so onto the bottom straight at a
        different angle. The bottom left junction, which `passing_checker`
        below names as one of the two bands that pass the checkerboard test,
        then held for the six frames the test asks for instead of the usual
        one or two, and the lap ended on the bottom straight at 22.5 s with
        the real board most of a loop away.

        So wait for the overtaking mission as well: the junction is passed
        while the lane follower is shifted out or holding beside a parked
        car, and the board is not. Still a place in the mission sequence and
        not a distance or a count of corners, which docs/02-roadmap.md rules
        out, and unlike `missions_done` it does not need a change to have
        been made, so a layout with no parked car still finishes.
        """
        return (self.cones.state == 'done' and self.change.state == 'off'
                and not self.change.seen)

    def passing_checker(self, lane):
        """Watch for the checkerboard going by, and say when it has gone.

        The second lap ends by crossing the finish, not by stopping on it, so
        what matters is the moment the board leaves the camera: measured in
        the simulator, that is with base_link 0.45 m short of the board's
        middle, after which the car covers the rest of it blind. The run on
        then carries the car across and clear.

        Armed only once the corridor is behind the car. The lap starts in the
        gap at x -0.654 with the board 0.346 m ahead, which is inside
        BirdsEye.near (0.45 m) and so invisible, but only by 10 cm, and where
        the driver sets the car down on the real mat is not that repeatable.
        Waiting for the corridor costs nothing, since it is the first thing
        on the lap, and it is a mission in the sequence rather than a count of
        corners or a distance, which docs/02-roadmap.md rules out because the
        practice hall and the final hall are laid out differently.

        The consecutive run is FinishLine's, for the reason given there: on a
        whole lap the only other bands that pass the checkerboard test are the
        bottom left junction and the right straight's white bar, and both come
        in bursts of one or two frames where a real pass holds six or more.

        `gone_frames` has to clear the gaps INSIDE a real approach, which is a
        different number. Logged frame by frame, one approach runs 19.41 to
        20.53 m in bursts of 1 to 17 frames with gaps between them, the widest
        9 frames. At 3 the pass fired on one of those gaps, with the board
        still 0.78 m ahead: x -0.220 where the board is at -1.000.
        """
        if self.checker is None or self.passed_at is not None:
            return False
        if not self.checker_armed:
            return False
        grid, fits = lane.get('grid'), lane.get('fits')
        if grid is None:
            return False
        seen = self.checker.sighting(self.finder.crossings(grid, fits)) is not None
        if seen:
            self.checker_run, self.checker_gone = self.checker_run + 1, 0
            if self.checker_run >= self.checker.confirm_frames:
                self.checker_seen = True
        elif self.checker_seen:
            self.checker_gone += 1
            if self.checker_gone >= self.gone_frames:
                return True
        else:
            self.checker_run = 0
        return False

    def step(self, bgr, ranges, elapsed):
        """Return the (steer, speed) bytes for one frame."""
        if self.signal is not None and not self.signal.update(bgr):
            # Held at the stop line by the light. Nothing else is stepped:
            # the lane finder keeps a history and the corridor watcher a
            # running estimate, and feeding either the same standing frame
            # for several seconds teaches them a speed the car is not doing.
            # They start clean on the frame the light goes green.
            self.state = 'signal'
            pair = self.limiter.step(0.0, SPEED_STOP)
            self.sent_speed = pair[1]
            self.frames += 1
            # A whole row, not a short one. Both run loops print rows[-1]
            # every half second and would raise IndexError on an empty list
            # before the light ever changed, and --log takes its CSV columns
            # from rows[0], so a row missing keys here would cut every later
            # row down to this one's fields.
            self.rows.append(dict(
                t=round(elapsed, 3), steer=pair[0], speed=pair[1],
                angle=0.0, valid=0, error=0.0, across=0.0, heading=0.0,
                shift=round(self.change.shift, 4), curvature=0.0,
                lines='-', state=self.state, gates=0))
            return pair
        velocity = command.speed_mps(self.sent_speed)
        # The wheels are where the last byte put them, not where the controller
        # wished they were: the limiter moves at most MAX_STEP a write, and on
        # the way to the steering stop that is several frames.
        yaw_rate = command.yaw_rate(steer_angle(self.limiter.steer),
                                    velocity, self.wheelbase)
        self.finder.follow_speed(velocity)
        self.finder.expect_offset(self.aimed_shift)
        lane = self.finder.find(bgr)
        if self.passing_checker(lane):
            self.passed_at = elapsed
        want = self.cones.update(ranges, lane, 1 / self.hz, velocity,
                                 yaw_rate=yaw_rate)
        if want.driving:
            angle, speed, state = want.steer, want.speed, want.state
            self.aimed_shift = self.change.shift + want.shift
        else:
            shift, cap, lane_state = self.change.update(
                lane, ranges, 1 / self.hz, velocity)
            aim = want.aim if want.aim is not None else self.change.aim
            self.aimed_shift = shift + want.shift
            angle, speed = self.driver.update(
                shifted(lane, self.aimed_shift, aim), 1 / self.hz,
                yaw_rate=yaw_rate, velocity=velocity)
            if lane_state != 'off':
                speed = min(speed, self.bay_speed)
            for limit in (cap, want.speed):
                if limit is not None:
                    speed = min(speed, limit)
            state = (want.state if want.state not in ('off', 'done')
                     else lane_state)
        if self.passed_at is not None and elapsed - self.passed_at >= self.run_on:
            # Across the line and clear of it. Stop where the car stands: the
            # wheels go back to centre with the speed, which is what
            # neutral_steps does on every other exit path too.
            self.finished, angle, speed, state = True, 0.0, SPEED_STOP, 'finished'
        elif self.passed_at is not None:
            state = 'run-on'
        pair = self.limiter.step(angle, speed)
        self.sent_speed, self.state = pair[1], state
        self.frames += 1
        self.blind = 0 if lane['valid'] else self.blind + 1
        self.last_lane = lane
        self.rows.append(dict(
            t=round(elapsed, 3), steer=pair[0], speed=pair[1],
            angle=round(angle, 4), valid=int(lane['valid']),
            error=round(lane['error'], 4),
            # The axis the parked cars are placed on. error is not it: see the
            # same note in lap_drive.py. shift is where the controller is
            # holding the car relative to that axis, so across minus shift is
            # how well it is holding it.
            across=round(lane['across'], 4), heading=round(lane['heading'], 4),
            shift=round(self.change.shift, 4),
            curvature=round(lane['curvature'], 3),
            lines=''.join(sorted(lane['fits'])) or '-',
            state=state, gates=len(self.cones.way)))
        return pair

    def report(self):
        parts = [self.cones.report(), self.change.report()]
        if self.signal is not None:
            parts.insert(0, self.signal.report())
        return ' | '.join(parts)


def build_controller(args):
    """The same four objects sim/lap2.py builds, from the command line."""
    # --camera-fovy is DEGREES and build_camera converts it; converting here
    # too made the field of view 1.047 degrees, a focal length of 26262 px
    # against 416, and not one cell of the BEV grid landed inside the frame.
    # Lap 2 was blind on the car and nothing caught it: the simulator builds
    # its camera from the MJCF through car.camera_model() and the tests drive
    # a StubFinder, so neither path goes through this line. Fixed 2026-12-31.
    camera = build_camera(args.camera_forward, args.camera_height,
                          args.camera_pitch, args.camera_fovy,
                          (args.width, args.height))
    bev = BirdsEye(camera)
    finder = LaneFinder(bev, lane_width=args.lane_width)
    # One speed the whole way round, corners included, exactly as lap 1 does
    # it. PurePursuit computes speed = base - ramp * (base - corner), so corner
    # above base makes the car ACCELERATE into corners; its own defaults are
    # base 119 AND corner 119. This passed SPEED_MAX for corner until
    # 2026-12-30, which was never a design: it happened to deliver the right
    # speed at the corridor mouth while an untested constant made byte 119 mean
    # 0.929 m/s. Measuring the car made that byte 2.153 m/s and the mission
    # stopped finishing at all.
    #
    # Holding one speed is also better on both counts that matter, 43.10 s
    # against 43.73 s and 163 mm of cone clearance against 83. Which speed is
    # in cone_run.CORRIDOR_CRUISE_MPS, with the sweep that picked it; --speed
    # defaults to it. --slow-corners is still here to try lap 1's old policy.
    driver = PurePursuit(
        args.wheelbase, max_steer=args.max_steer, base_speed=args.speed,
        corner_speed=(command.speed_fraction(args.speed, 0.5625)
                      if args.slow_corners else args.speed))
    cones = ConeRun(args.wheelbase, speed=args.cone_speed,
                    lidar_entry=args.lidar_entry)
    change = LaneChange(**BAY_TUNING)
    # Only the detector is wanted, so arm_distance is irrelevant here: the
    # corridor arms it instead. See Lap2Run.passing_checker.
    checker = None if args.no_finish else FinishLine()
    # The real lap begins on the light, not on the operator's key press: the
    # car is already standing on the stop line when lap 1 ends. --no-signal
    # drives away at once, which is what the bench tests and a rolling start
    # on an empty mat want.
    signal = None if args.no_signal else SignalWatch()
    return finder, bev, driver, cones, change, checker, signal


def subscribe(node, args, latest):
    """Camera and lidar onto one dict of the newest of each."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, LaserScan

    size = (args.width, args.height)

    def on_image(message):
        try:
            frame = decode_image(message)
        except ValueError:
            latest['bad'] += 1
            return
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        latest['frame'], latest['frame_at'] = frame, time.monotonic()

    def on_scan(message):
        # obstacle.py and corridor.py both take a plain sequence in /scan order
        # and throw away inf, nan and non positive returns themselves.
        latest['scan'], latest['scan_at'] = list(message.ranges), time.monotonic()

    node.create_subscription(Image, args.camera_topic, on_image,
                             qos_profile_sensor_data)
    node.create_subscription(LaserScan, args.lidar_topic, on_scan,
                             qos_profile_sensor_data)


def wait_for_sensors(node, args, latest, seconds=10):
    """Both topics have to arrive before anything else happens."""
    import rclpy

    print(f'카메라 {args.camera_topic} · 라이다 {args.lidar_topic} 대기 중 '
          f'· 최대 {seconds}초', flush=True)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if latest['frame'] is not None and latest['scan'] is not None:
            print('카메라·라이다 수신 확인', flush=True)
            return
        rclpy.spin_once(node, timeout_sec=0.1)
    missing = [name for name, key in (('카메라', 'frame'), ('라이다', 'scan'))
               if latest[key] is None]
    raise RuntimeError(f'{", ".join(missing)} 수신 없음 · 센서 노드를 먼저 켜세요.')


def preview(args):
    """Watch what the two missions see, without opening the motor."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    finder, bev, driver, cones, change, checker, signal = build_controller(args)
    run = Lap2Run(finder, driver, cones, change, speed=args.speed,
                  wheelbase=args.wheelbase, checker=checker,
                  run_on=args.run_on, signal=signal,
                  bay_speed=args.bay_speed)
    latest = {'frame': None, 'scan': None, 'frame_at': 0.0, 'scan_at': 0.0, 'bad': 0}

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_navi_lap2_preview')
    try:
        subscribe(node, args, latest)
        wait_for_sensors(node, args, latest)
        print('\nCtrl+C로 끝냅니다. 모터는 열지 않습니다.', flush=True)
        started, report_at = time.monotonic(), 0.0
        while True:
            elapsed = time.monotonic() - started
            if args.seconds and elapsed >= args.seconds:
                break
            rclpy.spin_once(node, timeout_sec=0.0)
            if latest['frame'] is None or latest['scan'] is None:
                continue
            # The bytes are computed and thrown away: nothing is sent.
            run.step(latest['frame'], latest['scan'], elapsed)
            if elapsed >= report_at:
                row = run.rows[-1]
                print(f'  {elapsed:6.2f}s  상태 {row["state"]:<9} '
                      f'조향 {row["steer"]:3d}  속도 {row["speed"]:3d}  '
                      f'게이트 {row["gates"]:2d}  선 {row["lines"]:5s}  '
                      f'오차 {row["error"]:+.3f} m', flush=True)
                report_at = elapsed + 0.5
    except KeyboardInterrupt:
        pass
    finally:
        print(f'\n프레임 {run.frames} · {run.report()}', flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


def drive(args):
    """Subscribe to both sensors, publish commands at HZ, drive the second lap."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    from src.checks.runtime import motor_lock

    if not args.confirmed:
        raise SystemExit('--drive에는 --confirmed가 필요합니다. '
                         '주행로를 비우고 즉시 차단 수단을 확인하세요.')
    from datetime import datetime
    from .finals_drive import FrameSaver

    finder, bev, driver, cones, change, checker, signal = build_controller(args)
    saver = (FrameSaver(args.save, args.save_every,
                        datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
             if args.save else None)
    run = Lap2Run(finder, driver, cones, change, speed=args.speed,
                  wheelbase=args.wheelbase, checker=checker,
                  run_on=args.run_on, signal=signal,
                  bay_speed=args.bay_speed)
    latest = {'frame': None, 'scan': None, 'frame_at': 0.0, 'scan_at': 0.0, 'bad': 0}

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_navi_lap2_drive')
    stopped_by, elapsed = '종료', 0.0
    try:
        subscribe(node, args, latest)
        wait_for_sensors(node, args, latest)
        with motor_lock():
            with motor_bridge(node) as send:
                print('\n1랩이 멈춘 자리, 체커보드와 흰 선 사이에 세운 뒤 '
                      'Enter를 누르면 출발합니다. 멈추려면 Enter 또는 Ctrl+C.',
                      flush=True)
                while not pressed_enter():
                    rclpy.spin_once(node, timeout_sec=0.05)
                    send((STEER_STRAIGHT, SPEED_STOP))
                started = time.monotonic()
                report_at = started
                print(f'출발 · 속도 바이트 {args.speed} · 콘 {args.cone_speed}',
                      flush=True)
                while True:
                    tick = time.monotonic()
                    elapsed = tick - started
                    if elapsed >= args.seconds:
                        stopped_by = f'제한 시간 {args.seconds:.0f}초'
                        break
                    rclpy.spin_once(node, timeout_sec=0.0)
                    if pressed_enter():
                        stopped_by = '운전자 Enter'
                        break
                    age = tick - latest['frame_at']
                    if age > CAMERA_TIMEOUT:
                        stopped_by = f'카메라 수신 끊김 {age * 1000:.0f} ms'
                        break
                    scan_age = tick - latest['scan_at']
                    if scan_age > args.scan_timeout:
                        stopped_by = f'라이다 수신 끊김 {scan_age * 1000:.0f} ms'
                        break
                    # Blind frames only stop the car while the camera is the
                    # one driving. Inside the corridor there is no paint to
                    # find and the lane is invalid by design, which is the
                    # whole reason the lidar has the car there.
                    if (run.blind >= args.blind_limit
                            and run.cones.state in ('off', 'done')):
                        stopped_by = f'차선 미검출 {run.blind}프레임 연속'
                        break
                    send(run.step(latest['frame'], latest['scan'], elapsed))
                    if saver is not None:
                        saver('lap2', latest['frame'], run, tick)
                    if run.finished:
                        stopped_by = (f'체커보드 통과 후 {args.run_on:.1f}초 주행, '
                                      f'2랩 종료')
                        break
                    if tick >= report_at:
                        row = run.rows[-1]
                        print(f'  {elapsed:6.2f}s  상태 {row["state"]:<9} '
                              f'조향 {row["steer"]:3d}  속도 {row["speed"]:3d}  '
                              f'게이트 {row["gates"]:2d}  '
                              f'오차 {row["error"]:+.3f} m', flush=True)
                        report_at = tick + 0.5
                    time.sleep(max(0.0, 1 / HZ - (time.monotonic() - tick)))
                for pair in run.limiter.neutral_steps():
                    send(pair)
    except KeyboardInterrupt:
        stopped_by = 'Ctrl+C'
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    print(f'\n정지 사유        : {stopped_by}')
    print(f'경과             : {elapsed:.2f} 초 · 프레임 {run.frames}')
    print(f'미션             : {run.report()}')
    if saver is not None:
        print(f'사진             : {saver.saved}쌍 · {saver.folder.resolve()}')
    if run.passed_at is not None:
        print(f'체커보드 통과    : {run.passed_at:.2f} 초')
    if args.log and run.rows:
        write_log(run, args.log)
    return 0


def write_log(run, path):
    import csv
    from pathlib import Path

    from .lap_drive import free_path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out = free_path(out)
    with out.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run.rows[0]))
        writer.writeheader()
        writer.writerows(run.rows)
    print(f'기록             : {out}')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true',
                      help='카메라·라이다만 구독해 두 미션이 보는 것을 확인한다. '
                           '모터를 열지 않는다')
    mode.add_argument('--drive', action='store_true', help='실차 조향·구동 명령을 보낸다')
    parser.add_argument('--confirmed', action='store_true',
                        help='--drive 필수. 주행로 확보와 즉시 구동 차단 수단 확인')
    parser.add_argument('--speed', type=int,
                        default=command.speed_byte(CORRIDOR_CRUISE_MPS),
                        help='한 바퀴 내내 쓸 속도 바이트, 코너 포함. 90 정지 ~ '
                             '119 최대 (기본 104 = 0.80 m/s). 코리도 입구가 '
                             '102~106만 허용한다. cone_run.py 참고')
    parser.add_argument('--cone-speed', type=int, default=CONE_SPEED,
                        help=f'콘 코스 안에서 쓸 속도 바이트 (기본 {CONE_SPEED} = '
                             '0.256 m/s). 96은 데드밴드 바로 위라 0.076 m/s로 '
                             '기어간다')
    parser.add_argument('--bay-speed', type=int, default=BAY_SPEED,
                        help=f'2차선 구간에서 차선변경을 하는 동안 쓸 속도 '
                             f'바이트 상한 (기본 {BAY_SPEED} = 0.527 m/s, '
                             '5.2 m 구간을 9.9 초에). 102 이상은 배치에 따라 '
                             '주차 차량 옆에서 멈춰 랩이 끝나지 않는다')
    parser.add_argument('--no-lidar-entry', dest='lidar_entry',
                        action='store_false',
                        help='입구 선회를 게이트가 아니라 고정 조향으로 돈다')
    parser.set_defaults(lidar_entry=True)
    parser.add_argument('--no-signal', action='store_true',
                        help='신호등을 기다리지 않고 바로 출발한다')
    parser.add_argument('--slow-corners', action='store_true',
                        help='1랩과 같은 코너 감속을 켠다. 기본은 끔 — ConeRun이 '
                             '감속 없는 접근을 전제로 맞춰져 있다. 모듈 설명 참고')
    parser.add_argument('--run-on', type=float, default=RUN_ON,
                        help=f'체커보드를 지난 뒤 더 달릴 시간 초 (기본 {RUN_ON}). '
                             '2랩은 결승 센서를 통과해야 끝나므로 선 위에 서지 않고 '
                             '지나쳐서 선다. 차로를 막는 빨간 콘이 체커보드에서 '
                             '1.54 m뿐이라 5초는 들이받는다. 모듈 설명 참고')
    parser.add_argument('--no-finish', action='store_true',
                        help='체커보드 통과 판정을 끈다. --seconds나 Enter로만 멈춘다')
    parser.add_argument('--seconds', type=float, default=120.0,
                        help='이 시간이 지나면 중립으로 정지한다 (기본 120). '
                             '시뮬에서 2랩은 34.6초다')
    parser.add_argument('--blind-limit', type=int, default=45,
                        help='차선을 못 본 채 지나갈 수 있는 연속 프레임 (기본 45 = 1.5초). '
                             '콘 코스 안에서는 세지 않는다')
    parser.add_argument('--scan-timeout', type=float, default=0.40,
                        help='가장 최근 스캔이 이보다 오래되면 중립 정지 초 (기본 0.40)')
    parser.add_argument('--wheelbase', type=float, default=WHEELBASE,
                        help='앞 조향축에서 뒤축까지 m (기본 0.270)')
    parser.add_argument('--max-steer', type=float, default=0.35,
                        help='차선 추종의 최대 조향각 rad (기본 0.35). 콘 코스는 '
                             'ConeRun이 관절 끝까지 쓴다')
    parser.add_argument('--lane-width', type=float, default=0.365,
                        help='차선 중심선 간격 m (기본 0.365)')
    parser.add_argument('--camera-topic', default='/camera/image_raw')
    parser.add_argument('--lidar-topic', default='/scan')
    parser.add_argument('--width', type=int, default=CAMERA['size'][0])
    parser.add_argument('--height', type=int, default=CAMERA['size'][1])
    parser.add_argument('--camera-forward', type=float, default=CAMERA['forward'],
                        help='축 중점에서 렌즈까지 전방 거리 m')
    parser.add_argument('--camera-height', type=float, default=CAMERA['above_ground'],
                        help='지면에서 렌즈까지 높이 m')
    parser.add_argument('--camera-pitch', type=float, default=CAMERA['pitch'],
                        help='렌즈 하향 각도 rad (기본 27.16도 실측)')
    parser.add_argument('--camera-fovy', type=float, default=60.0,
                        help='세로 화각 도 (기본 60)')
    parser.add_argument('--log', default='results/lap2-drive.csv',
                        help='--drive에서 프레임별 기록을 저장할 CSV')
    parser.add_argument('--save', help='주행 중 카메라·BEV 사진을 저장할 폴더')
    parser.add_argument('--save-every', type=float, default=0.5,
                        help='사진 저장 간격 초 (기본 0.5)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not SPEED_STOP <= args.speed <= SPEED_MAX:
        raise SystemExit(f'--speed는 {SPEED_STOP}에서 {SPEED_MAX} 사이여야 합니다.')
    if not SPEED_STOP <= args.cone_speed <= SPEED_MAX:
        raise SystemExit(f'--cone-speed는 {SPEED_STOP}에서 {SPEED_MAX} 사이여야 합니다.')
    return drive(args) if args.drive else preview(args)


if __name__ == '__main__':
    raise SystemExit(main())
