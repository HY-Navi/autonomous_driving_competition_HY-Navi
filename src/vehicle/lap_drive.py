"""Follow the lane on the real car at one fixed speed byte and time the lap.

**Publishes real steering and drive commands in --drive mode.** Runs on the
Jetson, where the camera topic and the Arduino both are. Perception is
src.perception.lane, steering src.control.pursuit and the byte conversion
src.control.command, so the simulator and the car run the same controller:

    python -m sim.lap --speed 98          # the same drive in MuJoCo

Without --finish the car follows the lane until the operator presses Enter or
--seconds runs out. With it, src.control.finish watches for the checkerboard
after a lap and stops the car between it and the white line.

Check perception before anything moves. --preview never opens the Arduino:

    python -m src.vehicle.lap_drive --preview --save data/lane/real
    python -m src.vehicle.lap_drive --drive --confirmed --speed 98
    python -m src.vehicle.lap_drive --drive --confirmed --speed 94 --finish

The last of those is a slow lap to the destination. In MuJoCo byte 94 laps in
179.5 s and stops 285 mm inside the zone, byte 95 in 143.3 s; both through this
same LapRun. Nobody has sent the car any speed byte but 98, and the lowest byte
that actually turns the wheels has never been measured, so find that first.

The speed and steering constants in src.control.command are not measured on the
car. Read docs/03-lap-drive.md before --drive.
"""
import argparse
from contextlib import contextmanager
import csv
import itertools
import math
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import sys
import time

import cv2
import numpy as np

from src.control import command
from src.control.command import (
    MAX_STEP, STEER_LEFT, STEER_RIGHT, STEER_STRAIGHT, CommandLimiter,
)
from src.control.finish import FinishLine
from src.control.pursuit import SPEED_MAX, SPEED_STOP, PurePursuit
from src.perception.lane import BirdsEye, Camera, LaneFinder

HZ = 30
PERIOD = 1 / HZ
# One lap of the practice track. MuJoCo drives this same controller round it in
# 88.5 s at byte 98 and 179.5 s at byte 94, which is 28.4 m at the assumed pace
# either way. Only the time guard uses it, so being a metre out costs nothing.
LAP_METRES = 28.4
MOTOR_TIMEOUT = 0.25        # the supplied bridge's own watchdog
CAMERA_TIMEOUT = 0.30       # neutral if the newest frame is older than this
# The drive only ever runs on the Jetson, but the tests import this module on
# whatever the team is sitting at, and Windows has no SIGHUP.
STOP_SIGNALS = tuple(getattr(signal, name) for name in ('SIGHUP', 'SIGTERM', 'SIGINT')
                     if hasattr(signal, name))

# Front steering axis to rear axle, from sim/vehicle/orda_car.urdf. The tape
# measure on the car said 28 cm; re-measure and pass --wheelbase if it differs.
WHEELBASE = 0.270

# The camera on the car. Position, view and frame size are what
# sim/vehicle/orda_car.urdf models: 0.2522 m ahead of base_link (midway between
# the axles), 0.2298 m above the ground, 60 degrees of vertical view. Height
# matches the 23 cm measured on the car. The real lens is a wide APC920W, not a
# 60 degree pinhole, so fovy is still a stand in. All four are --camera-*
# overrides.
#
# Pitch does NOT come from the URDF, which says 0.1847 rad (10.58 deg). The RL
# branch measured the mount in the field and got 26.87 deg (the median of 250
# frames in its results/rl/field/profile.json), drove the car on 27.16 deg, and
# followed lanes with it. Its camera model is otherwise the same as this one, so
# the number transfers directly: same 0.252245 m forward offset, same 60 degrees
# (it writes the focal length as h*sqrt(3)/2, which is the same thing), same
# 640x480, and 0.2295 m of height against the 0.2298 here. This file used to say
# 0.232, which was the URDF's 0.22983 transcribed 2 mm too high.
#
# The URDF value is 2.6 times too small, which made every image row map to a
# ground distance far further away than it really is: a lane 0.55 m ahead was
# sampled from a row that actually shows ground at about 1.5 m, so the lateral
# error this node steers on was wrong in metres before the steering bytes ever
# came into it.
#
# The URDF carries the same angle now, so the simulator sees the ground the car
# sees. PracticeCar.camera_model() reads the pose out of the MJCF rather than
# copying these numbers, which is why tests compare the two. Correcting the URDF
# also freed BirdsEye.near: see src/perception/lane.py, where 0.55 was pinned by
# what the CAD angle could show, not by what the lane finder wanted.
CAMERA = dict(forward=0.2522, above_ground=0.2298, pitch=math.radians(27.16),
              fovy=math.radians(60), size=(640, 480))


# --------------------------------------------------------------------------
# Perception


def build_camera(forward, above_ground, pitch, fovy, size):
    return Camera(forward, above_ground, pitch, math.radians(fovy), size)


def apply_distortion(bev, k1, k2):
    """Bend a BirdsEye's sampling grid by a radial lens model, in place.

    BirdsEye projects the ground through a pinhole, so on a wide lens it samples
    the wrong pixels and a straight line comes out curved. Pushing each ideal
    pixel out to where the lens actually puts it costs nothing per frame, because
    the maps are built once.

    k1, k2 are the usual OpenCV radial terms for the normalised image plane.
    Both zero leaves the maps untouched. Estimate them from a chequerboard with
    cv2.calibrateCamera, or read them off the camera node's camera_info.
    """
    if not k1 and not k2:
        return bev
    width, height = bev.camera.size
    focal = bev.camera.focal
    cx, cy = (width - 1) / 2, (height - 1) / 2
    x = (bev.map_x - cx) / focal
    y = (bev.map_y - cy) / focal
    r2 = x * x + y * y
    gain = 1 + k1 * r2 + k2 * r2 * r2
    inside = bev.map_x >= 0
    bev.map_x = np.where(inside, x * gain * focal + cx, -1).astype(np.float32)
    bev.map_y = np.where(inside, y * gain * focal + cy, -1).astype(np.float32)
    return bev


def decode_image(message):
    """ROS Image to BGR, padding included, without cv_bridge.

    Same encodings as src/debug/sensors.py, which is what the sensor report uses.
    """
    encodings = {'bgr8': (3, None), 'rgb8': (3, cv2.COLOR_RGB2BGR),
                 'bgra8': (4, cv2.COLOR_BGRA2BGR), 'rgba8': (4, cv2.COLOR_RGBA2BGR),
                 'mono8': (1, cv2.COLOR_GRAY2BGR)}
    if message.encoding not in encodings:
        raise ValueError(f'지원하지 않는 인코딩 {message.encoding}')
    channels, conversion = encodings[message.encoding]
    if (not message.width or not message.height
            or message.step < message.width * channels
            or len(message.data) < message.step * message.height):
        raise ValueError('영상 데이터가 불완전합니다')
    image = np.ndarray((message.height, message.width, channels), dtype=np.uint8,
                       buffer=message.data, strides=(message.step, channels, 1))
    return image if conversion is None else cv2.cvtColor(image, conversion)


def draw_lane(bev, lane, behind=0.135):
    """Paint the grid, the fitted lines and the target for a preview picture.

    `behind` is LaneFinder.reference_behind: find() reports the target from the
    rear axle, while the grid rows are distances from base_link.
    """
    picture = cv2.cvtColor(lane['grid'], cv2.COLOR_GRAY2BGR)
    picture[lane['grid'] > 0] = (210, 210, 210)
    for side, fit in lane['fits'].items():
        low, high = lane['spans'][side]
        rows = np.arange(low, high + 1, 2.0)
        cols = np.polyval(fit, rows)
        colour = (90, 230, 90) if side == 'left' else (90, 190, 255)
        for row, col in zip(rows, cols):
            if 0 <= col < bev.width_px:
                cv2.circle(picture, (int(col), int(row)), 1, colour, -1)
    if lane['valid']:
        col = (0.5 - lane['error'] / bev.view_width) * (bev.width_px - 1)
        row = bev.row_at(lane['forward'] - behind)
        if 0 <= row < bev.height_px:
            cv2.drawMarker(picture, (int(col), int(row)), (60, 60, 255),
                           cv2.MARKER_CROSS, 14, 2)
    return picture


# --------------------------------------------------------------------------
# Motor bridge. Mirrors src/vehicle/wasd_receiver.py, with the six key command
# whitelist replaced by a range check so the controller can send any byte.


def autonomous_motor(motor):
    """Limit actual serial writes to MAX_STEP of steering, as the manual bridge does."""
    class AutoMotor(motor.MotorSerial):
        last_steer = motor.NEUTRAL[0]

        def write_step(self, target):
            steer, speed = target
            delta = max(-MAX_STEP, min(MAX_STEP, steer - self.last_steer))
            limited = (self.last_steer + delta, speed)
            motor.write_motor_command(self.serial, limited)
            self.last_steer = limited[0]

        def send_command(self):
            fresh = time.monotonic() - self.command_at <= MOTOR_TIMEOUT
            steer, speed = self.command
            allowed = (fresh and STEER_LEFT <= steer <= STEER_RIGHT
                       and SPEED_STOP <= speed <= SPEED_MAX)
            self.write_step(self.command if allowed else motor.NEUTRAL)
            self.serial.read(1024)

        def stop(self):
            try:
                while abs(self.last_steer - motor.NEUTRAL[0]) > MAX_STEP:
                    self.write_step(motor.NEUTRAL)
                    time.sleep(motor.MOTOR_PERIOD_S)
            finally:
                super().stop()

    return AutoMotor


def run_bridge(parent, topic):
    """Child process that owns /dev/arduino. Dies with its parent."""
    import ctypes

    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
        sys.exit('모터 브리지를 시작할 수 없습니다')
    from hanyang_finals import motor
    motor.spin_node(autonomous_motor(motor),
                    ['--ros-args', '-r', 'motor_topic:=' + topic])


def ignore_stop_signals():
    for event in STOP_SIGNALS:
        signal.signal(event, signal.SIG_IGN)


@contextmanager
def motor_bridge(node):
    """Yield send((steer, speed)); only the supplied bridge touches the serial port."""
    from std_msgs.msg import Int16MultiArray
    from src.checks.ros_env import source_overlays

    # `from hanyang_finals import motor` in the child below needs the overlay
    # a login shell never sourced. Doing it here rather than at import time
    # keeps it on the one path that actually opens the motor, and the child
    # inherits the PYTHONPATH this sets. Without it the run got through the
    # camera wait and died at the start line, which is the worst place for it.
    # A workspace that is not on the machine is skipped, so this is a no-op
    # off the car.
    source_overlays('~/ros2_ws/install', '~/hanyang_finals/install')

    topic = '/hy_navi/lap_' + secrets.token_hex(8)
    bridge = subprocess.Popen(
        [sys.executable, '-m', 'src.vehicle.lap_drive', '--motor-bridge',
         str(os.getpid()), topic],
        stdin=subprocess.DEVNULL, stdout=sys.stderr, start_new_session=True)
    try:
        publisher = node.create_publisher(Int16MultiArray, topic, 1)
        deadline = time.monotonic() + 12
        while publisher.get_subscription_count() == 0:
            if bridge.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('모터 브리지 시작 실패 · /dev/arduino 연결과 '
                                   '점유 상태를 확인하세요.')
            time.sleep(PERIOD)

        def send(pair):
            if (bridge.poll() is not None
                    or publisher.get_subscription_count() != 1
                    or node.count_publishers(topic) != 1):
                raise RuntimeError('모터 브리지 또는 명령 송신자 상태가 변경됐습니다.')
            publisher.publish(Int16MultiArray(data=[int(pair[0]), int(pair[1])]))

        for _ in range(30):
            send((STEER_STRAIGHT, SPEED_STOP))
            time.sleep(PERIOD)
        try:
            yield send
        finally:
            for _ in range(10):
                send((STEER_STRAIGHT, SPEED_STOP))
                time.sleep(PERIOD)
    finally:
        ignore_stop_signals()
        if bridge.poll() is None:
            bridge.terminate()
            bridge.wait(timeout=3)
        if bridge.returncode:
            raise RuntimeError('모터 브리지 비정상 종료 · 현장에서 즉시 구동을 차단하세요.')


# --------------------------------------------------------------------------
# The lap


class LapRun:
    """One camera frame to one command, plus the lap clock and the log.

    Knows nothing about ROS or the serial port, so the whole control path can be
    driven frame by frame from a test or from recorded images.
    """

    def __init__(self, finder, driver, *, speed=98, wheelbase=WHEELBASE, hz=HZ,
                 finish=None):
        """finish: a src.control.finish.FinishLine to stop at the destination,
        or None to follow the lane until the operator says otherwise."""
        self.finder, self.driver, self.finish = finder, driver, finish
        self.speed, self.wheelbase, self.hz = speed, wheelbase, hz
        self.limiter = CommandLimiter()
        self.rows = []
        self.frames = 0
        self.blind = 0          # frames in a row with no usable lane
        self.last_lane = None
        self.last_frame_id = None
        self.state = 'lap' if finish is not None else 'free'
        # The byte sent last frame, which is the only thing the car's speed can
        # be guessed from. It starts stopped, so the first lookahead is the floor.
        self.sent_speed = SPEED_STOP

    @property
    def stopped(self):
        return self.state == 'stopped'

    @property
    def stop_reason(self):
        if self.stopped:
            return '도착지 정지'
        if self.state == 'distance_limit':
            return '체커보드 미확인 · 주행 거리 한계'
        if self.state == 'corner_unconfirmed':
            return '코너 차선 재확인 실패'
        return None

    @property
    def travelled(self):
        """Metres the finish line thinks the car has covered, 0 without one.

        As good as command.speed_mps, so it inherits the speed calibration's
        error in full. The arm and lap distances are compared against this.
        """
        return 0.0 if self.finish is None else self.finish.travelled

    def step(self, bgr, elapsed, *, frame_id=None):
        """Return the (steer, speed) bytes for one frame."""
        # Last frame's byte, not the base speed, so the finish line's own stop
        # feeds back and it can see the car come to rest.
        velocity = command.speed_mps(self.sent_speed)
        if frame_id is not None and frame_id == self.last_frame_id:
            lane = self.last_lane
        else:
            self.finder.follow_speed(velocity)
            lane = self.finder.find(bgr)
            lane['frame_id'] = self.last_frame_id = frame_id
        rate = command.yaw_rate(self.driver.output, velocity, self.wheelbase)
        angle, speed = self.driver.update(lane, 1 / self.hz,
                                          yaw_rate=rate, velocity=velocity)
        if self.finish is not None:
            allowed, self.state = self.finish.update(
                self.finder.crossings(lane['grid'], lane['fits']),
                1 / self.hz, velocity)
            if allowed is not None:
                speed = min(speed, allowed)
        if getattr(self.driver, 'hold_exhausted', False):
            self.state = 'corner_unconfirmed'
        pair = self.limiter.step(angle, speed)
        self.sent_speed = pair[1]
        self.frames += 1
        self.blind = 0 if lane['valid'] else self.blind + 1
        self.last_lane = lane
        self.rows.append(dict(
            t=round(elapsed, 3), steer=pair[0], speed=pair[1],
            angle=round(angle, 4), valid=int(lane['valid']),
            error=round(lane['error'], 4), forward=round(lane['forward'], 3),
            # across and heading say where the car is and which way it points,
            # where error is a steering command a lookahead ahead of it. On a
            # straight the first two make error redundant; in a corner they are
            # a long way apart, and that gap is what the lane change got wrong
            # until 2026-12-31. Logged so the fix can be checked on real frames.
            across=round(lane['across'], 4), heading=round(lane['heading'], 4),
            curvature=round(lane['curvature'], 3),
            lines=''.join(sorted(lane['fits'])) or '-',
            travelled=round(self.travelled, 3), state=self.state))
        return pair

    def write_log(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path = free_path(path)
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return path


def free_path(path):
    """`path`, or the next free `-2`, `-3`... beside it.

    A run's log is the only copy of what the car saw, and there is no getting
    it back by driving again: the light, the floor and the cones will not be
    the same. Two runs in a row with the same --log, or one run with the
    default on a car that already has a log from an earlier day, used to leave
    one file. On a day of back to back runs that is the normal case, not the
    careless one, so this never writes over a log that is already there.
    """
    out = Path(path)
    if not out.exists():
        return out
    for n in itertools.count(2):
        beside = out.with_name(f'{out.stem}-{n}{out.suffix}')
        if not beside.exists():
            return beside


def build_controller(args):
    """LaneFinder, PurePursuit and the finish line, as sim/lap.py sets them up."""
    camera = build_camera(args.camera_forward, args.camera_height,
                          args.camera_pitch, args.camera_fovy,
                          (args.width, args.height))
    bev = apply_distortion(BirdsEye(camera), args.k1, args.k2)
    finder = LaneFinder(bev, lane_width=args.lane_width, check_boundaries=True,
                        divider_by_shape=True)
    driver = PurePursuit(
        args.wheelbase, max_steer=args.max_steer, base_speed=args.speed,
        corner_speed=(command.speed_fraction(args.speed, 0.5625)
                      if args.slow_corners
                      else args.speed),
        lost_speed=command.speed_fraction(args.speed, 0.25),
        corner_hold=args.hold)
    finish = None
    if getattr(args, 'finish', False):
        finish = FinishLine(arm_distance=args.arm_distance,
                            lap_distance=args.lap_distance)
    return finder, bev, driver, finish


def time_guard(speed):
    """Seconds to allow one lap at a speed byte before cutting the drive off.

    A fixed guard is a trap: 150 s is generous at byte 98 and truncates a byte
    96 lap, which takes 375. This leaves 60 % headroom over the simulated pace
    plus 15 s of setup, so a car slower than assumed still finishes.

    A byte at or below the deadband gets the 60 s floor rather than an hour.
    It cannot move the car, so there is no lap to allow time for, and the only
    thing left to guard is the operator noticing.
    """
    pace = command.speed_mps(speed)
    return 60.0 if pace <= 0 else round(LAP_METRES / pace * 1.6 + 15)


_OPERATOR_TTY = None


def operator_tty():
    """The terminal the operator is sitting at, even when stdin is not it.

    `ros2 launch` hands its children a pipe for stdin, so sys.stdin.isatty()
    is False under a launch file and Enter would never arrive, which is how
    one command for the whole finals run would otherwise be impossible. The
    controlling terminal is still there and still the operator's, so ask it
    by name. None where there is no terminal at all, such as under a service
    or a cron job, and the callers refuse to drive in that case.
    """
    global _OPERATOR_TTY
    if _OPERATOR_TTY is None:
        if sys.stdin.isatty():
            _OPERATOR_TTY = sys.stdin
        else:
            try:
                _OPERATOR_TTY = open('/dev/tty')
            except OSError:
                _OPERATOR_TTY = False
    return _OPERATOR_TTY or None


def pressed_enter():
    """True if the operator has hit Enter since the last check."""
    tty = operator_tty()
    if tty is None:
        return False
    ready, _, _ = select.select([tty], [], [], 0)
    if not ready:
        return False
    return tty.readline() != ''


def drive(args):
    """Subscribe to the camera, publish commands at HZ, and time the lap."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image

    from src.checks.runtime import motor_lock

    finder, _, driver, finish = build_controller(args)
    run = LapRun(finder, driver, speed=args.speed, wheelbase=args.wheelbase,
                 finish=finish)
    size = (args.width, args.height)
    latest = {'frame': None, 'at': 0.0, 'bad': 0}

    def on_image(message):
        try:
            frame = decode_image(message)
        except ValueError:
            latest['bad'] += 1
            return
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        latest['frame'], latest['at'] = frame, time.monotonic()

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_navi_lap_drive')
    node.create_subscription(Image, args.camera_topic, on_image,
                             qos_profile_sensor_data)

    print(f'카메라 {args.camera_topic} 대기 중 · 최대 10초', flush=True)
    deadline = time.monotonic() + 10
    while latest['frame'] is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if latest['frame'] is None:
        node.destroy_node()
        rclpy.try_shutdown()
        raise RuntimeError(f'{args.camera_topic} 수신 없음 · 카메라 노드를 먼저 켜세요.')
    print('카메라 수신 확인', flush=True)

    stopped_by, elapsed, started = '종료', 0.0, None
    try:
        with motor_lock():
            with motor_bridge(node) as send:
                print('\n바퀴 앞을 비우고 출발선에 세운 뒤 Enter를 누르면 출발합니다. '
                      '멈추려면 Enter 또는 Ctrl+C.', flush=True)
                while not pressed_enter():
                    rclpy.spin_once(node, timeout_sec=0.05)
                    send((STEER_STRAIGHT, SPEED_STOP))
                started = time.monotonic()
                report_at = started
                print(f'출발 · 속도 바이트 {args.speed}', flush=True)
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
                    age = tick - latest['at']
                    if age > CAMERA_TIMEOUT:
                        stopped_by = f'카메라 수신 끊김 {age * 1000:.0f} ms'
                        break
                    if run.blind >= args.blind_limit:
                        stopped_by = f'차선 미검출 {run.blind}프레임 연속'
                        break
                    send(run.step(latest['frame'], elapsed, frame_id=latest['at']))
                    if tick >= report_at:
                        lane = run.last_lane
                        print(f'  {elapsed:6.2f}s  조향 {run.limiter.steer:3d}  '
                              f'속도 {run.rows[-1]["speed"]:3d}  '
                              f'선 {run.rows[-1]["lines"]:5s}  '
                              f'오차 {lane["error"]:+.3f} m  '
                              f'곡률 {lane["curvature"]:.2f}'
                              + (f'  주행 {run.travelled:5.2f} m  {run.state}'
                                 if finish is not None else ''), flush=True)
                        report_at = tick + 0.5
                    if run.stop_reason is not None:
                        stopped_by = run.stop_reason
                        break
                    time.sleep(max(0.0, tick + PERIOD - time.monotonic()))
                for pair in run.limiter.neutral_steps():
                    send(pair)
                    time.sleep(PERIOD)
    except KeyboardInterrupt:
        stopped_by = 'Ctrl+C'
        if started is not None:
            elapsed = time.monotonic() - started
    finally:
        ignore_stop_signals()
        node.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()

    print(f'\n정지 사유        : {stopped_by}')
    print(f'랩 타임          : {elapsed:.2f} 초')
    print(f'프레임           : {run.frames}  ({run.frames / max(elapsed, 1e-9):.1f} Hz)')
    if latest['bad']:
        print(f'해석 실패 프레임 : {latest["bad"]}')
    if run.rows:
        valid = sum(row['valid'] for row in run.rows)
        print(f'차선 검출        : {valid}/{len(run.rows)} 프레임 '
              f'({100 * valid / len(run.rows):.0f}%)')
        print(f'조향 바이트 범위 : {min(r["steer"] for r in run.rows)} '
              f'~ {max(r["steer"] for r in run.rows)}')
        print(f'추정 주행 거리   : {command.speed_mps(args.speed) * elapsed:.2f} m  '
              f'(속도 바이트 {args.speed} = {command.speed_mps(args.speed):.3f} m/s 가정)')
        if finish is not None:
            print(f'도착지 상태      : {finish.report()}')
            seen = [row['t'] for row in run.rows if row['state'] == 'approach']
            print(f'체커보드 포착    : {seen[0]:.2f}초' if seen else
                  '체커보드 포착    : 한 번도 못 봄 · 주행 거리만으로 멈췄다면 '
                  '정지 위치를 자로 확인하세요')
        print(f'로그             : {run.write_log(args.log)}')
    print('\n랩 타임은 Enter를 누른 사람의 반응 시간을 포함합니다. '
          '추정 주행 거리는 측정값이 아니라 src/control/command.py의 가정입니다.')
    if finish is not None:
        print('도착지 정지는 추정 속도로 잰 주행 거리에 기대므로, 속도 보정 전에는 '
              '1랩을 다 돌기 전이나 지나서 멈출 수 있습니다. 정지 위치를 자로 재세요.')
    return 0


def preview(args):
    """Run perception on the live camera without opening the Arduino at all."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    finder, bev, _, _ = build_controller(args)
    size = (args.width, args.height)
    state = {'frame': None, 'count': 0}

    def on_image(message):
        try:
            frame = decode_image(message)
        except ValueError:
            return
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        state['frame'], state['count'] = frame, state['count'] + 1

    rclpy.init(args=[])
    node = rclpy.create_node('hy_navi_lap_preview')
    node.create_subscription(Image, args.camera_topic, on_image,
                             qos_profile_sensor_data)
    print(f'{args.camera_topic} 구독 · {args.seconds:.0f}초 · 모터를 열지 않습니다.',
          flush=True)
    print(f'카메라가 보는 가장 가까운 지면 {bev.camera.ground_limit():.2f} m · '
          f'BEV 구간 {bev.near:.2f} ~ {bev.far:.2f} m', flush=True)
    if bev.camera.ground_limit() > bev.near:
        print(f'  경고 · BEV 하단 {bev.near:.2f} m는 화면 밖입니다. '
              f'--camera-pitch 또는 --camera-height를 실측값으로 맞추세요.', flush=True)

    started = time.monotonic()
    report_at, save_at, saved, valid, total = started, started, 0, 0, 0
    try:
        while time.monotonic() - started < args.seconds:
            rclpy.spin_once(node, timeout_sec=0.1)
            if state['frame'] is None:
                continue
            frame, state['frame'] = state['frame'], None
            finder.follow_speed(command.speed_mps(args.speed))
            lane = finder.find(frame)
            total += 1
            valid += int(lane['valid'])
            now = time.monotonic()
            if now >= report_at:
                print(f'  {now - started:6.2f}s  선 {"".join(sorted(lane["fits"])) or "-":5s}  '
                      f'{"유효" if lane["valid"] else "무효"}  '
                      f'오차 {lane["error"]:+.3f} m  전방 {lane["forward"]:.2f} m  '
                      f'곡률 {lane["curvature"]:.2f}  노란선 '
                      f'{"보임" if lane["divider"] else "없음"}', flush=True)
                report_at = now + 1.0
            # Saving runs on its own clock, denser than the once a second the
            # terminal prints at. A corner is only one or two metres long, so at
            # a hand-pushed 0.25 m/s one pair a second leaves four to eight
            # pictures of the only place worth looking at.
            if args.save and now >= save_at:
                folder = Path(args.save)
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f'{saved:03d}-camera.png'), frame)
                cv2.imwrite(str(folder / f'{saved:03d}-bev.png'),
                            draw_lane(bev, lane))
                saved += 1
                save_at = now + args.save_every
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    print(f'\n수신 {state["count"]} · 분석 {total} · '
          f'차선 유효 {valid}/{max(total, 1)} ({100 * valid / max(total, 1):.0f}%)')
    if args.save:
        print(f'사진 {saved}쌍 · {Path(args.save).resolve()}')
    print('BEV 사진에서 직선 구간의 선이 직선으로 펴지는지, 두 선 간격이 '
          f'{args.lane_width:.3f} m로 일정한지 확인하세요.')
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true',
                      help='카메라만 구독해 차선 인식을 확인한다. 모터를 열지 않는다')
    mode.add_argument('--drive', action='store_true', help='실차 조향·구동 명령을 보낸다')
    parser.add_argument('--confirmed', action='store_true',
                        help='--drive 필수. 주행로 확보와 즉시 구동 차단 수단 확인')
    parser.add_argument('--speed', type=int, default=100,
                        help='속도 바이트, 90 정지 ~ 119 최대 (기본 100). '
                             '코너에서도 이대로 간다')
    parser.add_argument('--seconds', type=float,
                        help='이 시간이 지나면 중립으로 정지한다 '
                             '(기본값은 속도에 맞춰 자동: 98이면 158초, 94면 302초)')
    parser.add_argument('--finish', action='store_true',
                        help='한 바퀴 뒤 체커보드와 흰 선 사이에서 스스로 멈춘다')
    # The real car entered approach at 6.134 m in finals-lap1-4.csv.
    # Leave room for speed estimation error before the finish at ~19.3 m.
    parser.add_argument('--arm-distance', type=float, default=12.0,
                        help='체커보드 접근 판정을 허용할 추정 주행 거리 m (기본 12)')
    parser.add_argument('--lap-distance', type=float, default=19.6,
                        help='한 바퀴로 보는 거리 m. 체커보드를 못 보면 '
                             '이 거리 + 2.5 m에서 중단한다 (기본 19.6)')
    parser.add_argument('--slow-corners', action='store_true',
                        help='코너에서 속도 바이트를 94.5까지 줄인다. 기본은 끔 — '
                             '차선 추종은 lookahead_max로 코너를 잡고, 줄인 바이트가 '
                             '실차 데드밴드 아래다. docs/03-lap-drive.md 참고')
    parser.add_argument('--no-hold', dest='hold', action='store_false',
                        help='코너 구간 고정 조향을 끈다. 기본은 켬')
    parser.set_defaults(hold=True)
    parser.add_argument('--blind-limit', type=int, default=45,
                        help='차선을 못 본 채 지나갈 수 있는 연속 프레임 (기본 45 = 1.5초)')
    parser.add_argument('--wheelbase', type=float, default=WHEELBASE,
                        help='앞 조향축에서 뒤축까지 m (기본 0.270)')
    parser.add_argument('--max-steer', type=float, default=0.35,
                        help='앞바퀴 최대 조향각 rad (기본 0.35 = 20.1도)')
    parser.add_argument('--lane-width', type=float, default=0.365,
                        help='차선 중심선 간격 m (기본 0.365)')
    parser.add_argument('--camera-topic', default='/camera/image_raw')
    parser.add_argument('--width', type=int, default=CAMERA['size'][0])
    parser.add_argument('--height', type=int, default=CAMERA['size'][1])
    parser.add_argument('--camera-forward', type=float, default=CAMERA['forward'],
                        help='축 중점에서 렌즈까지 전방 거리 m')
    parser.add_argument('--camera-height', type=float, default=CAMERA['above_ground'],
                        help='지면에서 렌즈까지 높이 m')
    parser.add_argument('--camera-pitch', type=float, default=CAMERA['pitch'],
                        help='렌즈 하향 각도 rad (기본 27.16도 실측. URDF 값은 0.1847)')
    parser.add_argument('--camera-fovy', type=float, default=60.0,
                        help='세로 화각 도 (기본 60)')
    parser.add_argument('--k1', type=float, default=0.0, help='방사 왜곡 계수 k1')
    parser.add_argument('--k2', type=float, default=0.0, help='방사 왜곡 계수 k2')
    parser.add_argument('--save', help='--preview에서 카메라·BEV 사진을 저장할 폴더')
    parser.add_argument('--save-every', type=float, default=0.5,
                        help='--save 사진 저장 간격 초 (기본 0.5)')
    parser.add_argument('--log', default='results/lap-drive.csv',
                        help='--drive에서 프레임별 기록을 저장할 CSV')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not SPEED_STOP <= args.speed <= SPEED_MAX:
        parser.error(f'--speed는 {SPEED_STOP}에서 {SPEED_MAX} 사이여야 합니다.')
    if args.preview:
        if args.seconds is None:
            args.seconds = 30.0
        return preview(args)
    if not args.confirmed:
        parser.error('주행로를 비우고 즉시 구동을 차단할 수단을 확인한 뒤 '
                     '--confirmed를 붙여 실행하세요.')
    if operator_tty() is None:
        parser.error('출발과 정지에 Enter를 쓰므로 대화형 터미널에서 실행하세요.')
    if args.seconds is None:
        args.seconds = time_guard(args.speed)
    return drive(args)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--motor-bridge']:
        run_bridge(int(sys.argv[2]), sys.argv[3])
    else:
        try:
            sys.exit(main())
        except KeyboardInterrupt:
            sys.exit(130)
        except (OSError, RuntimeError, ValueError) as error:
            sys.exit(f'주행 종료 · {error}')
