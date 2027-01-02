"""Both laps of the finals in one run, from one command.

Lap 1 starts on the operator's Enter, as the rules have it: the start is a
beep and somebody presses a key. It drives to the stop line and stops. Lap 2
then begins by itself, holding the car still until the traffic light turns
green, and ends past the checkerboard.

Why one process and not two commands run back to back:

  * The motor bridge and the motor lock are taken once. Between two separate
    commands there is a gap where the lock is free and the Arduino has no
    writer, and the car is standing on the stop line in the middle of a run.
  * The camera and lidar are subscribed once. `lap_drive --drive` waits up to
    10 seconds for the first frame on start-up, which would land in the gap
    between the laps, after lap 1 has already stopped on the line.
  * The operator presses Enter once, at the start, and then has both hands
    free. Lap 2's go signal is the light, not a key.

Lap 2 runs ONLY if lap 1 stopped at the line of its own accord. A lap 1 that
ran out of time, lost the camera, lost the lane or was stopped by Enter ends
the whole run: those are the cases where nobody knows where the car is, and
the next thing lap 2 would do is drive.

Run from the repository root, in the `mujoco` environment:

    python -m src.vehicle.finals_drive --preview
    python -m src.vehicle.finals_drive --drive --confirmed

`ros2 launch src/vehicle/finals.launch.py` does the same and brings the
sensors up with it.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.control.command import SPEED_STOP, STEER_STRAIGHT
from src.vehicle import lap2_drive, lap_drive
from src.vehicle.lap_drive import (
    CAMERA_TIMEOUT, HZ, LapRun, ignore_stop_signals, motor_bridge,
    operator_tty, pressed_enter, time_guard)
from src.vehicle.lap2_drive import Lap2Run

PERIOD = 1 / HZ
# How long the car may sit on the stop line waiting for green before the run
# is called off. The rules do not say how long the light takes; this is long
# enough that a slow marshal is not a failure and short enough that a light
# the camera cannot see does not leave the car armed on the mat all day.
SIGNAL_LIMIT = 120.0


# Flags the launch file may pass straight through, by launch argument name.
PASS_THROUGH = (('camera_topic', '--camera-topic'),
                ('lidar_topic', '--lidar-topic'),
                ('lap1_speed', '--lap1-speed'),
                ('lap2_speed', '--lap2-speed'),
                ('cone_speed', '--cone-speed'),
                ('bay_speed', '--bay-speed'),
                ('log', '--log'),
                ('save', '--save'),
                ('save_every', '--save-every'),
                ('run_id', '--run-id'))


def runner_command(values, python=None, module=__name__):
    """The argv for this module, from a launch file's resolved arguments.

    Here rather than in finals.launch.py so that it can be tested without
    ROS on the machine, and because the obvious way to write it in a launch
    file is wrong: a LaunchConfiguration that is unset substitutes to an
    empty string, and an empty string is still an argv element. argparse
    then stops on an unrecognised empty argument, after the sensors have
    already come up. Built as a plain list, nothing empty gets in.
    """
    command = [python or sys.executable, '-m', module,
               '--drive' if values.get('mode') == 'drive' else '--preview']
    if values.get('confirmed') == 'true':
        command.append('--confirmed')
    if values.get('no_signal') == 'true':
        command.append('--no-signal')
    for name, flag in PASS_THROUGH:
        if values.get(name):
            command += [flag, values[name]]
    return command


def build_parser():
    parser = argparse.ArgumentParser(
        description='본선 1랩과 2랩을 한 번에 주행한다.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--drive', action='store_true', help='모터를 연다')
    mode.add_argument('--preview', action='store_true',
                      help='모터를 열지 않고 두 랩의 판단만 지켜본다')
    parser.add_argument('--confirmed', action='store_true',
                        help='--drive에 필요하다')
    parser.add_argument('--lap1-speed', type=int, default=None,
                        help='1랩 구동 바이트 (기본은 lap_drive의 기본값)')
    parser.add_argument('--lap2-speed', type=int, default=None,
                        help='2랩 구동 바이트 (기본은 lap2_drive의 기본값)')
    parser.add_argument('--cone-speed', type=int, default=None,
                        help='라바콘 구간 구동 바이트')
    parser.add_argument('--bay-speed', type=int, default=None,
                        help='2차선 구간 차선변경 중 속도 상한 바이트')
    parser.add_argument('--camera-topic', default='/camera/image_raw')
    parser.add_argument('--lidar-topic', default='/scan')
    parser.add_argument('--no-signal', action='store_true',
                        help='2랩이 신호등을 기다리지 않고 바로 출발한다')
    parser.add_argument('--signal-limit', type=float, default=SIGNAL_LIMIT,
                        metavar='SECONDS', help='초록불을 이만큼 기다리고 포기한다')
    parser.add_argument('--save',
                        help='주행 중 카메라·BEV 사진을 저장할 폴더')
    parser.add_argument('--save-every', type=float, default=0.5,
                        help='--save 저장 간격 초 (기본 0.5)')
    parser.add_argument('--log', default=None,
                        help='CSV 경로의 앞부분. 랩 번호와 실행 시각이 붙는다')
    stamp = datetime.now()
    parser.add_argument('--run-id',
                        default=f'{stamp:%Y%m%d-%H%M%S}-{stamp.microsecond // 1000:03d}',
                        help='CSV와 사진 이름에 붙일 실행 시각')
    return parser


def lap_arguments(args):
    """One namespace per lap, each from that lap's own parser.

    Built by handing the other parser a command line rather than by copying
    its defaults here. There are about forty options between the two and a
    second copy of them would drift from the first the next time either lap
    is tuned.
    """
    shared = ['--drive' if args.drive else '--preview',
              '--camera-topic', args.camera_topic]
    if args.confirmed:
        shared.append('--confirmed')

    # Lap 1 has to stop at the line, which is the whole condition for lap 2
    # running at all: `run_loop` calls the lap well ended only when
    # `LapRun.stopped`, and that stays False for ever without a FinishLine.
    # Left off until 2026-12-31, which made the one-command run impossible -
    # lap 1 drove past the line and round again until its time guard, and lap
    # 2 was then refused because nobody knew where the car was.
    first = list(shared) + ['--finish']
    if args.lap1_speed is not None:
        first += ['--speed', str(args.lap1_speed)]
    if args.log:
        first += ['--log', f'{args.log}-lap1-{args.run_id}.csv']

    second = list(shared) + ['--lidar-topic', args.lidar_topic]
    if args.lap2_speed is not None:
        second += ['--speed', str(args.lap2_speed)]
    if args.cone_speed is not None:
        second += ['--cone-speed', str(args.cone_speed)]
    if args.bay_speed is not None:
        second += ['--bay-speed', str(args.bay_speed)]
    if args.no_signal:
        second.append('--no-signal')
    if args.log:
        second += ['--log', f'{args.log}-lap2-{args.run_id}.csv']

    one = lap_drive.build_parser().parse_args(first)
    two = lap2_drive.build_parser().parse_args(second)
    # Lap 1's --seconds is left None by its parser and filled from the speed,
    # because the guard is a distance the car cannot have exceeded. Lap 2's
    # parser has a plain default and is already a number here.
    if one.seconds is None:
        one.seconds = time_guard(one.speed)
    return one, two


class FrameSaver:
    """Writes the camera frame and the BEV a lap actually steered by.

    The log says the lane went to one line and the error grew. It cannot say
    WHY the other line was missing - off the grid, thrown out by a gate, or
    thrown out as a duplicate of the line that stayed - and those want
    different fixes. Only the picture the finder had settles it. Measured on
    2026-12-31, 46 frames that reported one line all had the other line's
    paint in view and 44 of them had a start proposed for it, which the log
    alone would never have shown.

    PNG at compression 1 rather than the default 3. The pictures are read
    back through `paint_masks`, so they have to be the bytes the finder saw
    and JPEG is out. Timed on the laptop over the 2026-12-31 frames, a pair
    costs 18.7 ms at compression 1 against 29.5 ms at 3 (16.3 and 2.4 ms for
    the camera and the BEV; the BEV is 7 KB and does not care), and a tick is
    33 ms. The Jetson is slower and has not been timed, so assume the saving
    tick sometimes runs late rather than that it always fits.

    Running late is affordable, which is why this writes in the loop instead
    of on a thread: the controller steps on a fixed 1/HZ whatever the clock
    did, so a late tick means the car travelled further than that step
    assumed. At byte 98, 0.2563 m/s, 19 ms is 5 mm, once every half second.
    The error being chased here is 0.195 m.

    Off unless --save is given. A lap at byte 98 is about 75 seconds, so the
    default half second leaves roughly 150 pairs, 10 to 20 of them in any one
    corner.
    """

    PNG = (cv2.IMWRITE_PNG_COMPRESSION, 1)

    def __init__(self, folder, every, run_id):
        self.folder, self.every = Path(folder), every
        self.run_id = run_id
        self.due, self.saved = 0.0, 0

    def __call__(self, tag, frame, run, now):
        if frame is None or run.last_lane is None or now < self.due:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = f'{tag}-{self.saved:03d}'
        cv2.imwrite(str(self.folder / f'{stem}-camera-{self.run_id}.png'),
                    frame, self.PNG)
        cv2.imwrite(str(self.folder / f'{stem}-bev-{self.run_id}.png'),
                    lap_drive.draw_lane(run.finder.bev, run.last_lane),
                    self.PNG)
        self.saved += 1
        self.due = now + self.every


def lap1_outcome(run):
    reason = run.stop_reason
    return (reason, run.stopped) if reason is not None else None


def run_loop(*, node, rclpy, send, run, step, finished, blind_limit,
             blind_now, limit, scan_timeout, latest, label, save=None,
             tag=None):
    """One lap. Returns (why it ended, seconds, whether it ended well).

    `finished` returns (reason, success) for a terminal state, or None.
    Both laps share the clock, operator input, sensor watchdogs and reporting.
    """
    started = report_at = time.monotonic()
    print(f'{label} 출발', flush=True)
    while True:
        tick = time.monotonic()
        elapsed = tick - started
        if elapsed >= limit:
            return f'{label} 제한 시간 {limit:.0f}초', elapsed, False
        rclpy.spin_once(node, timeout_sec=0.0)
        if pressed_enter():
            return f'{label} 운전자 Enter', elapsed, False
        age = tick - latest['frame_at']
        if age > CAMERA_TIMEOUT:
            return f'{label} 카메라 끊김 {age * 1000:.0f} ms', elapsed, False
        if scan_timeout is not None:
            scan_age = tick - latest['scan_at']
            if scan_age > scan_timeout:
                return (f'{label} 라이다 끊김 {scan_age * 1000:.0f} ms',
                        elapsed, False)
        if blind_now(run) and run.blind >= blind_limit:
            return f'{label} 차선 미검출 {run.blind}프레임', elapsed, False
        send(step(elapsed))
        if save is not None:
            save(tag, latest['frame'], run, tick)
        done = finished(run)
        if done is not None:
            reason, success = done
            return f'{label} {reason}', elapsed, success
        if tick >= report_at:
            row = run.rows[-1] if run.rows else None
            if row is not None:
                print(f'  {elapsed:6.2f}s  상태 {row["state"]:<9} '
                      f'조향 {row["steer"]:3d}  속도 {row["speed"]:3d}  '
                      f'오차 {row["error"]:+.3f} m', flush=True)
            report_at = tick + 0.5
        time.sleep(max(0.0, tick + PERIOD - time.monotonic()))


def drive(args):
    """Subscribe once, take the motor once, run both laps."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    from src.checks.runtime import motor_lock

    one, two = lap_arguments(args)
    finder1, _, driver1, finish1 = lap_drive.build_controller(one)
    lap1 = LapRun(finder1, driver1, speed=one.speed, wheelbase=one.wheelbase,
                  finish=finish1)
    finder2, _, driver2, cones, change, checker, signal = \
        lap2_drive.build_controller(two)
    lap2 = Lap2Run(finder2, driver2, cones, change, speed=two.speed,
                   wheelbase=two.wheelbase, checker=checker,
                   run_on=two.run_on, signal=signal)
    # Lap 2 waits on the line for the light, and that wait is not the lap's
    # own time limit. Give the loop both and let the light arrive.
    two_limit = two.seconds + (0.0 if args.no_signal else args.signal_limit)

    saver = FrameSaver(args.save, args.save_every, args.run_id) if args.save else None
    latest = {'frame': None, 'scan': None, 'frame_at': 0.0, 'scan_at': 0.0,
              'bad': 0}
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_navi_finals')
    results = []
    try:
        lap2_drive.subscribe(node, two, latest)
        lap2_drive.wait_for_sensors(node, two, latest)
        with motor_lock() if args.drive else _no_lock():
            with motor_bridge(node) if args.drive else _no_bridge() as send:
                print('\n바퀴 앞을 비우고 출발선에 세운 뒤 Enter를 누르면 '
                      '1랩이 출발합니다. 2랩은 신호등 초록에 스스로 이어집니다. '
                      '멈추려면 Enter 또는 Ctrl+C.', flush=True)
                while not pressed_enter():
                    rclpy.spin_once(node, timeout_sec=0.05)
                    send((STEER_STRAIGHT, SPEED_STOP))

                results.append(run_loop(
                    node=node, rclpy=rclpy, send=send, run=lap1, latest=latest,
                    step=lambda t: lap1.step(latest['frame'], t, frame_id=latest['frame_at']),
                    finished=lap1_outcome,
                    blind_limit=one.blind_limit, blind_now=lambda r: True,
                    limit=one.seconds, scan_timeout=None, label='1랩',
                    save=saver, tag='lap1'))

                if not results[-1][2]:
                    print('\n1랩이 도착지에서 스스로 멈추지 않았습니다. '
                          '2랩을 잇지 않습니다.', flush=True)
                else:
                    print('\n1랩 완료. 신호등 초록을 기다립니다.', flush=True)
                    results.append(run_loop(
                        node=node, rclpy=rclpy, send=send, run=lap2,
                        latest=latest,
                        step=lambda t: lap2.step(latest['frame'],
                                                 latest['scan'], t),
                        finished=lambda r: (('체커보드 통과', True)
                                            if r.finished else None),
                        blind_limit=two.blind_limit,
                        # Inside the corridor there is no paint to find and
                        # the lane is invalid by design, which is the whole
                        # reason the lidar has the car there.
                        blind_now=lambda r: r.cones.state in ('off', 'done'),
                        limit=two_limit, scan_timeout=two.scan_timeout,
                        label='2랩', save=saver, tag='lap2'))
                # The wheels are wherever the lap that actually ran left
                # them, so the ramp back to centre has to come from that
                # lap's limiter. lap1's has not moved since lap 1 ended.
                last = lap2 if len(results) > 1 else lap1
                for pair in last.limiter.neutral_steps():
                    send(pair)
                    time.sleep(PERIOD)
    except KeyboardInterrupt:
        results.append(('Ctrl+C', 0.0, False))
    finally:
        ignore_stop_signals()
        node.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()

    print()
    for why, elapsed, well in results:
        print(f'{"완주" if well else "중단"}  {elapsed:6.2f}초  {why}')
    if finish1 is not None:
        print(f'1랩 도착지 : {finish1.report()}')
    print(f'2랩        : {lap2.report()}')
    if saver is not None:
        print(f'사진       : {saver.saved}쌍 · {saver.folder.resolve()}')
    if one.log and lap1.rows:
        print(f'1랩 로그   : {lap1.write_log(one.log)}')
    if two.log and lap2.rows:
        lap2_drive.write_log(lap2, two.log)
    return 0 if results and all(r[2] for r in results) else 1


class _no_lock:
    """--preview takes no motor lock and opens no bridge."""

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class _no_bridge(_no_lock):
    def __enter__(self):
        return lambda pair: None


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.drive:
        if not args.confirmed:
            parser.error('주행로를 비우고 즉시 구동을 차단할 수단을 확인한 뒤 '
                         '--confirmed를 붙여 실행하세요.')
        if operator_tty() is None:
            parser.error('출발과 정지에 Enter를 쓰므로 대화형 터미널에서 '
                         '실행하세요.')
    return drive(args)


if __name__ == '__main__':
    sys.exit(main())
