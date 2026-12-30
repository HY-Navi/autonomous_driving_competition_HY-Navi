"""One short wheel command using the competition Arduino serial helpers."""

import argparse
import signal
import sys
import time

from ..control.command import (
    SPEED_MAX, SPEED_STOP, STEER_LEFT, STEER_RIGHT, STEER_STRAIGHT,
)
from .runtime import motor_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description='고정된 차량에서 바퀴 동작을 한 번 확인합니다.',
                                     allow_abbrev=False)
    parser.add_argument('direction', choices=('left', 'right', 'forward'))
    parser.add_argument('--confirmed', action='store_true',
                        help='차체 고정, 구동륜 분리, 즉시 구동 차단 수단 확인')
    parser.add_argument('--steer', type=int,
                        help=f'조향 바이트를 직접 지정한다 {STEER_LEFT}~{STEER_RIGHT}, '
                             f'{STEER_STRAIGHT} 직선. direction의 기본 ±10을 대신한다')
    parser.add_argument('--seconds', type=float, default=2.0,
                        help='그 각도를 유지하는 시간 초 (기본 2.0, 최대 60). '
                             '주황 점선 5.00 m를 끝까지 가려면 느린 바이트에서 '
                             '25초가 넘게 걸리므로 10초로는 모자랐다. Ctrl-C로 '
                             '언제든 중립으로 돌아간다')
    parser.add_argument('--speed', type=int, default=98,
                        help=f'forward가 보낼 구동 바이트 {SPEED_STOP} 정지 ~ '
                             f'{SPEED_MAX} 최대 (기본 98). 데드밴드를 재려고 있다 — '
                             '94는 20초 동안 0 mm였고 98은 굴렀다. 그 사이를 좁히려면 '
                             '바퀴를 바닥에 두고 재야 한다. 띄우면 부하가 없어 더 낮은 '
                             '바이트에서도 돈다. 점선 끝에서 Ctrl-C로 끊으면 '
                             '걸린 시간이 찍힌다')
    options = parser.parse_args(argv)
    if not options.confirmed or not sys.stdin.isatty():
        parser.error('차체 고정 및 구동 차단 수단을 확인한 뒤 대화형 SSH에서 --confirmed를 붙여 실행하세요.')
    if options.steer is not None and not STEER_LEFT <= options.steer <= STEER_RIGHT:
        parser.error(f'--steer는 {STEER_LEFT}에서 {STEER_RIGHT} 사이여야 합니다.')
    if not 0.1 <= options.seconds <= 60.0:
        parser.error('--seconds는 0.1에서 60 사이여야 합니다.')
    if not SPEED_STOP <= options.speed <= SPEED_MAX:
        parser.error(f'--speed는 {SPEED_STOP}에서 {SPEED_MAX} 사이여야 합니다.')

    with motor_lock():
        return check_wheel(options.direction, steer=options.steer,
                           duration=options.seconds, speed=options.speed)


def check_wheel(direction, *, steer=None, duration=2.0, speed=98):
    from hanyang_finals.motor import (
        ARDUINO_PORT, MOTOR_PERIOD_S, NEUTRAL, open_arduino, wait_for_arduino,
        write_motor_command,
    )

    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for event in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, request_stop)

    def send_for(arduino, command, seconds, *, finish=False):
        """Hold one command. Returns how long it actually held and how many writes.

        Ctrl-C ends the loop early, which is what makes this a measurement: stop
        it as the car reaches the far end of the 5.00 m of yellow dashes and the
        elapsed time is that speed byte's run over a known distance.
        """
        started = time.monotonic()
        deadline = started + seconds
        frames = 0
        while (finish or not stopping) and time.monotonic() < deadline:
            write_motor_command(arduino, command)
            arduino.read(1024)
            frames += 1
            time.sleep(max(0.0, min(MOTOR_PERIOD_S, deadline - time.monotonic())))
        return time.monotonic() - started, frames

    command = {'left': (80, SPEED_STOP), 'right': (100, SPEED_STOP),
               'forward': (STEER_STRAIGHT, speed)}[direction]
    if steer is not None:
        # An explicit angle is for reading the wheels, so never roll at the same
        # time: hold the rear wheels at neutral whatever the direction asked for.
        command = (steer, SPEED_STOP)
    try:
        with open_arduino(ARDUINO_PORT) as arduino:
            try:
                wait_for_arduino(arduino)
                send_for(arduino, NEUTRAL, 1.0)
                if not stopping:
                    # Byte 45 is full left and 135 full right, so a byte below
                    # STEER_STRAIGHT turns left by that many units. One unit is
                    # one degree if src/control/command.py is right, which is
                    # exactly what this check is here to find out.
                    turn = STEER_STRAIGHT - command[0]
                    aim = '직진' if not turn else f'{"좌" if turn > 0 else "우"} {abs(turn)}도 목표'
                    print(f'바퀴 확인 · 조향 {command[0]} ({aim}), '
                          f'속도 {command[1]}, {duration:.2f}초'
                          + (' · 점선 끝에서 Ctrl-C' if command[1] != SPEED_STOP
                             else ''), flush=True)
                    held, frames = send_for(arduino, command, duration)
                    if command[1] != SPEED_STOP:
                        # Same line src/vehicle/wasd_receiver.py writes, so the
                        # two ways of measuring are read the same way.
                        print(f'구동 {command[1]} · {held:.2f}초 · {frames}프레임',
                              flush=True)
            finally:
                send_for(arduino, NEUTRAL, 0.5, finish=True)
    except OSError as exc:
        print(f'Arduino 오류 · {exc} · 차량이 멈췄는지 현장에서 확인하세요.', file=sys.stderr)
        return 1
    print('중립 명령 전송 완료 · 실제 움직임과 정지는 현장에서 확인하세요.')
    return 130 if stopping else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
