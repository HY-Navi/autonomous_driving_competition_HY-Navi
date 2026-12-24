"""One short wheel command using the competition Arduino serial helpers."""

import argparse
import signal
import sys
import time

from .runtime import motor_lock


def main(argv=None):
    parser = argparse.ArgumentParser(description='고정된 차량에서 바퀴 동작을 한 번 확인합니다.',
                                     allow_abbrev=False)
    parser.add_argument('direction', choices=('left', 'right', 'forward'))
    parser.add_argument('--confirmed', action='store_true',
                        help='차체 고정, 구동륜 분리, 즉시 구동 차단 수단 확인')
    options = parser.parse_args(argv)
    if not options.confirmed or not sys.stdin.isatty():
        parser.error('차체 고정 및 구동 차단 수단을 확인한 뒤 대화형 SSH에서 --confirmed를 붙여 실행하세요.')

    with motor_lock():
        return check_wheel(options.direction)


def check_wheel(direction):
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
        deadline = time.monotonic() + seconds
        while (finish or not stopping) and time.monotonic() < deadline:
            write_motor_command(arduino, command)
            arduino.read(1024)
            time.sleep(max(0.0, min(MOTOR_PERIOD_S, deadline - time.monotonic())))

    command = {'left': (80, 90), 'right': (100, 90), 'forward': (90, 98)}[direction]
    duration = 2.0
    try:
        with open_arduino(ARDUINO_PORT) as arduino:
            try:
                wait_for_arduino(arduino)
                send_for(arduino, NEUTRAL, 1.0)
                if not stopping:
                    print(f'바퀴 확인 · 조향 {command[0]}, 속도 {command[1]}, {duration:.2f}초', flush=True)
                    send_for(arduino, command, duration)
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
