"""One manually armed measurement. No hardware is opened without --live."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import select
import signal
import sys
import time

from .common import make_run, write_csv, json_file

NEUTRAL = (90, 90)
PERIOD = 1/30
OVERLAYS = ('~/ros2_ws/install', '~/hanyang_finals/install')


def valid(command):
    steer, speed = command
    return (speed == 90 and 75 <= steer <= 105) or (steer == 90 and 91 <= speed <= 98)


class Log:
    def __init__(self, send, arc=None):
        self.arc = arc
        self.send = send
        self.rows = []

    def write(self, command):
        arc_ok = command == self.arc and 85 <= command[0] <= 95 and 91 <= command[1] <= 98
        if not (valid(command) or arc_ok) or abs(command[0] - (self.rows[-1]['steer'] if self.rows else 90)) > 15:
            raise ValueError('측정 범위 밖 명령')
        before = time.monotonic_ns()
        self.send(command)
        after = time.monotonic_ns()
        self.rows.append(dict(event='write', seq=len(self.rows), before_ns=before, after_ns=after,
                              steer=command[0], speed=command[1]))
        return before, after


def hold(write, command, duration, allowed=lambda: True):
    finish = time.monotonic() + duration
    last = None
    while time.monotonic() < finish and allowed():
        now = time.monotonic()
        if command != NEUTRAL and last is not None and now-last > .12:
            raise RuntimeError('송신 주기 초과')
        write(command)
        last = now
        time.sleep(max(0., now + PERIOD - time.monotonic()))


@contextmanager
def serial_session(root, arc=None):
    """Use the team's motor lock. Persist measurements only after neutralisation."""
    from src.checks.runtime import motor_lock
    from hanyang_finals import motor
    if tuple(motor.NEUTRAL) != NEUTRAL:
        raise ValueError('중립 명령 규격 불일치')

    def interrupt(*_):
        raise KeyboardInterrupt

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    with motor_lock(), motor.open_arduino(motor.ARDUINO_PORT) as port:
        def send(cmd):
            motor.write_motor_command(port, cmd)

        log = Log(send, arc)
        old = {sig: signal.signal(sig, interrupt) for sig in signals}
        try:
            motor.wait_for_arduino(port)
            hold(log.write, NEUTRAL, 1.)
            yield log
        finally:
            for sig in signals:
                signal.signal(sig, signal.SIG_IGN)
            try:
                hold(log.write, NEUTRAL, .5)
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
                write_csv(root/'motor.csv', log.rows)


@contextmanager
def keys():
    import termios
    import tty
    fd = sys.stdin.fileno()
    state = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)

        def poll():
            if not select.select([fd], [], [], 0)[0]:
                return None
            return os.read(fd, 128) or b'EOF'

        yield poll
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, state)


class Deadman:
    """Require fresh auto-repeat before starting. Never re-arm a stopped pulse."""
    def __init__(self):
        self.last = None
        self.active = self.stopped = False

    def update(self, text, now):
        fresh = self.last is not None and 0 <= now - self.last < .16
        if (self.active and not fresh) or (text is not None and text not in (b'w', b'ww')):
            self.stopped = True
        if not self.stopped and text in (b'w', b'ww'):
            self.active = fresh
            self.last = now
        return self.active and not self.stopped


LEAD_S = 1.5


def moving_target(target, arc, elapsed):
    return arc if arc and elapsed >= LEAD_S else target


def drive(log, target, duration, poll):
    if target[1] == 90:
        print('조향 측정 중 · 아무 키나 누르면 종료', flush=True)
        hold(log.write, target, duration, lambda: poll() is None)
    else:
        print('8초 이내에 영문 소문자 w를 누르고 유지 · 놓거나 다른 키 입력 시 종료', flush=True)
        gate = Deadman()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not gate.stopped:
            if gate.update(poll(), time.monotonic()):
                start = time.monotonic()
                def step(cmd):
                    log.write(moving_target(cmd, log.arc, time.monotonic()-start))
                hold(step, target, duration, lambda: gate.update(poll(), time.monotonic()))
                break
            hold(log.write, NEUTRAL, PERIOD*.95)
    if not any((r['steer'], r['speed']) == target for r in log.rows):
        raise RuntimeError('동작 명령이 전송되지 않았습니다. 재입력이나 중단 여부를 확인하세요.')


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--steer', type=int)
    group.add_argument('--speed', type=int)
    p.add_argument('--seconds', type=float, default=2.)
    p.add_argument('--arc-steer', type=int, help='명시적 저속 곡선 시험 · 직진 1.5초 후 85~95 조향')
    p.add_argument('--out', type=Path)
    p.add_argument('--live', action='store_true')
    p.add_argument('--confirmed', action='store_true')
    args = p.parse_args()
    target = (args.steer, 90) if args.steer is not None else (90, args.speed)
    if target == NEUTRAL or not valid(target) or not .2 <= args.seconds <= 6:
        p.error('조향 75~105 (90 제외) 또는 속도 91~98, 0.2~6초만 허용')
    arc = None
    if args.arc_steer is not None:
        if (args.speed is None or not 85 <= args.arc_steer <= 95 or args.arc_steer == 90
                or not 2.5 <= args.seconds <= 3.5):
            p.error('곡선은 --speed 지정, 조향 85~95(90 제외), 총 2.5~3.5초만 허용')
        arc = (args.arc_steer, args.speed)
        print(f'곡선 시험 · w를 유지하면 직진 {LEAD_S}초 후 {arc}로 자동 변경')
    if not args.live:
        print(f'계획 확인만 · {NEUTRAL} → {target} 최대 {args.seconds}s → {NEUTRAL} · 장치 접근 없음')
        return
    if not args.confirmed or not sys.stdin.isatty() or not sys.platform.startswith('linux'):
        p.error('현장 확인 후 Jetson 대화형 터미널에서만 --live --confirmed 사용')
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.measure.motor', overlays=OVERLAYS)
    phrase = f'STEER {args.steer}' if args.steer is not None else f'SPEED {args.speed}'
    condition = '차체 고정·구동륜 분리' if args.steer is not None else '통제된 직선·정지 여유 확보'
    if arc:
        phrase = f'ARC {args.speed} {args.arc_steer}'
        condition = '직진 후 자동 조향·통제된 시험 공간·전방과 회전측 정지 여유 확보'
    if input(f'실제 작동 · {condition}·감시자·구동 차단 수단 확인 후 {phrase} 입력 > ') != phrase:
        p.error('취소')
    root = make_run(args.out, 'motor')
    json_file(root/'request.json', dict(target=target, arc=arc, max_seconds=args.seconds))
    with serial_session(root, arc=arc) as log, keys() as poll:
        try:
            drive(log, target, args.seconds, poll)
        finally:
            log.write(NEUTRAL)
    print('중립 송신 종료 · 현장에서 실제 정지를 확인하세요.')


if __name__ == '__main__':
    main()
