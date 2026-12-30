"""Continuous 30 Hz serial worker with a latched camera watchdog."""
import csv
from math import isfinite
from pathlib import Path
from queue import Empty, Queue
from threading import Event, RLock, Thread
import time

from .lidar_guard import MAX_AGE_NS as SCAN_AGE_NS, MISSION_WAIT_NS


NEUTRAL = (90, 90)
PERIOD = 1 / 30
MAX_AGE_NS = 120_000_000
STARTUP_NS = 1_000_000_000
# From either steering limit two ramp packets precede 15 centred packets.
STOP_PACKETS = 17


def validate_speed(straight_code, verified_speed_bound):
    """Validate a hardware session before opening a port or forwarding CLI values."""
    if type(straight_code) is not int or not 98 <= straight_code <= 110:
        raise ValueError('--straight-code는 98~110 정수여야 합니다.')
    if verified_speed_bound is None:
        if straight_code > 98:
            raise ValueError('98 초과 시 코드 110의 실측 상한 --verified-speed-bound가 필요합니다.')
    elif (type(verified_speed_bound) is not float or not isfinite(verified_speed_bound)
          or not .28 < verified_speed_bound <= .85):
        raise ValueError('--verified-speed-bound는 0.28 초과 0.85 이하의 실측값(m/s)이어야 합니다.')


class GuardedMotor:
    """One session. Only the worker owns the port, including during shutdown."""

    def __init__(self, root, *, live=False, straight_code=98, verified_speed_bound=None):
        if type(live) is not bool:
            raise ValueError('live must be a boolean')
        validate_speed(straight_code, verified_speed_bound)
        self._speed_limit = straight_code
        self._live = live
        self._path = Path(root) / 'motor.csv'
        self._ready = Event()
        self._stopped = Event()
        self._lock = RLock()
        self._error = None
        self._target = None
        self._scan_ns = None
        self._last_tick = None
        self._steer = 90
        self._seq = 0
        self._records = Queue(maxsize=90)
        self._done = Event()
        self._worker = Thread(target=self._run, name='motor', daemon=False)

    def __enter__(self):
        self._worker.start()
        try:
            self._ready.wait()
            self.check()
            return self
        except BaseException:
            self.stop()
            self._worker.join()
            raise

    def __exit__(self, kind, *_):
        self.stop()
        self._worker.join()
        if kind is None and self._error is not None:
            raise RuntimeError(self._error)

    def stop(self):
        with self._lock:
            self._stopped.set()

    def _fail(self, reason):
        with self._lock:
            if self._error is None:
                message = str(reason) or type(reason).__name__
                self._error = f'모터 정지 요청 · {message}'
            self.stop()
            return RuntimeError(self._error)

    def _watchdog(self, now):
        if self._error is not None:
            raise RuntimeError(self._error)
        if self._stopped.is_set():
            raise RuntimeError('이미 정지한 주행 세션입니다.')
        if self._last_tick is not None and now - self._last_tick > MAX_AGE_NS:
            raise self._fail('모터 송신 주기 초과')
        if self._target is not None and now - self._target[1] > MAX_AGE_NS:
            raise self._fail('카메라 입력 만료')
        if self._scan_ns is not None and now - self._scan_ns >= MISSION_WAIT_NS:
            raise self._fail('라이다 stale · 입력 만료')

    def scan(self, captured_ns):
        """Validate receipt at the same instant as the previous mission deadline."""
        with self._lock:
            now = self.check()
            if (type(captured_ns) is not int or not 0 <= now-captured_ns < SCAN_AGE_NS
                    or (self._scan_ns is not None
                        and not 0 < captured_ns-self._scan_ns < SCAN_AGE_NS)):
                raise self._fail('라이다 timestamp · 입력 시각 오류 또는 만료')
            self._scan_ns = captured_ns

    def check(self):
        with self._lock:
            now = time.monotonic_ns()
            self._watchdog(now)
            if not self._ready.is_set():
                raise RuntimeError('모터 시작 전입니다.')
            return now

    def update(self, steer_code, captured_ns, *, moving=True, speed_code=98):
        """A neutral signal hold still requires fresh images. stop() remains terminal."""
        with self._lock:
            # A new frame must never hide an already-expired previous request.
            self.check()
            if type(steer_code) is not int or not 50 <= steer_code <= 130:
                raise self._fail('조향 명령은 50~130 정수여야 합니다.')
            if type(moving) is not bool:
                raise self._fail('전진 또는 중립 상태 오류')
            if moving and (type(speed_code) is not int or not 98 <= speed_code <= self._speed_limit):
                raise self._fail('전진 명령이 현재 세션의 속도 범위를 벗어났습니다.')
            if (type(captured_ns) is not int or not 0 <= time.monotonic_ns() - captured_ns <= MAX_AGE_NS
                    or (self._target is not None and captured_ns <= self._target[1])):
                raise self._fail('카메라 입력 시각 오류 또는 만료')
            self._target = steer_code if moving else 90, captured_ns, speed_code if moving else 90

    def _packet(self, motor, port, target, stamp):
        steer = self._steer + max(-15, min(15, target[0] - self._steer))
        before = time.monotonic_ns()
        if stamp is not None:
            self._watchdog(before)
        if motor is not None:
            try:
                motor.write_motor_command(port, (steer, target[1]))
            except BaseException:
                # A partial write leaves the last applied angle uncertain.
                # Ramp back from the more extreme of the two possibilities.
                if abs(steer - 90) > abs(self._steer - 90):
                    self._steer = steer
                raise
        after = time.monotonic_ns()
        self._steer = steer
        self._records.put_nowait((self._seq, self._live, stamp, before, after, after - before,
                                  steer, target[1]))
        self._seq += 1
        if port is not None:
            port.read(1024)  # Nonblocking drain of firmware debug replies.

    def _loop(self, motor=None, port=None):
        try:
            if motor is not None:
                motor.wait_for_arduino(port)
            start = next_tick = time.monotonic_ns()
            while not self._stopped.is_set():
                with self._lock:
                    if self._stopped.is_set():
                        break
                    now = time.monotonic_ns()
                    self._watchdog(now)
                    if now >= next_tick:
                        self._last_tick = now
                        if self._target is None:
                            self._packet(motor, port, NEUTRAL, None)
                        else:
                            steer, stamp, speed = self._target
                            self._packet(motor, port, (steer, speed), stamp)
                        next_tick = now + round(PERIOD * 1e9)
                        if now - start >= STARTUP_NS:
                            self._ready.set()
                    # Wake for expiry even when it falls between two serial ticks.
                    wake = next_tick
                    if self._target is not None:
                        wake = min(wake, self._target[1] + MAX_AGE_NS + 1)
                    if self._scan_ns is not None:
                        wake = min(wake, self._scan_ns + MISSION_WAIT_NS)
                self._stopped.wait(max(0., (wake - time.monotonic_ns()) / 1e9))
        except BaseException as error:
            self._fail(error)
        finally:
            self.stop()
            for _ in range(STOP_PACKETS):
                start = time.monotonic()
                try:
                    self._packet(motor, port, NEUTRAL, None)
                except BaseException as error:
                    self._fail(error)  # Continue attempting neutral after a failed write.
                time.sleep(max(0., PERIOD - (time.monotonic() - start)))

    def _record(self, writer):
        # Disk stalls must not suspend the motor watchdog. A full queue stops the run.
        try:
            while not self._done.is_set() or not self._records.empty():
                try:
                    writer.writerow(self._records.get(timeout=.05))
                except Empty:
                    pass
        except BaseException as error:
            self._fail(error)

    def _run(self):
        try:
            with self._path.open('x', newline='', encoding='utf-8', buffering=1) as stream:
                writer = csv.writer(stream)
                writer.writerow(('seq', 'live', 'captured_ns', 'before_ns', 'after_ns',
                                 'duration_ns', 'steer', 'speed'))
                logger = Thread(target=self._record, args=(writer,), name='motor-log')
                logger.start()
                try:
                    if self._live:
                        from hanyang_finals import motor
                        from src.checks.runtime import motor_lock
                        if tuple(motor.NEUTRAL) != NEUTRAL:
                            raise RuntimeError('중립 명령 규격 불일치')
                        with motor_lock(), motor.open_arduino(motor.ARDUINO_PORT) as port:
                            self._loop(motor, port)
                    else:
                        self._loop()
                finally:
                    self._done.set()
                    logger.join()
        except BaseException as error:
            self._fail(error)
        finally:
            self._ready.set()
