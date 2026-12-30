"""Clock and sensor checks for the shared mission policy. No ROS or motor I/O."""
from math import isfinite, radians
import time

import cv2
import numpy as np

from sim.rl.fusion_policy import (DEFAULT, FPS, KIND, FusionDriver, project, read_policy,
                                  steering_code)
from sim.rl.racing_vision import Arc
from sim.rl.obstacle_path import steer_around
from sim.rl.straight import StraightSpeed
from .lidar_guard import MAX_AGE_NS, MISSION_WAIT_NS, LidarStop
from .path_guard import PathGuard, SPEED, MAX_SPEED


NEUTRAL = (90, False)
PERIOD_NS = 1_000_000_000 // FPS
PAIR_NS = 220_000_000
# Limits bound unobserved travel if an expected event never arrives. A
# timeout is terminal. Never infer a successful phase transition from time.
TIMEOUT_S = dict(start=30, lap_1=105, red_light=16, wait_green=60,
                 find_block=6, cone_gates=22, rejoin=14, passing=30,
                 approach_40=23, zone=32, finish=5)


def _fresh(stamp, now, limit, sensor):
    if type(stamp) is not int or stamp <= 0 or not 0 <= now-stamp < limit:
        raise RuntimeError(f'{sensor} 입력 시각 오류 또는 만료')


class MissionAdapter:
    """One session, monotonic capture stamps in ns and 20 Hz camera callbacks.

    The caller must also enforce front clearance and an independent motor
    watchdog while waiting for callbacks. Every exception latches neutral.
    """
    @classmethod
    def from_file(cls, path=DEFAULT, *, straight_code=98, speed_bound=None):
        return cls(read_policy(path), straight_code=straight_code, speed_bound=speed_bound)

    def __init__(self, policy, *, straight_code=98, speed_bound=None):
        if (policy['kind'] != KIND or policy['fps'] != FPS or policy['width'] != 320
                or policy['speed_code'] != 98 or len(policy['weights']) != 12
                or not .20 <= policy['cruise_mps'] <= .25
                or not 20 < policy['profile']['pitch_deg'] < 33
                or not .007 < policy['fit']['gain_rad_per_code'] < .010
                or not abs(policy['fit']['intercept_rad']) < .03):
            raise ValueError('지원하지 않는 미션 정책')
        self.fit = dict(policy['fit'])
        self.guard = PathGuard(self.fit)
        self.throttle = StraightSpeed(straight_code, policy.get('straight_weights'))
        if ((straight_code > 98 and speed_bound is None) or
                (speed_bound is not None and not SPEED < speed_bound <= MAX_SPEED)):
            raise ValueError('직선 가속에 사용할 속도 상한을 확인하세요.')
        self._fast_bound = speed_bound
        self._coast_until = 0
        self.speed_code = 90
        pitch = policy['profile']['pitch_deg']
        self.driver = FusionDriver(tuple(policy['weights']), pitch, policy['cruise_mps'],
                                   lane_policy=policy.get('lane_policy'))
        # Preflight must not advance the trained driver's phase or timer.
        self._alignment = Arc(radians(pitch), robust=True)
        self.ready = self.finished = False
        self._aligned = self._missing = 0
        self._image_ns = self._scan_ns = self._mid_ns = None
        self._start_ns = self._phase_ns = self._due_ns = None
        self._points = None
        self._held = NEUTRAL
        self.avoidances = 0

    def stop(self):
        self.finished = True
        self.speed_code = 90
        self._held = NEUTRAL
        return NEUTRAL

    def _deadlines(self, now):
        if (now-self._start_ns >= 230_000_000_000 or
                now-self._phase_ns >= TIMEOUT_S[self.driver.phase]*1_000_000_000):
            raise RuntimeError(f'미션 시간 초과 · {self.driver.phase}')

    def scan(self, msg, captured_ns):
        if self.finished:
            return
        try:
            now = time.monotonic_ns()
            _fresh(captured_ns, now, MAX_AGE_NS, '라이다 stale ·')
            if self._scan_ns is not None:
                _fresh(self._scan_ns, now, MISSION_WAIT_NS, '라이다 stale ·')
                if captured_ns <= self._scan_ns:
                    raise LidarStop('라이다 timestamp · 입력 중복 또는 역행')
                if captured_ns-self._scan_ns >= MAX_AGE_NS:
                    raise LidarStop('라이다 stale · 입력 단절')
            if not 0 < msg.scan_time < MAX_AGE_NS*1e-9:
                raise LidarStop('라이다 scan_time · 회전 주기 오류')
            points = project(msg.ranges, msg.angle_min, msg.angle_increment,
                             msg.range_min, msg.range_max)
            self._points = points
            self._scan_ns = captured_ns
            # ROS LaserScan stamps the first ray, not the middle of the sweep.
            self._mid_ns = captured_ns+round(msg.scan_time*5e8)
            self._arrival_ns = now
            return self.guard.receive(msg, points, captured_ns, time.monotonic_ns())
        except Exception:
            self.stop()
            raise

    def _sensors(self, captured_ns):
        now = time.monotonic_ns()
        _fresh(captured_ns, now, 100_000_000, '카메라')
        _fresh(self._scan_ns, now, MISSION_WAIT_NS, '라이다 stale ·')
        # Never pair a delayed incoming sweep with an unrelated image.
        # A previously timely one can remain in the collision predictor
        # during a gap, but cannot provide fresh camera/laser matches.
        if (self._mid_ns-captured_ns > PAIR_NS or
                self._arrival_ns-self._mid_ns > PAIR_NS):
            raise RuntimeError('라이다와 카메라 동기 오류')

    def update(self, rgb, captured_ns):
        if self.finished:
            return NEUTRAL
        try:
            self._sensors(captured_ns)
            if self._image_ns is not None and not 0 < captured_ns-self._image_ns <= 120_000_000:
                raise RuntimeError('카메라 입력 중복 또는 단절')
            self._image_ns = captured_ns
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise RuntimeError('640×480 RGB 영상 필요')
            frame = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
            if np.ptp(frame) < 30:
                raise RuntimeError('카메라 영상 대비 부족')
            if not self.ready:
                angle = self._alignment.observe(frame, 0.)
                if angle is None or not isfinite(angle) or abs(angle) > .08:
                    raise RuntimeError('출발 직선에 정렬하고 양쪽 차선을 확인하세요.')
                self._aligned += 1
                if self._aligned >= 20:
                    if len(self._alignment.samples) < 8:
                        raise RuntimeError('출발선 양쪽 차선 확인 필요')
                    self.ready = True
                    self._start_ns = self._phase_ns = captured_ns
                self._sensors(captured_ns)
                return NEUTRAL
            self._deadlines(captured_ns)
            if self._due_ns is None:
                self._due_ns = captured_ns
            if captured_ns >= self._due_ns:
                # Maintain the 5 Hz time grid despite camera jitter. Do not
                # replay skipped ticks with the same image.
                if captured_ns-self._due_ns >= PERIOD_NS:
                    raise RuntimeError('미션 추론 주기 초과')
                self._due_ns += PERIOD_NS
                self._held = self._infer(frame, captured_ns)
                self._speed(captured_ns)
            if not self.finished:
                self.guard.verify(time.monotonic_ns(),self._held[0])
            self._sensors(captured_ns)
            return self._held
        except Exception:
            self.stop()
            raise

    def _speed(self, captured_ns):
        # Only the accepted steering and current sensor pair can start a ramp.
        # Keep the high prediction bound through motor lag and speed decay.
        paired = abs(captured_ns-self._mid_ns) <= PAIR_NS
        self.speed_code = self.throttle.update(self.driver, paired and self._held[1])
        if not self._held[1]:
            self.speed_code = 90
        if self.speed_code > 98:
            self._coast_until = captured_ns + 1_500_000_000
        self.guard.set_speed_bound(self._fast_bound if captured_ns < self._coast_until else SPEED)

    def _infer(self, frame, captured_ns):
        d = self.driver
        previous = d.phase
        paired = abs(captured_ns-self._mid_ns) <= PAIR_NS
        points = (self.guard.align(self._points, captured_ns, d.velocity)
                  if paired else self._points[:0])
        if not paired and previous in ('wait_green', 'find_block') and not d.moving:
            return NEUTRAL
        # Time alignment can change the coordinates of a reused scan. It
        # must not turn one observation into two confirmations for avoidance.
        d.sweep_stamp = self._scan_ns
        steer, moving = d.update(frame, points)
        if d.lost:
            raise RuntimeError('차선 인식 끊김')
        if d.phase != previous:
            self._phase_ns = captured_ns
            self._missing = 0
        if d.phase == 'find_block' and (not moving or d.block is None):
            raise RuntimeError('진입 차단물 확인 불가')
        if d.phase == 'cone_gates' and d.merge is None:
            # Markers naturally leave the image as the re-entry lane appears.
            if d.distance < 1.95:
                self._missing = 0 if d.cues.get('green') else self._missing+1
                if self._missing >= 3:
                    raise RuntimeError('콘 통로 인식 끊김')
        if previous == 'cone_gates' and d.phase == 'rejoin' and d.merge is None:
            raise RuntimeError('복귀 차선 확인 불가')
        if d.phase == 'finish' and d.distance >= .66:
            return self.stop()
        if not moving:
            return NEUTRAL
        requested = steering_code(steer, self.fit)
        code = (steer_around(self.guard, d, time.monotonic_ns(), captured_ns, requested)
                if paired else requested)
        if code != requested:
            self.avoidances += 1
            d.steer = self.guard.trim+(90-code)*self.guard.gain
        return code, True
