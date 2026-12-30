"""Clock and sensor checks for the shared mission policy. No ROS or motor I/O."""
from math import isfinite, radians
import time

import cv2
import numpy as np

from sim.rl.fusion_policy import (DEFAULT, FPS, KIND, FusionDriver, project, read_policy,
                                  steering_code)
from sim.rl.racing_vision import Arc
from .path_guard import PathGuard


NEUTRAL = (90, False)
PERIOD_NS = 1_000_000_000 // FPS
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
    def from_file(cls, path=DEFAULT):
        return cls(read_policy(path))

    def __init__(self, policy):
        if (policy['kind'] != KIND or policy['fps'] != FPS or policy['width'] != 320
                or policy['speed_code'] != 98 or len(policy['weights']) != 12
                or not .20 <= policy['cruise_mps'] <= .25
                or not 20 < policy['profile']['pitch_deg'] < 33
                or not .007 < policy['fit']['gain_rad_per_code'] < .010
                or not abs(policy['fit']['intercept_rad']) < .03):
            raise ValueError('지원하지 않는 미션 정책')
        self.fit = dict(policy['fit'])
        self.guard = PathGuard(self.fit)
        pitch = policy['profile']['pitch_deg']
        self.driver = FusionDriver(tuple(policy['weights']), pitch, policy['cruise_mps'])
        # Preflight must not advance the trained driver's phase or timer.
        self._alignment = Arc(radians(pitch), robust=True)
        self.ready = self.finished = False
        self._aligned = self._missing = 0
        self._image_ns = self._scan_ns = self._mid_ns = None
        self._start_ns = self._phase_ns = self._due_ns = None
        self._points = None
        self._held = NEUTRAL

    def stop(self):
        self.finished = True
        self._held = NEUTRAL
        return NEUTRAL

    def scan(self, msg, captured_ns):
        if self.finished:
            return
        try:
            _fresh(captured_ns, time.monotonic_ns(), 320_000_000, '라이다')
            if self._scan_ns is not None and not 0 < captured_ns-self._scan_ns < 320_000_000:
                raise RuntimeError('라이다 입력 중복 또는 단절')
            if not 0 < msg.scan_time < .32:
                raise RuntimeError('라이다 회전 주기 오류')
            points = project(msg.ranges, msg.angle_min, msg.angle_increment,
                             msg.range_min, msg.range_max)
            if not len(points):
                raise RuntimeError('라이다 유효점 없음')
            self._points = points
            self._scan_ns = captured_ns
            # ROS LaserScan stamps the first ray, not the middle of the sweep.
            self._mid_ns = captured_ns+round(msg.scan_time*5e8)
            return self.guard.receive(msg, points, captured_ns, time.monotonic_ns())
        except Exception:
            self.stop()
            raise

    def _sensors(self, captured_ns):
        now = time.monotonic_ns()
        _fresh(captured_ns, now, 100_000_000, '카메라')
        _fresh(self._scan_ns, now, 320_000_000, '라이다')
        if abs(captured_ns-self._mid_ns) > 220_000_000:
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
            if (captured_ns-self._start_ns >= 230_000_000_000 or
                    captured_ns-self._phase_ns >= TIMEOUT_S[self.driver.phase]*1_000_000_000):
                raise RuntimeError(f'미션 시간 초과 · {self.driver.phase}')
            if self._due_ns is None:
                self._due_ns = captured_ns
            if captured_ns >= self._due_ns:
                # Maintain the 5 Hz time grid despite camera jitter. Do not
                # replay skipped ticks with the same image.
                if captured_ns-self._due_ns >= PERIOD_NS:
                    raise RuntimeError('미션 추론 주기 초과')
                self._due_ns += PERIOD_NS
                self._held = self._infer(frame, captured_ns)
            if not self.finished:
                self.guard.verify(time.monotonic_ns(),self._held[0])
            self._sensors(captured_ns)
            return self._held
        except Exception:
            self.stop()
            raise

    def _infer(self, frame, captured_ns):
        d = self.driver
        previous = d.phase
        steer, moving = d.update(frame, self.guard.align(self._points,captured_ns,d.velocity))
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
        return (steering_code(steer, self.fit), True) if moving else NEUTRAL
