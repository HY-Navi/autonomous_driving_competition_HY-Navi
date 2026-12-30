"""Pure, single-scan front clearance. No ROS, commands or temporal hold."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, tau

MAX_AGE_NS = 320_000_000
# A 7.5 Hz sweep is already ~133 ms old on delivery. One dropped
# callback costs another two periods before the next complete turn.
# Only waiting for a successor uses this limit, never accepting a late scan.
MISSION_WAIT_NS = 450_000_000
MIN_FRONT_M = .70


class LidarStop(RuntimeError):
    """Classified stop for operator logs and offline diagnostics."""


@dataclass(frozen=True)
class FrontScan:
    reason: str
    nearest: float | None
    centre: int
    centre_total: int
    front: int
    front_total: int
    missing: int
    invalid: int
    gap_deg: float
    prior_count_ok: bool

    @property
    def distance(self):
        # Keep a single close measurement even if the rest of the sector is blind.
        return self.nearest if self.reason in ('dense', 'distributed', 'near') else None

    def require(self, age):
        if self.distance is None:
            raise LidarStop(f'라이다 {self.reason} · 중앙 {self.centre}/{self.centre_total}, '
                            f'전방 {self.front}/{self.front_total}, 미반사 {self.missing}, '
                            f'오류 {self.invalid}, 최대 내부 공백 {self.gap_deg:.2f}°')
        check_scan(self.distance, age)
        return self.distance


def check_scan(distance, age):
    check_fresh(age)
    if distance is None or not isfinite(distance):
        raise LidarStop('라이다 missing · 전방 거리 확인 불가')
    if distance < MIN_FRONT_M:
        raise LidarStop(f'라이다 near · 전방 {distance:.3f} m')


def check_fresh(age):
    if not 0 <= age < MAX_AGE_NS*1e-9:
        raise LidarStop(f'라이다 stale · 스캔 나이 {age} s')


def check_mission_wait(age):
    if not 0 <= age < MISSION_WAIT_NS*1e-9:
        raise LidarStop(f'라이다 stale · 다음 스캔 대기 만료 {age} s')


def assess(scan):
    return _assess(scan, radial_stop=True)


def require_coverage(scan):
    """Check a complete mission sweep. A return in front is optional."""
    report = _assess(scan, radial_stop=False)
    if report.reason not in ('dense', 'partial_returns', 'no_front_return'):
        raise LidarStop(f'라이다 {report.reason} · 중앙 {report.centre}/{report.centre_total}, '
                        f'전방 {report.front}/{report.front_total}, 미반사 {report.missing}, '
                        f'오류 {report.invalid}, 공백 {report.gap_deg:.2f}°')
    return report


def _complete_turn(step, count):
    # Accept either convention for the duplicated endpoint of a revolution.
    turn = min(abs(count*step-360), abs((count-1)*step-360))
    return 0 < step <= .5 and turn <= .25*step


def _assess(scan, *, radial_stop):
    import numpy as np
    from src.debug.sensor_metrics import lidar_metrics

    r = np.asarray(scan.ranges)
    if (r.ndim != 1 or (r.size-1)*abs(scan.angle_increment) > tau+1e-5
            or not scan.range_min < MIN_FRONT_M < scan.range_max):
        raise ValueError('invalid scan geometry')
    _, _, (ranges, angle, valid, _) = lidar_metrics(scan)
    deg = np.degrees(angle)
    front = np.abs(deg) <= 18
    centre = np.abs(deg) <= 6
    measured = front & valid
    hits = np.sort(deg[measured])
    n, c = len(hits), int((centre & valid).sum())
    total, mid = int(front.sum()), int(centre.sum())
    near = float(ranges[measured].min()) if n else None
    # In the field we also receive finite echoes beyond range_max. The
    # projector discards those rays. Do not reject the rest of a mission
    # sweep or supply a fictitious endpoint at the sensor's range limit.
    missing_mask = np.isposinf(ranges) if radial_stop else ranges > scan.range_max
    missing = int(missing_mask[front].sum())
    invalid_mask = ~(valid | missing_mask)
    invalid = int(invalid_mask[front].sum() if radial_stop else invalid_mask.sum())

    # Some drivers report both endpoints (-pi, pi) along the same forward ray.
    # Count that direction only once for the coverage and blind-spot checks.
    if n > 1:
        hits = hits[np.r_[True, np.diff(hits) > .25*np.degrees(abs(scan.angle_increment))]]
    gap = float(np.diff(hits).max()) if len(hits) > 1 else 36.
    core = hits[np.abs(hits) <= 6]
    enough = c >= max(3, mid//3) and n >= max(5, total//3)
    prior = (near is not None and near >= MIN_FRONT_M and enough
             and bool(np.any(deg[front] < -8) and np.any(deg[front] > 8)))
    if radial_stop and near is not None and near < MIN_FRONT_M:
        reason = 'near'
    elif invalid:
        reason = 'invalid_range'
    elif not radial_stop:
        # The mission processes the whole turn, including points on bends.
        # Do not fabricate a distance for absent echoes. The radial-only
        # controller below has no path prediction and uses separate rules.
        if not _complete_turn(np.degrees(abs(scan.angle_increment)), len(ranges)):
            reason = 'partial_scan'
        elif not n:
            reason = 'no_front_return'
        elif missing:
            reason = 'partial_returns'
        else:
            reason = 'dense'
    elif not n:
        reason = 'empty_front'
    elif not (np.any(deg[front] <= -16) and np.any(deg[front] >= 16)):
        reason = 'partial_front'
    elif not (hits[0] < -8 and hits[-1] > 8):
        reason = 'blind_side'
    elif len(core) < 3 or min(abs(core)) > 2:
        reason = 'blind_centre'
    elif gap > 5:
        reason = 'blind_gap'
    elif enough:
        reason = 'dense'
    elif (hits[0] <= -15 and hits[-1] >= 15 and gap <= 3
          and (core < 0).sum() >= 2 and (core > 0).sum() >= 2):
        reason = 'distributed'
    else:
        reason = 'sparse'
    return FrontScan(reason, near, c, mid, n, total, missing, invalid, gap, prior)


def clearance(scan):
    return assess(scan).distance
