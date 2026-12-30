"""Near-field protection with a configurable speed bound. Rear axle frame, SI."""
from collections import deque
from math import ceil, cos, exp, isfinite, sin, tan
from numbers import Real
from typing import NamedTuple

import numpy as np

from .lidar_guard import LidarStop, check_fresh, check_mission_wait, require_coverage

WHEELBASE = .270
REAR, FRONT, HALF_WIDTH = -.070, .390, .112
# A ray intersects the upper part of a cone ~5 cm inside its foot.
PADDING = .060
# Engineering bounds, NOT measured emergency braking performance. Allow for
# the next sweep, actuator lag and decay after a neutral request.
SPEED = .28
MAX_SPEED = .85
FRONT_LOOKAHEAD_M = .20  # travel of the body, not a laser-centred radius
STEP = 1/30
NEXT_SWEEP = .16
DECAY = .09
MAX_DELAY = .30-3*STEP
LASER_X = .28
HOUSING_RADIUS = .031  # nominal radius at the scan plane, not the lower base


def footprint_gap(points, poses):
    """Minimum distance to any oriented body box. A single return can stop us."""
    return _closest(points, poses)[0]


def _closest(points, poses):
    if not len(points):
        return float('inf'), None
    x, y, yaw = poses.T
    c, s = np.cos(yaw)[:,None], np.sin(yaw)[:,None]
    dx = points[:,0]-x[:,None]
    dy = points[:,1]-y[:,None]
    along = c*dx+s*dy
    forward = np.maximum(0.,np.maximum(REAR-along,along-FRONT))
    across = np.maximum(0.,np.abs(c*dy-s*dx)-HALF_WIDTH)
    squared = forward**2+across**2
    i = int(squared.argmin())
    return float(np.sqrt(squared.flat[i])), i % len(points)


def _clearance(points, braking, sweep, padding):
    brake, i = _closest(points, braking)
    ahead, j = _closest(points, sweep)
    if brake-padding <= ahead-1e-6:
        return brake-padding, 'braking', i
    return ahead-1e-6, 'bumper_20cm', j


class Housing(NamedTuple):
    x: float
    y: float
    count: int
    span: float
    bow: float
    rms: float


def _housing(cluster):
    """Check the near face of a small cylinder from this scan's bearing."""
    if len(cluster) < 3:
        return None
    rel = cluster-(LASER_X, 0.)
    ranges = np.linalg.norm(rel, axis=1)
    if ranges.min() <= 0:
        return None
    # Bisect unit rays, including when a scan wraps at the rear. A chord
    # with large range variation alone does not imply a wide target.
    axis = rel[0]/ranges[0] + rel[-1]/ranges[-1]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return None
    axis /= length
    lateral = rel @ (-axis[1], axis[0])
    span = float(np.ptp(lateral))
    if not .036 < span < .076:
        return None
    depth = rel @ axis
    reach = float(ranges.min())+HOUSING_RADIUS
    if depth.min() <= 0 or depth.max() > reach+.008:
        return None

    # Fit depth = offset + slope*u + bow*u² on a transverse half-span.
    # Removing the constant and linear terms rejects both flat and angled
    # strips. Three distinct hits can still support a partially seen arc.
    u = (lateral-lateral.mean())*(2/span)
    curve = u*u
    curve -= curve.mean()
    curve -= u*((u @ curve)/(u @ u))
    support = curve @ curve
    if support < .08:
        return None
    bow = float((curve @ (depth-depth.mean()))/support)
    # Near the axis the expected rise is half_span² / (2*radius).
    # Allow shallow partial observations, but not a slightly warped flat
    # panel as broad as an entire housing.
    if bow < .4*span**2/(8*HOUSING_RADIUS):
        return None
    # Keep a loose tolerance for partial arcs and range noise. An isolated
    # angular corner must also fit the known radius around the inferred axis.
    error = np.hypot(depth-reach, lateral)-HOUSING_RADIUS
    rms = float(np.sqrt(np.mean(error**2)))
    if rms > .010 or np.max(np.abs(error)) > .018:
        return None
    x, y = reach*axis
    return Housing(LASER_X+x, y, len(cluster), span, bow, rms)


def housings(points, *, far=1.10, lateral=.68):
    """Plausible ORDA scanner arcs. Never filter points used for direct stops."""
    xy = points[(points[:,0] > .18) & (points[:,0] < far) & (abs(points[:,1]) < lateral)]
    if len(xy) < 3:
        return
    xy = xy[np.argsort(np.arctan2(xy[:,1],xy[:,0]-LASER_X))]
    cuts = np.flatnonzero(np.sum(np.diff(xy,axis=0)**2,axis=1)>.04**2)+1
    for cluster in np.split(xy, cuts):
        housing = _housing(cluster)
        if housing is not None:
            yield housing


def car_surfaces(points):
    """Infer the footprint below compact ORDA scanner clusters on parallel cars."""
    return _surfaces(housings(points))


def _surfaces(cars):
    boxes = []
    for car in cars:
        # The sensor can be the only part returning rays. Sample the whole
        # lower hull, including its rear corners, not just the housing.
        back = car.x-.344
        ys = car.y+np.linspace(-.095,.095,13)
        xs = np.linspace(back,back+.448,28)
        boxes.extend((np.column_stack((np.full_like(ys,x),ys)) for x in (xs[0],xs[-1])))
        boxes.extend((np.column_stack((xs,np.full_like(xs,y))) for y in (ys[0],ys[-1])))
    return np.vstack(boxes) if boxes else np.empty((0,2))


class PathGuard:
    """Use only accepted scans and steering command history, never map coordinates."""
    def __init__(self, fit):
        self.gain = float(fit['gain_rad_per_code'])
        self.trim = float(fit['intercept_rad'])
        lag = float(fit.get('lag_ms',220))*.001
        if not .15 <= lag <= .30:
            raise ValueError('Invalid steering delay')
        # As in local_mission.Plant, the measured response already includes
        # three motor ticks of slew. Model those explicitly, not twice.
        self.delay = (round(lag/STEP)-3)*STEP
        self.commands = deque(maxlen=64)
        self.stamp = self.checked_ns = None
        self.coverage_reason = None
        self.scans = self.close_scans = self.no_front_scans = self.checks = 0
        self.minimum = float('inf')
        self._speed_bound = SPEED

    @property
    def speed_bound(self):
        return self._speed_bound

    def set_speed_bound(self, mps):
        """Bound prediction only. The caller must include residual speed during slowdown."""
        if not isinstance(mps, Real) or not isfinite(mps) or not SPEED <= mps <= MAX_SPEED:
            raise ValueError('Invalid speed bound')
        resize = (self._speed_bound == SPEED) != (mps == SPEED)
        self._speed_bound = float(mps)
        if resize and self.stamp is not None:
            self._select_points()

    def _select_points(self):
        # Keep the code-98 crop unchanged. At higher speeds retain another
        # second of differential travel on both axes for stale-sweep motion,
        # coast and the part of a parked car behind its visible housing.
        extra = 0. if self.speed_bound == SPEED else (MAX_SPEED-SPEED)*1.
        points = self._scan_points
        self.points = points[(points[:,0] >= -.30) & (points[:,0] <= 1.15+extra)
                             & (abs(points[:,1]) < .75+extra)]
        self._cars = tuple(housings(self.points, far=1.10+extra, lateral=.68+extra))
        self.hulls = _surfaces(self._cars)

    def _sweep(self, start, candidate=None):
        end = start + round(FRONT_LOOKAHEAD_M / self.speed_bound * 1e9)
        return self.trajectory(end, braking=False, candidate=candidate)

    def receive(self, scan, points, stamp, now):
        check_fresh((now-stamp)*1e-9)
        report = require_coverage(scan)
        if (report.nearest is None and self.stamp is not None
                and self.coverage_reason != 'no_front_return' and len(self.points)):
            # A missing echo cannot erase an approaching obstacle. Reproject
            # the last measured points through the new time before replacing
            # them. Never add stale points to the current scan or to steering.
            path = self._sweep(now)
            braking = self.trajectory(now)
            gap = min(_clearance(self.points, braking, path, PADDING)[0],
                      _clearance(self.hulls, braking, path, .015)[0])
            if gap <= 0:
                raise LidarStop(f'라이다 last_obstacle · 이전 실측 경로 여유 {gap:.4f} m')
        self.stamp = stamp
        self.middle = stamp+round(scan.scan_time*5e8)
        self.scans += 1
        self.no_front_scans += int(report.nearest is None)
        self.close_scans += int(report.nearest is not None and report.nearest < .70)
        self._scan_points = points.copy()
        self._select_points()
        self.verify(now)
        self.coverage_reason = report.reason
        return report.nearest

    def trajectory(self, now, *, speed=None, braking=True, candidate=None,
                   response=1., delay=None):
        # Reconstruct recent steering with the same code slew as the motor.
        # Use a bounded forward speed even before the first forward command.
        if speed is None:
            speed = self.speed_bound
        origin = min(self.middle,now)
        age = (now-origin)*1e-9
        history = list(self.commands)
        # A preview must never advance the actual command history.
        if candidate is not None:
            history.append(candidate)
        delay = self.delay if delay is None else delay
        i, code, target = 0, 90, 90
        x = y = yaw = 0.
        poses = [(x,y,yaw)]
        # Integrate the neutral coast instead of driving at cruise with
        # straight wheels after the stop packet. Use the upper lag bound
        # for the drive and the fitted value for the recent steering.
        coast = age+NEXT_SWEEP+MAX_DELAY
        ticks = ceil((coast+5*DECAY if braking else age)/STEP)
        for k in range(-15,ticks):
            stamp = origin+round((k*STEP-delay)*1e9)
            while i < len(history) and history[i][0] <= stamp:
                target = history[i][1]
                i += 1
            # At the next sweep, the emergency command starts returning
            # the wheels to straight, with the same delay and slew as driving.
            if stamp >= now+round(NEXT_SWEEP*1e9):
                target = 90
            code += max(-15,min(15,target-code))
            if k < 0:
                continue
            duration = STEP if braking else min(STEP,age-k*STEP)
            ds = speed*duration*exp(-max(0.,k*STEP-coast)/DECAY)
            delta = ds*tan(self.trim+(90-code)*self.gain)*response/WHEELBASE
            x += ds*cos(yaw+delta/2)
            y += ds*sin(yaw+delta/2)
            yaw += delta
            poses.append((x,y,yaw))
        return np.asarray(poses)

    def preview(self, now, code, travel, *, response=1., delay=None):
        """Predict an alternative, including motion since this sweep's midpoint.

        The planner sees further than the independent final check. It compares
        both raw returns and inferred hulls in the original, unaligned frame.
        """
        candidate = (now, code)
        end = now + round(travel / self.speed_bound * 1e9)
        poses = self.trajectory(end, braking=False, candidate=candidate,
                                response=response, delay=delay)
        gap = min(footprint_gap(self.points, poses)-PADDING,
                  footprint_gap(self.hulls, poses)-.015)
        return gap, poses

    def admissible(self, now, code):
        """Evaluate the exact two final checks, without recording a proposed turn."""
        plan = (now, code)
        braking = self.trajectory(now, candidate=plan)
        forward = self._sweep(self.middle, candidate=plan)
        return (_clearance(self.points, braking, forward, PADDING)[0] > 0
                and _clearance(self.hulls, braking, forward, .015)[0] > 0)

    def align(self, points, camera_ns, speed):
        """Transform the last scan to image time for perception only."""
        if speed <= 0 or camera_ns <= self.middle:
            return points
        x,y,yaw = self.trajectory(camera_ns,speed=speed,braking=False)[-1]
        c,s = cos(yaw),sin(yaw)
        return (points-(x,y)) @ np.array(((c,-s),(s,c)))

    def verify(self, now, code=None):
        if self.stamp is None:
            raise LidarStop('라이다 missing')
        if code is not None:
            if type(code) is not int or not 50 <= code <= 130:
                raise LidarStop('라이다 invalid_steering')
            if not self.commands or code != self.commands[-1][1]:
                self.commands.append((now,code))
        check_mission_wait((now-self.stamp)*1e-9)
        self.checked_ns = now
        self.checks += 1
        if not len(self.points):
            return
        poses = self.trajectory(now)
        # Sweep the bumper through 20 cm at the requested steering, including
        # turns. Never clip an already longer predicted stopping envelope.
        forward = self._sweep(self.middle)
        gap, trigger, index = _clearance(self.points, poses, forward, PADDING)
        car_gap, hull_trigger, hull_index = _clearance(self.hulls, poses, forward, .015)
        self.minimum = min(self.minimum, gap, car_gap)
        if min(gap,car_gap) <= 0:
            # Prefer a measured collision when both checks would stop the car.
            if gap <= 0:
                x, y = self.points[index]
                cause = f'return · {trigger} · point=({x:.3f},{y:.3f})m'
            else:
                per_car = len(self.hulls)//len(self._cars)
                car = self._cars[hull_index//per_car]
                cause = (f'vehicle · {hull_trigger} · housing=({car.x:.3f},{car.y:.3f})m '
                         f'n={car.count} span={car.span*1000:.1f}mm '
                         f'bow={car.bow*1000:.1f}mm rms={car.rms*1000:.1f}mm')
            hull = f'{car_gap:.6f}m' if self._cars else 'none'
            raise LidarStop(f'라이다 path_collision · {cause} · raw={gap:.6f}m hull={hull}')
