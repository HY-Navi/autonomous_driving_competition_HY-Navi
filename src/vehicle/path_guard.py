"""Near-field protection for the fixed code-98 mission. Rear axle frame, SI."""
from collections import deque
from math import ceil, cos, exp, sin, tan

import numpy as np

from .lidar_guard import LidarStop, check_fresh, require_coverage

WHEELBASE = .270
REAR, FRONT, HALF_WIDTH = -.070, .390, .112
# A ray intersects the upper part of a cone ~5 cm inside its foot.
PADDING = .060
# Engineering bounds, NOT measured emergency braking performance. Allow for
# the next sweep, actuator lag and decay after a neutral request.
SPEED = .28
STEP = 1/30
NEXT_SWEEP = .16
DECAY = .09
MAX_DELAY = .30-3*STEP


def footprint_gap(points, poses):
    """Minimum distance to any oriented body box. A single return can stop us."""
    if not len(points):
        return float('inf')
    x, y, yaw = poses.T
    c, s = np.cos(yaw)[:,None], np.sin(yaw)[:,None]
    dx = points[:,0]-x[:,None]
    dy = points[:,1]-y[:,None]
    along = c*dx+s*dy
    forward = np.maximum(0.,np.maximum(REAR-along,along-FRONT))
    across = np.maximum(0.,np.abs(c*dy-s*dx)-HALF_WIDTH)
    return float(np.sqrt(np.min(forward**2+across**2)))


def car_surfaces(points):
    """Infer the footprint below compact ORDA scanner clusters on parallel cars."""
    xy = points[(points[:,0] > .18) & (points[:,0] < 1.10) & (abs(points[:,1]) < .68)]
    if len(xy) < 3:
        return np.empty((0,2))
    xy = xy[np.argsort(np.arctan2(xy[:,1],xy[:,0]-.28))]
    cuts = np.flatnonzero(np.sum(np.diff(xy,axis=0)**2,axis=1)>.04**2)+1
    boxes = []
    for cluster in np.split(xy, cuts):
        width = np.linalg.norm(cluster[-1]-cluster[0])
        if len(cluster) < 3 or not .036 < width < .102:
            continue
        # The sensor can be the only part returning rays. Sample the whole
        # lower hull, including its rear corners, not just the housing.
        # At an oblique angle the median return lies on the near face, up
        # to a housing radius to the side of the actual centre. Estimate the
        # centre on the bisecting ray before offsetting to the rear bumper.
        rel = cluster-(.28,0.)
        angle = float(np.mean(np.arctan2(rel[[0,-1],1],rel[[0,-1],0])))
        reach = float(np.linalg.norm(rel,axis=1).min())+.031
        back = .28+reach*cos(angle)-.344
        centre = reach*sin(angle)
        ys = centre+np.linspace(-.095,.095,13)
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
        self.stamp = None
        self.scans = self.close_scans = self.checks = 0
        self.minimum = float('inf')

    def receive(self, scan, points, stamp, now):
        report = require_coverage(scan)
        self.stamp = stamp
        self.middle = stamp+round(scan.scan_time*5e8)
        self.scans += 1
        self.close_scans += int(report.nearest < .70)
        self.points = points[(points[:,0] >= -.30) & (points[:,0] <= 1.15)
                             & (abs(points[:,1]) < .75)]
        self.hulls = car_surfaces(self.points)
        self.verify(now)
        return report.nearest

    def trajectory(self, now, *, speed=SPEED, braking=True):
        # Reconstruct recent steering with the same code slew as the motor.
        # Use a bounded forward speed even before the first forward command.
        origin = min(self.middle,now)
        age = (now-origin)*1e-9
        history = list(self.commands)
        i, code, target = 0, 90, 90
        x = y = yaw = 0.
        poses = [(x,y,yaw)]
        # Integrate the neutral coast instead of driving at cruise with
        # straight wheels after the stop packet. Use the upper lag bound
        # for the drive and the fitted value for the recent steering.
        coast = age+NEXT_SWEEP+MAX_DELAY
        ticks = ceil((coast+5*DECAY if braking else age)/STEP)
        for k in range(-15,ticks):
            stamp = origin+round((k*STEP-self.delay)*1e9)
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
            delta = ds*tan(self.trim+(90-code)*self.gain)/WHEELBASE
            x += ds*cos(yaw+delta/2)
            y += ds*sin(yaw+delta/2)
            yaw += delta
            poses.append((x,y,yaw))
        return np.asarray(poses)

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
        check_fresh((now-self.stamp)*1e-9)
        self.checks += 1
        if not len(self.points):
            return
        poses = self.trajectory(now)
        gap = footprint_gap(self.points, poses)-PADDING
        car_gap = footprint_gap(self.hulls, poses)-.015
        self.minimum = min(self.minimum, gap, car_gap)
        if min(gap,car_gap) <= 0:
            kind = 'vehicle' if car_gap <= gap else 'return'
            raise LidarStop(f'라이다 path_collision · {kind} · 여유 {min(gap,car_gap):.3f} m')
