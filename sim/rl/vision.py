"""Localise with the front image, the fixed lane map and command odometry."""
from math import cos, pi, sin, tan

import numpy as np

from sim.track.build import CENTER_Y, PITCH, START_Y
from .course import A, B, HALF_AXLE, R
from .policy import HZ, SPEED


def paint_points(rgb):
    """Backproject centres of narrow paint runs. Nominal URDF pinhole camera."""
    h, w, _ = rgb.shape
    f = h / (2 * tan(pi / 6))
    rows = np.arange(h // 2 + 4, h, 4)
    # Both yellow and white have high red & green. Ignore transverse bars.
    mask = np.min(rgb[rows, :, :2], axis=2) > 130
    changes = np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)
    rid, begin = np.where(changes == 1)
    end = np.where(changes == -1)[1]
    v = (rows[rid] + .5 - h / 2) / f
    pitch = .184729565
    z = .2295 / (sin(pitch) + v * cos(pitch))
    x = .252245 + z * (cos(pitch) - v * sin(pitch))
    y = (w - begin - end) * .5 * z / f
    width = (end - begin) * z / f
    keep = (begin > 0) & (end < w) & (width > .021) & (width < .10) & (x < 1.30)
    return x[keep], y[keep]


class Localizer:
    """No simulation pose input. Start with a nominal grid pose for every run."""
    def __init__(self):
        self.pose = (.6, START_Y, pi)
        self.missed = 0
        self.angle = 0.
        self.speed = 0.

    def predict(self, command):
        x, y, yaw = self.pose
        # Approximate acceleration and slip from simulated driving logs.
        target = SPEED * .04 * (.99 - .3 * self.angle**2)
        self.speed += .29 * (target - self.speed)
        ds = self.speed / HZ
        self.angle += .5 * (command - self.angle)
        turn = ds * tan(self.angle) / (2 * HALF_AXLE)
        x += ds * cos(yaw + turn/2) + HALF_AXLE * (cos(yaw + turn) - cos(yaw))
        y += ds * sin(yaw + turn/2) + HALF_AXLE * (sin(yaw + turn) - sin(yaw))
        self.pose = x, y, yaw + turn

    points = staticmethod(paint_points)

    def observe(self, rgb):
        u, v = self.points(rgb)
        x, y, yaw = self.pose
        for _ in range(3):
            dx, dy = cos(yaw)*u - sin(yaw)*v, sin(yaw)*u + cos(yaw)*v
            X, Y = x + dx, y + dy - CENTER_Y
            nx, ny = X - X.clip(-A, A), Y - Y.clip(-B, B)
            radius = np.hypot(nx, ny)
            distance = radius - R
            residual = distance - np.sign(distance) * PITCH / 2
            keep = (np.abs(residual) < (.085 if self.missed else .065)) & (radius > 0)
            if keep.sum() < 8:
                self.missed += 1
                return None if self.missed > 4 else self.pose
            # Robust point-to-line fit with a prior for unobservable motion
            # (forward on straights, rotation about the centre on circular arcs).
            nx = nx[keep] / radius[keep]
            ny = ny[keep] / radius[keep]
            j = np.column_stack([nx, ny, ny*dx[keep] - nx*dy[keep]])
            r = residual[keep]
            jt = j.T / (1 + (r/.018)**2)
            delta = np.linalg.solve(jt @ j + np.diag([1., 1., 1.]), -jt @ r)
            x, y, yaw = np.array([x, y, yaw]) + delta.clip(-.025, .025)
        self.missed = 0
        self.pose = float(x), float(y), float(yaw)
        return self.pose
