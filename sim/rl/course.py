"""Geometry of the inner lane. Odometry and URDF dimensions in metres."""
from math import atan2, cos, hypot, pi, sin

from sim.track.build import BLACK, CENTER_Y, CHECKER_X, HEIGHT, LANE_WIDTH, RADIUS, WIDTH

A = WIDTH / 2 - RADIUS
B = HEIGHT / 2 - RADIUS
R = RADIUS - LANE_WIDTH / 2
LENGTH = 4 * (A + B) + 2 * pi * R
HALF_AXLE = .135


def distance(x, y):
    """Signed distance to lane centre, positive towards the outside."""
    return hypot(max(abs(x) - A, 0.), max(abs(y - CENTER_Y) - B, 0.)) - R


def frame(x, y):
    """Offset and counterclockwise unit tangent on the regular loop."""
    u = x - min(A, max(-A, x))
    v = y - CENTER_Y
    v -= min(B, max(-B, v))
    r = hypot(u, v)
    if not r:
        raise ValueError('No lane tangent in the infield')
    return r - R, -v / r, u / r


def features(pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    x, y = x - HALF_AXLE * c, y - HALF_AXLE * s
    e, tx, ty = frame(x, y)
    angle = atan2(c * ty - s * tx, c * tx + s * ty)

    def bend(look):
        # Curvature proxy from the lane's departure from the rear tangent.
        return (distance(x + look * tx, y + look * ty) - e) * (2 * R / look**2)

    return e / .05, angle / .2, bend(.18), bend(.50)


# Neutral bounding box plus a separate box around the swept front tyres.
# Sample the two long sides, including rear axle where the inside is closest.
EDGES = [(x, side * w) for side in (-1, 1) for w, xs in (
    (.095, (-.205, -.135, -.065, 0., .065, .135, .195, .255)),
    (.112, (.09, .135, .18))) for x in xs]


def clearance(pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    worst = max(abs(distance(x + c*u - s*v, y + s*u + c*v)) for u, v in EDGES)
    # Allow 1 mm for sampling (chord sagitta below 0.9 mm at 7 cm spacing)
    # and the discretisation of the painted arcs.
    return BLACK / 2 - worst - .001


class Lap:
    """Directed gates. The initial approach does not count as a timed lap."""
    def __init__(self, laps=1):
        if type(laps) is not int or laps < 1:
            raise ValueError('Positive integer lap count required')
        self.laps = laps
        self.gate = 0
        self.times = []
        self.start = self.finish = None

    def update(self, before, after, time):
        x, y = before[:2]
        X, Y = after[:2]
        crossings = (
            x > CHECKER_X >= X and Y > CENTER_Y + B,
            y > CENTER_Y >= Y and X < -A,
            x < 0 <= X and Y < CENTER_Y - B,
            y < CENTER_Y <= Y and X > A,
        )
        # Each finish is also the next start. It must not reset the car or tracker.
        if self.finish is None and crossings[self.gate % 4]:
            self.times.append(time)
            if self.gate == 0:
                self.start = time
            elif self.gate == 4*self.laps:
                self.finish = time
            self.gate += 1
        return self.finish is not None
