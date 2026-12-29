"""Shared simulation and Jetson shadow policy. No physics or device dependencies."""
from math import cos, sin, tan

from .course import HALF_AXLE, features


HZ = 30
SPEED = 12.0  # rear wheel rad/s
MAX_ANGLE = .42
SLEW = .10  # simulated rad per control tick, not servo units
INITIAL = (.30, .36, 0., 0.)  # straight-line feedback only


def steer(weights, pose, previous):
    target = sum(w * f for w, f in zip(weights, features(pose), strict=True))
    target = max(-MAX_ANGLE, min(MAX_ANGLE, target))
    return previous + min(SLEW, max(-SLEW, target - previous))


def command(weights, pose, history, speed):
    """The previous four weights use no prediction. The fifth learns a horizon."""
    if len(weights) == 5:
        # Only command history and estimated wheel speed. Never read the
        # randomized latency, gains, camera parameters or true track geometry.
        x, y, yaw = pose
        ds = speed * min(10., max(0., weights[4])) / (HZ * len(history))
        for angle in history:
            turn = ds * tan(angle) / (2 * HALF_AXLE)
            x += ds*cos(yaw + turn/2) + HALF_AXLE*(cos(yaw + turn) - cos(yaw))
            y += ds*sin(yaw + turn/2) + HALF_AXLE*(sin(yaw + turn) - sin(yaw))
            yaw += turn
        pose = x, y, yaw
    return steer(weights[:4], pose, history[-1])
