"""Manual practice in MuJoCo. No ROS or vehicle I/O."""
from copy import copy
from math import atan2

import mujoco as mj

from . import scene


class PracticeKeys:
    """Keep simultaneous key presses separate from the inputs allowed to move."""

    def __init__(self):
        self.held = set()
        self.blocked = set()

    def press(self, key):
        if key not in ('w', 'a', 's', 'd', 'space'):
            return
        self.held.add(key)
        if self.held.intersection(('s', 'space')):
            # Releasing stop must not re-activate a key that is still held.
            self.blocked.update(self.held)

    def release(self, key):
        self.held.discard(key)
        self.blocked.discard(key)

    def clear(self):
        self.held.clear()
        self.blocked.clear()

    def command(self):
        active = self.held - self.blocked
        steer = 90 + 7 * (('d' in active) - ('a' in active))
        return steer, 98 if 'w' in active else 90


class PracticeCar:
    """Steering angles and wheel speeds are practice estimates, uncalibrated on the car."""

    def __init__(self, *, decorate=None):
        self.model, self.data = scene.load(decorate=decorate)
        self._start = copy(self.data)

    def step(self, steer, speed):
        """Apply one 30 Hz command. Only speed 98 drives the rear wheels."""
        # At 8 rad/s, ±7 command units give a turning radius of about 1.03 m.
        angle = max(-0.35, min(0.35, (90 - steer) * 0.039))
        wheel_speed = 8.0 if speed == 98 else 0.0
        for side in ('left', 'right'):
            self.data.actuator('steering_' + side).ctrl[0] = angle
            self.data.actuator('drive_' + side).ctrl[0] = wheel_speed
        mj.mj_step(self.model, self.data, nstep=scene.HZ // 30)
        mj.mj_forward(self.model, self.data)

    def pose(self):
        """Return track x, y in metres and yaw in radians, positive to the left."""
        base = self.data.body('base_link')
        return float(base.xpos[0]), float(base.xpos[1]), atan2(base.xmat[3], base.xmat[0])

    def reset(self):
        self.data = copy(self._start)

    def track_rgb(self):
        """Render a 1720 × 1184 background at 200 px/m without moving the car."""
        return scene.overhead(self.model, self.data, hide_vehicle=True)

    def close(self):
        self._start = self.data = self.model = None
