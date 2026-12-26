"""Manual practice in MuJoCo. No ROS or vehicle I/O."""
from copy import copy
from math import atan2, cos, hypot, radians, sin

import mujoco as mj

from src.control.pursuit import SPEED_MAX, SPEED_STOP
from src.perception.lane import Camera
from . import scene


# Front steering axis x=+0.135 to rear axle x=-0.135 in the URDF, so base_link
# sits exactly between them. Pure pursuit measures from the rear axle instead.
WHEELBASE = 0.270
MAX_STEER = 0.35      # rad, the steering joint limit
DRIVE_SPEED = 8.0     # rad/s at the rear wheels for command 98
# One byte unit in rad/s, derived from that single anchor rather than guessed.
# It comes out at exactly 1.0: 8 units above stop for 8 rad/s.
RAD_PER_UNIT = DRIVE_SPEED / (98 - SPEED_STOP)


def wheel_rate(speed):
    """Rear wheel rad/s for a speed byte, 90 stop to 119 full.

    Command 98 driving at DRIVE_SPEED is the only calibration point anywhere in
    this repository, and src/vehicle/wasd_receiver.py only ever sends 90 or 98,
    so everything above 98 assumes the response stays linear. Nobody has driven
    the real car faster than 98, so what 119 actually gives is the first thing
    to measure on the car.
    """
    return max(0.0, min(float(speed), SPEED_MAX) - SPEED_STOP) * RAD_PER_UNIT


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

    def __init__(self, signal=None, cones=False):
        """signal: None for a bare track, or 'red'/'green'/'off' to add the
        speed signs and the traffic light. The fixtures are placed when the model
        is built, so a run that wants them on a later lap has to load with them
        and switch the lamp with scene.set_signal().

        cones: True adds the second lap cones, one red one blocking the lane."""
        self.model, self.data = scene.load(signal=signal, cones=cones)
        self._start = copy(self.data)
        self._renderer = None   # built on the first camera_rgb() call

    def step(self, steer, speed):
        """Apply one 30 Hz command in the bytes the car takes, steer 45..135."""
        # At 8 rad/s, ±7 command units give a turning radius of about 1.03 m.
        self.drive((90 - steer) * 0.039, wheel_rate(speed))

    def drive(self, steer, wheel_speed):
        """Apply one 30 Hz command as physical units, for the autonomous controller.

        steer: front wheel angle in radians, positive to the left, clipped to the
        joint limit. Both front wheels take the same angle, as the real car does.
        wheel_speed: rear wheel speed in rad/s, positive forward. Unlike step(),
        any value is allowed, so a controller can slow down before a corner.
        """
        angle = max(-MAX_STEER, min(MAX_STEER, steer))
        for side in ('left', 'right'):
            self.data.actuator('steering_' + side).ctrl[0] = angle
            self.data.actuator('drive_' + side).ctrl[0] = wheel_speed
        mj.mj_step(self.model, self.data, nstep=scene.HZ // 30)
        mj.mj_forward(self.model, self.data)

    def pose(self):
        """Return track x, y in metres and yaw in radians, positive to the left."""
        base = self.data.body('base_link')
        return float(base.xpos[0]), float(base.xpos[1]), atan2(base.xmat[3], base.xmat[0])

    def rear_axle(self):
        """Pose of the rear axle centre, the reference point for pure pursuit.

        pose() returns base_link, which the URDF puts midway between the axles,
        so a lookahead measured from it is WHEELBASE / 2 too long.
        """
        x, y, yaw = self.pose()
        return x - WHEELBASE / 2 * cos(yaw), y - WHEELBASE / 2 * sin(yaw), yaw

    def twist(self):
        """Speed in m/s and yaw rate in rad/s, what odometry gives the controller.

        The free joint stores linear velocity in world axes and angular velocity
        in body axes, so the z component is the yaw rate on flat ground.
        """
        return float(hypot(*self.data.qvel[:2])), float(self.data.qvel[5])

    def camera_rgb(self):
        """Front camera frame, reusing one renderer across steps."""
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera='front')
        return self._renderer.render()

    def camera_model(self, size=(640, 480)):
        """Describe the front camera for src.perception.lane, read from the model.

        Taking the mounting out of MuJoCo rather than copying the URDF numbers
        keeps the bird's eye view correct if the camera ever moves.
        """
        camera = self.model.camera('front')
        base = self.data.body('base_link')
        offset = self.data.cam_xpos[camera.id] - base.xpos
        forward = float(base.xmat.reshape(3, 3)[:, 0] @ offset)
        look = -self.data.cam_xmat[camera.id].reshape(3, 3)[:, 2]   # MuJoCo looks down -Z
        pitch = atan2(-float(look[2]), float(hypot(look[0], look[1])))
        return Camera(forward, float(self.data.cam_xpos[camera.id][2]), pitch,
                      radians(float(self.model.cam_fovy[camera.id])), size)

    def reset(self):
        self.data = copy(self._start)

    def track_rgb(self):
        """Render a 1720 × 1184 background at 200 px/m without moving the car."""
        return scene.overhead(self.model, self.data, hide_vehicle=True)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._start = self.data = self.model = None
