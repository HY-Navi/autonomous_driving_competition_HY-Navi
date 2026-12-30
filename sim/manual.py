"""Manual practice in MuJoCo. No ROS or vehicle I/O."""
from copy import copy
from math import atan2, cos, hypot, radians, sin

import mujoco as mj

from src.control.command import RAD_PER_SPEED_UNIT as RAD_PER_UNIT  # noqa: F401
from src.control.command import steer_angle, wheel_rate              # noqa: F401
from src.perception.lane import Camera
from . import scene


# Front steering axis x=+0.135 to rear axle x=-0.135 in the URDF, so base_link
# sits exactly between them. Pure pursuit measures from the rear axle instead.
WHEELBASE = 0.270
# rad, the steering joint limit, read off the knuckle joints in
# sim/vehicle/orda_car.urdf. It was 0.35 here, which is not the joint's limit
# but the lane follower's own default, so the clip in drive() refused angles
# the model would have taken. The lane follower never asks for more than 0.35
# and is unaffected; src/control/cone_run.py needs the whole joint, because the
# two mouths of the cone corridor are square on to the lane and a 0.35 rad turn
# into them clips a cone. Whether the car really reaches 45 deg, as one byte
# per degree in src/control/command.py implies, is still unmeasured; this is
# the URDF's number, not that one.
MAX_STEER = 0.45
DRIVE_SPEED = wheel_rate(98)    # rad/s at the rear wheels for command 98, 8.0

# Bytes either side of centre that A and D ask for in the practice window. It is
# chosen so holding one traces this track's 0.905 m corner, which is what makes
# the window useful for practice: at the measured half degree per byte, 32 units
# is 16 degrees, or 0.279 rad. That is the same arc this window has always had,
# through three different values of RAD_PER_STEER_UNIT: 7 units at 0.039 rad,
# then 16 at one degree, now 32 at half a degree. The byte keeps moving because
# the scale keeps being corrected; the arc the driver feels does not, which is
# why tests/test_wasd.py still measures 0.905 m.
#
# The car's own A and D send 21 (src/vehicle/wasd_receiver.py TURN), which is
# now 10.5 degrees, so the car's manual turn is GENTLER than this window, not
# tighter as it was under one degree per byte. The gap flipped sign when the
# scale was halved and is still open; closing it means retuning that test's
# corner radius, and the car's own value is a driving preference anyway.
PRACTICE_TURN = 32

# Both byte conversions now live in src/control/command.py, imported above, so
# the simulator and the car cannot disagree about what a byte means. They did:
# this file assumed 0.039 rad of steering per byte unit, against the 1 degree
# per unit the car appears to give, and nothing would have caught it.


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
        steer = 90 + PRACTICE_TURN * (('d' in active) - ('a' in active))
        return steer, 98 if 'w' in active else 90


class PracticeCar:
    """Steering angles and wheel speeds are practice estimates, uncalibrated on the car."""

    def __init__(self, signal=None, cones=False, vehicles=False, **pose):
        """signal: None for a bare track, or 'red'/'green'/'off' to add the
        speed signs and the traffic light. The fixtures are placed when the model
        is built, so a run that wants them on a later lap has to load with them
        and switch the lamp with scene.set_signal().

        cones: True adds the second lap cones, one red one blocking the lane.

        vehicles: True adds the lane change mission's two obstacle cars.

        pose: x, y, yaw to start somewhere other than the grid, for a run
        that exercises one mission rather than driving a lap to reach it."""
        self.model, self.data = scene.load(signal=signal, cones=cones,
                                           vehicles=vehicles, **pose)
        self._start = copy(self.data)
        self._renderer = None   # built on the first camera_rgb() call

    def step(self, steer, speed):
        """Apply one 30 Hz command in the bytes the car takes, steer 45..135.

        drive() still clips to MAX_STEER, so bytes past the joint limit saturate
        rather than being refused.
        """
        self.drive(steer_angle(steer), wheel_rate(speed))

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

    def lidar(self):
        """One 360 beam scan in /scan order, metres, inf where nothing is hit.

        Index 0 is the car's rear and 180 straight ahead, the real car's own
        convention; see sim/vehicle/README.md.
        """
        return scene.lidar_ranges(self.model, self.data)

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
