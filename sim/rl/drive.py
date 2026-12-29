"""Shared training and evaluation dynamics. No ROS, network, or motor I/O."""
from math import cos, pi, sin

from sim import scene
from sim.manual import PracticeCar
from sim.track.build import START_Y
from .policy import HZ, INITIAL, MAX_ANGLE, SLEW, SPEED, steer

import mujoco as mj


class Car(PracticeCar):
    def start(self, x=.6, offset=0., yaw_error=0.):
        self.reset()
        base = self.data.joint('base').qpos
        base[:2] = x, START_Y + offset
        yaw = pi + yaw_error
        base[3:] = cos(yaw / 2), 0., 0., sin(yaw / 2)
        mj.mj_forward(self.model, self.data)
        return self.pose()

    def advance(self, angle, speed=SPEED):
        for side in ('left', 'right'):
            self.data.actuator('steering_' + side).ctrl[0] = angle
            self.data.actuator('drive_' + side).ctrl[0] = speed
        mj.mj_step(self.model, self.data, nstep=scene.HZ // HZ)
        mj.mj_forward(self.model, self.data)
        return self.pose()
