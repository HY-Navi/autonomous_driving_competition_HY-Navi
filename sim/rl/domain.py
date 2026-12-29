"""Reproducible episode conditions for the URDF scene, independent of policy."""
from dataclasses import dataclass
from math import radians, sin, tau

import cv2
import numpy as np

from .drive import HZ
import mujoco as mj


@dataclass(frozen=True)
class Domain:
    seed: int
    light: float
    friction: float
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    sigma: float
    drop: float
    phase: float
    start_m: float
    start_deg: float

    @classmethod
    def sample(cls, seed):
        # Engineering stress ranges, not estimates of measured distributions.
        draw = np.random.default_rng(seed).uniform
        return cls(seed, draw(.45, 1.25), draw(.50, 1.30), draw(-3, 3),
                   draw(-1.5, 1.5), draw(-1, 1), draw(2, 14), draw(0, .02),
                   draw(0, tau), draw(-.03, .03), draw(-3, 3))


class Camera:
    """One worker owns one model and renderer. Reset parameters before car.start."""
    def __init__(self, model, width):
        self.model = model
        self.index = model.camera('front').id
        self.nominal = model.cam_quat[self.index].copy()
        self.headlight = model.vis.headlight
        self.ambient = self.headlight.ambient.copy()
        self.diffuse = self.headlight.diffuse.copy()
        self.surfaces = [model.geom('flat_floor').id]
        for i, body in enumerate(model.geom_bodyid):
            if model.geom_group[i] == 2 and model.body(body).name.endswith('_wheel'):
                self.surfaces.append(i)
        if len(self.surfaces) != 7:
            raise ValueError('Expected floor and six tyres')
        self.renderer = mj.Renderer(model, height=width * 3 // 4, width=width)
        self.noise = np.empty((width * 3 // 4, width, 3), np.int16)

    def reset(self, domain):
        self.domain = d = domain
        self.rng = np.random.default_rng([d.seed, 7919])
        self.tick = self.dropped = 0
        # Equal-priority contacts combine sliding friction with max().
        self.model.geom_friction[self.surfaces, 0] = d.friction
        quat = self.nominal.copy()
        # Camera local axes: right, up, backwards.
        for axis, degrees in zip(np.eye(3), (-d.pitch_deg, d.yaw_deg, d.roll_deg)):
            rotation = np.empty(4)
            mj.mju_axisAngle2Quat(rotation, axis, radians(degrees))
            mj.mju_mulQuat(quat, quat.copy(), rotation)
        self.model.cam_quat[self.index] = quat

    def update_scene(self, data, camera='front'):
        d = self.domain
        gain = d.light * (1 + .15 * sin(d.phase + tau*self.tick / (5*HZ)))
        self.headlight.ambient[:] = self.ambient * gain
        self.headlight.diffuse[:] = self.diffuse * gain
        self.renderer.update_scene(data, camera=camera)

    def render(self):
        self.tick += 1
        if self.rng.random() < self.domain.drop:
            self.dropped += 1
            return np.zeros(self.noise.shape, np.uint8)
        rgb = self.renderer.render()
        cv2.setRNGSeed(int(self.rng.integers(2**31)))
        cv2.randn(self.noise, (0.,)*3, (self.domain.sigma,)*3)
        return cv2.add(rgb, self.noise, dtype=cv2.CV_8U)

    def close(self):
        self.renderer.close()
