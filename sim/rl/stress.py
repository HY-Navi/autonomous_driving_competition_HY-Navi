"""Expanded episode conditions, command pipeline and steering predictor."""
from collections import deque
from dataclasses import asdict, dataclass
from math import exp, radians

import numpy as np

from .domain import Domain
from .policy import HZ, command


@dataclass(frozen=True)
class Stress(Domain):
    height_m: float
    k1: float
    shadow: float
    glare: float
    dx_m: float
    dy_m: float
    dr_m: float
    dw_m: float
    jetson_ticks: int
    servo_ticks: int
    tau_s: float
    gain_left: float
    gain_right: float
    trim_rad: float

    @classmethod
    def sample(cls, seed):
        rng = np.random.default_rng([seed, 539])
        u = rng.uniform
        return cls(**asdict(Domain.sample(seed)),
                   height_m=u(-.015, .015), k1=u(-.18, .08), shadow=u(.25, .65),
                   glare=u(.10, .45), dx_m=u(-.04, .04), dy_m=u(-.03, .03),
                   dr_m=u(-.04, .04), dw_m=u(-.012, .012),
                   jetson_ticks=int(rng.integers(1, 4)), servo_ticks=int(rng.integers(0, 3)),
                   tau_s=u(.03, .10), gain_left=u(.90, 1.10), gain_right=u(.90, 1.10),
                   trim_rad=radians(u(-.8, .8)))


class Pipeline:
    """30 Hz pipelined image-to-command latency followed by servo dynamics."""
    def __init__(self, d):
        self.d = d
        self.compute = deque([0.] * d.jetson_ticks)
        self.servo = deque([0.] * d.servo_ticks)
        self.alpha = 1 - exp(-1 / (HZ * d.tau_s))
        self.angle = 0.

    def apply(self, command):
        self.compute.append(command)
        self.servo.append(self.compute.popleft())
        delayed = self.servo.popleft()
        gain = self.d.gain_left if delayed > 0 else self.d.gain_right
        target = max(-.45, min(.45, gain * delayed + self.d.trim_rad))
        self.angle += self.alpha * (target - self.angle)
        return self.angle
