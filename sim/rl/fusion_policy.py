"""Shared onboard and simulator inference, with no device or simulator imports."""
import json
from math import isfinite, pi
from pathlib import Path

import numpy as np

from . import cone_vision, park_vision
from .lane_choice import LaneChoice, coefficients
from .obstacle_path import early_pass, in_lane
from .local_policy import Driver, FPS, clip

KIND = 'relative-rgb-laser-v1'
RESULTS = Path(__file__).resolve().parents[2]/'results/rl'
BASE_POLICY = RESULTS/'fusion/mission.json'
LANE_POLICY = RESULTS/'lane_choice/choice.json'
DEFAULT = RESULTS/'straight/mission.json'


def read_policy(path=DEFAULT):
    p = json.loads(path.read_text())
    if (p['kind'] != KIND or p['fps'] != FPS or p['width'] != 320 or p['speed_code'] != 98
            or len(p['weights']) != 12 or not all(map(isfinite, p['weights']))
            or not .20 <= p['cruise_mps'] <= .25 or not 20 < p['profile']['pitch_deg'] < 33
            or not .007 < p['fit']['gain_rad_per_code'] < .010
            or not abs(p['fit']['intercept_rad']) < .03):
        raise ValueError('Incompatible camera/lidar mission policy')
    if 'lane_policy' in p:
        coefficients(p['lane_policy'])
    return p


def steering_code(steer, fit):
    if not isfinite(steer):
        raise ValueError('Invalid steering angle')
    return int(clip(round(90-(steer-fit['intercept_rad'])/fit['gain_rad_per_code']), 50, 130))


def project(ranges, angle_min, increment, near=.05, far=12.):
    """ROS laser zero points backwards. The scanner is 28 cm ahead of the rear axle."""
    r = np.asarray(ranges, dtype=float)
    if (r.ndim != 1 or not r.size or not all(map(isfinite, (angle_min, increment, near, far)))
            or not 0 < near < far or not increment):
        raise ValueError('Invalid scan geometry')
    valid = np.isfinite(r) & (r >= near) & (r <= far)
    a = angle_min+pi+np.flatnonzero(valid)*increment
    return np.column_stack((.28+r[valid]*np.cos(a), r[valid]*np.sin(a)))


class FusionDriver(Driver):
    green_hits = 0
    # Start the bend up to 160 ms early at 5 Hz. The steering response
    # lags the command, and the requested first turn is already saturated.
    entry_lead_ticks = .8

    def __init__(self, weights, pitch_deg, cruise, *, field=False, lane_policy=None):
        super().__init__(weights, pitch_deg, cruise, field=field)
        self.choice = LaneChoice(lane_policy) if lane_policy is not None else None

    def lane_angle(self, rgb):
        if self.phase != 'lap_1' or self.outer:
            return super().lane_angle(rgb)
        base = self.arc.observe(rgb, self.last, first_lap=True)
        if self.choice is None:
            return base
        return self.choice.angle(self.arc.paint, base, self.last)

    def avoid(self, rgb, step):
        return early_pass(self, super().avoid(rgb, step))

    def green_ready(self, light):
        # Require two consecutive, unambiguous observations at policy rate.
        self.green_hits = self.green_hits+1 if light['green'] and not light['red'] else 0
        if self.green_hits < 2:
            return False
        self.green_hits = 0
        return True

    def update(self, rgb, points):
        if rgb.shape != (240,320,3) or rgb.dtype != np.uint8:
            raise ValueError('Expected RGB 320x240')
        self.points = points
        previous = self.steer
        super().update(rgb)
        self.steer = in_lane(self, previous)
        return self.steer, self.moving

    def cones(self, rgb):
        return cone_vision.fused(rgb, self.arc.pitch, self.steer, self.points)

    def parked(self, rgb):
        return park_vision.fused(rgb, self.arc.pitch, self.points)

    def sign_seen(self, light):
        # Small, partially clipped glyphs can swap 40/80. Require a ring
        # and a transverse line together, then use the observed event order.
        ring = light['sign_40'] or light['sign_80']
        if self.phase == 'zone' and self.zone_time < 2*FPS:
            return False
        return super().sign_seen(light) or (ring and light['line_m'] is not None)
