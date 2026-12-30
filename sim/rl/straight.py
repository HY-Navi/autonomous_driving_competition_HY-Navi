"""Local straight-line throttle selection. No map, timer or global position."""
from math import isfinite

import numpy as np

from .obstacle_path import _corridor

BASE, MAXIMUM = 98, 110
DEFAULT_WEIGHTS = (.020, .035, .90)
BOUNDS = ((.009, .045), (.020, .080), (.81, 1.035))


class StraightSpeed:
    """Require consecutive camera and scan observations before ramping up."""
    def __init__(self, limit=MAXIMUM, weights=None):
        if type(limit) is not int or not BASE <= limit <= MAXIMUM:
            raise ValueError('Expected straight speed code 98 to 110')
        self.limit = limit
        self.weights = tuple(DEFAULT_WEIGHTS if weights is None else weights)
        if len(self.weights) != 3 or not all(isfinite(w) and lo <= w <= hi
                for w, (lo, hi) in zip(self.weights, BOUNDS)):
            raise ValueError('Invalid straight-line policy')
        self.hits = 0
        self.last_scan = None
        self.code = 90

    def _clear(self, driver):
        if driver.phase not in ('lap_1', 'approach_40') or driver.lost or driver.outer:
            return False
        if driver.shift is not None or driver.sign or driver.line is not None:
            return False
        cues = driver.cues
        if any(cues.get(k) for k in ('red','green','sign_40','sign_80','edge_avoid','path_avoid')):
            return False
        if cues.get('line_m') is not None:
            return False
        steer, slope, reach = self.weights
        if abs(driver.steer) > steer:
            return False
        # The opposite lane, bends and partial views must not look straight
        # by virtue of the wheels being momentarily centred.
        lines = _corridor(driver.arc.paint, reach)
        if lines is None or max(abs(m) for m, _ in lines) > slope:
            return False
        if abs(lines[0][1]+lines[1][1]) > .070:
            return False
        # Include the possible hidden rear of a parked car. Lack of a
        # return does not itself request a stop.
        x, y = driver.points.T
        return not np.any((x > .12) & (x < 1.75) & (abs(y) < .32))

    def update(self, driver, paired=True):
        stamp = getattr(driver, 'sweep_stamp', driver.frames)
        if (self.limit > BASE and driver.moving and paired and stamp != self.last_scan
                and self._clear(driver)):
            self.hits += 1
        else:
            self.hits = 0
        self.last_scan = stamp
        if not driver.moving:
            self.code = 90
        elif self.hits < 3:
            self.code = BASE
        else:
            self.code = min(self.limit, self.code+3)
        return self.code
