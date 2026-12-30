"""Estimate a short driving arc from paint and the preceding camera angle."""
from math import atan, cos, sin, tan

import numpy as np

from sim.track.build import LINE, PITCH
from .adaptive import HEIGHT, stripes

# Candidate curvatures in inverse metres for the rear-axle trajectory.
CURVATURE = np.linspace(-1.9, 1.9, 77)[:, None]


class Arc:
    def __init__(self, pitch, *, robust=False):
        self.robust = robust
        self.pitch = self.prior = pitch
        self.samples = []
        self.frames = 0

    def observe(self, rgb, previous):
        # Prevent black lens borders from dominating the floor/paint threshold.
        floor = 60
        if self.robust:
            # Adapt the clipping floor to exposure. A fixed floor turns bright
            # mat grains into spurious paint when only one boundary is visible.
            roi = rgb[rgb.shape[0]//3::3, ::3]
            level = np.minimum(roi[:, :, 0], roi[:, :, 1]).ravel()
            k = int(.98*len(level))
            floor = max(floor, int(.53*np.partition(level, k)[k]))
        v, u, width = stripes(np.maximum(rgb, floor), start=.32)
        if len(v) < 6:
            return None
        h, w = rgb.shape[:2]
        f = h * np.sqrt(3) / 2
        colors = rgb[np.int32(v*f+h/2), np.int32(w/2-u*f)].astype(float)
        yellow = np.minimum(colors[:, 0], colors[:, 1]) > colors[:, 2]*1.4
        if self.frames < 8:
            # Calibrate from paired paint on the starting straight, before
            # relying on single-sided observations through bends.
            self.frames += 1
            pairs = (np.diff(v) == 0) & (v[1:] > -.05) & (v[1:] < .32)
            spacing = -np.diff(u)[pairs]
            slope = v[1:][pairs]
            value = HEIGHT * spacing / (PITCH * np.hypot(1., slope))
            angles = np.arcsin(value.clip(-1., 1.)) - np.arctan(slope)
            self.samples.extend(angles[np.abs(angles - self.prior) < .11])
            if len(self.samples) >= 8:
                self.pitch = float(np.median(self.samples))

        z = HEIGHT / np.maximum(.01, sin(self.pitch) + v * cos(self.pitch))
        x = .252245 + .135 + z * (cos(self.pitch) - v * sin(self.pitch))
        y = u*z
        ok = (width*z > .48*LINE) & (width*z < 2.25*LINE) & (x < 1.08)
        if ok.sum() < 6:
            return None
        x, y, yellow = x[ok], y[ok], yellow[ok]
        # A point belongs to either concentric stripe. Yellow can only be
        # the right-hand boundary of the regular lane on the passing straight.
        d = PITCH/2
        reach = .5 * (x*x+y*y-d*d)
        offset = y - CURVATURE*reach
        error = np.abs(np.where(yellow, -offset, np.abs(offset)) - d)
        support = np.maximum(0., 1.-(error/.065)**2)
        prior = tan(previous)/.27
        score = support.sum(axis=1) / (1.+((CURVATURE[:, 0]-prior)/.48)**2)
        best = int(np.argmax(score))
        good = error[best] < .06
        if good.sum() < 6 or np.ptp(x[good]) < .045:
            return None
        side = np.where(offset[best, good] > 0, 1., -1.)
        curvature = np.median((y[good]-side*d)/reach[good])
        return atan(.27 * curvature)
