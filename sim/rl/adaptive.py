"""Exposure adaptation and image-only pitch estimation on the starting straight."""
from math import cos, pi, sin, tan

import cv2
import numpy as np

from sim.track.build import PITCH
from .vision import Localizer

HEIGHT = .2295
NOMINAL = .184729565


def stripes(rgb, *, start=.5):
    h, w, _ = rgb.shape
    f = h / (2 * tan(pi / 6))
    rows = np.arange(int(h * start) + 4, h, max(1, h // 120))
    lower = rgb[rows, :, :2]
    # Smooth across each scanline. Threshold adapts to exposure and paint.
    level = cv2.GaussianBlur(np.minimum(lower[:, :, 0], lower[:, :, 1]), (5, 1), 1.)
    _, mask = cv2.threshold(level, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    changes = np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)
    rid, begin = np.where(changes == 1)
    end = np.where(changes == -1)[1]
    valid = (begin > 0) & (end < w) & (end - begin >= 3)
    rid = rid[valid]
    v = (rows[rid] + .5 - h / 2) / f
    u = (w - begin[valid] - end[valid]) * .5 / f
    return v, u, (end[valid] - begin[valid]) / f


class Calibrated(Localizer):
    def __init__(self, pitch_prior=NOMINAL):
        super().__init__()
        self.pitch = self.pitch_prior = pitch_prior
        self.samples = []
        self.frames = 0

    def points(self, rgb):
        v, u, width = stripes(rgb)
        self.frames += 1
        if self.frames <= 8 and len(u) > 1:
            # Two stripe centres in one near-field row constrain the ground
            # projection scale. No access to the simulator camera transform.
            good = (np.diff(v) == 0) & (v[1:] > .25) & (v[1:] < .46)
            spacing = -np.diff(u)[good]
            slope = v[1:][good]
            value = HEIGHT * spacing / (PITCH * np.hypot(1., slope))
            pitch = np.arcsin(value.clip(-1., 1.)) - np.arctan(slope)
            usable = pitch[np.abs(pitch - self.pitch_prior) < .08]
            if len(usable) >= 5:
                self.samples.extend(usable)
                self.pitch = float(np.median(self.samples))
        return self.project(v, u, width)

    def project(self, v, u, width):
        z = HEIGHT / (sin(self.pitch) + v * cos(self.pitch))
        x = .252245 + z * (cos(self.pitch) - v * sin(self.pitch))
        keep = (width*z > .021) & (width*z < .10) & (x < 1.30)
        return x[keep], (u*z)[keep]
