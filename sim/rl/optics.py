"""Camera mount, radial lens distortion and moving image-space light patches."""
from math import radians, tan

import cv2
import mujoco as mj
import numpy as np

from .domain import Camera
from .drive import HZ


def radial_map(width, height, fovy, k1):
    """Sample undistorted pinhole pixels at the inverse of r_d=r*(1+k1*r²)."""
    f = height / (2 * tan(radians(fovy) / 2))
    cx, cy = (width-1)/2, (height-1)/2
    yy, xx = np.indices((height, width), dtype=np.float32)
    rd = np.hypot(xx-cx, yy-cy) / f
    # Only the monotone branch has a unique preimage. Crop rays outside
    # the rendered frustum instead of reflecting paint into the frame.
    limit = np.sqrt(-1/(3*k1)) if k1 < 0 else 2.
    r = np.linspace(0, limit, 4096)
    distorted = r * (1 + k1*r*r)
    scale = np.interp(rd, distorted, 1 / (1 + k1*r*r), right=100.).astype(np.float32)
    return cv2.convertMaps(cx + (xx-cx)*scale, cy + (yy-cy)*scale, cv2.CV_16SC2)


class Optics(Camera):
    def __init__(self, model, width):
        super().__init__(model, width)
        self.origin = model.cam_pos[self.index].copy()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        base = data.body('base_link').xmat.reshape(3, 3)
        mount = data.xmat[model.cam_bodyid[self.index]].reshape(3, 3)
        self.up = mount.T @ base[:, 2]

    def reset(self, domain):
        super().reset(domain)
        self.model.cam_pos[self.index] = self.origin + domain.height_m * self.up
        h, w = self.noise.shape[:2]
        self.maps = radial_map(w, h, self.model.cam_fovy[self.index], domain.k1)
        rng = np.random.default_rng([domain.seed, 48901])
        self.patches = []
        for shadow, peak, sx, sy in (
            (True, domain.shadow, rng.uniform(.21, .36), rng.uniform(.06, .12)),
            (False, domain.glare, rng.uniform(.06, .17), rng.uniform(.025, .075)),
        ):
            rx, ry = round(2.7*sx*w), round(2.7*sy*h)
            y, x = np.ogrid[-ry:ry+1, -rx:rx+1]
            shape = ((x + y*rng.uniform(-1., 1.))/(sx*w))**2 + (y/(sy*h))**2
            alpha = peak * np.exp(-.5*shape)
            mask = np.rint(255 * (1-alpha if shadow else alpha)).astype(np.uint8)
            mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            self.patches.append((shadow, mask, rng.uniform(.16, .84),
                                 rng.uniform(3., 6.)*HZ, rng.random()))

    def illuminate(self, rgb):
        """Move a soft shadow and a specular spot down the image over time."""
        h, w = rgb.shape[:2]
        for shadow, mask, centre, period, phase in self.patches:
            mh, mw = mask.shape[:2]
            t = (phase + self.tick/period) % 1
            x = round(w*centre - mw/2)
            y = round(.36*h - mh + (.64*h+mh)*t)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x+mw), min(h, y+mh)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = rgb[y0:y1, x0:x1]
            part = mask[y0-y:y1-y, x0-x:x1-x]
            if shadow:
                cv2.multiply(roi, part, dst=roi, scale=1/255)
            else:
                cv2.add(roi, part, dst=roi)
        return rgb

    def render(self):
        self.tick += 1
        if self.rng.random() < self.domain.drop:
            self.dropped += 1
            return np.zeros(self.noise.shape, np.uint8)
        rgb = self.illuminate(self.renderer.render())
        rgb = cv2.remap(rgb, *self.maps, cv2.INTER_LINEAR)
        cv2.setRNGSeed(int(self.rng.integers(2**31)))
        cv2.randn(self.noise, (0.,)*3, (self.domain.sigma,)*3)
        return cv2.add(rgb, self.noise, dtype=cv2.CV_8U)
