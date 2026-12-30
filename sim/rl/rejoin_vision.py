"""Fit the pair of white stripes across the camera at the cone exit."""
from math import cos, sin, sqrt

import cv2
import numpy as np

from .adaptive import HEIGHT
from sim.track.build import PITCH

ANGLES = np.arange(.42, 1.93, .018)
NORMALS = np.column_stack((np.sin(ANGLES), -np.cos(ANGLES)))


def observe(rgb, pitch):
    """Return perpendicular distance from rear axle and left turn to lane tangent."""
    h, w = rgb.shape[:2]
    f = h*sqrt(3)/2
    ground = np.min(rgb[::2, ::2], axis=2)
    if np.ptp(ground) < 30:
        return None
    _, mask = cv2.threshold(np.maximum(ground, 65), 0, 1, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    i, j = np.where(mask)
    v = (2*i+.5-h/2)/f
    z = HEIGHT/np.maximum(.01, sin(pitch)+v*cos(pitch))
    x = .387245+z*(cos(pitch)-v*sin(pitch))
    y = (w/2-2*j-.5)*z/f
    keep = (x < 1.6) & (abs(y) < .6)
    if keep.sum() < 70:
        return None
    # Vote for both lines in metric camera coordinates. Restrict the score
    # to orientations supported by two parallel stripes of known separation.
    projected = NORMALS @ np.stack([x[keep], y[keep]])
    bins = np.int32(projected*200 + .5).clip(0, 399)
    votes = np.stack([np.bincount(row, minlength=400) for row in bins]).astype(np.float32)
    support = cv2.boxFilter(votes, -1, (9, 1), normalize=False)
    offset = round(PITCH*200)
    a, b = support[:, :400-offset], support[:, offset:]
    score = np.sqrt(a*b)
    score[:, :30] = 0
    angle, index = np.unravel_index(score.argmax(), score.shape)
    if min(a[angle,index], b[angle,index]) < 17:
        return None
    dist = (index+.5*offset)/200.
    return float(dist), float(ANGLES[angle])
