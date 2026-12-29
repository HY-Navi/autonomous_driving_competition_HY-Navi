"""Steer from visible boundary arcs in one front image. No map or odometry."""
from math import atan, cos, sin

import numpy as np

from .adaptive import HEIGHT, stripes
from sim.track.build import LINE, PITCH


def steering_code(angle, *, vehicle=False):
    if vehicle:
        # Experimental field gain. The motor worker slews every packet by at most 15.
        return 90 - max(-40, min(40, round(150*angle)))
    # Provisional practice-car scale, restricted to ten codes each side.
    return 90 - max(-10, min(10, round(1.25*angle/.039)))


def steer_frame(rgb, pitch=np.deg2rad(27.16)):
    v, u, width = stripes(rgb, start=.32)
    z = HEIGHT / np.maximum(.01, sin(pitch) + v * cos(pitch))
    x = .252245 + .135 + z * (cos(pitch) - v * sin(pitch))
    y = u*z
    valid = (width*z > .55*LINE) & (width*z < 2.0*LINE) & (x < 1.05)
    h,w = rgb.shape[:2]
    f = h*np.sqrt(3)/2
    colors = rgb[np.int32(v*f+h/2), np.int32(w/2-u*f)].astype(float)
    yellow = (np.minimum(colors[:,0], colors[:,1]) > colors[:,2]*1.4) & valid
    passing = yellow.sum() >= 4 and np.ptp(x[yellow]) > .04
    if passing:
        valid = yellow
    x, y = x[valid], y[valid]
    if not passing and (len(x) < 10 or np.ptp(x) < .09):
        return None
    # Each visible stripe should follow a circle concentric with the rear
    # axle's trajectory. Fit either edge using its tangent in the ground plane.
    d = PITCH/2
    if passing:
        return atan(.27 * np.median(2*(y+d)/(x*x+y*y-d*d)))
    candidates = []
    for side in (-1, 1):
        # Curvature to reach each paint point with half a lane of clearance.
        curvature = 2*(y-side*d)/(x*x+y*y-d*d)
        # On a curve, the inside stripe may be clipped. Require a consistent
        # normal direction from the slope of the visible boundary itself.
        for k in np.arange(-1.5, 1.51, .10):
            residual = y - side*d - k*.5*(x*x+y*y-d*d)
            good = np.abs(residual) < .045
            if good.sum() < 8 or np.ptp(x[good]) < .09:
                continue
            slope = np.polyfit(x[good], y[good], 1)[0]
            tangent = np.arctan(slope)
            error = abs(tangent - np.arctan2(k*x[good].mean(), 1.-k*y[good].mean()))
            if error < .42:
                candidates.append((good.sum()/(1+error*5), np.median(curvature[good])))
    if not candidates:
        return None
    return atan(.27 * max(candidates)[1])
