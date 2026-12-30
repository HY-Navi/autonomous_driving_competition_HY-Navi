"""Estimate rear bumper position from RGB alone or RGB and laser returns."""
from math import cos, sin, sqrt

import cv2
import numpy as np


def observe(rgb, pitch):
    """Return rear-axle-relative metres (forward, left), or None without a car."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB')
    h, w = rgb.shape[:2]
    f = h * sqrt(3) / 2
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb[:h//2], (3, 3), .6), cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (95, 80, 60), (128, 255, 255))
    # Separate the two silhouettes and remove thin blue fragments.
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(blue)

    def slope(v):
        return (sin(pitch)+v*cos(pitch))/(cos(pitch)-v*sin(pitch))

    candidates = []
    for i in range(1, count):
        _, y, width, height, area = map(int, boxes[i])
        if height < .083*h or y > .25*h or area < .002*h*w or not .4 < width/height < 2.4:
            continue
        # Estimate distance from the vertical angular span of the blue cabin.
        # The rear face sits 0.274 m ahead of the vehicle's rear bumper.
        top = (y-h/2)/f
        bottom = (y+height-h/2)/f
        depth = .19 / (slope(bottom) - slope(top))
        # The upper cabin is 19 cm wide, before the skirts extend rearwards.
        v = y + max(3, height//5)
        xs = np.where(labels[v] == i)[0]
        if xs.size < 5:
            continue
        centre = .5*(xs[0]+xs[-1]+1)
        bearing = (w/2-centre)/(f*cos(pitch)-(v+.5-h/2)*sin(pitch))
        # Oblique views expose the near skirt as well as the cabin.
        # These metre offsets are calibrated to the blue ORDA silhouette.
        depth += .09 + .115*min(1., abs(bearing)/.18)
        lateral = bearing*(depth+.06)
        candidates.append((float(depth+.252245+.135-.274), float(lateral)))
    return min(candidates, default=None)


def _housing(rgb, pitch, x, y):
    """Check the dark lidar housing above the cab at a projected laser hit."""
    h, w = rgb.shape[:2]
    f = h*sqrt(3)/2
    # Camera is .387 m ahead of the rear axle. Aim just below the .26 m
    # scan plane, where the upper housing is still visible in the image.
    forward = x+.031-.387245
    down = .2295-.246
    depth = forward*cos(pitch)+down*sin(pitch)
    u = w/2 - f*y/depth
    v = h/2 + f*(down*cos(pitch)-forward*sin(pitch))/depth
    r = max(3, round(.052*f/depth))
    if not (0 <= u < w and -r < v < h):
        return False
    patch = rgb[max(0, round(v)-r):round(v)+r+1,
                max(0, round(u)-r):round(u)+r+1]
    return (patch.size > 0 and np.ptp(patch) >= 40
            and np.count_nonzero(patch.max(2) < 78) >= max(4, r*r*.20))


def fused(rgb, pitch, points):
    """Estimate the ORDA rear bumper from camera and rear-axle-relative XY metres.

    The .26 m scan cuts the other ORDA's small lidar housing, not its whole
    body. Confirm its bearing in the image. Fall back to RGB when the scan
    misses the housing. No return here implies no claim about free space.
    """
    camera = observe(rgb, pitch)
    xy = np.asarray(points, dtype=float)
    if not xy.size:
        return camera
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError('Expected rear axle (forward, left) point pairs')
    x, y = xy.T
    xy = xy[(x > .91) & (x < 2.6) & (abs(y) < .80)]
    if len(xy) < 3:
        return camera
    # Sort in the forward sector to join returns straddling the scan seam.
    xy = xy[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]-.28))]
    split = np.flatnonzero(np.sum(np.diff(xy, axis=0)**2, axis=1) > .04**2)+1
    candidates = []
    for group in np.split(xy, split):
        if len(group) < 3:
            continue
        width = np.linalg.norm(group[-1]-group[0])
        # At the same height a simulated cone is only 31 mm across.
        if not .036 < width < .102 or np.ptp(group[:, 0]) > .08:
            continue
        x = float(group[:, 0].min())
        y = float(np.median(group[:, 1]))
        # The nearest point on the ORDA laser housing is .311 m forward
        # of the rear bumper. A straight passing bay assumes parallel cars.
        rear = x-.311
        paired = (camera is not None and abs(camera[0]-rear) < .30
                  and abs(camera[1]-y) < .12)
        if paired or _housing(rgb, pitch, x, y):
            candidates.append((rear, y))
    return min(candidates) if candidates else camera
