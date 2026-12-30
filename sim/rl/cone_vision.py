"""Estimate cone feet and steering from RGB, optionally with local laser returns."""
from math import atan, cos, sin

import cv2
import numpy as np

from .adaptive import HEIGHT

CAMERA_FROM_REAR = .387245
WHEELBASE = .27
BASE_RADIUS = .065
HALF_GATE = .315
# OpenCV hue units. Green cone samples in the field recordings cluster at
# 56–58, above the synthetic lime band. Keep the simulation default fixed.
SIM_GREEN_MAX = 54
FIELD_GREEN_MAX = 62


def _feet(mask, pitch):
    h, w = mask.shape
    f = h * np.sqrt(3) / 2  # 60° vertical camera FOV
    result = []
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(cv2.medianBlur(mask, 3))
    for i in range(1, count):
        x, y, dx, dy, area = map(int, boxes[i])
        # Reject tiny patches, round signal lamps and feet below the frame.
        if dy < .10*h or y+dy < .19*h or area < .001*h*w or y+dy == h:
            continue
        if dy < 1.2*dx and y != 0:
            continue
        base = labels[y+dy-max(3, int(.04*dy)):y+dy, x:x+dx]
        mid = x + np.where(base == i)[1].mean() + .5
        v = (y+dy-h/2)/f
        u = (w/2-mid)/f
        # Intersect the bottom pixel ray with the floor, then move from
        # the near rim of the cone to its centre.
        z = HEIGHT/max(.01, sin(pitch)+v*cos(pitch))
        forward = z*(cos(pitch)-v*sin(pitch)) + BASE_RADIUS
        lateral = u*(z+BASE_RADIUS*cos(pitch))
        result.append((float(forward+CAMERA_FROM_REAR), float(lateral)))
    return sorted(result)


def _steer(points, red_m, previous):
    if not points:
        return None
    x, y = points[0]
    if red_m is not None:
        # A red blockage marks the entrance. Aim inside the right row.
        x, y = min(points, key=lambda p: p[1])
    # With just one row visible its side is ambiguous through a bend.
    right = red_m is not None or previous > .05 or (not previous and y < 0)
    offset = -(HALF_GATE+.028) if right else HALF_GATE
    if len(points) >= 2 and red_m is None:
        x2, y2 = points[1]
        if x < .91 and .1 < x2-x < .42 and y2-y < -.14:
            # The visible row bends away to the right.
            offset = HALF_GATE
        elif abs(x2-x) < .17 and abs(y-y2) > .40:
            # Both gate markers visible at comparable range.
            offset = 0.
            x, y = (x+x2)/2, (y+y2)/2
    # Circular arc passing a signed lateral offset from the observed foot.
    angle = atan(2*WHEELBASE*(y-offset)/(x*x+y*y-offset*offset))
    if red_m is not None:
        angle *= max(0., min(1., (1.56-red_m)/.42))
    return max(-.42, min(.42, angle))


def observe(rgb, pitch, previous=0., *, field=False):
    """Use radians for downward pitch and previous wheel angle (left positive).

    Points are (forward, left) metres from the rear axle. Counts refer to
    visible colour components, which may merge under occlusion. Steering is
    undefined if no usable green feet are visible, including after the exit.
    field=True extends the hue range for the recorded vehicle camera.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 115, 72), (11, 255, 255)),
                         cv2.inRange(hsv, (170, 115, 72), (179, 255, 255)))
    upper = FIELD_GREEN_MAX if field else SIM_GREEN_MAX
    green = cv2.inRange(hsv, (32, 90, 68), (upper, 255, 255))
    reds = _feet(red, pitch)
    points = _feet(green, pitch)
    red_m = reds[0][0] if reds else None
    return dict(red=bool(reds), red_m=red_m, green=len(points),
                points=points, near_m=points[0][0] if points else None,
                angle=_steer(points, red_m, previous))


def _clusters(points):
    """Thin, compact returns at the height of the scanner, in rear-axle metres."""
    scan = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y = scan.T
    scan = scan[(x > .50) & (x < 2.36) & (abs(y) < 1.25)]
    if not len(scan):
        return
    # Sorting also joins the two halves of a forward object across the scan seam.
    scan = scan[np.argsort(np.arctan2(scan[:, 1], scan[:, 0]-.28))]
    split = np.flatnonzero(np.linalg.norm(np.diff(scan, axis=0), axis=1) > .045)+1
    for cloud in np.split(scan, split):
        if len(cloud) < 2 or np.linalg.norm(np.ptp(cloud, axis=0)) > .067:
            continue
        # The laser only intersects the narrow upper part of the cone.
        centre = cloud.mean(axis=0)
        ray = centre-(.28, 0.)
        xy = centre+.012*ray/np.linalg.norm(ray)
        yield float(xy[0]), float(xy[1])


def fused(rgb, pitch, previous, points):
    """Fuse compact returns with cone feet. Red paint alone cannot imply a blockage.

    The legacy 'green' count includes both colours of corridor markers. A
    positively matched green foot rules out the red blocker. Uncertain colour
    retains the geometric estimate, including on partly occluded cones.
    """
    # Contrast against the background across all three channels. Saturation
    # helps isolate feet on grey pavement regardless of the hue of the object.
    r, g, b = cv2.split(rgb)
    maximum, minimum = cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b)
    mask = cv2.inRange(maximum-minimum, 42, 255)
    feet = _feet(mask, pitch)
    visible = []
    blocked = []
    green_feet = None
    for x, y in _clusters(points):
        depth = (x-CAMERA_FROM_REAR)*cos(pitch)+HEIGHT*sin(pitch)
        if x < .595 or abs(y) > .77*depth+.04:
            continue
        match = min(feet, key=lambda p: (p[0]-x)**2+(p[1]-y)**2, default=None)
        matched = match is not None and (match[0]-x)**2+(match[1]-y)**2 < .095**2
        if matched:
            x = .75*x+.25*match[0]
            y = .75*y+.25*match[1]
        on_axis = abs(previous) < .08 and abs(y) < .16 and x > 1.05
        if on_axis and matched:
            if green_feet is None:
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                green_feet = _feet(cv2.inRange(hsv, (38, 85, 65), (87, 255, 255)), pitch)
            if any((u-match[0])**2+(v-match[1])**2 < .035**2 for u,v in green_feet):
                on_axis = False
        if on_axis:
            blocked.append(x)
        else:
            visible.append((x, y))
    visible.sort()
    red_m = min(blocked, default=None)
    return dict(red=bool(blocked), red_m=red_m, green=len(visible), points=visible,
                near_m=visible[0][0] if visible else None,
                angle=_steer(visible, red_m, previous))
