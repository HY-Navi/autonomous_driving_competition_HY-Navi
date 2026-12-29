"""Metric map for the OT illustration. Only used for the separate mission experiment."""
from math import acos, atan2, cos, hypot, pi, sin

import numpy as np

from sim import scene
from sim.track.build import BLACK, CENTER_Y, PITCH, START_Y
from .course import A, B, EDGES, HALF_AXLE, R, distance

LOW = CENTER_Y - B - R
LEFT = -A-R
RED = (-2.47, START_Y)
GAP = .315


def rear(pose):
    x, y, yaw = pose
    return x-HALF_AXLE*cos(yaw), y-HALF_AXLE*sin(yaw)


def corridor():
    """A 90-degree left, then a tangent S bend into the left straight."""
    turn_x, first, radius = -1.19, .76, .86
    angle = acos(1 - (turn_x-first-LEFT)/(2*radius))
    x, y, a = turn_x, START_Y, pi
    points = [(u, y, a) for u in np.arange(.1, turn_x, -.008)]
    for r, theta in [(first, pi/2), (-radius, -angle), (radius, angle)]:
        for da in np.linspace(0, theta, 166, endpoint=False):
            points.append((x+r*(sin(a+da)-sin(a)), y+r*(cos(a)-cos(a+da)), a+da))
        x, y, a = x+r*(sin(a+theta)-sin(a)), y+r*(cos(a)-cos(a+theta)), a+theta
    points.extend((x, v, a) for v in np.arange(y, -.9, -.008))
    pairs = []
    for i in range(len(points)):
        u, v, heading = points[i]
        if pairs and hypot(u-pairs[-1][0], v-pairs[-1][1]) < .267:
            continue
        ends = [(u-s*GAP*sin(heading), v+s*GAP*cos(heading)) for s in (-1, 1)]
        # The same green cones must leave the regular lap-one lane unobstructed.
        if all(distance(*p) < -.284 for p in ends):
            pairs.append((u, v, heading, ends))
    if len(pairs) < 4:
        raise ValueError('Invalid cone corridor')
    return np.array(points)[:, :2], pairs


def positions(seed, inner_first):
    rng = np.random.default_rng([seed, 787])
    return [(s*.96 + rng.uniform(-.055, .055),
             LOW if (s < 0) == inner_first else LOW-PITCH) for s in (-1, 1)]


def passing(first):
    """Shift to the open lane, exchange sides between cars, then merge."""
    if first not in (0, 1):
        raise ValueError('No valid initial blockage')
    x = np.linspace(-2.95, 2.7, 901)

    def change(lo, hi):
        return .5 - .5*np.cos(np.pi*np.clip((x-lo)/(hi-lo), 0, 1))

    initial = 1-first
    lateral = (initial*change(-2.50, -1.38)
               + (first-initial)*change(-.575, .575) - first*change(1.34, 2.46))
    return np.column_stack([x, LOW-PITCH*lateral])


def pursue(path, pose, look=.35):
    """Pure pursuit with a rear-axle reference on the two off-centre sections."""
    x, y = rear(pose)
    yaw = pose[2]
    diff = path - (x, y)
    r2 = (diff**2).sum(axis=1)
    near = int(r2.argmin())
    further = np.flatnonzero(r2[near:] >= look*look)
    idx = near + int(further[0]) if len(further) else len(path)-1
    dx, dy = diff[idx]
    cross = dy*cos(yaw) - dx*sin(yaw)
    return atan2(4*HALF_AXLE*cross, max(r2[idx], .01)), float(r2[near]**.5)


def road_gap(pose, bay=False):
    x, y, a = pose
    c, s = cos(a), sin(a)
    points = [(x+c*u-s*v, y+s*u+c*v) for u, v in EDGES]
    return min(BLACK/2 - .001 - (max(v-LOW, LOW-PITCH-v) if bay and abs(u) < 2.57
                               else abs(distance(u, v))) for u, v in points)


def scan_lanes(model, data, pose):
    """Classify forward laser returns in the two halves of the passing bay."""
    n = 1080
    scans = scene.lidar_ranges(model, data, beams=n, max_m=5.)
    keep = np.isfinite(scans)
    x, y, yaw = pose
    angle = yaw+np.pi+np.flatnonzero(keep)*(2*np.pi/n)
    u = x+.145*cos(yaw)+scans[keep]*np.cos(angle)
    v = y+.145*sin(yaw)+scans[keep]*np.sin(angle)
    hits = []
    for sign in (-1, 1):
        region = (sign*u > .45) & (sign*u < 1.55)
        counts = [np.count_nonzero(region & (np.abs(v-centre) < .143))
                  for centre in (LOW, LOW-PITCH)]
        hits.append(int(np.argmax(counts)) if max(counts) >= 2 and min(counts) == 0 else None)
    return hits
