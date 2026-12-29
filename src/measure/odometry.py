"""Estimate motion relative to one fixed, wide wall using the onboard scan."""
from dataclasses import dataclass
from math import atan2, cos, radians, sin, tau

import numpy as np


@dataclass(frozen=True)
class Wall:
    sensor_m: float  # Normal distance, not range along the centre beam
    rear_m: float
    yaw_rad: float   # Vehicle heading relative to the wall normal, left positive
    rms_m: float
    count: int
    span_m: float


FOV = radians(32)
MAX_YAW = radians(40)
TOL = .03


def fit_wall(ranges, angle_min, angle_increment, range_min=.12, range_max=12., offset_m=.28):
    """Robust orthogonal fit. The URDF has /scan zero pointing backwards."""
    d = np.asarray(ranges, dtype=float)
    if (d.ndim != 1 or not np.isfinite([angle_min, angle_increment, range_min,
                                        range_max, offset_m]).all()
            or not angle_increment or not 0 <= range_min < range_max or offset_m < 0):
        raise ValueError('invalid scan geometry')
    az = (angle_min + np.arange(d.size)*angle_increment) % tau - np.pi
    pick = (np.abs(az) <= FOV + 1e-8) & np.isfinite(d) & (d > range_min) & (d < range_max)
    rays = np.where(pick)[0]
    required = max(18, int(np.ceil(.60 * 2 * FOV / abs(angle_increment))))
    if rays.size < required:
        raise ValueError('insufficient forward returns')
    rays = rays[np.argsort(az[rays])]
    angles = az[rays]
    points = d[rays, None] * np.column_stack([np.cos(angles), np.sin(angles)])

    # Deterministic candidate lines from widely separated bearings. Isolated
    # obstacles and dropouts do not control the initial orthogonal regression.
    samples = np.linspace(0, len(points)-1, min(20, len(points)), dtype=int)
    i, j = np.triu_indices(len(samples), k=1)
    a, b = points[samples[i]], points[samples[j]]
    delta = b-a
    baseline = np.hypot(delta[:, 0], delta[:, 1])
    ok = baseline > .40
    if not ok.any():
        raise ValueError('wall too narrow')
    normals = delta[ok, ::-1] * [1., -1.] / baseline[ok, None]
    offsets = np.sum(a[ok]*normals, axis=1)
    residual = abs(normals @ points.T - offsets[:, None])
    mask = residual[np.argmax((residual <= TOL).sum(axis=1))] <= TOL
    required = max(required, int(np.ceil(.70*len(points))))
    for _ in range(4):
        if mask.sum() < required:
            raise ValueError('no dominant wall')
        support = points[mask]
        centre = support.mean(axis=0)
        _, _, vectors = np.linalg.svd(support-centre, full_matrices=False)
        n = vectors[-1]
        if n[0] < 0:
            n = -n
        distance = float(centre @ n)
        residual = abs(points @ n - distance)
        updated = residual <= TOL
        if np.array_equal(updated, mask):
            break
        mask = updated
    else:
        raise ValueError('unstable wall fit')
    yaw = atan2(-n[1], n[0])
    rms = float(np.sqrt(np.mean(residual[mask]**2)))
    span = float(np.ptp(support @ vectors[0]))
    if (distance <= 0 or abs(yaw) > MAX_YAW or rms > .015 or span < .65
            or angles[mask].min() > -radians(10) or angles[mask].max() < radians(10)):
        raise ValueError('unreliable wall geometry')
    return Wall(distance, distance + offset_m*cos(yaw), yaw, rms, len(support), span)


def motion(a, b):
    """Rear-axle signed travel and yaw change for a short constant-curvature arc."""
    if not all(np.isfinite([p.yaw_rad, p.rear_m]).all() and p.rear_m > 0
               and abs(p.yaw_rad) <= MAX_YAW for p in (a, b)):
        raise ValueError('wall poses outside valid range')
    turn = b.yaw_rad - a.yaw_rad
    if abs(turn) > radians(45):
        raise ValueError('wall direction jump')
    # Project the arc onto the fixed wall normal. The component parallel to
    # the wall is unobservable, so this assumes negligible lateral slip.
    half = turn / 2
    projection = cos(a.yaw_rad + half) * (sin(half) / half if half else 1.)
    return (a.rear_m - b.rear_m) / projection, turn
