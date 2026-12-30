"""Local path selection for edge obstacles and offset parked cars.

Never authorizes motion or replaces PathGuard. Metres from the rear axle.
"""
from math import atan, isfinite, tan

import numpy as np

from sim.track.build import BLACK, LINE, PITCH
from src.vehicle.path_guard import (FRONT, FRONT_LOOKAHEAD_M, HALF_WIDTH, MAX_DELAY,
                                    PADDING, REAR, STEP, WHEELBASE,
                                    car_surfaces, footprint_gap, housings)
from .lane_choice import divider, outer_boundary
from .local_policy import FPS


def _corridor(paint, reach, occluded_side=0):
    """Fit straight paint, rejecting outliers where a cone overlaps a stripe."""
    if paint is None:
        return None
    x, y, rgb = paint
    yellow = divider(rgb)
    lines = []
    for side in (-1, 1):
        mask = abs(y-side*PITCH/2) < .092
        if side > 0 and yellow[mask].sum() >= 3:
            return None
        if mask.sum() < 6 or np.ptp(x[mask]) < .14 or x[mask].max() < reach:
            if side == occluded_side:
                lines.append(None)
                continue
            return None
        u, v = x[mask], y[mask]
        for _ in range(2):
            slope = float((u-u.mean()) @ (v-v.mean()) / np.sum((u-u.mean())**2))
            intercept = float(np.median(v-slope*u))
            keep = abs(v-slope*u-intercept) <= .012
            u, v = u[keep], v[keep]
            if len(u) < 6 or np.ptp(u) < .14:
                break
        if (abs(slope) > .13 or len(u) < 6 or np.ptp(u) < .14 or u.max() < reach):
            if side == occluded_side:
                lines.append(None)
                continue
            return None
        lines.append((slope, intercept))
    # During a confirmed pass the near cone may hide its own stripe.
    # The opposite boundary (the direction of travel) must still be seen.
    if lines[0] is None:
        a, b = lines[1]
        lines[0] = (a, b-PITCH)
    if lines[1] is None:
        a, b = lines[0]
        lines[1] = (a, b+PITCH)
    (a, b), (c, d) = lines
    if abs(c-a) > .05 or abs(d-b-PITCH+.8*(c-a)) > .025:
        return None
    return lines


def _inside(lines, poses):
    x, y, yaw = poses.T
    c, s = np.cos(yaw), np.sin(yaw)
    for (m, b), side in zip(lines, (-1, 1)):
        for end in (REAR, FRONT):
            offset = side*(m*(x+end*c)+b-y-end*s)
            if np.any(offset < HALF_WIDTH*abs(c+m*s) + LINE/2 + .008):
                return False
    return True


def _arc(distance, previous, steer):
    # During the actuator lag the preceding command still determines yaw.
    s = np.linspace(0., distance, 41)
    delay = np.minimum(s, .30*.28)
    yaw = (delay*tan(previous) + (s-delay)*tan(steer))/WHEELBASE
    mid = .5*(yaw[1:]+yaw[:-1])
    return np.column_stack((np.r_[0., np.cumsum(np.cos(mid)*s[1])],
                            np.r_[0., np.cumsum(np.sin(mid)*s[1])], yaw))


def in_lane(driver, previous):
    """Track a feasible lateral offset until the whole car clears an edge object."""
    last = getattr(driver, '_edge_hit', None)
    driver._edge_hit = None
    angle = driver.steer
    if (driver.phase != 'lap_1' or not driver.moving or driver.lost
            or abs(angle) > .13 or abs(previous) > .20):
        return angle
    xy = driver.points
    nearby = xy[(xy[:, 0] >= -.30) & (xy[:, 0] <= 1.15) & (abs(xy[:, 1]) < .68)]
    if not len(nearby):
        return angle
    u, v = nearby.T
    edge = nearby[(u > REAR-PADDING) & (u < 1.02) & (abs(v) < .265)]
    if not len(edge):
        return angle
    x, y = edge[np.argmin(edge[:, 0])]
    stamp = getattr(driver, 'sweep_stamp', driver.frames)
    tracked = (last is not None and last[0]+1 == driver.frames and .005 < last[1]-x < .09
               and abs(last[2]-y) <= .05 and last[2]*y > 0 and stamp > last[3])
    lines = _corridor(driver.arc.paint, min(.90, max(.78, x)), np.sign(y) if tracked else 0)
    if lines is None or (not tracked and x <= FRONT):
        return angle
    driver._edge_hit = (driver.frames, x, y, stamp)
    if not tracked:
        return angle
    slope, origin = np.mean(lines, axis=0)
    # Intersect free lateral intervals in the observed lane. Include the
    # entire body and the base of the cone as it moves toward the rear.
    allowance = BLACK/2-HALF_WIDTH-.008
    lo, hi = -allowance, allowance
    hulls = car_surfaces(nearby)
    for points, pad in ((edge, PADDING), (hulls, .015)):
        offset = points[:,1]-slope*points[:,0]-origin
        need = HALF_WIDTH+pad+.015
        if (offset <= 0).any():
            lo = max(lo, float(offset[offset <= 0].max())+need)
        if (offset > 0).any():
            hi = min(hi, float(offset[offset > 0].min())-need)
    if lo > hi or lo <= 0 <= hi:
        return angle
    shift = min(hi, max(lo, 0.))
    look = .42
    candidate = atan(2*WHEELBASE*(origin+shift+look*slope)/look**2)
    candidate = max(-.18, min(.18, candidate))
    poses = _arc(FRONT_LOOKAHEAD_M, previous, candidate)
    if (not _inside(lines, poses) or footprint_gap(edge, poses) <= PADDING
            or footprint_gap(hulls, poses) <= .015):
        return angle
    driver.cues['edge_avoid'] = dict(x=float(x), y=float(y), steer=candidate, offset=shift)
    return candidate


def _local_path(poses, camera_ns, middle):
    """Express the predicted scanner-frame poses in the image-time axle frame."""
    index = max(0, min(len(poses)-1, round((camera_ns-middle)*1e-9/STEP)))
    x, y, yaw = poses[index]
    c, s = np.cos(yaw), np.sin(yaw)
    xy = (poses[index:, :2]-(x, y)) @ np.array(((c, -s), (s, c)))
    return np.column_stack((xy, poses[index:, 2]-yaw))


def steer_around(guard, driver, now, camera_ns, requested):
    """Use the onboard predictor to choose a safer curvature before a hard stop.

    The output is a steering code only. The caller owns the motion permission,
    deadline checks and independent braking check. No phase or speed override.
    """
    if (driver.lost or not driver.moving or not len(guard.points)
            or driver.phase not in ('lap_1', 'cone_gates', 'rejoin', 'passing',
                                    'approach_40', 'zone')):
        return requested
    shifting = driver.phase in ('rejoin', 'passing') and driver.shift is not None
    gates = driver.phase == 'cone_gates'
    # At a gate or during a shift the reference already leads through a
    # manoeuvre. Limit corrections to that manoeuvre's local corridor.
    if gates and not driver.cues.get('points'):
        return requested
    travel = .30 if shifting or gates else .42
    gap, reference = guard.preview(now, requested, travel)
    # While unwinding a lane change, the front corner can sweep sideways
    # for a whole decision interval before the next steering request acts.
    # Reserve that motion early rather than waiting for near-zero clearance.
    reserve = .010
    if shifting:
        steer = guard.trim+(90-requested)*guard.gain
        reserve += FRONT * driver.velocity * abs(tan(steer)) / (FPS*WHEELBASE)
    if gap >= reserve-.004:
        return requested
    lines = None
    if not (shifting or gates):
        if driver.outer:
            return requested
        lines = _corridor(driver.arc.paint, FRONT+travel)
        if lines is None:
            return requested

    def inside(path):
        if lines is not None:
            return _inside(lines, _local_path(path, camera_ns, guard.middle))
        # Bound departure of both ends of the car from the intended path,
        # including during the steering reversal of a lane change.
        turn = abs(path[:,2]-reference[:,2])
        deviation = np.linalg.norm(path[:,:2]-reference[:,:2], axis=1)
        return np.max(deviation+np.hypot(FRONT, HALF_WIDTH)*turn) <= (.085 if shifting else .060)

    # Slip/steering sensitivity and one more motor tick of response delay.
    # Risk is evaluated on the *same* raw scan for all hypotheses.
    variants = ((.92, MAX_DELAY+STEP), (1.08, guard.delay))
    best, best_gap, best_cost = requested, gap, float('inf')
    for change in (2, 4, 7, 10, 14, 19, 25, 32, 40):
        for code in (requested-change, requested+change):
            if not 50 <= code <= 130:
                continue
            if (shifting or gates) and (90-code)*(90-requested) < 0:
                continue
            margin, path = guard.preview(now, code, travel)
            if margin <= max(0., gap) or not inside(path):
                continue
            for response, delay in variants:
                other, path = guard.preview(now, code, travel, response=response, delay=delay)
                margin = min(margin, other)
                if margin <= 0 or not inside(path):
                    margin = -1.
                    break
            if margin <= max(0., gap) or not guard.admissible(now, code):
                continue
            cost = change + 900*max(0., reserve-margin)
            if cost < best_cost:
                best, best_gap, best_cost = code, margin, cost
        if best_cost <= change:
            break
    if best != requested:
        driver.cues['path_avoid'] = dict(requested=requested, selected=best,
                                         gap_m=gap, predicted_m=best_gap)
    return best


def _adjacent_lane(paint):
    """The lane camera is mirrored on the outer lane, so the divider is on the right."""
    if paint is None:
        return False
    x, y, rgb = paint
    marked = divider(rgb)
    if not marked.any() or abs(np.median(y[marked])+PITCH/2) > .06:
        return False
    return bool(outer_boundary(x, y, marked).any())


def _supported(points, x, y, side, turn, half, paint):
    """Check the legal adjacent lane and both arcs before starting a new shift."""
    xy = np.asarray(points, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        return False
    # Require the same cylindrical shape used by PathGuard in addition to
    # the camera cue. The centre of the housing is .344 m ahead of the rear.
    if not any(abs(h.x-.344-x) < .025 and abs(h.y-y) < .025
               for h in housings(xy, far=2.6)):
        return False
    # Distant walls need not be in range when the camera directly observes
    # the divider and the parallel outer stripe. Always check the actual
    # returns on the passing side and sweep both body arcs below.
    u, v = xy[:, 0], side*xy[:, 1]
    quadrant = (u >= .28) & (v >= 0)
    bearings = np.sort(np.degrees(np.arctan2(v[quadrant], u[quadrant]-.28)))
    if np.diff(np.r_[0., bearings, 90.]).max() > 2 and not _adjacent_lane(paint):
        return False
    # A second parked car may return only its scanner, .311 m from the rear.
    if np.any(quadrant & (u <= x+.448+.311) & (v <= PITCH+BLACK/2+.095)):
        return False

    # Nominal symmetric two-pulse shift. Include a straight 30 ms*10 delay
    # at .28 m/s and sample the full body through at least the first 20 cm.
    lag = .30*.28
    s = np.linspace(0., lag+2*half, 81)
    arc = np.maximum(s-lag, 0.)
    yaw = side*tan(turn)/WHEELBASE * np.minimum(arc, 2*half-arc)
    mid = .5*(yaw[1:]+yaw[:-1])
    dx = np.r_[0., np.cumsum(np.cos(mid)*s[1])]
    dy = np.r_[0., np.cumsum(np.sin(mid)*s[1])]
    if s[-1] < FRONT_LOOKAHEAD_M or abs(dy[-1]-side*PITCH) > .08:
        return False
    for end in (REAR, FRONT):
        centre = side*(dy+end*np.sin(yaw))
        extent = HALF_WIDTH*abs(np.cos(yaw))
        if np.any(centre-extent < -BLACK/2) or np.any(centre+extent > PITCH+BLACK/2):
            return False
    poses = np.column_stack((dx, dy, yaw))
    local = xy[(u >= -.30) & (u <= x+.448) & (abs(v) < .8)]
    return (footprint_gap(local, poses) > PADDING
            and footprint_gap(car_surfaces(local), poses) > .015)


def early_pass(driver, angle):
    """Catch a car outside the trained 19 cm centre gate but overlapping our side.

    Require two consecutive, consistent detections on a straight. Only shift
    *away* from the obstacle within the two-lane bay. On insufficient evidence
    leave the original steering and independent emergency stop in control.
    """
    previous = getattr(driver, '_edge_car', None)
    driver._edge_car = None
    if (driver.phase not in ('rejoin', 'passing') or driver.shift is not None
            or driver.passed >= 2 or driver.lost or not abs(angle) < .02):
        return angle
    hit = driver.cues.get('park')
    if hit is None or driver.park is None:
        return angle
    x, y = hit
    start, turn, half = driver.w[8:11]
    side = 1 if driver.outer else -1
    # Same projection as Driver.avoid. The adjacent ORDA is .19 m wide.
    offset = -side*(y-1.32*x*angle)
    if (not isfinite(x) or x != driver.park or not 1.15 <= x <= min(start+.08, 1.8)
            or not .19 <= offset < HALF_WIDTH+.095+.015 or not 0 < turn <= .34
            or not .4 < half < .65
            or not _supported(driver.points, x, y, side, turn, half, driver.arc.paint)):
        return angle
    stamp = getattr(driver, 'sweep_stamp', driver.frames)
    driver._edge_car = (driver.frames, side, x, y, stamp)
    if (previous is None or x > start or previous[0]+1 != driver.frames or previous[1] != side
            or not .005 < previous[2]-x < .09 or abs(previous[3]-y) > .04
            or stamp <= previous[4]):
        return angle
    driver.bias = 0.
    driver.shift = driver.distance
    driver.cues['edge_pass'] = True
    return side*turn
