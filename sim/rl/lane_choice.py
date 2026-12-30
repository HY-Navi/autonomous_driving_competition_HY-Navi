"""First-lap lane hypotheses from current paint and steering history only."""
from math import atan

import numpy as np

from sim.track.build import PITCH


KIND = 'paint-residual-v1'
FEATURES = ('left_arc_delta', 'right_arc_delta', 'near_far_change',
            'previous_delta', 'white_span', 'recent_delta')


def coefficients(policy):
    if (not isinstance(policy, dict) or policy.get('kind') != KIND
            or policy.get('features') != list(FEATURES)):
        raise ValueError('Incompatible lane observation layout')
    w = np.asarray(policy.get('weights'), dtype=float)
    if w.shape != (len(FEATURES),) or not np.isfinite(w).all() or np.max(abs(w)) > 2:
        raise ValueError('Invalid lane policy weights')
    return w


def divider(rgb):
    """A field dash can saturate both R and G even with B above 210."""
    r, g, b = np.asarray(rgb, dtype=float).T
    val = np.minimum(r, g)
    return ((val > 100) & (abs(r-g) < 85)
            & ((val > 1.4*b) | ((val > 160) & (abs(r-g) < 55) & (val-b > 20))))


def outer_boundary(x, y, marked):
    """Identify a parallel white edge one lane beyond a coherent divider.

    Slope is measured in the camera's ground plane. Never discard an
    ambiguous boundary at a corner, or extrapolate far past visible paint.
    """
    u, v = x[marked], y[marked]
    if u.size < 6 or np.ptp(u) < .08:
        return np.zeros_like(marked)
    slope = (u-u.mean()) @ (v-v.mean()) / np.sum((u-u.mean())**2)
    origin = np.median(v-u*slope)
    if abs(slope) > 1.5 or np.max(abs(v-origin-slope*u)) > .02:
        return np.zeros_like(marked)
    separation = (origin+slope*x-y)/np.hypot(1., slope)
    parallel = (~marked & (x >= u.min()-.15) & (x <= u.max()+.15)
                & (abs(separation-PITCH) < .065))
    if parallel.sum() < 4 or np.ptp(x[parallel]) < .04:
        return np.zeros_like(marked)
    return parallel


def hypotheses(paint):
    """Fit both possible lane centres beside a chromatic divider."""
    if paint is None:
        return None
    x, y, rgb = paint
    marked = divider(rgb)
    if marked.sum() < 4 or np.ptp(x[marked]) < .04:
        return None
    d = PITCH / 2
    dx, dy = x[marked], y[marked]
    reach = (dx*dx + dy*dy - d*d)/2
    # Each candidate is a concentric circle. Neither is a fixed steering action.
    left = np.arctan(.27*(dy+d)/reach)
    right = np.arctan(.27*(dy-d)/reach)
    mid = np.median(dx)
    a = dy/reach
    far, near = a[dx > mid], a[dx <= mid]
    change = atan(.27*float(np.median(far))) - atan(.27*float(np.median(near))) if far.size else 0.
    # A fork opens the white boundaries wider than one ordinary lane.
    ordinary = y[~marked]
    spread = np.ptp(ordinary) if ordinary.size > 1 else 0.
    extra = max(0., min(.3, float(spread)-PITCH))
    return float(np.median(left)), float(np.median(right)), change, extra


class LaneChoice:
    """Small trainable residual on top of the existing camera arc estimate."""
    def __init__(self, policy):
        self.weights = coefficients(policy)
        self.recent = 0.

    def angle(self, paint, base, previous):
        arcs = hypotheses(paint) if base is not None else None
        if arcs is None:
            # No steering from memory alone. A missing lane stays missing.
            self.recent = 0.
            return base
        left, right, change, extra = arcs
        obs = (left-base, right-base, change, previous-base, extra, self.recent)
        correction = float(self.weights @ obs)
        # A zero residual must preserve the deployed camera estimate exactly.
        self.recent = min(.37, max(-.37, correction))
        angle = base + self.recent
        return angle
