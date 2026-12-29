"""Image-only projection check for a stationary car between two straight lines."""
import numpy as np

from sim.rl.adaptive import Calibrated, HEIGHT, stripes
from sim.track.build import LINE, PITCH


class StartingStraight(Calibrated):
    """Estimate effective pitch assuming nominal camera height and field of view.

    The simulator's narrow pitch prior is not valid for every mounted camera.
    Require paired paint stripes with consistent geometry across image rows.
    This estimate is for stationary diagnostics only, not a lens calibration.
    """
    def points(self, rgb):
        v, u, width = stripes(rgb)
        self.frames += 1
        left = np.flatnonzero((np.diff(v) == 0) & (u[:-1] > 0) & (u[1:] < 0))
        right = left + 1
        spacing = u[left] - u[right]
        # On the starting straight the ratio of stripe width to centre spacing
        # is nearly invariant to distance, pitch and focal length.
        expected = spacing * LINE / PITCH
        paired = ((np.abs(width[left]/expected - 1) < .5)
                  & (np.abs(width[right]/expected - 1) < .5))
        slope = v[left]
        sine = HEIGHT * spacing / (PITCH * np.hypot(1., slope))
        angles = np.arcsin(sine.clip(0., 1.)) - np.arctan(slope)
        usable = paired & (sine < 1.) & (angles > 0.)
        if usable.sum() >= 12:
            pitch = float(np.median(angles[usable]))
            # Require support over a vertical span, not just a single marking.
            good = usable & (np.abs(angles - pitch) < .03)
            if (good.sum() >= 12 and np.ptp(slope[good]) >= .20
                    and (not self.samples or abs(pitch - self.pitch) < .03)):
                if len(self.samples) < 8:
                    self.samples.append(pitch)
                    self.pitch = float(np.median(self.samples))
                indices = np.concatenate((left[good], right[good]))
                return self.project(v[indices], u[indices], width[indices])
        return np.empty(0), np.empty(0)
