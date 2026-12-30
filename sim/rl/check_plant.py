"""Validate the mission plant from MuJoCo rear-axle motion. No hardware or ROS.

Run without --recording for public synthetic step checks. For the in-sample
fit replay, use --recording data/rl/jetson/measure/drive-20261229-180238-785437.
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .drive import Car, HZ
from .field_dynamics import WHEELBASE, fit, scan_motion, serial
from .local_mission import DATA, FIT, FPS, Plant, domain
from .mission_path import rear

SEED = 91


class InstrumentedCar(Car):
    """Observe at the serial rate, even when the driver holds each request."""
    def advance(self, angle, speed):
        pose = super().advance(angle, speed)
        self.rows.append((*rear(pose), pose[-1]))
        return pose

    def trial(self, codes, *, stop_s=None):
        pose = self.start()
        self.rows = [(*rear(pose), pose[-1])]
        plant = Plant(SEED, 0.)
        for i, code in enumerate(codes):
            requested = FIT['intercept_rad']+(90-code)*FIT['gain_rad_per_code']
            plant.advance(self, requested, stop_s is None or i/FPS < stop_s)
        self.x, self.y, heading = np.asarray(self.rows).T
        self.heading = np.unwrap(heading)
        self.time = np.arange(len(heading))/HZ
        if not np.isclose(self.time[-1], len(codes)/FPS):
            raise ValueError('Driver and physics periods are inconsistent')

    def motion(self, mid, dt):
        """Express each interval in its initial rear-axle frame, like scan ICP."""
        lo, hi = mid-dt/2, mid+dt/2
        if lo.min() < -1e-9 or hi.max() > self.time[-1]+1e-9:
            raise ValueError('Interval outside the simulated episode')

        def delta(series):
            return np.interp(hi, self.time, series)-np.interp(lo, self.time, series)

        yaw = np.interp(lo, self.time, self.heading)
        v = (delta(self.x)*np.cos(yaw)+delta(self.y)*np.sin(yaw))/dt
        return v, delta(self.heading)/dt


def step(car, target):
    t = np.arange(8*FPS)/FPS
    car.trial(np.where(t < 3, 90, target), stop_s=6.)
    mid = (np.arange(len(car.rows)-1)+.5)/HZ
    speed, yaw = car.motion(mid, 1/HZ)
    angle = np.arctan2(WHEELBASE*yaw, np.maximum(speed, .001))
    straight = (mid > 1.25) & (mid < 3.)
    settled = (mid > 4.5) & (mid < 6.)
    a, b = np.median(angle[straight]), np.median(angle[settled])
    half = (mid > 3.) & (mid < 6.) & ((angle-a)/(b-a) >= .5) if abs(b-a) > .02 else None
    return dict(code=int(target), start_above_0_08_s=mid[speed > .08][0],
                straight_mps=np.median(speed[straight]), settled_mps=np.median(speed[settled]),
                equivalent_deg=np.degrees(b), curvature_per_m=np.tan(b)/WHEELBASE,
                steer_half_step_s=mid[half][0]-3 if half is not None else None,
                stop_below_0_009_s=mid[(mid > 6.) & (speed < .009)][0]-6,
                stop_travel_m=speed[mid > 6.].sum()/HZ)


def replay(car, folder):
    """Fit the simulated and measured responses to the very same serial writes."""
    t0, writes, codes, _ = serial(folder)
    mid, dt, vx, _, yaw, _, _ = scan_motion(folder, t0)
    requests = np.arange(int(np.ceil(writes[-1]*FPS))+1)/FPS
    held = codes[np.searchsorted(writes, requests, side='right')-1]
    car.trial(held)
    positive = mid-dt/2 >= 0
    sim_v, sim_yaw = car.motion(mid[positive], dt[positive])
    # Discard acceleration exactly as in field_dynamics.analyze.
    steady = mid[positive] >= 1.25
    use = mid >= 1.25
    t, durations = mid[use], dt[use]
    actual_k = yaw[use]/vx[use]
    sim_k = sim_yaw[steady]/sim_v[steady]
    actual, cmd = fit(t, durations, actual_k, writes, codes)
    simulated, _ = fit(t, durations, sim_k, writes, codes)
    resampled, _ = fit(t, durations, sim_k, requests, held)

    def rms(values):
        return np.sqrt(np.mean(values**2))

    observed = np.degrees(np.arctan(WHEELBASE*actual_k))
    predicted = np.degrees(np.arctan(WHEELBASE*sim_k))
    binned = []
    for group in DATA['observed_bins']:
        lo, hi = group['codes']
        mask = (np.rint(cmd) >= lo) & (np.rint(cmd) <= hi)
        if mask.any():
            binned.append(dict(codes=[lo, hi], pairs=int(mask.sum()),
                               measured_deg=np.median(observed[mask]),
                               simulated_deg=np.median(predicted[mask])))

    return dict(scans=len(mid)+1, steady_pairs=len(t), measured=actual,
                simulated_vs_original_serial=simulated,
                simulated_vs_held_requests=resampled,
                simulated_start_at_scan_resolution_s=mid[positive][sim_v > .08][0],
                speed_rmse_mps=rms(sim_v[steady]-vx[use]),
                yaw_rate_rmse_rad_s=rms(sim_yaw[steady]-yaw[use]),
                equivalent_angle_rmse_deg=rms(predicted-observed), binned=binned)


def check(recording=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(11)
    car = InstrumentedCar()
    try:
        # Set the same planar friction as in the default mission, without GL.
        mu = domain(SEED, 0.).friction
        surfaces = [car.model.geom('flat_floor').id] + [
            i for i, body in enumerate(car.model.geom_bodyid) if car.model.geom_group[i] == 2
            and car.model.body(body).name.endswith('_wheel')]
        if len(surfaces) != 7:
            raise ValueError('Expected six tires and the ground')
        car.model.geom_friction[surfaces, 0] = mu
        field = DATA['scan_registration']
        results = dict(mujoco=mj.__version__, driver_hz=FPS, motor_hz=HZ,
                       queue_ticks=len(Plant(SEED, 0.).queue), seed=SEED, friction=mu,
                       field_straight_mps=field['straight_mps_p10_p50_p90'][1],
                       field_turn_mps=field['turn_mps_p10_p50_p90'][1],
                       field_start_above_0_08_s=field['start_above_0_08_s'],
                       field_lag_ms=FIT['lag_ms'],
                       steps=[step(car, code) for code in (91, 84, 75, 67, 62, 57, 50)])
        if recording is not None:
            results['in_sample_replay'] = replay(car, recording)
        return results
    finally:
        car.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path)
    parser.add_argument('--out', type=Path, default=Path('data/rl/dynamics/plant_check.json'))
    args = parser.parse_args()
    data = check(args.recording)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(data)
