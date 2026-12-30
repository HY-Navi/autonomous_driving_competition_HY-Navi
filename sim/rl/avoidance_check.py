"""Short guarded MuJoCo straightaways. No hardware or recorded observations."""
import argparse
from collections import Counter, deque
from dataclasses import replace
from hashlib import sha256
import json
from math import cos, sin
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from sim.track.build import START_Y
from . import local_mission as env
from .drive import Car, HZ
from .fusion_policy import DEFAULT
from .guarded_mission import Guarded
from .lane_env import fully_out
from .local_policy import FPS
from .mission import obstacle_gap
from .mission_path import rear
from .mission_scene import CONE_RADIUS
from .road import Road
from .surface import SurfaceCamera


OUT = Path('data/rl/lane_choice/avoid_runs')
PROFILES = {  # floor/tire friction, left and right steering gain, combined lag (s)
    'nominal': (.95, 1., 1., .220),
    'low_grip': (.50, .95, 1.08, .285),
    'high_grip': (1.30, 1.05, .92, .155),
}


class Trial(Guarded):
    """Preserve the standard scan clock and callbacks except explicit faults."""
    omitted = 0
    synthetic = 0

    def rays(self):
        scan = super().rays()
        if self.case == 'all_inf':
            scan.ranges = np.full_like(scan.ranges, np.inf)
            self.synthetic += 1
        return scan

    def laser(self, tick):
        if self.case == 'drop_one' and tick == 48:
            self.omitted += 1
            return
        super().laser(tick)


class MeasuredCar(Car):
    """Sample the referee at each 30 Hz tick, including coast after a stop."""
    def advance(self, angle, speed):
        before = self.pose()
        pose = super().advance(angle, speed)
        x, y = rear(before)
        u, v = rear(pose)
        self.slip = max(self.slip, HZ*abs((v-y)*cos(before[2])-(u-x)*sin(before[2])))
        self.margin = min(self.margin, self.road.clearance(pose))
        self.exited |= bool(fully_out(self.road, pose))
        if self.cones:
            self.gap = min(self.gap, obstacle_gap(pose, self.cones, []))
        return pose


def run(car, camera, policy, seed, profile, case, offset):
    mu, left, right, lag = PROFILES[profile]
    domain = replace(env.domain(seed, 0.), friction=mu)
    car.road = Road(domain)
    car.road.apply(car.model, camera.renderer)
    camera.reset(domain)
    env.scene.set_signal(car.model, 'green', colours=env.scene.lamp_colours(seed))
    start = 1.80
    car.start(start)
    car.slip, car.margin, car.exited, car.gap = 0., 1., False, float('inf')
    car.cones = [] if offset is None else [(.40, START_Y-offset)]  # heading toward -X
    for i in range(len(env.GREEN)):
        index = car.model.body(f'mission_green_{i}').mocapid[0]
        car.data.mocap_pos[index] = (*car.cones[0], 0.) if i == 0 and car.cones else (0., 0., -.6)
    mj.mj_forward(car.model, car.data)
    plant = env.Plant(seed, 0.)
    plant.left, plant.right, plant.delay = left, right, lag
    plant.queue = deque([(90, 90)]*(round(lag*HZ)-3))
    guard = Trial(car, camera, env.fusion_weights(policy), seed, 0., policy=policy)
    guard.case = case
    driver = guard.adapter.driver
    trace = []
    status = 'timeout'
    with guard:
        for _ in range(14*FPS):
            camera.update_scene(car.data)
            rgb = camera.render()
            try:
                code, moving = guard.command(rgb)
                trace.append(dict(t=guard.tick/HZ, x=car.pose()[0], left_m=START_Y-car.pose()[1],
                                  code=code, moving=moving, steer_rad=driver.steer,
                                  edge_hit=getattr(driver, '_edge_hit', None) is not None,
                                  correction=driver.cues.get('path_avoid') or driver.cues.get('edge_avoid'),
                                  coverage=guard.adapter.guard.coverage_reason))
                plant.advance(car, driver.steer, moving, guard=guard)
            except RuntimeError as exc:
                status, guard.failure = 'protection_stop', str(exc)
                break
            if plant.contact or car.gap <= 0 or car.exited:
                break
            if start-car.pose()[0] >= 2.0:
                status = 'complete'
                break
        guard.held = guard.adapter.stop()
        before_stop = car.gap if car.cones else None
        for _ in range(FPS):
            plant.advance(car, 0., False)
        if plant.contact or car.gap <= 0:
            status = 'contact'
        elif car.exited:
            status = 'lane_exit'
    codes = [p['code'] for p in trace]
    return dict(case=case, profile=profile, status=status, cone_left_m=offset, friction=mu,
                left_gain=left, right_gain=right, lag_s=lag, peak_rear_lateral_mps=car.slip,
                min_clearance_m=car.gap if car.cones else None, min_before_stop_m=before_stop,
                min_lane_margin_m=car.margin, lane_exit=car.exited,
                contact=bool(plant.contact or car.gap <= 0), mujoco_contact=bool(plant.contact),
                synthetic_inf_raycasts=guard.synthetic, omitted_callbacks=guard.omitted,
                code_min=min(codes, default=None), code_max=max(codes, default=None),
                edge_ticks=sum(p['edge_hit'] for p in trace),
                avoidance_ticks=sum(p['correction'] is not None for p in trace),
                guard=guard.report(), trace=trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=DEFAULT)
    p.add_argument('--seed', type=int, default=1100000)
    p.add_argument('--offset', type=float, default=.17, help='Cone centre from lane centre, metres')
    p.add_argument('--profile', choices=PROFILES, help='Run one dynamics profile')
    p.add_argument('--case', choices=('clear', 'left', 'right', 'centre', 'all_inf', 'drop_one'),
                   action='append', help='Limit to one or more cases')
    p.add_argument('--out', type=Path, default=OUT/'report.json')
    args = p.parse_args()
    if not 0 < args.offset < .112+CONE_RADIUS:
        p.error('Choose an edge cone overlapping the 11.2 cm half-width plus 6.5 cm base')
    cv2.setNumThreads(1)
    car = MeasuredCar(decorate=env.build_random)
    camera = SurfaceCamera(car.model, 320)
    rows = []
    try:
        for profile in ([args.profile] if args.profile else PROFILES):
            for case, offset in [('clear', None), ('left', args.offset), ('right', -args.offset),
                                 ('centre', 0.), ('all_inf', None), ('drop_one', None)]:
                if args.case and case not in args.case:
                    continue
                row = run(car, camera, args.policy, args.seed, profile, case, offset)
                rows.append(row)
                print(profile, case, row['status'], row['min_clearance_m'], row['edge_ticks'],
                      row['avoidance_ticks'], row['code_min'], row['code_max'],
                      row['guard']['failure'], flush=True)
    finally:
        camera.close()
        car.close()
    report = dict(seed=args.seed, policy_sha256=sha256(args.policy.read_bytes()).hexdigest(),
                  scope='2 m practice lap_1 straight, RGB renders at 320x240, real adapter preflight '
                        'with repeated starting image, neutral coast 1 s after each case. all_inf '
                        'replaces every 1080-ray scan with +inf on an empty lane. drop_one omits '
                        'one callback at 1.6 s. Friction changes are not calibrated slip. No hardware.',
                  statuses=dict(Counter(r['status'] for r in rows)), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
