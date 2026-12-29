"""OT two-lap simulation. Simulator localization with RGB cues and lidar passing."""
import argparse
from collections import deque
from contextlib import nullcontext
import csv
from dataclasses import asdict, replace
import json
from math import cos, hypot, radians, sin
from pathlib import Path

import cv2
import numpy as np

from sim import scene
from sim.track.build import CHECKER_X, STOP_X
from .course import Lap
from .drive import HZ, Car
from .mission_path import (GAP, RED, corridor, passing, positions, pursue, rear,
                           road_gap, scan_lanes)
from .mission_scene import (CAR_HALF_X, CAR_HALF_Y, CONE_RADIUS, activate,
                            add_obstacles, is_collision)
from .mission_vision import detect
from .policy import command
from .stress import Pipeline
from .stress_run import read_weights
from .surface import Surface, SurfaceCamera, decorate

POLICY = Path(__file__).with_name('policy_surface.json')


def obstacle_gap(pose, cones, cars):
    """Conservative plan-view body box against cone bases and parked car boxes."""
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    x, y = x+.025*c, y+.025*s
    gap = float('inf')
    for u, v in cones:
        dx, dy = u-x, v-y
        gap = min(gap, hypot(max(0., abs(c*dx+s*dy)-.23),
                             max(0., abs(c*dy-s*dx)-.112))-CONE_RADIUS)
    for u, v in cars:
        dx, dy = u-x, v-y
        separation = max(abs(dx)-CAR_HALF_X-.23*abs(c)-.112*abs(s),
                         abs(dy)-CAR_HALF_Y-.23*abs(s)-.112*abs(c),
                         abs(c*dx+s*dy)-.23-CAR_HALF_X*abs(c)-CAR_HALF_Y*abs(s),
                         abs(c*dy-s*dx)-.112-CAR_HALF_X*abs(s)-CAR_HALF_Y*abs(c))
        gap = min(gap, separation)
    return gap


def run(seed, inner_first, width, out, video, policy=POLICY):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    # Fixed nominal layout for this geometry prototype. Keep optical and actuator variation.
    d = replace(Surface.sample(seed), dx_m=0., dy_m=0., dr_m=0., dw_m=0.)
    path, pairs = corridor()
    green = [p for *_, ends in pairs for p in ends]
    cars = positions(seed, inner_first)
    weights = read_weights(policy)
    if len(weights) != 5:
        raise ValueError('Five-parameter controller expected')

    def build(root):
        decorate(root)
        scene.add_static(root, scene.FIXTURES)
        # Leave the green lamp in the front camera's FOV at the stop.
        root.find(".//body[@name='traffic_light']").set('pos', '-1.63 2.44 .24')
        add_obstacles(root, green, RED, cars)

    car = Car(decorate=build)
    camera = SurfaceCamera(car.model, width)
    try:
        scene.set_signal(car.model, 'green')
        camera.reset(d)
        car.start(.6, d.start_m, radians(d.start_deg))
        context = nullcontext()
        if video:
            from .mission_video import MissionVideo
            context = MissionVideo(car, out/'mission.mp4', d, green, RED, cars)
        with context as record:
            result, trace = simulate(car, camera, weights, path, pairs, green, cars, record)
    finally:
        camera.close()
        car.close()
    result.update(domain=asdict(d), width=width, weights=weights, cars=cars, red=RED, green=green,
                  localization='simulator', layout='inner_first' if inner_first else 'outer_first')
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if trace:
        with (out/'trace.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=trace[0].keys())
            writer.writeheader()
            writer.writerows(trace)
    print(result['status'], result['total_s'], result['events'], flush=True)
    return result


def simulate(car, camera, weights, path, pairs, green, cars, record):
    lap = Lap(2)
    pipeline = Pipeline(camera.domain)
    history = deque([0.]*6, maxlen=6)
    trace, events = [], {}
    pose = car.pose()
    speed = 0.
    status = 'timeout'
    active = stopped = released = returned = False
    brake = False
    hits = dict(red_light=0, green_light=0, red_cone=0, green_cones=0)
    next_pair = 0
    seen = [None, None]
    bypass = None
    zone = None
    min_gap = min_obstacle = float('inf')
    last_x = pose[0]
    for tick in range(160*HZ):
        t = tick/HZ
        x, y, yaw = pose
        rx, ry = rear(pose)
        gate = lap.gate
        # The lap-one car must clear both parking slots before they can be occupied.
        if gate == 3 and rx > 1.70 and not active:
            activate(car.model, car.data)
            scene.set_signal(car.model, 'red')
            active = True
            events['blockers_raised'] = t
        camera.update_scene(car.data)
        rgb = camera.render()
        # Latch only fresh observations in the relevant spatial window.
        approaching = gate == 4 and y > 1.75 and x < 1.15
        if approaching and not released:
            cues = detect(rgb)
            for key, value in cues.items():
                if key != 'red_light' and 'signal_changed' not in events:
                    continue
                success = value >= 2 if key == 'green_cones' else bool(value)
                hits[key] = hits[key]+1 if success else 0
                if hits[key] >= 2:
                    events.setdefault(key, t)
            if x < -.28 and 'red_light' not in events:
                status = 'red_not_seen'
                break
            if x <= -.635:
                brake = True
            if brake and speed < .009 and not stopped:
                if not (CHECKER_X+.05 < x-.255 and x+.205 < STOP_X-.0175):
                    status = 'stop_outside_box'
                    break
                stopped = True
                events.update(stop=t, stop_x=x)
            if stopped and t-events['stop'] >= 1.6 and 'signal_changed' not in events:
                events['signal_changed'] = t
                scene.set_signal(car.model, 'green')
            if 'green_light' in events and 'red_cone' in events and 'green_cones' in events:
                released = True
                events['restart'] = t
            if stopped and not released and t-events['stop'] > 4.:
                status = 'missing_camera_cue'
                break
        if gate >= 5 and not released:
            status = 'stop_missed'
            break
        if released and not returned:
            if next_pair < len(pairs):
                u, v, heading, _ = pairs[next_pair]
                dx, dy = rx-u, ry-v
                if dx*cos(heading)+dy*sin(heading) >= 0:
                    if hypot(dx, dy) > GAP-CONE_RADIUS:
                        status = 'cone_gate_missed'
                        break
                    next_pair += 1
                    events[f'pair_{next_pair}'] = t
            if y < -.51:
                if next_pair != len(pairs) or road_gap(pose) <= 0:
                    status = 'reentry_failed'
                    break
                returned = True
                events['rejoined'] = t
        if returned and y < -1.58 and -2.82 < x < .1 and None in seen and tick%3 == 0:
            current = scan_lanes(car.model, car.data, pose)
            for i, value in enumerate(current):
                if value is not None and seen[i] is None:
                    seen[i] = value
                    events[f'lidar_{i+1}'] = t
            if seen[0] is not None and bypass is None:
                bypass = passing(seen[0])
        if returned and y < -1.55:
            for i, (cx, cy) in enumerate(cars):
                if last_x <= cx < x:
                    if abs(y-cy) < .23:
                        status = 'pass_failed'
                        break
                    events[f'pass_{i+1}'] = t
            if status == 'pass_failed':
                break
        bay = returned and y < -1.55 and -2.78 < x < 2.76
        if bay and x >= -2.27 and (bypass is None or (x > -.65 and seen[1] != 1-seen[0])):
            status = 'blockers_unresolved'
            break
        if gate >= 8 and 'zone_in' not in events:
            events['zone_in'] = t
        if gate == 8 and last_x > STOP_X >= x and y > 1.7:
            events['zone_out'] = t
            zone = t-events['zone_in']
            if zone < 20.:
                status = 'speed_zone_short'
                break

        angle = None
        target = 12.
        phase = 'LAP 1'
        if not released:
            if approaching and 'red_light' in events:
                phase = 'STOPPED' if stopped else 'RED LIGHT'
                target = 0. if brake else min(12., max(2.8, (x+.635)*42))
        elif not returned:
            phase, target = 'CONE GATES', 7.
            angle, deviation = pursue(path, pose, .335)
            if deviation > .20:
                status = 'corridor_exit'
                break
        elif gate < 8:
            phase, target = 'REJOIN', 8.
            if bay and bypass is not None and -2.51 < x < 2.49:
                phase, target = 'LANE CHANGE', 6.6
                angle, _ = pursue(bypass, pose, .31)
            elif x > 2.49:
                phase, target = 'APPROACH 40', 8.
        else:
            phase, target = ('SPEED ZONE', 5.7) if zone is None else ('FINISH', 10.)
        if angle is None:
            angle = command(weights, pose, history, speed)
        gap = obstacle_gap(pose, green+[RED] if active else green, cars if active else [])
        min_obstacle = min(min_obstacle, gap)
        margin = gap if released and not returned else min(gap, road_gap(pose, bay))
        min_gap = min(min_gap, margin)
        if is_collision(car.model, car.data) or gap <= 0:
            status = 'obstacle_contact'
            break
        if margin <= 0:
            status = 'lane_exit'
            break
        if lap.finish is not None:
            if not (returned and zone is not None and None not in seen and 'restart' in events
                    and 'pass_1' in events and 'pass_2' in events):
                status = 'mission_incomplete'
                break
            status = 'complete'
        trace.append(dict(t=t, x=x, y=y, yaw=yaw, gate=gate, phase=phase, active=active,
                          speed_mps=speed, steer_rad=pipeline.angle, margin_m=margin,
                          obstacle_gap_m=gap, pose_error_m=0.,
                          zone_s=zone if zone is not None else t-events['zone_in'] if gate>=8 else None))
        if record:
            record(car, trace, rgb)
        if status == 'complete':
            break
        action = float(np.clip(angle, -.42, .42))
        new = car.advance(pipeline.apply(action), target)
        speed = hypot(new[0]-x, new[1]-y)*HZ
        lap.update(pose, new, (tick+1)/HZ)
        history.append(action)
        pose, last_x = new, x
    car.data.ctrl[:] = 0.
    result = dict(status=status, total_s=t, gate_times_s=lap.times, gates=lap.gate,
                  events=events, passed_pairs=next_pair, required_pairs=len(pairs),
                  lidar_lanes=seen, speed_zone_s=zone, min_obstacle_m=min_obstacle,
                  min_margin_m=min_gap, end_x=x, end_y=y,
                  lap_times_s=[b-a for a,b in zip(lap.times[::4], lap.times[4::4])],
                  elapsed_s=lap.finish-lap.start if status=='complete' else None)
    return result, trace


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=180001)
    parser.add_argument('--width', type=int, choices=(320,640), default=320)
    parser.add_argument('--outer-first', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy', type=Path, default=POLICY)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    result = run(args.seed, not args.outer_first, args.width, args.out, args.video, args.policy)
    raise SystemExit(0 if result['status']=='complete' else 1)
