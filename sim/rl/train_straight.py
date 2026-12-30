"""Paired ARS on simulated straight-to-corner transitions. No hardware I/O."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from math import cos, hypot, pi, sin
from pathlib import Path

import numpy as np

from sim.track.build import START_Y
from . import local_mission as env
from .course import HALF_AXLE
from .fusion_policy import LANE_POLICY, FusionDriver, read_policy
from .lane_env import LaneRoad, init_worker, reference
from .local_policy import FPS
from .mission_path import rear
from .straight import StraightSpeed
from .train_racing import save

INITIAL = (.020, .035, .90)
LOW = (.009, .020, .810)
HIGH = (.045, .080, 1.035)
NOISE = (.009, .015, .058)
# Simulator assumptions only. No longitudinal measurements at speed code 110.
ENTRY_LIMIT = .28
SIDES = ('start', 'bay', 'left', 'right')


def reset(road, side, seed):
    """Place the rear axle on a straight, with the next corner in front."""
    u = np.random.default_rng([seed, 25161]).uniform
    a, b, r, y0 = road.a, road.b, road.radius, road.center_y
    x, y, direction = dict(start=(-a, y0+b+r, pi), bay=(a, y0-b-r, 0.),
                           left=(-a-r, y0-b, -pi/2), right=(a+r, y0+b, pi/2))[side]
    distance = u(2.85, 3.45) if side in ('start', 'bay') else u(1.55, 1.82)
    offset, yaw = u(-.022, .022), direction+u(-.035, .035)
    x += HALF_AXLE*cos(yaw)-distance*cos(direction)-offset*sin(direction)
    y += HALF_AXLE*sin(yaw)-distance*sin(direction)+offset*cos(direction)
    return env.car.start(x, y-START_Y, yaw-pi), distance


def rollout(job):
    weights, limit, seed, side, scale, top = job
    car, camera = env.car, env.camera
    domain = env.domain(seed, scale)
    road = LaneRoad(domain)
    road.apply(car.model, camera.renderer)
    camera.reset(replace(domain, drop=0.))
    env.scene.set_signal(car.model, 'green', colours=env.scene.lamp_colours(seed))
    pose, distance = reset(road, side, seed)
    env.fusion_scene.apply(car, seed)
    rng = np.random.default_rng([seed, 871])
    plant = env.Plant(seed, scale, top_speed=top)
    policy = read_policy(LANE_POLICY)
    driver = FusionDriver(policy['weights'], policy['profile']['pitch_deg'], policy['cruise_mps'],
                          lane_policy=policy.get('lane_policy'))
    driver.change('lap_1')
    planner = StraightSpeed(limit=limit, weights=weights)
    entered = entry_code = last_fast = None
    progress = error = peak = 0.
    codes = Counter()
    _, _, tangent = reference(road, pose)
    status = 'timeout'
    overlap = fast_in_curve = 0
    for tick in range(1, 145):
        camera.update_scene(car.data)
        driver.sweep_stamp = tick
        steer, moving = driver.update(camera.render(), env.fusion_scene.scan(car, rng, scale))
        code = planner.update(driver, paired=True)
        if driver.lost or not moving or code == 90 or driver.phase != 'lap_1':
            status = 'lane_lost' if driver.lost else 'interrupted'
            break
        codes[int(code)] += 1
        x, y = rear(pose)
        pose = plant.advance(car, steer, moving, speed_code=code)
        u, v = rear(pose)
        speed = FPS*hypot(u-x, v-y)
        peak = max(peak, speed)
        progress += (u-x)*cos(tangent)+(v-y)*sin(tangent)
        offset, heading, tangent = reference(road, pose)
        error += abs(offset)
        if code > 98:
            last_fast = distance-progress
            fast_in_curve += int(progress >= distance)
        if entered is None and progress >= distance:
            entered, entry_code = speed, int(code)
        margin = road.clearance(pose)
        overlap = overlap+1 if margin <= 0 else 0
        if plant.contact or env.yellow_crossed(pose, road) or margin < -.035 or overlap > FPS:
            status = 'contact' if plant.contact else 'lane_exit'
            break
        # Require a full quarter turn, not just touching the tangent point.
        if progress >= distance+road.radius*pi/2:
            if abs(offset) > .06 or abs(heading) > .18:
                status = 'off_target'
            elif fast_in_curve or entered > ENTRY_LIMIT:
                status = 'late_slowdown'
            else:
                status = 'complete'
            break
    car.data.ctrl[:] = 0.
    seconds = tick/FPS
    mae = error/max(1, sum(codes.values()))
    score = (4*progress-seconds-55*mae-40*max(0., (entered or 0.)-ENTRY_LIMIT)
             - fast_in_curve - 30*(status != 'complete'))
    return dict(seed=seed, side=side, scale=scale, assumed_top_mps=top, ticks=tick,
                status=status, score=score, duration_s=seconds, progress_m=progress,
                mean_error_m=mae, peak_mps=peak, entry_mps=entered, entry_code=entry_code,
                last_fast_before_curve_m=last_fast, fast_in_curve=fast_in_curve,
                code_histogram=dict(codes), straight_m=distance)


def cases(first, n, top):
    return [(first+i, SIDES[i%4], (0., .50, 1.)[i%3], top*(1., .85, 1.15)[(i//3+i)%3])
            for i in range(n)]


def evaluate(pool, weights, jobs, limit=110):
    rows = list(pool.map(rollout, [(weights, limit, *j) for j in jobs]))
    ok = [r for r in rows if r['status']=='complete']
    reached = [r for r in rows if r['entry_mps'] is not None]
    return dict(statuses=dict(Counter(r['status'] for r in rows)), completed=len(ok),
                score=float(np.mean([r['score'] for r in rows])),
                mean_complete_s=sum(r['duration_s'] for r in ok)/len(ok) if ok else None,
                max_entry_mps=max((r['entry_mps'] for r in reached), default=None),
                code110_runs=sum(110 in r['code_histogram'] for r in rows),
                rows=rows)


def train(pool, args):
    rng = np.random.default_rng(args.seed)
    valid = cases(4110000, 12, args.top_speed)
    test = cases(4120000, 24, args.top_speed)
    initial = evaluate(pool, INITIAL, valid)
    best, weights = initial, np.asarray(INITIAL)
    history, steps = [], 0
    for epoch in range(args.epochs):
        directions = rng.standard_normal((args.pairs, len(weights)))
        noise = np.asarray(NOISE)*(.4**(epoch/args.epochs))
        jobs = []
        for i, direction in enumerate(directions):
            index = epoch*args.pairs+i
            trial = (4100000+index, SIDES[index%4], float(rng.random()),
                     args.top_speed*float(rng.uniform(.85, 1.15)))
            for sign in (1, -1):
                proposal = np.clip(weights+sign*noise*direction, LOW, HIGH)
                jobs.append((proposal.tolist(), 110, *trial))
        rows = list(pool.map(rollout, jobs))
        steps += sum(r['ticks'] for r in rows)
        scores = np.asarray([r['score'] for r in rows]).reshape(-1, 2)
        gradient = np.clip(scores[:,0]-scores[:,1], -5., 5.) @ directions
        proposal = np.clip(weights+noise*gradient/max(1e-8, np.linalg.norm(gradient)), LOW, HIGH)
        result = evaluate(pool, proposal.tolist(), valid)
        if (result['completed'], result['score']) > (best['completed'], best['score']):
            weights, best = proposal, result
        history.append(dict(epoch=epoch+1, weights=proposal.tolist(), steps=steps,
                            trials=rows, validation=result))
        save(args.out/'history.json', history)
        print(epoch+1, steps, best['completed'], best['mean_complete_s'], weights, flush=True)
    report = dict(scope='Simulation only. Code 110 speed is assumed. No transport loss or '
                        'mission watchdogs. Each episode runs from rest through one corner.',
                  seed=args.seed, epochs=args.epochs, pairs=args.pairs, training_ticks=steps,
                  steering_sha256=sha256(LANE_POLICY.read_bytes()).hexdigest(),
                  top_mps=args.top_speed, entry_limit_mps=ENTRY_LIMIT, initial=list(INITIAL),
                  weights=weights.tolist(), validation_initial=initial, validation_selected=best)
    for name, theta, limit in [('fixed98', INITIAL, 98), ('initial110', INITIAL, 110),
                                ('selected110', weights.tolist(), 110)]:
        result = evaluate(pool, theta, test, limit)
        report[name] = result
        print(name, {k:v for k,v in result.items() if k!='rows'}, flush=True)
    save(args.out/'report.json', report)
    save(args.out/'mission.json', dict(read_policy(LANE_POLICY),
         straight_weights=report['weights'], straight_training_ticks=steps,
         steering_sha256=report['steering_sha256']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--pairs', type=int, default=6)
    p.add_argument('--seed', type=int, default=28059)
    p.add_argument('--top-speed', type=float, default=.56)
    p.add_argument('--out', type=Path, default=Path('data/rl/straight/train'))
    args = p.parse_args()
    if (min(args.workers, args.epochs, args.pairs)<1 or args.epochs*args.pairs>10000
            or not np.isfinite(args.top_speed) or args.top_speed<=env.CRUISE):
        p.error('Invalid trial count or assumed top speed')
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        train(pool, args)
