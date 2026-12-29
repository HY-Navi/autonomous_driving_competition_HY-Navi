"""Matched camera rollouts with randomized track geometry and latency."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from contextlib import nullcontext
from functools import partial
import json
from math import hypot, isfinite, pi, radians
from multiprocessing.util import Finalize
from pathlib import Path

import cv2

from sim.track.build import START_Y
from .adaptive import Calibrated, NOMINAL
from .course import A, Lap
from .drive import Car, HZ
from .optics import Optics
from .road import Road
from .stress import Pipeline, Stress, command
from .surface import Surface, read_field_profile

PREVIOUS = Path(__file__).with_name('policy_domain.json')


def init_worker(width, surface=False):
    global car, camera, scenario
    cv2.setNumThreads(1)
    if surface:
        from .surface import SurfaceCamera, decorate
        scenario = Surface
        car = Car(decorate=decorate)
        camera = SurfaceCamera(car.model, width)
    else:
        scenario = Stress
        car = Car()
        camera = Optics(car.model, width)
    Finalize(camera, camera.close, exitpriority=10)


def rollout(weights, seed, short=False, record=None, laps=1):
    return run_domain(weights, scenario.sample(seed), short, record, laps)


def run_domain(weights, d, short=False, record=None, laps=1, *, pitch_prior=NOMINAL):
    if short and laps != 1:
        raise ValueError('A partial training segment cannot span multiple laps')
    road = Road(d)
    road.apply(car.model, camera.renderer)
    camera.reset(d)
    x = -A + .96 if short else .6
    pose = car.start(x, road.start_y - START_Y + d.start_m, radians(d.start_deg))
    tracker = Calibrated(pitch_prior)
    tracker.pose = (x, START_Y, pi)
    pipeline = Pipeline(d)
    history = deque([0.]*6, maxlen=6)
    lap = Lap(laps)
    splits, margins = [], []
    lap_min = float('inf')
    score = 0.
    trace = []
    smallest = road.clearance(pose)
    limit = 230 if short else HZ*60*laps
    status = 'timeout'
    for tick in range(limit+1):
        margin = road.clearance(pose)
        smallest = min(margin, smallest)
        if margin <= 0:
            status = 'lane_exit'
            break
        if tick == limit and lap.finish is None:
            status = 'segment' if short else 'timeout'
            break
        camera.update_scene(car.data)
        rgb = camera.render()
        estimate = tracker.observe(rgb)
        if estimate is None:
            status = 'vision_lost'
            break
        if lap.start is not None:
            lap_min = min(lap_min, margin)
            # Credit a crossing only after the lane and camera checks for that tick.
            if lap.gate == 5 + 4*len(splits):
                splits.append(lap.times[-1] - lap.times[-5])
                margins.append(lap_min)
                lap_min = margin
        if record is not None:
            trace.append(dict(t=tick/HZ, gate=lap.gate, margin_m=margin, x=pose[0],
                              y=pose[1], yaw=pose[2], steer_rad=pipeline.angle,
                              offset_m=road.distance(*pose[:2]),
                              pose_error_m=hypot(estimate[0]-pose[0], estimate[1]-pose[1])))
            record(car, trace, rgb)
        if lap.finish is not None:
            status = 'complete'
            break
        action = command(weights, estimate, history, tracker.speed)
        applied = pipeline.apply(action)
        tracker.predict(action)
        new = car.advance(applied)
        lap.update(pose, new, (tick+1)/HZ)
        # The critic-free search only sees simulator truth through rewards.
        if short:
            move = hypot(new[0]-pose[0], new[1]-pose[1])
            score += (move/.016 + 12*margin - (road.distance(*pose[:2])/.05)**2
                      - 2*max(0., 1-margin/.025)**2 - 8*(action-history[-1])**2)
        history.append(action)
        pose = new
    car.data.ctrl[:] = 0.
    if short:
        return score + (1600*smallest if status == 'segment' else -100), tick, status == 'segment'
    details = {}
    if laps > 1:
        details.update(laps_requested=laps, laps_completed=len(splits), lap_times_s=splits,
                       lap_min_margin_m=margins, gate_times_s=lap.times)
    return dict(domain=asdict(d), status=status, gates=lap.gate, **details,
                total_s=tick/HZ, lap_s=lap.finish-lap.start if status == 'complete' else None,
                min_margin_m=smallest, end_x=pose[0], end_y=pose[1],
                dropped=camera.dropped, length_m=road.length)


def episode(job, *, profile=None):
    weights, seed, video, laps = job
    domain = Surface.sample(seed, profile) if profile is not None else scenario.sample(seed)
    prior = radians(profile['pitch_deg']) if profile is not None else NOMINAL
    context = nullcontext()
    if video:
        from .video import Video
        Road(domain).apply(car.model, camera.renderer)
        camera.reset(domain)
        context = Video(car, video, domain=domain, laps=laps)
    with context as record:
        return run_domain(weights, domain, record=record, laps=laps, pitch_prior=prior)


def read_weights(path):
    values = json.loads(path.read_text())['weights']
    if len(values) not in (4, 5) or not all(map(isfinite, values)):
        raise ValueError('Invalid weights')
    return values


def evaluate(policy, out, seed, count, workers, width, video, surface=False, laps=1, field_profile=None):
    if field_profile is not None and not surface:
        raise ValueError('--field-profile requires --surface')
    profile = read_field_profile(field_profile) if field_profile is not None else None
    weights = read_weights(policy)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    jobs = [(weights, seed+i, out/'lap.mp4' if video and i == 0 else None, laps)
            for i in range(count)]
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(width, surface)) as pool:
        for result in pool.map(partial(episode, profile=profile), jobs):
            results.append(result)
            print(f"{result['domain']['seed']} {result['status']} {result['total_s']:.2f} "
                  f"margin={result['min_margin_m']*1000:.2f} gates={result['gates']}", flush=True)
            completed = sum(r['status'] == 'complete' for r in results)
            report = dict(width=width, weights=weights, seed=seed, requested=count,
                          completed=completed, tested=len(results), results=results)
            if profile is not None:
                report['field_profile'] = profile
            if laps > 1:
                report['laps'] = laps
                report['completed_by_lap'] = [
                    sum(r['laps_completed'] >= n for r in results) for n in range(1, laps+1)]
            (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'{completed}/{count} complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=PREVIOUS)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=80000)
    p.add_argument('--count', type=int, default=60)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--width', type=int, choices=(320, 640), default=320)
    p.add_argument('--video', action='store_true')
    p.add_argument('--laps', type=int, choices=(1, 2), default=1,
                   help='Consecutive timed laps in the same simulation')
    p.add_argument('--surface', action='store_true', help='Bright indoor hall, dusty mat and variable paint')
    p.add_argument('--field-profile', type=Path, help='Measured pitch_deg, floor_rgb and paint_rgb for --surface')
    args = p.parse_args()
    if min(args.workers, args.count) < 1 or args.seed < 0:
        p.error('Expected positive workers/count and nonnegative seed')
    try:
        evaluate(**vars(args))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
