"""Matched full-lap trials with independent domain and pixel-noise seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import json
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import numpy as np

from .domain import Camera, Domain
from .drive import Car
from .evaluate import POLICY, load_policy, run
from .vision import Localizer


def init_worker(width):
    global car, camera
    cv2.setNumThreads(1)
    car = Car()
    camera = Camera(car.model, width)
    Finalize(camera, camera.close, exitpriority=10)


def episode(job):
    seed, weights, adaptive, path = job
    d = Domain.sample(seed)
    camera.reset(d)
    tracker = Localizer
    if adaptive:
        from .adaptive import Calibrated
        tracker = Calibrated
    video = nullcontext()
    if path:
        from .video import Video
        video = Video(car, path, domain=d)
    with video as record:
        result, trace = run(car, weights, d.start_m, d.start_deg, camera, record, tracker=tracker)
    last = trace[-1]
    return dict(domain=asdict(d), **result, frames=camera.tick, dropped=camera.dropped,
                end_x=last['x'], end_y=last['y'], end_yaw=last['yaw'])


def benchmark(out, width, workers, count, seed, policy, adaptive, video=False):
    weights = load_policy(policy)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, weights, adaptive, out/'lap.mp4' if video and i == seed else None)
            for i in range(seed, seed + count)]
    results = []
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(width,)) as pool:
        for r in pool.map(episode, jobs):
            results.append(r)
            print(f"{r['domain']['seed']} {r['status']} {r['total_s']:.2f}s "
                  f"margin={1000*r['min_margin_m']:.1f}mm gates={r['gates']}", flush=True)
            complete = [v for v in results if v['status'] == 'complete']
            summary = dict(width=width, weights=weights, adaptive=adaptive, seed=seed,
                           requested=count, completed=len(complete), tested=len(results),
                           rate=len(complete)/len(results), results=results)
            (out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'{len(complete)}/{count} complete')
    if complete:
        print('median lap (s), minimum clearance (mm)',
              np.median([r['lap_s'] for r in complete]),
              min(r['min_margin_m'] for r in complete)*1000)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--width', type=int, choices=(320, 640), default=320)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--count', type=int, default=60)
    p.add_argument('--seed', type=int, default=30000)
    p.add_argument('--policy', type=Path, default=POLICY)
    p.add_argument('--adaptive', action='store_true')
    p.add_argument('--video', action='store_true', help='record the first seed at 2x')
    args = p.parse_args()
    if min(args.workers, args.count) < 1 or args.seed < 0:
        p.error('Positive count and workers, nonnegative seed required')
    benchmark(**vars(args))
