"""Paired ARS for camera-only steering and speed on full, randomized MuJoCo laps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .course import R
from .racing import (CORNER_KIND, FPS, INITIAL, KIND, PROFILE, conditions, episode, init_worker,
                     read_field_profile, sample, summarize)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def preference(row):
    cost = (row['median_s'] or float('inf')) + row.get('risk_s', 0.)
    return row['completed'], -cost, row['mean_return']


def domains(seed, count, friction, jitter, profile, corners):
    """Pair ordinary laps with low-grip, high-latency and distorted views."""
    for i, (s, mu) in enumerate(conditions(seed, count, friction)):
        if corners and i % 2 == 0:
            mu = friction[0] + .25*(mu-friction[0])
        d = sample(s, profile, mu, jitter)
        if corners:
            if i % 4 == 0:
                d = replace(d, jetson_ticks=3, servo_ticks=2)
            elif i % 4 == 2:
                d = replace(d, k1=-.18 + (d.k1+.18)*.25)
        yield d


def reward(r):
    # Directly penalize time spent outside the black lane and deep or long
    # excursions. These ground-truth quantities are unavailable to control().
    return (r['score'] - 2*r['overlap_s'] - 4*r['longest_overlap_s']
            - 25*max(0., .006-r['min_margin_m']))


def metrics(results, corners, laps):
    row = summarize(results)
    if corners:
        ok = [r for r in results if r['status'] == 'complete']
        row['no_overlap'] = sum(r['overlap_s'] == 0 for r in ok)
        row['risk_s'] = (float(np.mean([r['score']-reward(r) for r in ok])) * laps
                         if ok else 0.)
    return row


def train(out, epochs, seed, workers, width, pairs, checks, friction, jitter, profile, corners=False):
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    if corners:
        weights = np.array([1.26, .08, .88, .12, 35., 11., 3., .65, 2.5])
        noise = np.array([.055, .05, .20, .045, 2., 1.5, .9, .10, .4])
        lower = [.7, -.45, 0., 0., 22., 2., 0., 0., .5]
        upper = [1.8, .45, 2.5, .55, 55., 28., 9., 1.3, 6.]
    else:
        weights = np.array(INITIAL)
        noise = np.array([.07, .06, .20, .06, 2.5, 1.75])
        lower = [.65, -.5, -.2, 0., 12., 0.]
        upper = [1.85, .5, 1.5, .65, 60., 35.]
    meta = dict(kind=CORNER_KIND if corners else KIND, algorithm='paired ARS', fps=FPS, width=width,
                profile=profile, radius_m=R, jitter=jitter, friction=friction,
                seed=seed, epochs=epochs, pairs=pairs, validation_count=checks)
    valid = list(domains(730000 if corners else 700000, checks, friction, jitter, profile, corners))
    save(out/'conditions.json', dict(**meta, validation=[vars(d) for d in valid]))
    steps = 0
    history = []
    best = None

    def job(w, d):
        return w.tolist(), d, profile['pitch_deg'], 1, None

    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(width,)) as pool:
        for epoch in range(epochs+1):
            draws = []
            if epoch:
                directions = rng.normal(size=(pairs, len(weights)))
                scale = noise*.35**((epoch-1)/epochs)
                # Mirrored policies see exactly the same track, camera and contact friction.
                start = int(rng.integers(100000, 600000-pairs))
                jobs = []
                batch = domains(start, pairs, friction, jitter, profile, corners)
                for delta, d in zip(directions, batch):
                    draws.append(dict(seed=d.seed, friction=d.friction, radius_m=R+d.dr_m, dw_m=d.dw_m))
                    if corners:
                        draws[-1].update(delay_ticks=d.jetson_ticks+d.servo_ticks, k1=d.k1)
                    for sign in (1, -1):
                        trial = weights + sign*scale*delta
                        jobs.append(job(np.clip(trial, lower, upper) if corners else trial, d))
                trials = list(pool.map(episode, jobs))
                steps += sum(t['steps'] for t in trials)
                scores = np.array([reward(t) if corners else t['score'] for t in trials]).reshape(-1,2)
                for info, pair in zip(draws, scores):
                    info['returns'] = pair.tolist()
                # Keep a failure decisive without letting one seed dominate every update.
                diff = np.clip(scores[:,0]-scores[:,1], -14.,14.)
                direction = diff @ directions
                weights += 1.2*scale*direction/max(1.e-8, np.linalg.norm(direction))
                weights = np.clip(weights, lower, upper)
            results = list(pool.map(episode, [job(weights,d) for d in valid]))
            steps += sum(r['steps'] for r in results)
            row = dict(epoch=epoch, weights=weights.tolist(), steps=steps, **metrics(results, corners, 1))
            history.append(dict(**row, training=draws, validation=[r['status'] for r in results]))
            if not epoch:
                save(out/'initial.json', dict(**meta, **row))
            if best is None or preference(row) > preference(best):
                best = row
                save(out/'policy.json', dict(**meta, **row))
            save(out/'history.json', history)
            print(f"{epoch:02d}/{epochs} completed={row['completed']}/{checks} median={row['median_s']} "
                  f"best={best['epoch']} steps={steps} {weights.round(3)}", flush=True)
    save(out/'final.json', dict(**meta, **row))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pairs', type=int, default=6)
    parser.add_argument('--checks', type=int, default=10)
    parser.add_argument('--width', type=int, choices=(160,240,320,640), default=240)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--friction', type=float, nargs=2, default=[.5,1.3])
    parser.add_argument('--jitter', type=float, default=.02, help='common corner-radius variation in m')
    parser.add_argument('--corners', action='store_true', help='train camera-based braking and recovery')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path('data/rl/corners/train' if args.corners else 'data/rl/racing/train')
    if (min(args.epochs, args.workers, args.pairs, args.checks) < 1 or args.seed < 0
            or not 0 < args.friction[0] <= args.friction[1] < float('inf')
            or not 0 <= args.jitter <= .04):
        parser.error('Check run sizes, friction bounds and 0 to 0.04 m jitter')
    args.profile = read_field_profile(args.profile)
    train(**vars(args))
