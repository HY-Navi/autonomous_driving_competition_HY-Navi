"""Replay one recorded MuJoCo failure while changing one disturbance at a time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from math import degrees
from pathlib import Path

from .adaptive import NOMINAL
from .racing import episode, init_worker, sample
from .train_racing import save


def variants(domain, profile):
    yield 'original', domain
    yield 'no_glare', replace(domain, glare=0.)
    yield 'no_shadow', replace(domain, shadow=0.)
    yield 'no_dust', replace(domain, dust=0., specks=0., grain=0.)
    yield 'normal_light', replace(domain, light=1.)
    yield 'nominal_pitch', replace(domain, pitch_deg=profile['pitch_deg']-degrees(NOMINAL))
    yield 'no_distortion', replace(domain, k1=0.)
    yield 'short_latency', replace(domain, jetson_ticks=1, servo_ticks=0)
    yield 'no_pixel_noise', replace(domain, sigma=0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.workers < 1 or args.seed < 0:
        p.error('Expected positive workers and a non-negative seed')
    policy = json.loads(args.policy.read_text())
    profile = policy['profile']
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(policy['width'],)) as pool:
        for mu in policy['friction']:
            d = sample(args.seed, profile, mu, policy['jitter'])
            cases = dict(variants(d, profile))
            jobs = [(policy['weights'], v, profile['pitch_deg'], 2, None) for v in cases.values()]
            for label, result in zip(cases, pool.map(episode, jobs), strict=True):
                row = {k: result[k] for k in ('status', 'lap_s', 'gates', 'total_s', 'min_margin_m',
                                               'overlap_s', 'missed', 'dropped')}
                rows.append(dict(friction=mu, variant=label, **row))
                print(mu, label, result['status'], result['lap_s'])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, dict(seed=args.seed, kind=policy['kind'], epoch=policy['epoch'], results=rows))


if __name__ == '__main__':
    main()
