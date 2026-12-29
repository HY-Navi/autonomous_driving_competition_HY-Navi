"""Replay failed laps after suppressing only dust, grain and paint wear."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

from .stress_run import init_worker, run_domain
from .surface import Surface
from .surface_report import ROOT, load


def repeat(job):
    weights, reference = job
    domain = Surface.sample(reference['domain']['seed'])
    if json.loads(json.dumps(asdict(domain))) != reference['domain']:
        raise ValueError('Domain no longer matches the recorded evaluation')
    clean = replace(domain, dust=0., grain=0., specks=0.)
    result = run_domain(weights, clean)
    return dict(seed=domain.seed, original=reference, smooth=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'new')
    args = p.parse_args()
    batch = load(args.run)
    jobs = [(batch['weights'], r) for r in batch['results'] if r['status'] != 'complete']
    with ProcessPoolExecutor(3, initializer=init_worker, initargs=(batch['width'], True)) as pool:
        rows = list(pool.map(repeat, jobs))
    for r in rows:
        before, after = r['original'], r['smooth']
        print(r['seed'], before['status'], before['total_s'], after['status'], after['total_s'])
    (args.run/'smooth-recheck.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
