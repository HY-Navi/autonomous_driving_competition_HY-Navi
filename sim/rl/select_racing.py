"""Recheck the top one-lap policies on a separate set of continuous two-lap runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .racing import CORNER_KIND, episode, init_worker
from .train_racing import domains, metrics, preference, save


def select(run, workers, top, checks):
    config = json.loads((run/'conditions.json').read_text())
    config.pop('validation')
    history = json.loads((run/'history.json').read_text())
    if history[-1]['epoch'] != config['epochs']:
        raise ValueError('Finish training before selecting a checkpoint')
    profile = config['profile']
    corners = config['kind'] == CORNER_KIND
    trials = list(domains(740000 if corners else 710000, checks, config['friction'],
                          config['jitter'], profile, corners))
    cases = [(d.seed, d.friction) for d in trials]
    candidates = sorted(history[1:], key=preference, reverse=True)[:top]
    if corners:
        # Include the tuned starting point as a fallback if training regresses.
        candidates.append(history[0])
    ranking = []
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(config['width'],)) as pool:
        for row in candidates:
            jobs = [(row['weights'], d, profile['pitch_deg'], 2, None) for d in trials]
            results = list(pool.map(episode, jobs))
            scores = metrics(results, corners, 2)
            ranking.append(dict(epoch=row['epoch'], **scores,
                                status=[r['status'] for r in results]))
            print(row['epoch'], scores, flush=True)
    winner = max(ranking, key=preference)
    row = history[winner['epoch']]
    policy = {key: value for key, value in row.items() if key not in ('validation', 'training')}
    save(run/'selection.json', dict(laps=2, cases=cases, candidates=ranking, selected=row['epoch']))
    save(run/'selected.json', dict(**config, **policy, two_lap_validation=winner))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--top', type=int, default=4)
    parser.add_argument('--checks', type=int, default=40)
    args = parser.parse_args()
    if min(args.workers, args.top, args.checks) < 1:
        parser.error('Expected positive workers, top and checks')
    select(**vars(args))
