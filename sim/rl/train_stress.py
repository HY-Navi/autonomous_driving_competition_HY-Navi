"""Optimize five ARS parameters from paired partial-lap camera rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .stress_run import PREVIOUS, init_worker, read_weights, rollout


def train_trial(job):
    return rollout(*job, short=True)


def train(seed, epochs, workers, out, surface=False):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    if surface:
        weights = np.array(read_weights(PREVIOUS.with_name('policy_stress.json')))
        if len(weights) != 5:
            raise ValueError('Surface fine-tuning needs the five-parameter stress policy')
        train_range, validation = (100000, 160000), range(170000, 170010)
    else:
        weights = np.array([*read_weights(PREVIOUS), 4.5])
        train_range, validation = (50000, 64000), range(65000, 65010)
    best = -np.inf
    history = []
    steps = 0
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(320, surface)) as pool:
        for epoch in range(epochs+1):
            seeds = []
            if epoch:
                scale = np.array([.065, .08, .078, .065, 1.25]) * .28**((epoch-1)/epochs)
                if surface:
                    scale *= .55
                directions = rng.normal(size=(8, 5))
                seeds = rng.integers(*train_range, size=8).tolist()
                jobs = [(weights + sign*scale*delta, s)
                        for delta, s in zip(directions, seeds) for sign in (1, -1)]
                returns, lengths, _ = zip(*pool.map(train_trial, jobs))
                steps += sum(lengths)
                paired = np.array(returns).reshape(-1, 2)
                diff = (paired[:, 0] - paired[:, 1]).clip(-80, 80)
                weights += .55 * scale * (diff @ directions) / max(np.linalg.norm(diff), 1e-6)
                weights[4] = weights[4].clip(0., 10.)
            checks = [(weights, s) for s in validation]
            returns, lengths, ok = zip(*pool.map(train_trial, checks))
            steps += sum(lengths)
            score = float(np.mean(returns))
            row = dict(epoch=epoch, score=score, passed=sum(ok), steps=steps,
                       weights=weights.tolist())
            history.append(dict(**row, train_domains=seeds))
            if epoch == 0:
                (out/'initial.json').write_text(json.dumps(row, indent=2)+'\n')
            if score > best:
                best = score
                checkpoint = dict(algorithm='paired ARS with prediction', seed=seed,
                                  epochs=epochs, **row)
                if surface:
                    checkpoint.update(parent='policy_stress.json', domain='surface',
                                      validation_seeds=list(validation))
                (out/'policy.json').write_text(json.dumps(checkpoint, indent=2)+'\n')
            (out/'history.json').write_text(json.dumps(history, indent=2)+'\n')
            print(f'{epoch:02} score={score:.2f} best={best:.2f} '
                  f'passed={sum(ok)}/10 steps={steps} {weights.round(4)}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--seed', type=int, default=725)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--surface', action='store_true', help='Fine-tune policy_stress.json with indoor surface variation')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if min(args.workers, args.epochs) < 1:
        p.error('Positive workers and epochs required')
    if args.out is None:
        args.out = Path('data/rl/surface/train' if args.surface else 'data/rl/stress/train')
    train(**vars(args))
