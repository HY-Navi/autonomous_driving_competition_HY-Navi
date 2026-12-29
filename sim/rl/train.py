"""Paired Augmented Random Search on short MuJoCo runs through one corner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot
from pathlib import Path

import numpy as np

from .course import A, clearance, distance
from .drive import Car, INITIAL, steer


def rollout(car, weights, offset, yaw_error):
    pose = car.start(-A + .9, offset, yaw_error)
    previous = score = 0.
    for step in range(220):
        action = steer(weights, pose, previous)
        new = car.advance(action)
        margin = clearance(new)
        if margin <= 0:
            return score - 100, step + 1
        # Fixed wheel speed. Reward motion, balance both body edges and
        # discourage near-misses, centre drift and abrupt steering.
        move = hypot(new[0] - pose[0], new[1] - pose[1])
        score += (move / .016 + 12 * margin - (distance(*new[:2]) / .05)**2
                  - 2 * max(0., 1 - margin / .025)**2 - 8 * (action - previous)**2)
        previous, pose = action, new
    return score, step + 1


def init_worker():
    global car
    car = Car()


def trial(args):
    return rollout(car, *args)


def train(epochs, seed, workers, out):
    rng = np.random.default_rng(seed)
    weights = np.array(INITIAL)
    out.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    steps = 0
    history = []
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for epoch in range(epochs + 1):
            if epoch:
                scale = .085 * .22**((epoch - 1) / epochs)
                directions = rng.normal(size=(10, len(weights)))
                # Common initial conditions for all +/- perturbations.
                offset, yaw = rng.uniform(-.025, .025), rng.uniform(-.05, .05)
                jobs = [(weights + sign * scale * d, offset, yaw)
                        for d in directions for sign in (1, -1)]
                returns, lengths = zip(*pool.map(trial, jobs))
                steps += sum(lengths)
                scores = np.array(returns).reshape(-1, 2)
                idx = scores.max(axis=1).argsort()[-5:]
                elite = scores[idx]
                gradient = (elite[:, 0] - elite[:, 1]) @ directions[idx]
                weights += .65 * scale * gradient / (len(idx) * max(elite.std(), 1e-6))
            checks = [(weights, o, a) for o, a in [(0., 0.), (.02, -.04), (-.02, .04)]]
            values, lengths = zip(*pool.map(trial, checks))
            steps += sum(lengths)
            score = float(np.mean(values))
            row = dict(epoch=epoch, score=score, steps=steps, weights=weights.tolist())
            history.append(row)
            if score > best:
                best = score
                checkpoint = dict(algorithm='ARS', seed=seed, epochs=epochs, **row)
                (out / 'policy.json').write_text(json.dumps(checkpoint, indent=2) + '\n')
            print(f'{epoch:02} return={score:.2f} best={best:.2f} {weights.round(4)}', flush=True)
    (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=28)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('data/rl/train'))
    args = parser.parse_args()
    if min(args.workers, args.epochs) < 1:
        parser.error('workers and epochs must be positive')
    train(**vars(args))
