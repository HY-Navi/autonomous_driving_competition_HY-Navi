"""Warm-start ARS on noisy camera observations and randomized MuJoCo contacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot, pi, radians
from pathlib import Path

import numpy as np

from sim.track.build import START_Y
from . import benchmark
from .adaptive import Calibrated
from .course import A, clearance, distance
from .domain import Domain
from .drive import steer
from .evaluate import POLICY, load_policy


def trial(job):
    weights, seed = job
    car, camera = benchmark.car, benchmark.camera
    domain = Domain.sample(seed)
    camera.reset(domain)
    x = -A + .96
    pose = car.start(x, domain.start_m, radians(domain.start_deg))
    loc = Calibrated()
    loc.pose = (x, START_Y, pi)
    previous = score = 0.
    smallest = clearance(pose)
    for step in range(230):
        camera.update_scene(car.data)
        estimate = loc.observe(camera.render())
        if estimate is None:
            return score - 100, step + 1, False
        # Only the reward and failure checks see the true pose.
        action = steer(weights, estimate, previous)
        loc.predict(action)
        new = car.advance(action)
        margin = clearance(new)
        if margin <= 0:
            return score - 100, step + 1, False
        smallest = min(smallest, margin)
        move = hypot(new[0] - pose[0], new[1] - pose[1])
        score += (move/.016 + 12*margin - (distance(*new[:2])/.05)**2
                  - 3*max(0., 1 - margin/.025)**2 - 8*(action-previous)**2)
        previous, pose = action, new
    return score + 1500*smallest, step + 1, True


def train(epochs, seed, workers, out):
    rng = np.random.default_rng(seed)
    weights = np.array(load_policy(POLICY))
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = -np.inf
    steps = 0
    # The same eight validation corners select checkpoints, separate from
    # training scenarios (seeds < 18000) and full-lap tests (30000+).
    with ProcessPoolExecutor(workers, initializer=benchmark.init_worker,
                             initargs=(320,)) as pool:
        for epoch in range(epochs + 1):
            domains = []
            if epoch:
                scale = .045 * .25**((epoch-1)/epochs)
                directions = rng.normal(size=(8, 4))
                domains = rng.integers(1, 18000, size=8).tolist()
                jobs = [(weights + sign*scale*d, s)
                        for d, s in zip(directions, domains) for sign in (1, -1)]
                returns, lengths, _ = zip(*pool.map(trial, jobs))
                steps += sum(lengths)
                scores = np.array(returns).reshape(-1, 2)
                # Normalise paired reward differences, not the between-track
                # variation. Bound the effect of one early termination.
                differences = (scores[:, 0] - scores[:, 1]).clip(-50, 50)
                denom = max(np.linalg.norm(differences), 1e-6)
                weights += .65 * scale * (differences @ directions) / denom
            checks = [(weights, s) for s in range(19000, 19008)]
            returns, lengths, ok = zip(*pool.map(trial, checks))
            steps += sum(lengths)
            score = float(np.mean(returns))
            row = dict(epoch=epoch, score=score, passed=sum(ok), steps=steps,
                       weights=weights.tolist())
            history.append(dict(**row, train_domains=domains))
            if score > best:
                best = score
                checkpoint = dict(algorithm='paired ARS', tracker='Calibrated',
                                  seed=seed, epochs=epochs, **row)
                (out/'policy.json').write_text(json.dumps(checkpoint, indent=2) + '\n')
            (out/'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(f'{epoch:02} score={score:.2f} best={best:.2f} '
                  f'passed={sum(ok)}/8 steps={steps} {weights.round(4)}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--seed', type=int, default=842)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--out', type=Path, default=Path('data/rl/dr/train'))
    args = p.parse_args()
    if min(args.workers, args.epochs) < 1:
        p.error('Positive workers and epochs required')
    train(**vars(args))
