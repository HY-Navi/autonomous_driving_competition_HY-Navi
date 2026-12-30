"""Paired policy search for lap-one lane recovery. No vehicle or ROS access."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from .fusion_policy import BASE_POLICY, read_policy
from .lane_choice import FEATURES, KIND
from .lane_env import SCENARIOS, init_worker, rollout
from .train_racing import save


def residual(weights):
    return dict(kind=KIND, features=list(FEATURES), weights=weights.tolist())


def cases(first, count):
    return [(first+i, name, (.35, .75, 1.)[i % 3])
            for i in range(count) for name in SCENARIOS]


def evaluate(pool, policy, jobs):
    rows = list(pool.map(rollout, [(policy, *case) for case in jobs]))
    return dict(rows=rows, completed=sum(r['status']=='complete' for r in rows),
                statuses=dict(Counter(r['status'] for r in rows)),
                reward=float(np.mean([r['reward'] for r in rows])),
                mean_error_m=float(np.mean([r['mean_abs_error_m'] for r in rows])))


def holdout(pool, policy, refined, robust):
    test = (cases(2700000, 24) if robust else
            cases(2600000, 12) if refined else cases(2500000, 6))
    return dict(baseline=evaluate(pool, None, test), candidate=evaluate(pool, policy, test))


def train(pool, out, seed, epochs, pairs, *, refine=False, robust=False, validation_only=False):
    """Common random numbers for +/- trials. Hold-out results never select weights."""
    base = read_policy(BASE_POLICY)
    source = sha256(BASE_POLICY.read_bytes()).hexdigest()
    rng = np.random.default_rng(seed)
    w = np.zeros(len(FEATURES))
    scale = np.array([.32, .30, .13, .16, .13, .12])
    if refine:
        # Small changes to the second arc and white span already induce
        # sizable steering changes. Keep the search local to the baseline.
        scale *= [.5, .18, .55, .55, .3, .6]
    if robust:
        scale = np.array([.22, .026, .065, .055, .018, .11])
    validation = cases(2400000, 15 if robust else 6 if refine else 3)
    reference = evaluate(pool, None, validation)
    best = (reference['completed'], reference['reward'])
    best_w = w.copy()
    history, steps = [], 0
    hard = []
    for epoch in range(epochs):
        directions = rng.standard_normal((pairs, len(w)))
        noise = scale * .4**(epoch/epochs)
        jobs = []
        for i, direction in enumerate(directions):
            # No recorded steering labels, locations or phase timers in the observation.
            scenario = ('recover','entry','exit')[(epoch+i) % 3]
            trial = (2000000+epoch*pairs+i, scenario, float(rng.uniform(.25, 1.)))
            if robust and hard and i < pairs//3:
                trial = hard[int(rng.integers(len(hard)))]
            for sign in (1, -1):
                proposal = np.clip(w + sign*noise*direction, -2, 2)
                jobs.append((residual(proposal), *trial))
        rows = list(pool.map(rollout, jobs))
        steps += sum(r['steps'] for r in rows)
        returns = np.asarray([r['reward'] for r in rows]).reshape(-1, 2)
        if robust:
            # Revisit training disagreements only. Never sample validation
            # or holdout from this queue.
            for a, b in zip(rows[::2], rows[1::2]):
                case = (a['seed'], a['scenario'], a['scale'])
                if (a['status']=='complete') != (b['status']=='complete') and case not in hard:
                    hard.append(case)
        limit = 1.5 if refine or robust else 15.
        gradient = np.clip(returns[:, 0]-returns[:, 1], -limit, limit) @ directions
        w = np.clip(w + 1.4*noise*gradient/max(1e-8, np.linalg.norm(gradient)), -2, 2)
        valid = evaluate(pool, residual(w), validation)
        rank = valid['completed'], valid['reward']
        if rank > best:
            best, best_w = rank, w.copy()
        history.append(dict(epoch=epoch+1, weights=w.tolist(), steps=steps,
                            trials=rows, validation=valid))
        save(out/'history.json', history)
        print(epoch+1, steps, rank, 'best', best, flush=True)
        if refine or robust:
            w = best_w.copy()
    selected = residual(best_w)
    report = dict(scope='Short recovery segments in simulation only. No on-car validation.',
                  seed=seed, epochs=epochs, pairs=pairs, steps=steps, base_policy=source,
                  refined=refine, robust=robust, validation_baseline=reference, selected=selected,
                  validation_candidate=next((h['validation'] for h in history
                                             if h['weights']==selected['weights']), reference))
    if not validation_only:
        report.update(holdout(pool, selected, refine, robust))
    save(out/'report.json', report)
    # The original full-lap scores belong to the parent policy alone.
    model = {k: base[k] for k in ('kind', 'width', 'fps', 'profile', 'cruise_mps',
                                  'fit', 'speed_code', 'laser_offset_m', 'weights')}
    save(out/'choice.json', dict(model, lane_policy=selected, base_policy=source,
                                 lane_training_steps=steps))
    if not validation_only:
        print('holdout', report['baseline']['statuses'], report['candidate']['statuses'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/rl/lane_choice'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--pairs', type=int, default=9)
    parser.add_argument('--seed', type=int, default=81294)
    search = parser.add_mutually_exclusive_group()
    search.add_argument('--refine', action='store_true', help='Local search around the best policy')
    search.add_argument('--robust', action='store_true', help='Revisit ambiguous training cases')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validation-only', action='store_true', help='Keep holdout cases unseen')
    mode.add_argument('--evaluate-policy', type=Path, help='Evaluate a frozen choice.json only')
    args = parser.parse_args()
    if min(args.workers, args.epochs, args.pairs) < 1 or args.epochs*args.pairs >= 400000:
        parser.error('Invalid trial count or overlapping seed ranges')
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        if args.evaluate_policy:
            model = read_policy(args.evaluate_policy)
            if model['base_policy'] != sha256(BASE_POLICY.read_bytes()).hexdigest():
                parser.error('Checkpoint does not match the current base policy')
            report = holdout(pool, model['lane_policy'], args.refine, args.robust)
            report['checkpoint_sha256'] = sha256(args.evaluate_policy.read_bytes()).hexdigest()
            save(args.out/'holdout.json', report)
            print('holdout', report['baseline']['statuses'], report['candidate']['statuses'])
        else:
            train(pool, args.out, args.seed, args.epochs, args.pairs,
                  refine=args.refine, robust=args.robust, validation_only=args.validation_only)
