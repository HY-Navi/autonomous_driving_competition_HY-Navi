"""Paired random search over the RGB mission driver. No device access."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .local_mission import CRUISE, FIT, FPS, INITIAL, PROFILE, RESULTS, episode, init_worker
from .train_racing import save


NOISE = np.array([.05, .10, .008, .016, .018, .012, .006, .09, .04, .009, .009])
LOW = [.95, .10, .27, 1.30, 1.11, .068, .287, .17, 1.22, .262, .49]
HIGH = [1.32, .8, .33, 1.43, 1.24, .155, .33, .96, 1.51, .325, .579]


def reward(r):
    # Progress, clearance, elapsed time and the requirement to recover
    # from any brief overlap are evaluated only after a rollout.
    events = r['events']
    progress = 5*r['gates'] + 2*r['pairs'] + 4*sum(
        key in events for key in ('stop', 'rejoined', 'pass_1', 'pass_2', 'zone_out'))
    cost = 2*r['overlap_s']+4*r['longest_overlap_s']
    cost += 120*max(0., .01-r['min_margin_m'])+70*max(0., .05-r['min_obstacle_m'])
    cost += 35*abs(events.get('stop_x', -.63)+.63)
    if r['status'] == 'complete':
        progress += 40
        cost += .12*(r['elapsed_s']-170)
    return progress-cost


def metrics(results):
    completed = [r for r in results if r['status']=='complete']
    def med(key):
        return float(np.median([r[key] for r in completed])) if completed else None
    return dict(n=len(results), completed=len(completed),
                no_overlap=sum(r['overlap_s']==0. for r in completed),
                median_s=med('elapsed_s'), median_zone_s=med('speed_zone_s'),
                mean_return=float(np.mean([reward(r) for r in results])),
                statuses=dict(Counter(r['status'] for r in results)))


def run(pool, w, cases):
    return list(pool.map(episode, [(w, seed, inner, scale, None, False)
                                   for seed, inner, scale in cases]))


def train(out, seed, epochs, pairs, workers):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = dict(kind='local-rgb-mission-v1', algorithm='paired ARS', width=320, fps=FPS,
                profile=PROFILE, cruise_mps=CRUISE, fit=FIT, speed_code=98,
                seed=seed, pairs=pairs, epochs=epochs)
    valid = [(810000+i, i%2==0, (.35, .65, 1., 1.)[i%4]) for i in range(16)]
    weights = np.array(INITIAL)
    history = []
    best = None
    steps = 0
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for epoch in range(epochs+1):
            draws = []
            if epoch:
                batch = []
                delta = rng.standard_normal((pairs,len(weights)))
                noise = NOISE*.40**((epoch-1)/epochs)
                start = int(rng.integers(200000, 600000-pairs))
                for i, vector in enumerate(delta):
                    factor = (1., .5, .75, 1.)[(i+epoch)%4]
                    inner = (i+epoch)%2 == 0
                    draws.append(dict(seed=start+i, inner=inner, scale=factor))
                    for sign in (1,-1):
                        trial = (weights+sign*noise*vector).clip(LOW,HIGH)
                        batch.append((trial, start+i, inner, factor, None, False))
                trials = list(pool.map(episode, batch))
                steps += sum(round(r['total_s']*FPS) for r in trials)
                scores = np.array([reward(r) for r in trials]).reshape(-1,2)
                for info, values in zip(draws, scores):
                    info['returns'] = values.tolist()
                direction = (scores[:,0]-scores[:,1]).clip(-16,16) @ delta
                weights += 1.15*noise*direction/max(1e-8,np.linalg.norm(direction))
                weights = weights.clip(LOW,HIGH)
            row = dict(epoch=epoch, weights=weights.tolist(), training_steps=steps)
            if epoch%2 == 0 or epoch == epochs:
                results = run(pool, weights, valid)
                row.update(**metrics(results))
                rank = (row['completed'], row['no_overlap'], row['mean_return'])
                if best is None or rank > best[0]:
                    best = rank, row
                    save(out/'selected.json', dict(**meta, **row))
                save(out/f'validation_{epoch:02d}.json', results)
            history.append(dict(**row, training=draws))
            save(out/'history.json', history)
            print(f"{epoch}/{epochs}  best={best[1]['epoch']}  {row}", flush=True)
    return best[1]


def evaluate(out, workers):
    selected = json.loads((out/'selected.json').read_text())
    report = dict(selected_epoch=selected['epoch'])
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for name, count, scale, base in [('nominal', 4, 0., 880000), ('random', 16, 1., 890000)]:
            cases = [(base+i, inner, scale) for i in range(count) for inner in (True,False)]
            report[name] = {}
            for key, w in [('initial', INITIAL), ('trained', selected['weights'])]:
                rows = run(pool, w, cases)
                report[name][key] = metrics(rows)
                save(out/f'{name}_{key}.json', rows)
                print(name,key,report[name][key],flush=True)
                save(out/'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RESULTS)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=826)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    if not args.evaluate_only:
        train(args.out, args.seed, args.epochs, args.pairs, args.workers)
    evaluate(args.out, args.workers)
