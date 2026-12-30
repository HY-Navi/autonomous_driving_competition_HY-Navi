"""Fit the last lane-change handover and evaluate on unobserved worlds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .local_mission import FPS, INITIAL, RESULTS, init_worker
from .train_local import metrics, run, save


def rank(row):
    return row['completed'], row['no_overlap'], row['mean_return']


def select(pool, out):
    history = json.loads((out/'history.json').read_text())
    baseline = json.loads((out/'selected.json').read_text())
    if history[-1]['epoch'] != baseline['epochs']:
        raise ValueError('Finish the paired ARS run first')
    # The last lane change only occurs with the outer parked car first.
    # Optimise this one scalar on additional random outer-first worlds.
    trained = max((r for r in history[1:] if 'completed' in r), key=rank)
    train = [(620000+i, False, 1. if i%2 else .60) for i in range(8)]
    validation = [(825000+i, i%2==0, 1. if i%4<2 else .65) for i in range(16)]
    search, checks = [], []
    for row in (history[0], trained):
        candidates = []
        for lead in (0., .12, .18, .24):
            weights = row['weights']+[lead]
            trials = run(pool, weights, train)
            candidates.append(dict(epoch=row['epoch'], weights=weights, **metrics(trials),
                                   returns=[r['status'] for r in trials],
                                   steps=sum(round(r['total_s']*FPS) for r in trials)))
            print('handover',row['epoch'],lead,metrics(trials),flush=True)
        search.extend(candidates)
        winner = max(candidates, key=rank)
        results = run(pool, winner['weights'], validation)
        checks.append(dict(epoch=row['epoch'], weights=winner['weights'], **metrics(results)))
        save(out/f"refined_validation_{row['epoch']:02d}.json", results)
        print('validation', checks[-1], flush=True)
    save(out/'handover.json', dict(training_cases=train, search=search, validation=checks))
    # Both use the same additional training worlds. Keep their independent
    # validation results for comparison, including the unmodified policy.
    selected = max(checks, key=rank)
    meta = dict(baseline, algorithm='paired ARS and discrete handover search',
                training_steps=history[-1]['training_steps']+sum(r['steps'] for r in search))
    meta.update(selected)
    save(out/'mission.json', meta)
    return meta


def compare(pool, out, choice):
    report = dict(selected_epoch=choice['epoch'])
    for name, count, scale, base in [('standard',4,0.,910000), ('stress',16,1.,920000)]:
        cases = [(base+i, inner, scale) for i in range(count) for inner in (True,False)]
        report[name] = {}
        for key, weights in [('initial', INITIAL), ('mission', choice['weights'])]:
            rows = run(pool, weights, cases)
            summary = metrics(rows)
            summary.update(inner=sum(r['inner_first'] and r['status']=='complete' for r in rows),
                           outer=sum(not r['inner_first'] and r['status']=='complete' for r in rows))
            report[name][key] = summary
            save(out/f'{name}_{key}.json', rows)
            print(name,key,summary,flush=True)
            save(out/'independent.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RESULTS)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        selected = (json.loads((args.out/'mission.json').read_text())
                    if args.evaluate_only else select(pool,args.out))
        compare(pool, args.out, selected)
