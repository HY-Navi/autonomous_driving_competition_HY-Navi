"""Paired ARS on coloured, irregular gate corridors. No real-world I/O."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .fusion_policy import BASE_POLICY, KIND, read_policy
from .local_mission import CRUISE, FIT, FPS, PROFILE, RESULTS, episode, init_worker, load_policy
from .train_local import LOW, HIGH, NOISE, metrics, reward, save


def run(pool, weights, cases, mode='fusion'):
    jobs = [(weights, seed, side, scale, None, False, mode, None) for seed, side, scale in cases]
    return list(pool.map(episode, jobs))


def train(pool, out, seed, epochs, pairs):
    rng = np.random.default_rng(seed)
    weights = np.array(load_policy(RESULTS/'mission.json'))
    low, high = LOW+[.06], HIGH+[.30]
    scale = np.r_[NOISE, .032]
    meta = dict(kind=KIND, algorithm='paired ARS', width=320, fps=FPS,
                profile=PROFILE, cruise_mps=CRUISE, fit=FIT, speed_code=98,
                seed=seed, directions=pairs, epochs=epochs, laser_offset_m=.28)
    valid = [(1010000+i, i%2==0, (1.,.6,.6,1.)[i%4]) for i in range(16)]
    history, steps, best = [], 0, None
    for epoch in range(epochs+1):
        samples = []
        if epoch:
            delta = rng.normal(size=(pairs,len(weights)))
            noise = scale*.7*.5**((epoch-1)/epochs)
            jobs = []
            for j, direction in enumerate(delta):
                case = 1000000+epoch*pairs+j, (epoch+j)%2==0, float(rng.uniform(.4,1.))
                for sign in (1,-1):
                    trial = np.clip(weights+sign*noise*direction, low, high)
                    jobs.append((trial, *case, None, False, 'fusion', None))
                samples.append(dict(seed=case[0], inner=case[1], scale=case[2]))
            trials = list(pool.map(episode, jobs))
            steps += sum(round(r['total_s']*FPS) for r in trials)
            scores = np.array([reward(r) for r in trials]).reshape(-1,2)
            for i, row in enumerate(samples):
                row.update(returns=scores[i].tolist(), status=[r['status'] for r in trials[2*i:2*i+2]])
            direction = (scores[:,0]-scores[:,1]).clip(-16,16) @ delta
            weights = np.clip(weights+1.25*noise*direction/max(1e-8,np.linalg.norm(direction)),low,high)
        record = dict(epoch=epoch, weights=weights.tolist(), training_steps=steps)
        if epoch%2==0 or epoch==epochs:
            rows = run(pool, weights, valid)
            record.update(metrics(rows))
            rank = (record['completed'],record['no_overlap'],record['mean_return'])
            if best is None or rank > best[0]:
                best = (rank,record)
                save(out/'mission.json',dict(**meta,**record))
            save(out/f'validation_{epoch:02d}.json',rows)
        history.append(dict(**record,training=samples))
        save(out/'history.json',history)
        print(epoch, 'steps', steps, 'validation',record.get('statuses'),'best',best[1]['epoch'],flush=True)
    return best[1]['weights']


def refine(pool, out):
    """Use common hard training cases to refine turns without changing the test set."""
    history = json.loads((out/'history.json').read_text())
    meta = read_policy(out/'mission.json')
    rank = lambda r: (r['completed'],r['no_overlap'],r['mean_return'])
    learned = max((r for r in history[1:] if 'completed' in r), key=rank)
    hard = [row for epoch in history for row in epoch['training']
            if 'obstacle_contact' in row['status']]
    rng = np.random.default_rng([meta['seed'], 972])
    cases = []
    for side in (True,False):
        choices = [r for r in hard if r['inner']==side]
        for i in rng.choice(len(choices), min(3,len(choices)), replace=False):
            row = choices[i]
            cases.append((row['seed'],side,row['scale']))
    if not cases:
        return
    initial = np.array(history[0]['weights'])
    elite = np.array(learned['weights'])
    proposals = [initial,elite]
    for i in range(7):
        centre = (initial+elite)*.5 if i%2 else initial
        delta = rng.normal(size=len(initial))*np.r_[NOISE,.032]*.48
        for w in (centre+delta,centre-delta):
            proposals.append(np.clip(w,LOW+[.06],HIGH+[.30]))
    jobs = [(w,*case,None,False,'fusion',None) for w in proposals for case in cases]
    trials = list(pool.map(episode,jobs))
    total_steps = history[-1]['training_steps']+sum(round(r['total_s']*FPS) for r in trials)
    n = len(cases)
    scores = [dict(candidate=i, weights=w.tolist(), **metrics(trials[i*n:(i+1)*n]))
              for i,w in enumerate(proposals)]
    finalists = [0,1]+[r['candidate'] for r in sorted(scores[2:],key=rank,reverse=True)[:3]]
    valid = [(base+i,i%2==0,(1.,.6,.6,1.)[i%4])
             for base in (1010000,1040000) for i in range(16)]
    results = []
    for i in finalists:
        rows = run(pool, proposals[i], valid)
        results.append(dict(candidate=i,**metrics(rows)))
        save(out/f'finalist_{i:02d}.json',rows)
        print('candidate',i,results[-1],flush=True)
    winner = max(results,key=rank)
    i = winner['candidate']
    meta.update(winner)
    meta.update(algorithm='paired ARS + hard-case search', training_steps=total_steps,
                weights=proposals[i].tolist(),epoch=[0,learned['epoch']][i] if i<2 else None)
    save(out/'refinement.json',dict(cases=cases,training=scores,validation=results,selected=i))
    save(out/'mission.json',meta)


def evaluate(pool, weights, out, fresh=False):
    original = load_policy(RESULTS/'mission.json')
    report = {}
    for name, scale, first, count in [('standard',0.,1020000,4), ('stress',1.,1030000,12)]:
        cases = [(first+80000*int(fresh)+i,side,scale) for i in range(count) for side in (True,False)]
        report[name] = {}
        for tag, mode, w in [('camera','rgb',original), ('warm','fusion',original),
                             ('selected','fusion',weights)]:
            rows = run(pool, w, cases, mode)
            summary = metrics(rows)
            summary['all_gates'] = sum(r['pairs']==7 for r in rows)
            summary['both_cars'] = sum('pass_2' in r['events'] and 'pass_1' in r['events'] for r in rows)
            report[name][tag] = summary
            save(out/f'{name}_{tag}.json',rows)
            save(out/'report.json',report)
            print(name,tag,summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BASE_POLICY.parent)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=4839)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--evaluate-only', action='store_true')
    mode.add_argument('--refine', action='store_true', help='Resume from an existing ARS history')
    mode.add_argument('--full', action='store_true', help='Train ARS and refine on hard cases')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(True,)) as pool:
        if not args.refine and not args.evaluate_only:
            train(pool,args.out,args.seed,args.epochs,args.pairs)
        if args.refine or args.full:
            refine(pool,args.out)
        policy = read_policy(args.out/'mission.json')
        evaluate(pool,policy['weights'],args.out,fresh='candidate' in policy)
