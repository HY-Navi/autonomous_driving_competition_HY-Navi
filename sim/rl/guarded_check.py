"""Test the deployed mission weights with onboard protection in closed loop."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from .fusion_policy import DEFAULT
from .local_mission import episode, fusion_weights, init_worker
from .train_racing import save


def evaluate(pool, out):
    weights = fusion_weights()
    report = dict(policy_sha256=sha256(DEFAULT.read_bytes()).hexdigest(),
                  scope='Simulated indoor walls, 7.5 Hz midpoint raycasts, 20 Hz image callbacks, '
                        '5 Hz mission decisions and 30 Hz motor ticks. No host or device I/O. '
                        'Repeated initial image for preflight. Open removes wall returns.')
    for label, first, count, scale, mode in [('standard',1100000,4,0.,'guarded'),
                                              ('open',1100000,1,0.,'guarded_open'),
                                              ('stress',1110000,12,1.,'guarded')]:
        jobs = [(weights,first+i,inner,scale,None,False,mode)
                for i in range(count) for inner in (True,False)]
        rows = list(pool.map(episode,jobs))
        passed = [r for r in rows if r['status']=='complete']
        for row in passed:
            assert (row['gates']==9 and row['pairs']==7 and row['speed_zone_s']>=20
                    and row['protection']['neutral'] and not row['protection']['failure']
                    and row['min_obstacle_m']>0 and 'pass_2' in row['events'])
        summary = dict(cases=len(rows), completed=len(passed),
                       statuses=dict(Counter(r['status'] for r in rows)),
                       reasons=dict(Counter(r['protection']['failure'] for r in rows
                                            if r['protection']['failure'])))
        print(label,summary,flush=True)
        report[label] = dict(**summary,rows=rows)
        save(out,report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('data/rl/path/report.json'))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(True,)) as pool:
        evaluate(pool,args.out)
