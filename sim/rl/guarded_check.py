"""Test the deployed mission weights with onboard protection in closed loop."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from .fusion_policy import DEFAULT
from .local_mission import episode, fusion_weights, init_worker
from .train_racing import save


def evaluate(pool, out, policy=DEFAULT, seed_offset=0, straight_code=98, top_speed=.56):
    weights = fusion_weights(policy)
    report = dict(policy_sha256=sha256(policy.read_bytes()).hexdigest(), seed_offset=seed_offset,
                  scope='Simulated indoor walls, 7.5 Hz midpoint raycasts, 20 Hz image callbacks, '
                        '5 Hz mission decisions and 30 Hz motor ticks. No host or device I/O. '
                        'Repeated initial image for preflight. Open removes wall returns.')
    for label, first, count, scale, mode in [('standard',1100000,4,0.,'guarded'),
                                              ('open',1100000,1,0.,'guarded_open'),
                                              ('stress',1110000,12,1.,'guarded')]:
        jobs = [(weights,first+seed_offset+i,inner,scale,None,False,mode,policy,
                 straight_code,top_speed)
                for i in range(count) for inner in (True,False)]
        rows = list(pool.map(episode,jobs))
        for row in rows:
            assert set(row['protection']['fast_phases']) <= {'lap_1', 'approach_40'}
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
    parser.add_argument('--policy', type=Path, default=DEFAULT)
    parser.add_argument('--straight-code', type=int, choices=range(98,111), default=98)
    parser.add_argument('--top-speed', type=float, default=.56)
    parser.add_argument('--seed-offset', type=int, default=0,
                        help='Shift all layouts together for a fresh evaluation set')
    parser.add_argument('--out',type=Path,default=Path('data/rl/path/report.json'))
    args = parser.parse_args()
    if not .28 < args.top_speed <= .72:
        parser.error('Expected top speed in (.28, .72] m/s')
    if args.seed_offset < 0 or args.workers < 1:
        parser.error('Expected a non-negative seed offset and at least one worker')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(True,)) as pool:
        evaluate(pool,args.out,args.policy,args.seed_offset,args.straight_code,args.top_speed)
