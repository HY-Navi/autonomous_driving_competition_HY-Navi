"""Compare a standing start on the bend with a continuous approach from the straight."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from .fusion_policy import BASE_POLICY, LANE_POLICY, read_policy
from .lane_env import APPROACH_HORIZON, HORIZON, init_worker
from .train_lane_choice import evaluate
from .train_racing import save


def check(pool):
    policy = read_policy(LANE_POLICY)
    base = read_policy(BASE_POLICY)
    digest = sha256(BASE_POLICY.read_bytes()).hexdigest()
    if (policy['base_policy'] != digest or
            any(policy[k] != base[k] for k in ('weights', 'profile', 'fit', 'cruise_mps'))):
        raise ValueError('Expected the same underlying mission checkpoint')
    report = dict(scope='MuJoCo lap_1 camera steering only. No transport loss or mission score. '
                        'Approach requires the rear axle to pass the bend by at least 0.60 m. '
                        'Yellow crossings are counted separately.',
                  base_policy=digest, checkpoint_sha256=sha256(LANE_POLICY.read_bytes()).hexdigest(),
                  pairs=24, horizons=dict(entry=HORIZON, approach=APPROACH_HORIZON))
    for scenario in ('entry', 'approach'):
        jobs = [(2800000+i, scenario, (.35, .75, 1.)[i % 3]) for i in range(report['pairs'])]
        report[scenario] = {}
        for name, residual in [('baseline', None), ('candidate', policy['lane_policy'])]:
            result = evaluate(pool, residual, jobs)
            if scenario == 'approach':
                result['crossed_yellow'] = sum(r['crossed_yellow'] for r in result['rows'])
            report[scenario][name] = result
            print(scenario, name, result['statuses'], result['mean_error_m'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('data/rl/lane_choice/approach.json'))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        save(args.out, check(pool))
