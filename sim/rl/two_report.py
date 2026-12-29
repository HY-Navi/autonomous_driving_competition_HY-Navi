"""Verify uninterrupted two-lap runs against the original one-lap results."""
import argparse
from collections import Counter
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .surface_report import load

ROOT = Path('data/rl/two')


def check(first, run):
    """Gates are timestamped at crossing, but lap credit also requires valid vision and clearance."""
    seed = first['domain']['seed']
    gates = run['gate_times_s']
    times = run['lap_times_s']
    margins = run['lap_min_margin_m']
    n = len(times)
    ok = run['status'] == 'complete'
    if (first['domain'] != run['domain'] or first['length_m'] != run['length_m']
            or run['laps_requested'] != 2):
        raise ValueError(f'Mismatched conditions at {seed}')
    if (n != run['laps_completed'] or len(margins) != n or n > 2 or ok != (n == 2)
            or run['gates'] != len(gates) or len(gates) > 9
            or (n and len(gates) < 1+4*n) or len(gates) > 5+4*n
            or not isfinite(run['total_s']) or not isfinite(run['min_margin_m'])
            or any(not a < b <= run['total_s'] for a, b in zip([0.]+gates, gates))
            or any(not 0 < v < float('inf') or v < run['min_margin_m'] for v in margins)):
        raise ValueError(f'Invalid progress at {seed}')
    if run['status'] not in ('complete', 'vision_lost', 'timeout', 'lane_exit'):
        raise ValueError(f'Unknown failure at {seed}')
    if (run['status'] == 'lane_exit') != (run['min_margin_m'] <= 0):
        raise ValueError(f'Inconsistent clearance at {seed}')
    if not ok and (run['lap_s'] is not None or
                   (len(gates) == 5+4*n and gates[-1] != run['total_s'])):
        raise ValueError(f'Invalid failure time at {seed}')
    if any(not isclose(t, gates[i*4+4]-gates[i*4], abs_tol=1e-9) for i, t in enumerate(times)):
        raise ValueError(f'Invalid split at {seed}')
    if ok and (run['total_s'] != gates[8] or run['lap_s'] is None
               or not isclose(run['lap_s'], sum(times), abs_tol=1e-9)):
        raise ValueError(f'Invalid timed total at {seed}')
    if n:
        same = (first['status'] == 'complete' and first['gates'] == 5
                and first['lap_s'] == times[0] and first['total_s'] == gates[4])
    else:
        same = all(first[k] == run[k] for k in ('status', 'gates', 'total_s', 'min_margin_m'))
    if not same:
        raise ValueError(f'First lap does not match at {seed}')


def report(one, two, out):
    base = load(one)
    batch = json.loads((two/'summary.json').read_text(encoding='utf-8-sig'))
    runs = sorted(batch['results'], key=lambda r: r['domain']['seed'])
    if (batch['laps'] != 2 or batch['tested'] != len(runs)
            or any(base[k] != batch[k] for k in ('weights', 'width', 'seed', 'requested', 'tested'))):
        raise ValueError('Different policies, resolution, seed range or incomplete results')
    rows = []
    for first, run in zip(base['results'], runs, strict=True):
        check(first, run)
        row = dict(**first['domain'], one_status=first['status'], one_lap_s=first['lap_s'],
                   one_total_s=first['total_s'], one_gates=first['gates'],
                   two_status=run['status'], laps_completed=run['laps_completed'],
                   two_lap_s=run['lap_s'], total_s=run['total_s'], gates=run['gates'],
                   min_margin_mm=1000*run['min_margin_m'])
        for i in range(2):
            passed = i < run['laps_completed']
            row[f'lap{i+1}_s'] = run['lap_times_s'][i] if passed else None
            row[f'lap{i+1}_min_mm'] = 1000*run['lap_min_margin_m'][i] if passed else None
        for i in range(9):
            row[f'gate{i+1}_s'] = run['gate_times_s'][i] if i < run['gates'] else None
        rows.append(row)
    good = [r for r in rows if r['laps_completed'] == 2]
    n, first, both = len(runs), base['completed'], len(good)
    if batch['completed'] != both or batch['completed_by_lap'] != [first, both]:
        raise ValueError('Incorrect completion counts')
    failures = [r for r in rows if r['laps_completed'] < 2]
    summary = dict(count=n, width=batch['width'], seed=batch['seed'], weights=batch['weights'],
                   first_lap_matches=n, completed_by_lap=[first, both], first_rate=first/n,
                   two_rate=both/n, second_given_first=both/first if first else None,
                   failures_by_lap=[n-first, first-both], failures=Counter(r['two_status'] for r in failures),
                   failed_seeds=[r['seed'] for r in failures],
                   worst_mm=min((r['min_margin_mm'] for r in good), default=None))
    for key in ('lap1_s', 'lap2_s', 'two_lap_s', 'total_s', 'lap1_min_mm', 'lap2_min_mm', 'min_margin_mm'):
        summary['median_'+key] = median(r[key] for r in good) if good else None
    out.mkdir(parents=True, exist_ok=True)
    with (out/'paired.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out/'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--one', type=Path, default=Path('data/rl/surface/new'))
    p.add_argument('--two', type=Path, default=ROOT/'test')
    p.add_argument('--out', type=Path, default=ROOT)
    print(json.dumps(report(**vars(p.parse_args())), indent=2))
