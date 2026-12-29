"""Compare matched full laps in the bright, dusty surface domain."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .stress_report import paired, stats


ROOT = Path('data/rl/surface')


def load(folder):
    batch = json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'))
    runs = batch['results']
    count = batch['requested']
    if count < 1 or batch['tested'] != count or len(runs) != count:
        raise ValueError(f'{folder} contains an incomplete evaluation')
    if sum(r['status'] == 'complete' for r in runs) != batch['completed']:
        raise ValueError(f'{folder} completion count does not match its results')
    runs.sort(key=lambda r: r['domain']['seed'])
    for seed, run in enumerate(runs, start=batch['seed']):
        domain = run['domain']
        if domain['seed'] != seed or 'floor_rgb' not in domain:
            raise ValueError(f'{folder} missing expected surface conditions at seed {seed}')
        if not isfinite(run['min_margin_m']) or not 0 < run['length_m'] < float('inf'):
            raise ValueError(f'{folder} invalid distances at seed {seed}')
        if run['status'] == 'complete':
            if (run['lap_s'] is None or not 0 < run['lap_s'] < float('inf')
                    or run['min_margin_m'] <= 0 or run['gates'] != 5):
                raise ValueError(f'{folder} invalid full lap at seed {seed}')
        elif run['status'] not in ('lane_exit', 'vision_lost', 'timeout'):
            raise ValueError(f'{folder} invalid full-lap status at seed {seed}')
    return batch


def report(old, new, out):
    a, b = load(old), load(new)
    # Checks equality of the entire sampled domain, track length and resolution.
    rows = list(paired(a, b))
    both = []
    for r in rows:
        r['delta_margin_mm'] = None
        if r['old_status'] == r['new_status'] == 'complete':
            r['delta_margin_mm'] = 1000 * (r['new_min_margin_m'] - r['old_min_margin_m'])
            both.append(r)
    changes = [r['delta_margin_mm'] for r in both]
    summary = dict(
        width=a['width'], seed=a['seed'], count=len(rows),
        old=dict(stats(a['results']), weights=a['weights']),
        new=dict(stats(b['results']), weights=b['weights']),
        both=len(both), gained=b['completed']-len(both), lost=a['completed']-len(both),
        neither=len(rows)-a['completed']-b['completed']+len(both),
        improved_clearance=sum(x > 0 for x in changes),
        reduced_clearance=sum(x < 0 for x in changes),
        unchanged_clearance=sum(x == 0 for x in changes),
        median_delta_mm=median(changes) if changes else None,
        min_delta_mm=min(changes, default=None))
    for label in ('old', 'new'):
        margins = [r[label+'_min_margin_m']*1000 for r in both]
        summary[label]['both_median_mm'] = median(margins) if margins else None
        summary[label]['both_worst_mm'] = min(margins, default=None)
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'paired.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out/'comparison.json').write_text(encoded+'\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', type=Path, default=ROOT/'old')
    p.add_argument('--new', type=Path, default=ROOT/'new')
    p.add_argument('--out', type=Path, default=ROOT)
    args = p.parse_args()
    print(json.dumps(report(**vars(args)), indent=2))
