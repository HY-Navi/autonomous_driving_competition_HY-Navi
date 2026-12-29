"""Compare paired policies from stress_run and export per-seed metrics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median


def paired(old, new):
    if old['width'] != new['width'] or old['requested'] != new['requested']:
        raise ValueError('Resolution or sample size mismatch')
    seen = set()
    for a, b in zip(old['results'], new['results'], strict=True):
        d = a['domain']
        if d != b['domain'] or d['seed'] in seen or a['length_m'] != b['length_m']:
            raise ValueError('Conditions do not match or contain duplicates')
        seen.add(d['seed'])
        row = dict(width=old['width'], **d, length_m=a['length_m'])
        for label, run in [('old', a), ('new', b)]:
            row.update({label+'_'+key: val for key, val in run.items()
                        if key not in ('domain', 'length_m')})
        yield row
    if len(seen) != old['requested']:
        raise ValueError('Run is incomplete')


def stats(rows):
    good = [r for r in rows if r['status'] == 'complete']
    margins = [r['min_margin_m']*1000 for r in good]
    return dict(completed=len(good), count=len(rows), rate=len(good)/len(rows),
                median_lap_s=median(r['lap_s'] for r in good) if good else None,
                worst_mm=min(margins, default=None),
                median_mm=median(margins) if good else None,
                failures=Counter(r['status'] for r in rows if r['status'] != 'complete'),
                failure_gates=Counter(r['gates'] for r in rows if r['status'] != 'complete'))


def report(root, suffixes):
    rows = []
    results = {}
    for suffix in suffixes:
        a, b = [json.loads((root/f'{name}-{suffix}'/'summary.json').read_text())
                for name in ('old', 'new')]
        pairs = list(paired(a, b))
        rows.extend(pairs)
        both = [r for r in pairs if r['old_status'] == r['new_status'] == 'complete']
        results[suffix] = dict(old=stats(a['results']), new=stats(b['results']),
                               both=len(both), gained=b['completed']-len(both),
                               lost=a['completed']-len(both),
                               improved_clearance=sum(r['new_min_margin_m'] > r['old_min_margin_m']
                                                      for r in both))
    extra = root/'predict-only'/'summary.json'
    if 'stress' in suffixes and extra.exists():
        ref = json.loads(extra.read_text())
        batch = [r for r in rows if r['width'] == ref['width']][:ref['requested']]
        if len(ref['results']) != ref['requested']:
            raise ValueError('Incomplete fixed prediction comparison')
        for pair, init in zip(batch, ref['results'], strict=True):
            if any(pair[key] != val for key, val in init['domain'].items()):
                raise ValueError('Different prediction-only test conditions')
        results['prediction_check'] = dict(
            fixed=stats(ref['results']),
            old=sum(r['old_status'] == 'complete' for r in batch),
            new=sum(r['new_status'] == 'complete' for r in batch),
            count=len(batch))
    with (root/'paired.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (root/'comparison.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/rl/stress'))
    p.add_argument('--suffixes', nargs='+', default=['stress', '640'])
    args = p.parse_args()
    report(args.root, args.suffixes)
