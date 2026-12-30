"""Compare camera racing evaluations on identical simulation conditions."""
import argparse
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median


def load(folder):
    run = json.loads((Path(folder)/'summary.json').read_text(encoding='utf-8-sig'))
    rows = run['results']
    seeds = {r['domain']['seed'] for r in rows}
    if not rows or len(rows) != run['tested'] or len(seeds) != len(rows):
        raise ValueError(f'Empty, incomplete or duplicate seeds in {folder}')
    if run['completed'] != sum(r['status'] == 'complete' for r in rows):
        raise ValueError(f'Incorrect completion count in {folder}')
    for r in rows:
        t = r['lap_s']
        if ((r['status'] == 'complete') != (t is not None)
                or (t is not None and not 0 < t < float('inf'))
                or not 0 <= r['longest_overlap_s'] <= r['overlap_s'] < float('inf')
                or not isfinite(r['min_margin_m'])):
            raise ValueError(f'Invalid result at seed {r["domain"]["seed"]} in {folder}')
    rows.sort(key=lambda r: r['domain']['seed'])
    return run


def midpoint(values):
    return round(median(values), 6) if values else None


def stats(rows):
    complete = [r for r in rows if r['status'] == 'complete']
    return dict(completed=len(complete),
                no_overlap_completed=sum(r['overlap_s'] == 0 for r in complete),
                median_s=midpoint([r['lap_s'] for r in complete]),
                max_recovery_s=max((r['longest_overlap_s'] for r in complete), default=None),
                failures=Counter(r['status'] for r in rows if r['status'] != 'complete'))


def compare(name, old, new):
    if (old['laps'] != new['laps'] or old['tested'] != new['tested']
            or old['nominal_geometry'] != new['nominal_geometry']
            or old['policy']['width'] != new['policy']['width']):
        raise ValueError(f'Incompatible evaluation settings in {name}')
    rows, changes, latency = [], [], {}
    for a, b in zip(old['results'], new['results'], strict=True):
        d = a['domain']
        if d != b['domain'] or a['radius_m'] != b['radius_m']:
            raise ValueError(f'Different conditions in {name} at seed {d["seed"]}')
        ticks = d['jetson_ticks'] + d['servo_ticks']
        counts = latency.setdefault(ticks, dict(tested=0, old_completed=0, new_completed=0))
        counts['tested'] += 1
        row = dict(group=name, laps=old['laps'], seed=d['seed'], mu=d['friction'],
                   radius_m=a['radius_m'], delay_ticks=ticks)
        for label, result in [('old', a), ('new', b)]:
            counts[label+'_completed'] += int(result['status'] == 'complete')
            for key in ('status', 'lap_s', 'min_margin_m', 'overlap_s', 'longest_overlap_s'):
                row[label+'_'+key] = result[key]
        row['change_s'] = None
        if a['status'] == b['status'] == 'complete':
            row['change_s'] = round(b['lap_s'] - a['lap_s'], 6)
            changes.append(row['change_s'])
        rows.append(row)
    summary = dict(laps=old['laps'], tested=len(rows),
                   old=stats(old['results']), new=stats(new['results']),
                   both_completed=len(changes), paired_median_change_s=midpoint(changes),
                   new_faster=sum(change < 0 for change in changes),
                   by_delay_ticks={str(k): latency[k] for k in sorted(latency)})
    return summary, rows


def report(pairs, out):
    comparisons, rows = {}, []
    for name, old, new in pairs:
        if name in comparisons:
            raise ValueError(f'Duplicate group {name}')
        comparisons[name], matched = compare(name, load(old), load(new))
        rows.extend(matched)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'paired.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out/'comparison.json').write_text(json.dumps(comparisons, indent=2, allow_nan=False)+'\n',
                                      encoding='utf-8')
    return comparisons


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', nargs=3, action='append', required=True,
                   metavar=('NAME', 'OLD_DIR', 'NEW_DIR'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(report(args.pair, args.out), indent=2))
