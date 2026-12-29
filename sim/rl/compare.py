"""Check matching seeds and export paired full-lap results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def compare(folder):
    groups = {}
    reference = None
    for name in ('baseline', 'vision-only', 'trained'):
        report = json.loads((folder / name / 'summary.json').read_text())
        rows = report['results']
        domains = [row['domain'] for row in rows]
        if len(rows) != report['requested'] or len({d['seed'] for d in domains}) != len(rows):
            raise ValueError(f'Incomplete or duplicate trials in {name}')
        if reference is None:
            reference = (report['width'], domains)
        if reference != (report['width'], domains):
            raise ValueError(f'Domain mismatch in {name}')
        groups[name] = rows
        good = [r for r in rows if r['status'] == 'complete']
        print(f'{name}: {len(good)}/{len(rows)}', end=' ')
        if good:
            margins = [1000*r['min_margin_m'] for r in good]
            print(f'lap median {median(r["lap_s"] for r in good):.2f}s, '
                  f'clearance median {median(margins):.2f}mm, worst {min(margins):.2f}mm')
        else:
            print()
    paired = []
    for i, d in enumerate(domains):
        row = dict(d)
        for name, trials in groups.items():
            for key in ('status', 'lap_s', 'min_margin_m', 'gates', 'dropped'):
                row[f'{name}_{key}'] = trials[i][key]
        paired.append(row)
    with (folder/'paired.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)
    improved = sum(t['min_margin_m'] > v['min_margin_m']
                   for t, v in zip(groups['trained'], groups['vision-only']))
    print(f'Improved minimum clearance after retraining: {improved}/{len(paired)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=Path('data/rl/dr'))
    compare(p.parse_args().folder)
