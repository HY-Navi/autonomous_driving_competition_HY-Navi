"""Validate a complete surface training history and export selected and final weights."""
import argparse
import json
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).parent


def export(train, selected):
    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))

    history = load(train/'history.json')
    best = load(train/'policy.json')
    if (best.get('domain') != 'surface' or len(history) != best['epochs'] + 1
            or len(history) < 2 or history[0]['weights'] != load(ROOT/'policy_stress.json')['weights']):
        raise ValueError('Incomplete surface history or different parent policy')
    examples = []
    steps = 0
    for i, row in enumerate(history):
        seeds = row['train_domains']
        if (row['epoch'] != i or row['steps'] <= steps or len(row['weights']) != 5
                or not all(map(isfinite, row['weights'] + [row['score']]))
                or len(seeds) != (8 if i else 0)
                or any(not 100000 <= seed < 160000 for seed in seeds)):
            raise ValueError(f'Unexpected training history at epoch {i}')
        steps = row['steps']
        examples.extend(seeds)
    winner = max(history, key=lambda r: r['score'])
    fields = ['epoch', 'steps', 'weights', 'score', 'passed']
    if any(best[k] != winner[k] for k in fields):
        raise ValueError('Best checkpoint is inconsistent with the history')
    summary = dict(total_steps=steps, training_rollouts=2*len(examples),
                   unique_training_seeds=len(set(examples)),
                   validation_rollouts=len(history)*len(best['validation_seeds']))
    for target, source, rule in ((selected, winner, 'maximum validation score'),
                                 (train/'final.json', history[-1], 'last update')):
        result = dict(best, **summary, selection=rule)
        result.update({k: source[k] for k in fields})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(f"{target}  epoch {result['epoch']}  score {result['score']:.3f}")
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, default=Path('data/rl/surface/train'))
    p.add_argument('--selected', type=Path, default=Path('data/rl/surface/selected.json'))
    print(export(**vars(p.parse_args())))
