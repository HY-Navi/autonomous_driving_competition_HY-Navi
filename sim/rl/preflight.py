"""Check the portable RL snapshot and run a two-lap smoke test without vehicle I/O."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from .stress_run import evaluate, read_weights

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/'results/rl'
SELECTED = ROOT/'sim/rl/policy_surface.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check():
    train = ARCHIVE/'surface/train'
    history = read(train/'history.json')
    selected = read(SELECTED)
    last = read(train/'final.json')
    if (len(history) != 51 or max(history, key=lambda row: row['score'])['epoch'] != selected['epoch']
            or last['epoch'] != 50 or read(train/'policy.json')['weights'] != selected['weights']
            or read(ARCHIVE/'two/comparison.json')['weights'] != selected['weights']):
        raise ValueError('RL snapshot and selected policy do not match')
    for checkpoint in (selected, last):
        if history[checkpoint['epoch']]['weights'] != checkpoint['weights']:
            raise ValueError('Training history has different weights')
    bundled = {
        'policy_surface.json': SELECTED,
        'policy_surface_final.json': train/'final.json',
        'policy_stress.json': ROOT/'sim/rl/policy_stress.json',
    }
    with ZipFile(ARCHIVE/'hy-measure.zip') as kit:
        if kit.testzip():
            raise ValueError('Invalid Jetson kit')
        for name, path in bundled.items():
            payload = json.loads(kit.read('sim/rl/'+name))
            if payload != read(path) or len(read_weights(path)) != 5:
                raise ValueError(f'Jetson policy mismatch: {name}')
    print(f"RL archive and Jetson kit OK. Selected epoch {selected['epoch']}, final epoch {last['epoch']}.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/rl/preflight'))
    args = parser.parse_args()
    check()
    evaluate(SELECTED, args.out, seed=180001, count=1, workers=1,
             width=320, video=False, surface=True, laps=2)
    result = read(args.out/'summary.json')['results'][0]
    if (result['status'] != 'complete' or result['gates'] != 9 or result['laps_completed'] != 2
            or result['min_margin_m'] <= 0):
        raise SystemExit(f"Two-lap test failed: {result['status']}")
    print(f"Timed two laps {result['lap_s']:.2f} s. Saved to {args.out/'summary.json'}")


if __name__ == '__main__':
    main()
