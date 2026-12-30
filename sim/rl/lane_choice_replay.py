"""Compare first-lap steering on local Jetson frames without ROS or motor I/O."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import cv2

from .fusion_policy import BASE_POLICY, FusionDriver, read_policy, steering_code
from .local_policy import Driver, clip


def frames(folder):
    """Accept a capture or just its numbered PNGs, including partial copies."""
    directory = folder/'frames' if (folder/'frames').is_dir() else folder
    manifest = directory.parent/'frames.csv'
    if not manifest.exists():
        files = sorted((int(p.stem), p) for p in directory.glob('*.png') if p.stem.isdigit())
        return len(files), files
    files = []
    listed = 0
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            listed += 1
            path = (manifest.parent/row['file']).resolve()
            if row['status'] != 'saved' or not path.is_file():
                continue
            if path.parent != directory.resolve() or path.suffix.lower() != '.png':
                raise ValueError('Expected PNGs inside frames/')
            files.append((int(row['seq']), path))
    return listed, files


def replay(folder, lane_policy=None, stride=4):
    if stride < 1:
        raise ValueError('Expected a positive stride')
    listed, files = frames(folder)
    base = read_policy(BASE_POLICY)
    args = (base['weights'], base['profile']['pitch_deg'], base['cruise_mps'])
    last = None
    sampled = gaps = 0
    names = ['baseline', 'improved']
    if lane_policy is not None:
        names.append('choice')
    lost = dict.fromkeys(names, 0)
    pairs = list(combinations(names, 2))
    changed = {f'{a}_vs_{b}': 0 for a, b in pairs}
    examples = []
    for seq, path in files:
        if seq % stride:
            continue
        if last is None or seq != last + stride:
            gaps += int(last is not None)
            drivers = dict(baseline=Driver(*args), improved=FusionDriver(*args))
            if lane_policy is not None:
                drivers['choice'] = FusionDriver(*args, lane_policy=lane_policy)
            for driver in drivers.values():
                driver.change('lap_1')
        last = seq
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f'Unreadable frame {path}')
        rgb = cv2.cvtColor(cv2.resize(raw, (320, 240), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        row = dict(seq=seq)
        for key, driver in drivers.items():
            driver.steer = clip(driver.lane(rgb), -.34, .34)
            lost[key] += int(bool(driver.lost))
            row[key] = dict(rad=round(float(driver.steer), 5), lost=bool(driver.lost),
                            code=steering_code(driver.steer, base['fit']))
        sampled += 1
        for a, b in pairs:
            changed[f'{a}_vs_{b}'] += int(row[a]['code'] != row[b]['code'])
        if 500 <= seq <= 520:
            examples.append(row)
    if not sampled:
        raise ValueError(f'No sampled local frames in {folder}')
    return dict(run=folder.parent.name if folder.name == 'frames' else folder.name,
                listed=listed, local=len(files), missing=listed-len(files), sampled=sampled,
                gaps=gaps, lost=lost, code_changes=changed, examples=examples)


def report(folders, policy=None, stride=4):
    lane_policy = None if policy is None else json.loads(policy.read_text(encoding='utf-8'))['lane_policy']
    return dict(scope='Open-loop lap_1 steering on unlabelled images. '
                      'Baseline uses the original Arc, improved uses first-lap perception, '
                      'and optional choice adds the supplied learned lane policy. '
                      'Recorded motion is fixed. No lane or lap success estimate.',
                policy=policy.name if policy else None, stride=stride,
                runs=[replay(folder, lane_policy, stride) for folder in folders])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--policy', type=Path, help='Also compare a trained choice.json')
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = json.dumps(report(args.folders, args.policy, args.stride), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result+'\n', encoding='utf-8')
    print(result)
