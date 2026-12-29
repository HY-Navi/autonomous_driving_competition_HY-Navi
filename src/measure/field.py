"""저장된 카메라 영상으로 MuJoCo 노면 학습용 색상과 유효 하향각을 추정한다."""
import argparse
import csv
import json
from math import cos, degrees, sin
from pathlib import Path

import cv2
import numpy as np

from sim.rl.adaptive import HEIGHT, stripes
from sim.track.build import LINE
from .common import json_file
from .straight import StartingStraight


def colours(rgb, pitch):
    """Sample white stripe cores and adjacent mat on near-field scanlines."""
    v, u, width = stripes(rgb)
    scale = HEIGHT / (sin(pitch) + v*cos(pitch))
    keep = (width*scale > .5*LINE) & (width*scale < 2*LINE)
    h, w = rgb.shape[:2]
    f = h*np.sqrt(3)/2
    rows = np.int32(h/2 + v[keep]*f)
    centre = w/2 - u[keep]*f
    # Both neighbours must be darker, neutral road. Avoid borders and shadows
    # from objects by rejecting coloured or partly clipped stripe candidates.
    cols = np.int32(centre[:, None] + width[keep, None]*f*np.array([-1., -.2, 0., .2, 1.]))
    inside = (cols[:, 0] >= 0) & (cols[:, -1] < w)
    rows = rows[inside]
    samples = rgb[rows[:, None], cols[inside]].astype(float)
    paint = np.median(samples[:, 1:4], axis=1)
    road = samples[:, [0, 4]]
    neutral = (np.ptp(samples, axis=2) < 40).all(axis=1)
    good = neutral & (paint.min(axis=1) > road.max(axis=(1, 2)) + 30)
    if good.sum() < 8 or np.ptp(rows[good]) < .10*h:
        return None
    return np.median(road[good], axis=(0, 1)), np.median(paint[good], axis=0)


def first_active(folder):
    path = folder/'camera.csv'
    if not path.exists():
        return None
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['active'].lower() in ('true', '1'):
                return int(row['header_ns'])
    return None


def measure(folder):
    with (folder/'frames.csv').open(newline='', encoding='utf-8-sig') as f:
        frames = [r for r in csv.DictReader(f) if r['status'] == 'saved']
    capture = json.loads((folder/'capture.json').read_text(encoding='utf-8-sig'))
    if len(frames) != capture['saved'] or not frames:
        raise ValueError(f'{folder} · 저장 영상 수와 capture.json을 확인하세요.')
    active = first_active(folder)
    tracker = StartingStraight()
    samples = []
    for i, row in enumerate(frames):
        path = (folder/row['file']).resolve()
        if path.parent != (folder/'frames').resolve() or path.suffix.lower() != '.png':
            raise ValueError(f'{folder} · frames/ 아래의 PNG만 지원합니다.')
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (int(row['height']), int(row['width'])):
            raise ValueError(f'손상된 영상 또는 크기 불일치 · {path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if len(tracker.samples) < 8 and i < 20 and (active is None or int(row['header_ns']) < active):
            tracker.points(rgb)
        if tracker.samples:
            result = colours(rgb, tracker.pitch)
            if result is not None:
                samples.append(result)
    if len(tracker.samples) < 8:
        raise ValueError(f'{folder} · 출발 직선에서 양쪽 차선이 보이는 초기 영상 8장이 필요합니다.')
    if len(samples) < 8:
        raise ValueError(f'{folder} · 무채색 차선과 양쪽 노면을 관측한 영상이 부족합니다.')
    quality = dict(saved=len(frames), used=len(samples), pitch_samples=len(tracker.samples),
                   pitch_deg=round(degrees(tracker.pitch), 3),
                   pitch_source='before_active' if active is not None else 'first_20',
                   clipped_paint_frames=sum(bool(np.max(paint) >= 254) for _, paint in samples))
    return quality, samples


def build(folders, out):
    runs, samples = [], []
    for folder in folders:
        quality, values = measure(folder)
        runs.append(quality)
        samples.extend(values)
    pitch = [run['pitch_deg'] for run in runs]
    if np.ptp(pitch) > 3.:
        raise ValueError('회차의 유효 하향각 차이가 3°를 넘습니다. 카메라 설정별로 분리하세요.')
    floor, paint = np.median(samples, axis=0)
    profile = dict(pitch_deg=float(np.median(pitch)), floor_rgb=floor.tolist(),
                   paint_rgb=paint.tolist(), runs=runs)
    out.mkdir(exist_ok=True, parents=True)
    json_file(out/'profile.json', profile)
    return profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', nargs='+', type=Path, help='frames.csv와 frames/가 있는 기록 폴더')
    p.add_argument('--out', default=Path('data/rl/field'), type=Path)
    args = p.parse_args()
    try:
        profile = build(args.folders, args.out)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        p.error(str(exc))
    print(args.out/'profile.json', json.dumps(profile, ensure_ascii=False))


if __name__ == '__main__':
    main()
