"""Print an A4 calibration target and fit an OpenCV camera model from raw images."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PATTERN = (9, 6)
MIN_VIEWS = 12


def board(path):
    """A white paper border surrounds 10 by 7 squares of side 25 mm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = [f'<rect x="{23.5+25*x}" y="{17.5+25*y}" width="25" height="25"/>'
             for x in range(10) for y in range(7) if (x+y) % 2 == 0]
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
        'viewBox="0 0 297 210">\n<rect width="297" height="210" fill="white"/>\n'
        + '\n'.join(cells) + '\n</svg>\n', encoding='utf-8')


def read(path):
    # cv2.imread does not support all Windows paths with Korean characters.
    raw = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None


def choose(views, size):
    """Farthest-point sampling of the four outer corners, modulo a 180° flip."""
    edge = np.stack([v[1][[0, 8, -1, -9], 0] for v in views]) / size
    # Begin with the largest board. Keep a limited number of distinct poses.
    current = int(np.argmax(np.linalg.norm(edge[:, 0]-edge[:, 2], axis=1)))
    closest = np.full(len(views), np.inf)
    selected = []
    while len(selected) < 35:
        selected.append(views[current])
        for reference in (edge[current], np.roll(edge[current], 2, axis=0)):
            distances = np.sqrt(np.mean(np.sum((edge - reference)**2, axis=2), axis=1))
            closest = np.minimum(closest, distances)
        current = int(np.argmax(closest))
        if closest[current] < .035:
            break
    return selected


def fit(folder, out=None, square_mm=25., max_frames=180):
    if not np.isfinite(square_mm) or square_mm <= 0 or max_frames < MIN_VIEWS:
        raise ValueError('격자 크기는 양수, 최대 표본 수는 12 이상이어야 합니다.')
    out = out or folder/'lens'
    source = folder/'frames' if (folder/'frames').is_dir() else folder
    if (out/'calibration.json').exists():
        raise ValueError('기존 보정값이 있습니다. --out 으로 새 결과 폴더를 지정하세요.')
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not files:
        raise ValueError(f'PNG 또는 JPEG 원본이 없습니다. {source}')
    indices = np.linspace(0, len(files)-1, min(max_frames, len(files)), dtype=int)
    views, rows = [], []
    size = None
    for i in indices:
        path = files[i]
        row = dict(file=path.name, status='unreadable')
        rows.append(row)
        frame = read(path)
        if frame is None:
            continue
        shape = frame.shape[1], frame.shape[0]
        size = size or shape
        if shape != size:
            raise ValueError(f'해상도 혼합 {path.name} {shape}, 최초 {size}')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, PATTERN)
        row['status'] = 'similar_or_limit' if found else 'not_found'
        if found:
            views.append((row, corners))
    selected = choose(views, size) if views else []
    for row, _ in selected:
        row['status'] = 'selected'
    out.mkdir(parents=True, exist_ok=True)

    def write_audit():
        with (out/'views.csv').open('w', newline='', encoding='utf-8-sig') as log:
            writer = csv.DictWriter(log, fieldnames=['file', 'status', 'rms_px'])
            writer.writeheader()
            writer.writerows(rows)

    write_audit()
    if len(selected) < MIN_VIEWS:
        raise ValueError(f'서로 다른 자세가 부족합니다. {len(selected)}/{MIN_VIEWS}장, {out}/views.csv 확인')
    grid = np.zeros((np.prod(PATTERN), 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2) * square_mm
    pixels = [corners for _, corners in selected]
    rms, K, dist, rotations, translations = cv2.calibrateCamera(
        [grid] * len(selected), pixels, size, None, None)
    if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(dist).all():
        raise ValueError('유효한 보정값을 얻지 못했습니다. 격자 각도와 초점을 확인하세요.')
    for (row, points), r, t in zip(selected, rotations, translations):
        projected = cv2.projectPoints(grid, r, t, K, dist)[0]
        row['rms_px'] = float(np.sqrt(np.mean(np.sum((points - projected)**2, axis=2))))
    write_audit()
    normals = np.stack([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    warnings = []
    if (normals @ normals.T).min() > np.cos(np.deg2rad(15)):
        warnings.append('격자 기울기 다양성이 낮음')
    if min(np.ptp(np.vstack(pixels)[:, 0], axis=0) / size) < .7:
        warnings.append('화면 가장자리 표본이 부족함')
    if rms > .6 or max(row['rms_px'] for row, _ in selected) > 1.:
        warnings.append('재투영 오차가 큼')
    example = selected[0][0]['file']
    undistorted = cv2.undistort(read(source/example), K, dist)
    ok, encoded = cv2.imencode('.png', undistorted)
    if not ok:
        raise OSError('보정 예시를 저장하지 못했습니다.')
    encoded.tofile(out/'undistorted.png')
    report = dict(width=size[0], height=size[1], model='opencv_pinhole',
                  K=K.tolist(), dist=dist.ravel().tolist(), rms_px=rms,
                  square_mm=square_mm, inner_corners=PATTERN, total=len(files),
                  sampled=len(rows), detected=len(views), used=len(selected),
                  example=example, views=[row for row, _ in selected], warnings=warnings)
    (out/'calibration.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                  allow_nan=False)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pattern = sub.add_parser('board', help='A4 가로 25 mm 체커보드')
    pattern.add_argument('--out', type=Path, default=Path('data/board.svg'))
    solve = sub.add_parser('fit', help='원본 PNG/JPEG로 렌즈 보정')
    solve.add_argument('folder', type=Path)
    solve.add_argument('--out', type=Path)
    solve.add_argument('--square-mm', type=float, default=25.)
    solve.add_argument('--max-frames', type=int, default=180)
    args = parser.parse_args()
    try:
        if args.command == 'board':
            board(args.out)
            print(args.out)
            return
        result = fit(args.folder, args.out, args.square_mm, args.max_frames)
        print(f"{result['used']} views, RMS {result['rms_px']:.3f} px")
        print((args.out or args.folder/'lens') / 'calibration.json')
        for message in result['warnings']:
            print(f'재점검 · {message}')
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
