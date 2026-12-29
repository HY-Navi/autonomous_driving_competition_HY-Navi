"""Offline lens check from ROS CameraInfo or straight features already on site."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .common import json_file


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'영상 읽기 실패 · {path}')
    return image


def save_example(path, image, K, dist):
    ok, png = cv2.imencode('.png', cv2.undistort(image, K, dist))
    if not ok:
        raise OSError('미리보기 저장 실패')
    png.tofile(path)


def check_info(meta, size):
    w, h = size
    if (meta.get('width'), meta.get('height')) != (w, h):
        raise ValueError('CameraInfo와 영상 해상도가 다릅니다.')
    model = meta.get('distortion_model')
    expected = {'plumb_bob': 5, 'rational_polynomial': 8}.get(model)
    if expected is None:
        raise ValueError(f'지원하지 않는 왜곡 모델 · {model}')
    K = np.asarray(meta.get('k', meta.get('K')), float).reshape(3, 3)
    d = np.asarray(meta.get('d', meta.get('D')), float).flatten()
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0 or not (
            0 <= K[0, 2] < w and 0 <= K[1, 2] < h and
            np.allclose(K[2], [0, 0, 1]) and np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError('내부 행렬 K가 유효하지 않습니다.')
    if d.size != expected or not np.isfinite(d).all():
        raise ValueError('왜곡 계수 개수 또는 값이 잘못되었습니다.')
    if any(meta.get(k, 0) not in (0, 1) for k in ('binning_x', 'binning_y')):
        raise ValueError('비닝 영상은 내부 행렬을 별도로 확인하세요.')
    roi = meta.get('roi') or {}
    if isinstance(roi, list):
        roi = dict(zip(('x_offset', 'y_offset', 'width', 'height'), roi, strict=True))
    if not isinstance(roi, dict):
        raise ValueError('ROI 형식을 확인하세요.')
    if (roi.get('x_offset') or roi.get('y_offset') or
            roi.get('width', 0) not in (0, w) or roi.get('height', 0) not in (0, h)):
        raise ValueError('잘라낸 영상은 내부 행렬을 별도로 확인하세요.')
    warnings = [] if d.any() else ['모든 왜곡 계수가 0입니다. 기본값인지 보정된 영상인지 확인하세요.']
    return dict(source='camera_info', model=model, width=w, height=h,
                K=K.tolist(), dist=d.tolist(), warnings=warnings)


def export_info(root, out):
    if not (root/'camera_info.json').is_file():
        raise ValueError('녹화 중 CameraInfo를 받지 못했거나 값이 바뀌었습니다. 토픽도 확인하세요.')
    meta = json.loads((root/'camera_info.json').read_text(encoding='utf-8'))
    files = sorted((root/'frames').glob('*.png'))
    if not files:
        raise ValueError('frames/ 원본 PNG가 없습니다.')
    image = read_image(files[0])
    size = image.shape[1::-1]
    if (root/'frames.csv').exists():
        with (root/'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if meta.get('frame_id') and row.get('frame_id') and row['frame_id'] != meta['frame_id']:
                    raise ValueError('CameraInfo와 원본 영상의 frame_id가 다릅니다.')
                if (int(row['width']), int(row['height'])) != size:
                    raise ValueError('한 기록에 여러 해상도가 섞여 있습니다.')
    report = check_info(meta, size)
    if (out/'calibration.json').exists():
        raise ValueError('기존 보정값이 있습니다. 다른 --out 경로를 사용하세요.')
    out.mkdir(parents=True, exist_ok=True)
    save_example(out/'camera_info_preview.png', image, np.asarray(report['K']),
                 np.asarray(report['dist']))
    json_file(out/'calibration.json', report)
    return report


def straighten(points, coefficient):
    """Invert r_distorted = r * (1 + coefficient * r²) on its monotone branch."""
    r2 = np.sum(points**2, axis=1)
    scale = np.ones(len(points))
    for _ in range(9):
        q = coefficient * r2 * scale**2
        scale -= (scale*(1+q) - 1) / (1+3*q)
    return points * scale[:, None]


def fit(lines, size, fx=None, fy=None):
    """Fit a single radial term. Reserve the last annotated view for evaluation."""
    if (fx is None and fy is not None) or any(
            f is not None and (f <= 0 or not np.isfinite(f)) for f in (fx, fy)):
        raise ValueError('양수 --fx를 먼저 지정하세요.')
    w, h = size
    centre = (np.array(size)-1) / 2
    # Normalise such that a corner has unit radius even with unequal fx and fy.
    shape = np.array([1., (fy or fx)/fx if fx else 1.])
    basis = shape * np.linalg.norm(centre/shape)
    views = list(dict.fromkeys(item['file'] for item in lines))
    if len(views) < 3 or len(lines) < 5:
        raise ValueError('서로 다른 3프레임 이상에서 총 5개 이상 직선을 표시하세요.')
    train, check = [], []
    for item in lines:
        p = np.asarray(item['points'], float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(np.unique(p, axis=0)) < 6 or
                not np.isfinite(p).all() or np.any(p < 0) or np.any(p >= size)):
            raise ValueError('각 선에 서로 다른 점이 6개 이상 필요합니다.')
        axis = p[-1] - p[0]
        length = np.linalg.norm(axis)
        if length < .22 * min(w, h):
            raise ValueError('선의 양 끝이 너무 가깝습니다.')
        if abs(np.linalg.det([axis/length, centre-p[0]])) < .05 * min(w, h):
            raise ValueError('중앙을 지나는 직선은 왜곡 추정에 부적합합니다.')
        (check if item['file'] == views[-1] else train).append((p-centre)/basis)
    if len(train) < 4:
        raise ValueError('마지막 검증 프레임을 제외하고 직선 4개 이상이 필요합니다.')

    def error(a, samples=train):
        mse = []
        for points in samples:
            corrected = basis * straighten(points, a)
            distances = np.linalg.svd(corrected - corrected.mean(axis=0), compute_uv=False)
            mse.append(distances[-1]**2 / len(points))
        return float(np.sqrt(np.mean(mse)))

    # The lower bound keeps the inverse well-defined through the frame corners.
    low, high = -.145, .55
    for _ in range(3):
        grid = np.linspace(low, high, 41)
        i = int(np.argmin([error(v) for v in grid]))
        low, high = grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]
    a = float(grid[i])
    before, after = error(0., check), error(a, check)
    warnings = []
    if i in (0, len(grid)-1):
        warnings.append('탐색 경계에 도달했습니다.')
    if before-after < .15:
        warnings.append('검증 프레임에서 직선성 개선이 작거나 악화됐습니다.')
    if after > 2 or error(a) > 2:
        warnings.append('표시점 오차 또는 모델 불일치가 큽니다.')
    if max(float(np.linalg.norm(q, axis=1).max()) for q in train) < .7:
        warnings.append('가장자리 표본이 부족합니다.')
    report = dict(source='straight_edges', width=w, height=h, assumed_center=centre.tolist(),
                  normalization_px=basis.tolist(), normalized_coefficient=a,
                  assumed_fx=fx, assumed_fy=fy or fx,
                  k1_if_assumed_focal_correct=a*(fx/basis[0])**2 if fx else None,
                  training_lines=len(train), held_out=views[-1], held_out_lines=len(check),
                  train_before_px=error(0.), train_after_px=error(a),
                  validation_before_px=before, validation_after_px=after, warnings=warnings)
    # This matrix only converts the radial model to pixel coordinates for display.
    mapping = np.diag([*basis, 1.])
    mapping[:2, 2] = centre
    return report, mapping


def mark(files, size):
    name = 'Straight edge | click 6+ points in order | Space add | U undo | A D move | S finish'
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    items, clicked = [], []
    index = 0

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append([x, y])

    try:
        cv2.setMouseCallback(name, mouse)
        while True:
            frame = read_image(files[index])
            if frame.shape[1::-1] != size:
                raise ValueError('해상도 변경')
            while True:
                shown = frame.copy()
                for item in items:
                    if item['file'] == files[index].name:
                        cv2.polylines(shown, [np.int32(item['points'])], False, (0, 220, 0), 1)
                for pt in clicked:
                    cv2.circle(shown, pt, 2, (0, 185, 255), -1)
                text = f'{index+1}/{len(files)}   {len(items)} lines   {len(clicked)} points'
                cv2.putText(shown, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 230, 255), 2)
                cv2.imshow(name, shown)
                key = cv2.waitKey(30) & 255
                if key == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                    return []
                if key == ord('u'):
                    if clicked:
                        clicked.pop()
                    elif items:
                        items.pop()
                if key == 32 and len(clicked) >= 6:
                    items.append(dict(file=files[index].name, points=clicked.copy()))
                    clicked.clear()
                if key == ord('s') and not clicked:
                    return items
                if key in b'ad' and not clicked:
                    index = (index + (1 if key == ord('d') else -1)) % len(files)
                    break
    finally:
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    for name in ('info', 'lines'):
        cmd = sub.add_parser(name)
        cmd.add_argument('folder', type=Path)
        cmd.add_argument('--out', type=Path)
        if name == 'lines':
            cmd.add_argument('--fx', type=float)
            cmd.add_argument('--fy', type=float)
            cmd.add_argument('--marks', type=Path)
    args = p.parse_args()
    root = args.folder
    out = args.out or root/'lens'
    fallback = ('PC에서 원본 영상의 직선 차선이나 벽 모서리로 왜곡을 추정할 수 있습니다.\n'
                f'python -m src.measure.intrinsics lines "{root}"')
    try:
        if args.action == 'info':
            result = export_info(root, out)
            if result['warnings']:
                print(fallback, flush=True)
        else:
            files = sorted((root/'frames').glob('*.png'))
            if not files:
                raise ValueError('frames/ 원본 PNG가 없습니다.')
            size = read_image(files[0]).shape[1::-1]
            if args.marks:
                lines = json.loads(args.marks.read_text(encoding='utf-8'))
            else:
                sample = np.linspace(0, len(files)-1, min(len(files), 60), dtype=int)
                lines = mark([files[i] for i in sample], size)
                if not lines:
                    return
            out.mkdir(parents=True, exist_ok=True)
            json_file(out/'lines.json', lines)
            result, matrix = fit(lines, size, args.fx, args.fy)
            image = read_image(root/'frames'/result['held_out'])
            save_example(out/'line_preview.png', image, matrix,
                         np.array([result['normalized_coefficient'], 0., 0., 0., 0.]))
            json_file(out/'line_fit.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, TypeError, ValueError, KeyError, cv2.error) as exc:
        if args.action == 'info' and (root/'frames').is_dir() and not (out/'calibration.json').exists():
            p.error(f'{exc}\n{fallback}')
        p.error(str(exc))


if __name__ == '__main__':
    main()
