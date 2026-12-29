"""Measure speed between existing straight-course landmarks in onboard footage."""
import argparse
from bisect import bisect_right
import csv
import json
from math import isfinite
from pathlib import Path


def records(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} 기록 형식을 확인하세요.')
        return list(reader)


def frames(root, row):
    data = [r for r in records(root/'frames.csv', ('seq', 'status', 'rx_ns', 'height', 'width', 'file'))
            if r['status'] == 'saved']
    if len(data) < 4 or len({(r['width'], r['height']) for r in data}) != 1:
        raise ValueError('같은 해상도의 저장 프레임 4장 이상이 필요합니다.')
    if not 0 <= row < int(data[0]['height']):
        raise ValueError('기준 행이 화면 밖입니다.')
    for key in ('rx_ns', 'seq'):
        if any(int(b[key]) <= int(a[key]) for a, b in zip(data, data[1:])):
            raise ValueError('프레임 시간과 번호의 순서를 확인하세요.')
    return data


def verify(path, speed, first, last):
    """Bracket all admissible crossing times using actual serial writes."""
    rows = [r for r in records(path, ('event', 'before_ns', 'after_ns', 'steer', 'speed'))
            if r['event'] == 'write']
    if not 91 <= speed <= 119 or len(rows) < 2:
        raise ValueError('전진 속도 명령과 송신 기록이 필요합니다.')
    times = [int(r['before_ns']) for r in rows]
    ends = [int(r['after_ns']) for r in rows]
    if any(b < a for a, b in zip(times, ends)) or any(
            b <= a for a, b in zip(ends, times[1:])):
        raise ValueError('모터 송신 시각 순서를 확인하세요.')
    i, j = bisect_right(ends, first)-1, bisect_right(times, last)
    if i < 0 or j >= len(rows):
        raise ValueError('영상의 계측 구간을 포함하는 모터 로그가 필요합니다.')
    for k in range(i, j):
        if (int(rows[k]['steer']) != 90 or int(rows[k]['speed']) != speed
                or times[k+1]-times[k] > 120_000_000):
            raise ValueError('계측 구간 조향·속도가 바뀌었거나 송신 공백이 120 ms를 넘습니다.')


def measure(args, data, entry, exit_seq):
    if not all(isfinite(v) and v >= 0 for v in (args.distance_m, args.latency_ms,
                                                  args.jitter_ms)) or not args.distance_m:
        raise ValueError('거리와 지연값을 확인하세요.')
    index = {int(r['seq']): i for i, r in enumerate(data)}
    i, j = index.get(entry, 0), index.get(exit_seq, 0)
    if not i or j <= i + 1:
        raise ValueError('진입과 진출 모두 직전 저장 영상이 필요하며 두 구간이 겹치면 안 됩니다.')
    offset, error = round(args.latency_ms * 1e6), round(args.jitter_ms * 1e6)
    a, b, c, d = (int(data[k]['rx_ns']) - offset for k in (i-1, i, j-1, j))
    t_min, t_max = c-b-2*error, d-a+2*error
    if t_min <= 0:
        raise ValueError('불확실성에 비해 계측 구간이 너무 짧습니다.')
    verify(args.motor, args.speed, a-error, d+error)
    dt = (c+d-a-b)/2
    return dict(speed=args.speed, distance_m=args.distance_m, row=args.row,
                entry_seq=entry, exit_seq=exit_seq, latency_ms=args.latency_ms,
                jitter_ms=args.jitter_ms, elapsed_ms=dt/1e6, mps=args.distance_m*1e9/dt,
                mps_interval=[args.distance_m*1e9/t_max, args.distance_m*1e9/t_min],
                motor=str(args.motor), timing='rx_ns crossing brackets, fixed distance')


def choose(root, data, y):
    import cv2
    import numpy as np
    window = 'Onboard | A/D +/-1 J/L +/-10  1 entry  2 exit  S save  Esc cancel'
    i, entry, finish = 0, None, None
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            seq = int(data[i]['seq'])
            frame = cv2.imdecode(np.fromfile(root/data[i]['file'], np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'영상 읽기 실패 {seq}')
            h, w = frame.shape[:2]
            cv2.line(frame, (0, y), (w-1, y), (0, 200, 255))
            cv2.line(frame, (w//2, y-9), (w//2, y+9), (0, 200, 255))
            cv2.putText(frame, f'seq {seq}   1={entry}  2={finish}', (5, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, frame)
            key = cv2.waitKey(0) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit('취소')
            if key in b'adjl':
                i = max(0, min(len(data)-1, i + dict(zip(b'adjl', (-1, 1, -10, 10)))[key]))
            elif key == ord('1'):
                entry = seq
            elif key == ord('2'):
                finish = seq
            elif key == ord('s') and None not in (entry, finish):
                return entry, finish
    finally:
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--motor', type=Path, required=True)
    p.add_argument('--speed', type=int, required=True)
    p.add_argument('--distance-m', type=float, required=True)
    p.add_argument('--row', type=int, required=True)
    p.add_argument('--entry-seq', type=int)
    p.add_argument('--exit-seq', type=int)
    p.add_argument('--latency-ms', type=float, default=0.)
    p.add_argument('--jitter-ms', type=float, default=0.)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    pair = (args.entry_seq, args.exit_seq)
    if pair.count(None) == 1:
        p.error('진입과 진출 번호를 모두 지정하세요.')
    try:
        from .common import same_boot
        if not same_boot(args.root, args.motor):
            print('boot.txt 누락 · 같은 Jetson에서 재부팅 없이 기록했는지 확인하세요.')
        data = frames(args.root, args.row)
        if args.entry_seq is None:
            pair = choose(args.root, data, args.row)
        result = measure(args, data, *pair)
        path = args.out or args.root/'gate-speed.json'
        with path.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(f"{result['mps']:.3f} m/s  {result['mps_interval']}  {path}")
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
