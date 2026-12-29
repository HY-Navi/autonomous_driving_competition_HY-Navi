"""Build a silent review AVI from the lossless frames, using callback timestamps."""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


def preview(root, fps=30):
    with (root/'frames.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['status'] == 'saved']
    times = [int(r['rx_ns']) for r in rows]
    if len(rows) < 2 or not 1 <= fps <= 120 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('시간순으로 기록된 영상 2장 이상과 재생률 1~120이 필요합니다.')
    dest = root/'preview.avi'
    if dest.exists():
        raise FileExistsError(dest)
    writer = None
    try:
        i = 0
        prev = -1
        for frame in range(math.ceil((times[-1]-times[0])*fps/1e9)+1):
            now = times[0]+round(frame*1e9/fps)
            while i+1 < len(times) and times[i+1] <= now:
                i += 1
            if i != prev:
                image = cv2.imdecode(np.fromfile(root/rows[i]['file'], np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(rows[i]['file'])
                h, w = image.shape[:2]
                if writer is None:
                    size = w, h
                    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'MJPG'), fps, size)
                    if not writer.isOpened():
                        raise OSError(dest)
                if size != (w, h):
                    raise ValueError('기록 중 해상도 변경')
                prev = i
            writer.write(image)
    finally:
        if writer is not None:
            writer.release()
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    print(preview(args.folder, args.fps))
