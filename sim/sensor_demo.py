"""Reproducible offline example for the same Session used by ROS callbacks."""
from datetime import datetime
from math import pi
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.debug.sensors import Session, report
from . import scene


def example(path):
    model, data = scene.load(signal='red')
    image = cv2.cvtColor(scene.camera_rgb(model, data), cv2.COLOR_RGB2BGR)
    ranges = scene.lidar_ranges(model, data)

    # Most rays clear the flat track. Simulate a 3 m background for this example only.
    ranges = np.minimum(ranges, 3.0)
    rng = np.random.default_rng(23)
    with (path / 'metrics.csv').open('x', newline='') as stream:
        session = Session(stream, path)
        for i in range(80):
            t = i / 20
            if i in (20, 42):
                session.mark(t)
            session.check(t)
            if 44 <= i < 58:   # A 700 ms outage in section 2.
                continue
            now_ns = 10**9 + i * 50_000_000
            if i % 4 == 0:
                scan = SimpleNamespace(ranges=ranges.copy(), angle_min=0.,
                                       angle_increment=pi / 180, range_min=.12, range_max=12.)
                if i == 32:
                    scan.ranges[162] = .35
                session.receive('lidar', t, now_ns, now_ns - 25_000_000, lambda: scan)
            noise = rng.integers(-2, 3, (*image.shape[:2], 1), dtype=np.int16)
            frame = np.clip(image + noise, 0, 255).astype(np.uint8)
            if 20 <= i <= 22:
                frame[325::3, 165:300:3] = 255
            lag = 180_000_000 if i == 58 else 5_000_000
            session.receive('camera', t, now_ns, now_ns - lag, lambda: frame)


if __name__ == '__main__':
    directory = Path('data') / datetime.now().strftime('demo-%Y%m%d-%H%M%S-%f')
    directory.mkdir(parents=True)
    print(f'모의 센서 기록 · {directory}')
    example(directory)
    report(directory)
