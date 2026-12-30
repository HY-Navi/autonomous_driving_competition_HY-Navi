"""Offline observations and steering proposals on recorded images, without motor I/O.

Reports are open-loop diagnostics. Camera motion is fixed by the original run.
A gap over 1.5 camera periods or an invalid observation breaks the steering
history. Keep the mount calibration from the original starting straight.
"""
import argparse
import csv
import json
from math import degrees, isfinite, radians
from pathlib import Path

import cv2
import numpy as np

from .racing_policy import CORNER_KIND, KIND, control
from .racing_vision import Arc
from .reactive import steering_code


class Replay:
    def __init__(self, policy):
        self.weights = policy['weights']
        robust = policy['kind'] == CORNER_KIND
        if ((not robust and policy['kind'] != KIND) or policy['width'] != 240
                or policy['fps'] != 20 or len(self.weights) != (9 if robust else 6)
                or not all(map(isfinite, self.weights))):
            raise ValueError('Expected a 20 Hz 240×180 racing or corner policy')
        pitch = radians(policy['profile']['pitch_deg'])
        self.arc = Arc(pitch, robust=robust)
        self.changes = []
        self.valid = self.saturated = 0
        self.reset()

    def reset(self):
        self.previous = self.steer = self.speed = 0.
        self.code = None

    def update(self, rgb):
        angle = self.arc.observe(rgb, self.previous)
        if angle is None or not isfinite(angle):
            self.reset()
            return
        self.steer, self.speed = control(self.weights, angle, self.previous, self.steer, self.speed)
        self.previous = angle
        code = steering_code(self.steer, vehicle=True)
        if self.code is not None:
            self.changes.append(abs(code - self.code))
        self.code = code
        self.valid += 1
        self.saturated += int(code in (50, 130))

    def summary(self, decoded):
        return dict(estimated_pitch_deg=round(degrees(self.arc.pitch), 3),
                    detected=self.valid, undetected=decoded-self.valid,
                    detection_pct=round(100*self.valid/decoded, 3),
                    saturated=self.saturated, consecutive_pairs=len(self.changes),
                    jumps_over_15=sum(d > 15 for d in self.changes),
                    delta_p95=float(np.percentile(self.changes, 95)) if self.changes else None,
                    delta_max=max(self.changes, default=None))


def replay(folder, policies):
    trackers = [Replay(p) for p in policies]
    last = None
    decoded = missing = gaps = 0
    with (folder/'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            path = (folder/row['file']).resolve()
            if row['status'] != 'saved' or not path.is_file():
                missing += 1
                continue
            if path.parent != (folder/'frames').resolve() or path.suffix.lower() != '.png':
                raise ValueError('Expected frame PNGs inside frames/')
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (480, 640):
                raise ValueError('Expected a readable 640×480 frame')
            stamp, seq = int(row['header_ns']), int(row['seq'])
            if last and (seq != last[1]+1 or not 0 < stamp-last[0] <= 75_000_000):
                gaps += 1
                for tracker in trackers:
                    tracker.reset()
            last = stamp, seq
            rgb = cv2.cvtColor(cv2.resize(bgr, (240, 180), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
            for tracker in trackers:
                tracker.update(rgb)
            decoded += 1
    if not decoded:
        raise ValueError('No local frames')
    return dict(listed=decoded+missing, decoded=decoded, missing=missing, gaps=gaps,
                policies=[t.summary(decoded) for t in trackers])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--policy', action='append', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    policies = [json.loads(path.read_text()) for path in args.policy]
    data = dict(epochs=[p['epoch'] for p in policies], kinds=[p['kind'] for p in policies],
                trace_ids=[folder.name for folder in args.folders],
                runs=[replay(folder, policies) for folder in args.folders])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(data)


if __name__ == '__main__':
    main()
