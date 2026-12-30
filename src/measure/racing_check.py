"""Stationary camera inference or offline scan diagnostics. No motor commands."""
import argparse
from collections import Counter
from math import degrees
from pathlib import Path
from types import SimpleNamespace

from src.vehicle.lidar_guard import MAX_AGE_NS, assess


class ScanSummary:
    """Compare single-frame decisions, without interpreting them as a drive."""
    def __init__(self):
        self.last_stamp = 0
        self.times = []
        self.ages = []
        self.scans = []
        self.reasons = Counter()

    def receive(self, msg, rx, ros, stamp):
        if stamp <= self.last_stamp:
            self.reasons['timestamp'] += 1
            return
        if not 0 <= ros-stamp < MAX_AGE_NS:
            self.reasons['stale'] += 1
            return
        self.last_stamp = stamp
        try:
            scan = assess(msg)
        except ValueError:
            self.reasons['invalid_geometry'] += 1
            return
        self.times.append(rx)
        self.ages.append((ros-stamp)*1e-6)
        self.scans.append(scan)
        self.reasons[scan.reason] += 1

    def summary(self):
        rows = self.scans
        old = sum(s.prior_count_ok for s in rows)
        gaps = [b-a for a, b in zip(self.times, self.times[1:])]
        return dict(scans=sum(self.reasons.values()), reasons=dict(self.reasons),
                    prior_count_ok=old, current_ok=self.reasons['dense']+self.reasons['distributed'],
                    max_gap_ms=max(gaps)*1e-6 if gaps else None,
                    max_age_ms=max(self.ages, default=None),
                    centre_min=min((s.centre for s in rows), default=None),
                    centre_max=max((s.centre for s in rows), default=None),
                    front_min=min((s.front for s in rows), default=None),
                    front_max=max((s.front for s in rows), default=None),
                    front_inf=sum(s.missing for s in rows),
                    front_invalid=sum(s.invalid for s in rows),
                    min_valid_m=min((s.nearest for s in rows if s.nearest is not None), default=None))


def replay(folder):
    import csv
    import numpy as np
    ranges = np.load(folder/'ranges.npy', allow_pickle=False)
    report = ScanSummary()
    with (folder/'scans.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            i, n = int(row['start']), int(row['count'])
            if i < 0 or n < 1 or i+n > len(ranges):
                raise ValueError('Truncated scan archive')
            scan = SimpleNamespace(ranges=ranges[i:i+n], **{
                k: float(row[k]) for k in ('angle_min', 'angle_increment', 'range_min', 'range_max')})
            report.receive(scan, int(row['rx_ns']), int(row['ros_ns']), int(row['header_ns']))
    return report.summary()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--seconds', type=int, default=6, choices=range(3, 31))
    p.add_argument('--replay', type=Path, help='기존 scans.csv와 ranges.npy를 오프라인 분석')
    args = p.parse_args()
    if args.replay:
        print(replay(args.replay))
        return
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.measure.racing_check')
    from src.measure.common import subscribe
    from src.measure.shadow import start_sensors
    from src.debug.sensors import decode_image
    from sim.rl.racing_policy import CameraPolicy
    import cv2

    policy = CameraPolicy()
    angles, scans = [], ScanSummary()
    missed = frames = 0

    def camera(msg, rx, ros, stamp):
        nonlocal missed, frames
        frames += 1
        if not 0 <= ros - stamp < 100_000_000:
            missed += 1
            return
        rgb = cv2.cvtColor(decode_image(msg), cv2.COLOR_BGR2RGB)
        try:
            angles.append(policy.update(rgb))
        except RuntimeError:
            missed += 1

    def scan(msg, rx, ros):
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        scans.receive(msg, rx, ros, stamp)

    args.domain_id = 83
    args.topic, args.scan_topic = '/camera/image_raw', '/scan'
    subscribe(args, camera, scan=scan, drivers=start_sensors)
    print('camera', frames, 'valid', len(angles), 'missed', missed,
          'pitch_deg', degrees(policy.arc.pitch), 'steer_rad', (min(angles), max(angles)) if angles else None)
    print(scans.summary())


if __name__ == '__main__':
    main()
