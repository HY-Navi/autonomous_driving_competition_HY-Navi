"""Replay stationary scans or a saved collision decision offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.vehicle import mission_adapter
from src.vehicle.lidar_guard import MAX_AGE_NS, MISSION_WAIT_NS, assess
from .fusion_field_check import records


def check(folder):
    rows = records(folder, 'scans')
    ranges = np.load(folder/'ranges.npy', allow_pickle=False)
    adapter = mission_adapter.MissionAdapter.from_file()
    snapshot = folder/'lidar_stop.json'
    stop = json.loads(snapshot.read_text(encoding='utf-8')) if snapshot.exists() else {}
    collision = 'path_collision' in stop.get('reason', '')
    if collision:
        if len(rows) != 1 or not stop.get('checked_ns') or not stop.get('scan_ns'):
            raise ValueError('Expected one collision sweep and its original timing')
        # Older recordings only used the base speed. Newer ones can also
        # carry a raised bound during acceleration or motor coast.
        if 'speed_bound_mps' in stop:
            adapter.guard.set_speed_bound(stop['speed_bound_mps'])
    legacy, accepted = Counter(), Counter()
    nearest, failure = None, None
    skipped = last_header = 0
    with patch.object(mission_adapter, 'time', SimpleNamespace(monotonic_ns=lambda: rx)):
        for index, (rx, _, row) in enumerate(rows):
            try:
                header = int(row['header_ns'])
                age = int(row['ros_ns']) - header
                if not last_header and age >= MAX_AGE_NS:
                    skipped += 1
                    continue
                if header <= last_header:
                    raise RuntimeError('라이다 timestamp · 시각 역행 또는 중복')
                # The independent motor watchdog also expires between callbacks.
                if last_header and rx - adapter.guard.stamp >= MISSION_WAIT_NS:
                    raise RuntimeError('라이다 stale · 입력 만료')
                last_header = header
                i, n = int(row['start']), int(row['count'])
                if i < 0 or n < 1 or i+n > len(ranges):
                    raise ValueError('Truncated scan archive')
                msg = SimpleNamespace(ranges=ranges[i:i+n], **{
                    k: float(row[k]) for k in ('angle_min', 'angle_increment', 'range_min',
                                               'range_max', 'scan_time')})
                report = assess(msg)
                legacy[report.reason] += 1
                if report.nearest is not None and (nearest is None or report.nearest < nearest):
                    nearest = report.nearest
                if collision:
                    # Receipt and a later path check have separate deadlines.
                    commands = stop['commands']
                    adapter.guard.commands.extend(c for c in commands if c[0] <= rx)
                    adapter.scan(msg, stop['scan_ns'])
                    adapter.guard.commands.extend(c for c in commands if c[0] > rx)
                    adapter.guard.verify(stop['checked_ns'])
                else:
                    adapter.scan(msg, rx-age)
                accepted[adapter.guard.coverage_reason] += 1
            except (ValueError, RuntimeError) as exc:
                failure = dict(index=index, reason=str(exc))
                break
    scope = ('Saved collision sweep with command history and original check time.'
             if collision else 'Stationary recording with straight steering.')
    return dict(scope=scope+' No camera or motor. Replay ends at the first failure.',
                scans=len(rows), stale_startup=skipped, accepted=accepted.total(),
                coverage=dict(accepted), legacy_radial=dict(legacy), nearest_front_m=nearest,
                first_failure=failure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    result = check(parser.parse_args().folder)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    raise SystemExit(1 if result['first_failure'] or not result['accepted'] else 0)
