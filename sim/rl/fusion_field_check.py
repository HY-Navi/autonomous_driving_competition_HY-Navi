"""Replay paired Jetson captures in receive order. No ROS or serial I/O."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.measure.racing_check import replay as scan_report
from src.vehicle import mission_adapter
from .fusion_policy import DEFAULT


def records(folder, name):
    with (folder/f'{name}.csv').open(encoding='utf-8-sig', newline='') as stream:
        return [(int(row['rx_ns']), name, row) for row in csv.DictReader(stream)]


def check(folder, policy=DEFAULT):
    ranges = np.load(folder/'ranges.npy', allow_pickle=False)
    adapter = mission_adapter.MissionAdapter.from_file(policy)
    events = sorted(records(folder,'scans')+records(folder,'frames'), key=lambda item:item[0])
    stats = dict(policy_sha256=sha256(policy.read_bytes()).hexdigest(), folder=folder.name,
                 scope='Recorded sensor times without compute delay. The vehicle in the log '
                       'was controlled separately. No simulated response to new commands.',
                 scans=scan_report(folder), frames=0, accepted_scans=0, moving_requests=0,
                 alignment_completed=False, first_rejection=None, max_skew_ms=0.)
    with patch.object(mission_adapter,'time',SimpleNamespace(monotonic_ns=lambda:rx)):
        for rx, kind, row in events:
            capture = rx-(int(row['ros_ns'])-int(row['header_ns']))
            try:
                if kind == 'scans':
                    i, n = int(row['start']), int(row['count'])
                    msg = SimpleNamespace(ranges=ranges[i:i+n], **{
                        k:float(row[k]) for k in ('angle_min','angle_increment','range_min',
                                                  'range_max','scan_time')})
                    adapter.scan(msg,capture)
                    stats['accepted_scans'] += 1
                    mid = capture+round(msg.scan_time*5e8)
                elif stats['accepted_scans']:
                    path = (folder/row['file']).resolve()
                    if (row['status'] != 'saved' or path.parent != (folder/'frames').resolve()
                            or path.suffix != '.png'):
                        raise ValueError('Missing or invalid recording')
                    bgr = cv2.imread(str(path))
                    if bgr is None:
                        raise ValueError('Unreadable frame')
                    stats['max_skew_ms'] = max(stats['max_skew_ms'],abs(capture-mid)*1e-6)
                    _, moving = adapter.update(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),capture)
                    stats['frames'] += 1
                    stats['moving_requests'] += int(moving)
                    stats['alignment_completed'] = adapter.ready
            except (RuntimeError, ValueError) as exc:
                stats['first_rejection'] = dict(t=(rx-events[0][0])*1e-9,sensor=kind,reason=str(exc))
                break
    stats['last_phase'] = adapter.driver.phase
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--policy',type=Path,default=DEFAULT)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    result = json.dumps(check(args.folder,args.policy),indent=2,ensure_ascii=False,allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(result+'\n')
    print(result)
