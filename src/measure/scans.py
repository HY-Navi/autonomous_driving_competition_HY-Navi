"""Read-only /scan recorder. Use Jetson monotonic callback times like motor.csv."""
import argparse
from array import array
from pathlib import Path
import sys

from .common import make_run, subscribe, write_csv

if __name__ == '__main__' and not {'--help', '-h'}.intersection(sys.argv):
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.measure.scans')

import numpy as np


class ScanLog:
    def __init__(self, root):
        self.root = root
        self.rows = []
        self.ranges = array('f')

    def receive(self, msg, rx, ros):
        stamp = msg.header.stamp
        self.rows.append(dict(rx_ns=rx, ros_ns=ros, header_ns=stamp.sec*10**9 + stamp.nanosec,
                              frame_id=msg.header.frame_id, start=len(self.ranges),
                              count=len(msg.ranges), angle_min=msg.angle_min,
                              angle_increment=msg.angle_increment, range_min=msg.range_min,
                              range_max=msg.range_max, scan_time=msg.scan_time,
                              time_increment=msg.time_increment))
        self.ranges.extend(msg.ranges)

    def close(self):
        if not self.rows:
            raise RuntimeError('수신한 LaserScan 없음 · 라이다 드라이버, 토픽과 도메인 확인')
        np.save(self.root/'ranges.npy', np.asarray(self.ranges), allow_pickle=False)
        write_csv(self.root/'scans.csv', self.rows)
        print(f'LaserScan {len(self.rows)}건 저장')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain-id', type=int, default=83)
    p.add_argument('--scan-topic', default='/scan')
    p.add_argument('--out', type=Path)
    p.add_argument('--seconds', type=int, default=30)
    args = p.parse_args()
    if not 1 <= args.seconds <= 600:
        p.error('seconds 1..600')
    args.topic = args.scan_topic
    log = ScanLog(make_run(args.out, 'scan'))
    try:
        subscribe(args, None, scan=log.receive)
    finally:
        log.close()


if __name__ == '__main__':
    main()
