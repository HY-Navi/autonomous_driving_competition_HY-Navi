"""Replay synthetic Jetson scans without a camera, ROS or a motor."""
import json
from math import atan2, hypot, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from sim.rl.mission_scan_replay import check
from src.measure.scans import ScanLog


class MissionScanReplayTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.log = ScanLog(self.folder)

    def add(self, ms, *, age=130, distance=2., gap=False):
        rx = 2_000_000_000 + ms*1_000_000
        sec, nanosec = divmod(rx-age*1_000_000, 10**9)
        rays = np.full(1080, 2.)
        rays[0] = distance
        if gap:
            rays[19:37] = np.inf
        msg = SimpleNamespace(ranges=rays, angle_min=-pi, angle_increment=pi/540,
                              range_min=.05, range_max=12., scan_time=.13, time_increment=.13/1080,
                              header=SimpleNamespace(frame_id='laser',
                                                     stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))
        self.log.receive(msg, rx, rx)

    def test_startup_backlog_partial_returns_and_stop_at_first_obstacle(self):
        self.add(0, age=750)
        self.add(130)
        self.add(260, gap=True)
        self.add(390, distance=.25)
        self.add(520)
        self.log.close()
        result = check(self.folder)
        self.assertEqual(result['stale_startup'], 1)
        self.assertEqual(result['accepted'], 2)
        self.assertEqual(result['coverage'], dict(dense=1, partial_returns=1))
        self.assertEqual(result['legacy_radial'], dict(dense=1, blind_gap=1, near=1))
        self.assertEqual(result['nearest_front_m'], .25)
        self.assertEqual(result['first_failure']['index'], 3)
        self.assertIn('path_collision', result['first_failure']['reason'])

    def test_late_but_fresh_callback_cannot_hide_expired_previous_scan(self):
        self.add(0)
        # Previous age reaches 450 ms, but source headers are only 270 ms apart.
        self.add(320, age=180)
        self.log.close()
        result = check(self.folder)
        self.assertEqual(result['accepted'], 1)
        self.assertIn('stale', result['first_failure']['reason'])

    def test_one_missed_sweep_does_not_extend_new_message_deadline(self):
        self.add(0)
        self.add(267)
        self.add(534, age=320)
        self.log.close()
        result = check(self.folder)
        self.assertEqual(result['accepted'], 2)
        self.assertIn('stale', result['first_failure']['reason'])

    def test_path_recheck_can_follow_valid_receipt_after_one_missed_sweep(self):
        self.add(0)
        self.log.close()
        stamp = 2_000_000_000-130_000_000
        stop = dict(reason='라이다 path_collision', scan_ns=stamp,
                    checked_ns=stamp+400_000_000, commands=[])
        (self.folder/'lidar_stop.json').write_text(json.dumps(stop), encoding='utf-8')
        # Clear synthetic rays exercise only the deadline, not the recorded reason.
        self.assertEqual(check(self.folder)['accepted'], 1)

    def test_saved_steering_reproduces_bend_collision(self):
        self.add(0, age=135)
        self.log.close()
        rays = np.load(self.folder/'ranges.npy')
        rays[round(atan2(.20,.23)*540/pi)] = hypot(.23, .20)
        np.save(self.folder/'ranges.npy', rays)
        self.assertEqual(check(self.folder)['accepted'], 1)
        stamp = 2_000_000_000-135_000_000
        stop = dict(reason='라이다 path_collision', scan_ns=stamp,
                    checked_ns=stamp+180_000_000, commands=[[stamp-600_000_000, 50]])
        (self.folder/'lidar_stop.json').write_text(json.dumps(stop), encoding='utf-8')
        result = check(self.folder)
        self.assertEqual(result['accepted'], 0)
        self.assertIn('path_collision', result['first_failure']['reason'])

    def test_replay_restores_speed_bound_during_coast(self):
        self.add(0, age=130, distance=.48)
        self.log.close()
        stamp = 2_000_000_000-130_000_000
        stop = dict(reason='라이다 path_collision', scan_ns=stamp,
                    checked_ns=stamp+140_000_000, commands=[])
        snapshot = self.folder/'lidar_stop.json'
        snapshot.write_text(json.dumps(stop))
        self.assertEqual(check(self.folder)['accepted'], 1)
        stop['speed_bound_mps'] = .80
        snapshot.write_text(json.dumps(stop))
        self.assertIn('path_collision', check(self.folder)['first_failure']['reason'])
