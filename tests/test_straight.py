"""Synthetic lane and scan observations. No device or simulator access."""
import unittest

import numpy as np

from sim.rl.fusion_policy import read_policy
from sim.rl.straight import StraightSpeed
from sim.track.build import PITCH
from src.vehicle.mission_adapter import MissionAdapter, NEUTRAL, PAIR_NS, PERIOD_NS
from src.vehicle.path_guard import SPEED


def road(slope=0., offset=0., reach=1.06, both=True):
    x = np.linspace(.61, reach, 20)
    y = np.full_like(x, PITCH/2)
    if both:
        x, y = np.r_[x, x], np.r_[y, -y]
    return x, y+offset+slope*(x-.80), np.full((len(x), 3), 255, np.uint8)


class StraightTest(unittest.TestCase):
    def setUp(self):
        self.adapter = MissionAdapter.from_file(straight_code=110, speed_bound=.72)
        self.driver = self.adapter.driver
        self.driver.change('lap_1')
        self.driver.moving = True
        self.driver.cues = {}
        self.driver.points = np.empty((0, 2))
        self.driver.arc.paint = road()
        self.adapter._held = (90, True)
        self.now = 3_000_000_000

    def tick(self, *, repeat=False, age=0):
        self.now += PERIOD_NS
        self.driver.frames += 1
        if not repeat:
            self.driver.sweep_stamp = self.now-age
        self.adapter._mid_ns = self.driver.sweep_stamp
        self.adapter._speed(self.now)
        return self.adapter.speed_code

    def ramp(self):
        self.assertEqual([self.tick() for _ in range(7)], [98, 98, 101, 104, 107, 110, 110])

    def test_open_space_and_separate_speed_caps(self):
        self.ramp()
        self.driver.change('approach_40')
        self.driver.points = np.array([[1., -.42], [2., 0.]])
        for limit in (98, 105, 110):
            adapter = MissionAdapter.from_file(straight_code=limit,
                                               speed_bound=.72 if limit > 98 else None)
            adapter.driver = self.driver
            adapter._held = (90, True)
            self.adapter = adapter
            self.assertEqual([self.tick() for _ in range(7)][-1], limit)

    def test_reused_or_unpaired_scan_restarts_confirmation(self):
        self.ramp()
        self.assertEqual(self.tick(repeat=True), 98)
        self.ramp()
        self.assertEqual(self.tick(age=PAIR_NS+1), 98)
        self.ramp()

    def test_obstacle_curve_or_incomplete_corridor(self):
        self.ramp()
        self.driver.points = np.array([[1.45, .18]])
        self.assertEqual(self.tick(), 98)
        self.driver.points = np.empty((0, 2))
        for paint in (road(slope=.10), road(offset=.05), road(reach=.79),
                      road(both=False), None):
            self.driver.arc.paint = road()
            self.ramp()
            self.driver.arc.paint = paint
            self.assertEqual(self.tick(), 98)

    def test_mission_and_avoidance_exclusions(self):
        d = self.driver
        for phase in ('start', 'red_light', 'wait_green', 'find_block', 'cone_gates',
                      'rejoin', 'passing', 'zone', 'finish'):
            with self.subTest(phase=phase):
                d.change('lap_1')
                self.ramp()
                d.change(phase)
                self.assertEqual(self.tick(), 98)
        d.change('lap_1')
        for key in ('red', 'green', 'sign_40', 'sign_80', 'edge_avoid', 'path_avoid', 'line_m'):
            with self.subTest(key=key):
                self.ramp()
                d.cues[key] = 0. if key == 'line_m' else True
                self.assertEqual(self.tick(), 98)
                d.cues.clear()
        for key, value in dict(steer=-.07, outer=True, lost=1, line=0., shift=0., sign=2).items():
            with self.subTest(driver_state=key):
                self.ramp()
                old = getattr(d, key)
                setattr(d, key, value)
                self.assertEqual(self.tick(), 98)
                setattr(d, key, old)

    def test_upper_bound_survives_slowdown_and_stop_latches_neutral(self):
        guard = self.adapter.guard
        self.assertEqual(guard.speed_bound, SPEED)
        self.ramp()
        self.assertEqual(guard.speed_bound, .72)
        self.driver.steer = .12
        for _ in range(7):  # first 1.4 s after the last high command
            self.assertEqual(self.tick(), 98)
            self.assertEqual(guard.speed_bound, .72)
        self.assertEqual(self.tick(), 98)
        self.assertEqual(guard.speed_bound, SPEED)
        self.driver.steer = 0.
        self.ramp()
        self.adapter._held = NEUTRAL
        self.assertEqual(self.tick(), 90)
        self.adapter._held = (90, True)
        self.ramp()
        self.driver.moving = False
        self.assertEqual(self.tick(), 90)
        self.driver.moving = True
        self.ramp()
        self.assertEqual(self.adapter.stop(), NEUTRAL)
        self.assertEqual(self.adapter.update(None, self.now), NEUTRAL)
        self.assertEqual(self.adapter.speed_code, 90)

    def test_invalid_parameters(self):
        for limit in (97, 111, 100., True):
            with self.assertRaises(ValueError):
                StraightSpeed(limit)
        for bound in (None, SPEED, .86, np.nan, np.inf):
            with self.assertRaises(ValueError):
                MissionAdapter.from_file(straight_code=110, speed_bound=bound)
        for weights in ([], [.03, .04], [np.nan, .04, .9], [.03, .09, .9], [.03, .04, .7]):
            with self.assertRaises(ValueError):
                MissionAdapter(dict(read_policy(), straight_weights=weights))
