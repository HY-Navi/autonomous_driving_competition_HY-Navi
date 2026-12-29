"""Controller timing, telemetry separation and stress-test repeatability."""
from dataclasses import replace
from math import exp, pi
import unittest

import numpy as np

from sim.rl.drive import HZ, steer
from sim.rl.stress import Pipeline, Stress, command
from sim.rl.stress_run import PREVIOUS, read_weights
from sim.track.build import START_Y


class StressTest(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(Stress.sample(108), Stress.sample(108))
        self.assertNotEqual(Stress.sample(108), Stress.sample(109))

    def test_pipelined_delay_gain_lag_and_trim(self):
        d = replace(Stress.sample(12), jetson_ticks=2, servo_ticks=1,
                    gain_left=1.08, gain_right=.92, tau_s=.06, trim_rad=0.)
        alpha = 1 - exp(-1 / (HZ*d.tau_s))
        for u, gain in ((.2, 1.08), (-.2, .92)):
            system = Pipeline(d)
            self.assertEqual([system.apply(u) for _ in range(3)], [0., 0., 0.])
            self.assertAlmostEqual(system.apply(u), alpha*u*gain)
            for _ in range(60):
                result = system.apply(u)
            self.assertAlmostEqual(result, u*gain)
        system = Pipeline(replace(d, servo_ticks=0, trim_rad=.01))
        self.assertAlmostEqual(system.apply(0.), alpha*.01)
        for _ in range(60):
            result = system.apply(1.)
        self.assertAlmostEqual(result, .45)

    def test_same_baseline_and_zero_prediction(self):
        weights = read_weights(PREVIOUS)
        for x in (0., -2.25, -2.4):
            pose = x, START_Y-.005, pi
            history = [.02]*6
            expected = steer(weights, pose, history[-1])
            self.assertEqual(command(weights, pose, history, .46), expected)
            self.assertEqual(command(weights+[0.], pose, history, .46), expected)

    def test_prediction_sees_upcoming_bend(self):
        pose = -2.25, START_Y, pi
        weights = read_weights(PREVIOUS)
        history = np.zeros(6)
        self.assertGreater(command(weights+[6.], pose, history, .45),
                           command(weights, pose, history, .45))
