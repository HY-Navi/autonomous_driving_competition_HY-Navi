"""Local tests for corner braking, risk-aware ranking and open-loop replay."""
from math import degrees, radians
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from sim.rl import racing
from sim.rl.corner_diagnosis import variants
from sim.rl.field_replay import Replay
from sim.rl.racing_policy import CORNER_KIND, control
from sim.rl.racing_vision import Arc
from sim.rl.train_racing import domains, metrics, preference, reward

WEIGHTS = [1.26, .08, .88, .12, 35., 11., 3., .65, 2.5]


class CornerTest(TestCase):
    def test_entry_unwind_and_recovery(self):
        straight = control(WEIGHTS, 0., 0., 0., 35.)[1]
        steady = control(WEIGHTS, .10, .10, .05, 35.)[1]
        for sign in (-1, 1):
            entry = control(WEIGHTS, sign*.10, 0., .05, 35.)[1]
            self.assertLess(entry, steady)
            self.assertLess(steady, straight)
            self.assertLess(control(WEIGHTS, 0., 0., sign*.27, 35.)[1], straight)
        self.assertAlmostEqual(control(WEIGHTS, 0., 0., 0., 22.)[1], 24.5)
        self.assertEqual(control(WEIGHTS, 0., 0., 0., 0.)[1], 12.)

    def test_old_policy_ignores_speed_history(self):
        w = racing.INITIAL
        self.assertEqual(control(w, .11, 0., 0.), control(w, .11, 0., 0., 42.))

    def test_training_distribution_is_repeatable_and_bounds_hold(self):
        args = (730000, 20, (.5, 1.3), .02, racing.read_field_profile(racing.PROFILE))
        ordinary = list(domains(*args, False))
        stressed = list(domains(*args, True))
        self.assertEqual(stressed, list(domains(*args, True)))
        self.assertEqual(ordinary[1::2], stressed[1::2])
        self.assertTrue(all(.5 <= d.friction <= .7 for d in stressed[::2]))
        self.assertTrue(all(d.jetson_ticks+d.servo_ticks == 5 for d in stressed[::4]))
        self.assertTrue(all(-.18 <= d.k1 <= -.115 for d in stressed[2::4]))

    def test_diagnostics_preserve_case_geometry_and_friction(self):
        profile = racing.read_field_profile(racing.PROFILE)
        original = racing.sample(940025, profile, .5, .02)
        cases = dict(variants(original, profile))
        self.assertEqual(cases['original'], original)
        self.assertEqual(cases['no_shadow'].shadow, 0.)
        self.assertEqual(cases['short_latency'].servo_ticks, 0)
        for case in cases.values():
            self.assertEqual((case.seed, case.dr_m, case.friction),
                             (940025, original.dr_m, .5))

    def test_incompatible_policy_never_starts_simulation(self):
        with self.assertRaises(ValueError):
            racing.evaluate(dict(kind=CORNER_KIND, weights=WEIGHTS, fps=30),
                            None, [], 1)
        with self.assertRaises(ValueError):
            racing.evaluate(dict(kind=CORNER_KIND, weights=WEIGHTS[:6]),
                            None, [], 1)

    def test_prefer_completion_and_charge_for_overlaps(self):
        clear = dict(status='complete', score=82., lap_s=18., min_margin_m=.03,
                     overlap_s=0., longest_overlap_s=0.)
        corner = dict(clear, min_margin_m=-.025, overlap_s=.4, longest_overlap_s=.25)
        self.assertLess(reward(corner), reward(clear))
        good = metrics([clear, clear], True, 1)
        risky = metrics([corner, corner], True, 1)
        self.assertGreater(preference(good), preference(risky))
        self.assertGreater(preference(risky), preference(dict(good, completed=1)))
        self.assertEqual(good['no_overlap'], 2)
        self.assertEqual(good['risk_s'], 0.)

    def test_blank_frame_and_replay_gap(self):
        blank = np.zeros((180, 240, 3), np.uint8)
        self.assertIsNone(Arc(radians(26.), robust=True).observe(blank, 0.))
        p = dict(weights=WEIGHTS, kind=CORNER_KIND, fps=20, width=240,
                 profile={'pitch_deg': 26.})
        tracker = Replay(p)
        with patch.object(tracker.arc, 'observe', side_effect=[.22, None, -.2, -.21]):
            for _ in range(4):
                tracker.update(blank)
        self.assertEqual(tracker.summary(4)['consecutive_pairs'], 1)
        self.assertEqual(tracker.summary(4)['undetected'], 1)
        self.assertAlmostEqual(degrees(tracker.arc.pitch), 26.)
        with self.assertRaises(ValueError):
            Replay(dict(p, weights=WEIGHTS[:-1]))
