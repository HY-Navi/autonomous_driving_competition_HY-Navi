"""Offline checks of the camera-only policy, paired conditions and lap scoring."""
from math import cos, degrees, pi, radians, sin
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from sim.rl import racing
from sim.rl.racing_policy import CameraPolicy
from sim.rl.adaptive import HEIGHT, NOMINAL
from sim.rl.road import Road
from sim.rl.surface import Surface, read_field_profile
from sim.rl.train_racing import preference
from sim.track.build import LINE, PITCH


class RacingTest(unittest.TestCase):
    def test_jetson_shares_steering_and_stops_on_first_miss(self):
        policy = CameraPolicy()
        frame = np.zeros((480, 640, 3), np.uint8)
        steer = previous = 0.
        with patch.object(policy.arc, 'observe', side_effect=[.12, .24, None]) as observe:
            for angle in (.12, .24):
                steer, _ = racing.control(policy.weights, angle, previous, steer)
                self.assertAlmostEqual(policy.update(frame), steer)
                self.assertEqual(observe.call_args.args[0].shape, (180, 240, 3))
                self.assertEqual(observe.call_args.args[1], previous)
                previous = angle
            with self.assertRaises(RuntimeError):
                policy.update(frame)

    def test_delayed_command_at_physics_resolution(self):
        for ticks, periods, remainder in [(1, 0, 8), (2, 1, 4), (3, 2, 0), (5, 3, 4)]:
            delay = racing.Delay(ticks)
            self.assertEqual(delay.remaining, remainder)
            outputs = [delay.push(.1*i, i) for i in range(1, periods+3)]
            self.assertEqual(outputs, [(0., 0.)]*periods+[(.1, 1), (.2, 2)])

    def test_arc_uses_paired_paint_for_pitch_and_rejects_blank_frames(self):
        # Project a straight pair of stripes, as seen from a slightly steeper mount.
        pitch = radians(28.)
        camera = racing.Arc(radians(26.))
        image = np.zeros((180, 240, 3), np.uint8)
        self.assertIsNone(camera.observe(image, 0.))
        image[:] = 92
        f = 90 * np.sqrt(3)
        for row in range(60, 180):
            v = (row + .5 - 90) / f
            scale = f * (sin(pitch)+v*cos(pitch)) / HEIGHT
            for side in (-1, 1):
                centre = 120 + side*scale*PITCH/2
                lo, hi = round(centre-scale*LINE/2), round(centre+scale*LINE/2)
                if 0 < lo < hi < 240:
                    image[row, lo:hi] = 240
        self.assertAlmostEqual(camera.observe(image, 0.), 0., delta=.01)
        self.assertAlmostEqual(degrees(camera.pitch), 28., delta=.25)
        self.assertIsNone(camera.observe(np.zeros_like(image), 0.))

    def test_friction_strata_and_replay(self):
        cases = racing.conditions(123, 8, (.5, 1.3))
        self.assertEqual(cases, racing.conditions(123, 8, (.5, 1.3)))
        self.assertEqual([seed for seed, _ in cases], list(range(123, 131)))
        self.assertEqual(sorted(int((mu-.5)*10) for _, mu in cases), list(range(8)))
        self.assertEqual(racing.conditions(7, 2, (.8, .8)), [(7, .8), (8, .8)])

    def test_image_history_slew_angle_and_speed_limits(self):
        self.assertEqual(racing.control(racing.INITIAL, 0., 0., 0.), (0., 25.))
        a, speed = racing.control(racing.INITIAL, .05, 0., 0.)
        self.assertGreater(a, racing.control(racing.INITIAL, .05, .05, 0.)[0])
        self.assertLess(speed, 25.)
        for sign in (-1, 1):
            weights = (2., 0., 0., 0., 90., 100.)
            self.assertEqual(racing.control(weights, 0., 0., 0.), (0., 60.))
            self.assertEqual(racing.control(weights, sign, 0., 0.), (sign*.15, 12.))
            self.assertEqual(racing.control(weights, sign, 0., sign*.4), (sign*.42, 12.))

    def test_reject_wrong_policy_before_evaluation(self):
        for kind, weights in [('other', racing.INITIAL), (racing.KIND, [0.]*5),
                              (racing.KIND, [0.]*5 + [float('nan')])]:
            with self.assertRaises(ValueError):
                racing.evaluate(dict(kind=kind, weights=weights), Path('.'), [], 1)

    def test_measured_surface_and_radius_jitter(self):
        profile = read_field_profile(racing.PROFILE)
        base = Surface.sample(17, profile)
        d = racing.sample(17, profile, .72, .02)
        self.assertEqual(d, racing.sample(17, profile, .72, .02))
        self.assertEqual((d.floor_rgb, d.paint_rgb, d.friction), (base.floor_rgb, base.paint_rgb, .72))
        for name in ('drop', 'jetson_ticks', 'servo_ticks', 'tau_s', 'dx_m', 'dy_m', 'dw_m',
                     'height_m', 'k1', 'yaw_deg', 'roll_deg', 'pitch_deg'):
            self.assertAlmostEqual(getattr(d, name), getattr(base, name))
        self.assertAlmostEqual(Road(d).radius, .9225 + base.dr_m/2)
        self.assertLessEqual(abs(d.dr_m), .02)
        nominal = racing.sample(17, profile, .72, .02, nominal=True)
        self.assertAlmostEqual(nominal.pitch_deg + degrees(NOMINAL), profile['pitch_deg'])
        self.assertAlmostEqual(Road(nominal).radius, .9225)
        self.assertAlmostEqual(Road(nominal).black + LINE, PITCH)
        self.assertEqual((nominal.start_m, nominal.start_deg), (0., 0.))

    def test_whole_vehicle_must_clear_the_paint_to_exit(self):
        road = Road(racing.sample(17, read_field_profile(racing.PROFILE), .7, .02))
        edge = road.black/2 + LINE
        for side in (-1, 1):
            # The swept front tyre reaches 112 mm to either side of the centre.
            margin, outside = racing.footprint(road, (0., road.start_y + side*(edge+.111), pi))
            self.assertLess(margin, 0.)
            self.assertFalse(outside)
            self.assertTrue(racing.footprint(road, (0., road.start_y + side*(edge+.113), pi))[1])

    def test_prefer_completions_then_median_then_return(self):
        rows = [dict(completed=n, median_s=t, mean_return=r) for n, t, r in
                [(0, None, 99), (1, 10., 99), (2, 20., 5), (2, 19., 1), (2, 19., 2)]]
        self.assertEqual(sorted(reversed(rows), key=preference), rows)
