"""Synthetic local observations only. No ROS, MuJoCo, or motor access."""
from types import SimpleNamespace
import unittest

import numpy as np

from sim.rl.fusion_policy import FusionDriver, project, read_policy, steering_code
from sim.rl.obstacle_path import early_pass, in_lane, steer_around
from sim.track.build import PITCH
from src.vehicle.lidar_guard import LidarStop
from src.vehicle.path_guard import LASER_X, MAX_DELAY, STEP, PathGuard


class ObstaclePathTest(unittest.TestCase):
    def setUp(self):
        p = read_policy()
        self.driver = FusionDriver(p['weights'], p['profile']['pitch_deg'], p['cruise_mps'])
        self.driver.change('passing')

    def preview_scene(self, y, x=.77):
        # One measured return ahead, beyond the immediate braking envelope.
        # The camera sees both straight lane boundaries at the same time.
        rays = np.full(1080, 3.)
        step = 2*np.pi/len(rays)
        ray = round(np.arctan2(y, x-LASER_X)/step)
        rays[ray] = np.hypot(x-LASER_X, y)
        scan = SimpleNamespace(ranges=rays, angle_min=-np.pi, angle_increment=step,
                               range_min=.05, range_max=12., scan_time=.134)
        fit = read_policy()['fit']
        guard = PathGuard(fit)
        stamp = 2_000_000_000
        received = stamp+135_000_000
        guard.receive(scan, project(rays, -np.pi, step), stamp, received)
        requested = steering_code(0., fit)
        guard.verify(received, requested)
        self.driver.change('lap_1')
        self.approach(x, y)
        return guard, received+30_000_000, received+10_000_000, requested

    def test_preview_steers_away_before_braking_and_commits_only_selected_code(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                guard, now, camera, requested = self.preview_scene(.16*side)
                history = list(guard.commands)
                stats = guard.checks, guard.minimum, guard.checked_ns
                self.assertTrue(guard.admissible(now, requested))
                self.assertLess(guard.preview(now, requested, .42)[0], 0.)
                selected = steer_around(guard, self.driver, now, camera, requested)
                self.assertGreater(side*(selected-requested), 0)
                self.assertEqual(self.driver.cues['path_avoid']['selected'], selected)
                for gain, delay in ((1., guard.delay), (.92, MAX_DELAY+STEP), (1.08, guard.delay)):
                    gap, _ = guard.preview(now, selected, .42, response=gain, delay=delay)
                    self.assertGreater(gap, 0.)
                self.assertTrue(guard.admissible(now, selected))
                self.assertEqual(list(guard.commands), history)
                self.assertEqual((guard.checks, guard.minimum, guard.checked_ns), stats)
                guard.verify(now, selected)
                self.assertEqual(list(guard.commands), history+[(now, selected)])

    def test_blocked_lane_preserves_policy_and_immediate_stop(self):
        guard, now, camera, requested = self.preview_scene(0.)
        history = list(guard.commands)
        self.assertLess(guard.preview(now, requested, .42)[0], 0.)
        self.assertEqual(steer_around(guard, self.driver, now, camera, requested), requested)
        self.assertEqual(list(guard.commands), history)
        self.assertNotIn('path_avoid', self.driver.cues)
        with self.assertRaisesRegex(LidarStop, 'path_collision'):
            self.preview_scene(0., x=.53)

    def test_preview_does_not_override_signal_hold_or_missing_vision(self):
        guard, now, camera, requested = self.preview_scene(.16)
        history = list(guard.commands)
        d = self.driver
        for phase, moving, lost in (('wait_green', False, 0), ('red_light', True, 0),
                                    ('start', False, 0), ('lap_1', False, 0),
                                    ('lap_1', True, 1)):
            with self.subTest(phase=phase, moving=moving, lost=lost):
                d.change(phase)
                d.moving, d.lost = moving, lost
                self.assertEqual(steer_around(guard, d, now, camera, requested), requested)
                self.assertEqual((d.phase, d.moving, d.lost), (phase, moving, lost))
                self.assertNotIn('path_avoid', d.cues)
        d.lost, d.arc.paint = 0, None
        self.assertEqual(steer_around(guard, d, now, camera, requested), requested)
        self.assertEqual(list(guard.commands), history)

    def approach(self, x, y, *, both=True, blocked=False):
        d = self.driver
        d.frames += 1
        d.moving = True
        d.cues = {}
        d.points = np.array([(x, y), (x+.01, y)])
        if blocked:
            d.points = np.vstack((d.points, (x, -y)))
        u = np.linspace(.61, 1.06, 20)
        v = np.full_like(u, PITCH/2)
        if both:
            u, v = np.r_[u,u], np.r_[v,-v]
        d.arc.paint = u, v, np.full((len(u), 3), 255, np.uint8)
        return in_lane(d, 0.)

    def test_lap_one_moves_away_from_edge_and_returns_to_lane_command(self):
        for y in (-.16, .16):
            self.driver.change('lap_1')
            self.assertEqual(self.approach(.86, y), 0.)
            steer = self.approach(.815, y)
            self.assertLess(steer*y, 0.)
            self.assertIn('edge_avoid', self.driver.cues)
            self.assertEqual(self.approach(.77, .28), 0.)

    def test_lap_one_does_not_swerve_at_blockage_or_across_unseen_line(self):
        for y, kwargs in ((.02, {}), (.16, dict(both=False)), (.16, dict(blocked=True))):
            self.driver.change('lap_1')
            self.approach(.86, y, **kwargs)
            self.assertEqual(self.approach(.815, y, **kwargs), 0.)
            self.assertNotIn('edge_avoid', self.driver.cues)
        self.driver.change('zone')
        self.approach(.86, .16)
        self.assertEqual(self.approach(.815, .16), 0.)

    def test_reprojecting_one_scan_does_not_count_twice(self):
        self.driver.sweep_stamp = 1000
        self.driver.change('lap_1')
        self.approach(.86, .16)
        self.assertEqual(self.approach(.815, .16), 0.)
        self.driver.change('passing')
        self.frame(1.39)
        self.assertEqual(self.frame(1.345), 0.)
        self.assertIsNone(self.driver.shift)

    def frame(self, x, y=.20, *, housing=True, hole=False, point=None, angle=0.):
        # The camera supplies a fresh parked-car cue. Positive Y is left.
        d = self.driver
        d.frames += 1
        d.distance += .045
        d.park = x
        d.cues = {'park': (x, y)}
        a = np.arange(-90, 91)*np.pi/180
        if hole:
            a = a[abs(a) > .19]
        points = np.column_stack((.28+3*np.cos(a), 3*np.sin(a)))
        if housing:
            phi = np.linspace(-1., 1., 7)
            offsets = np.column_stack((x+.344-.031*np.cos(phi), y+.031*np.sin(phi)))
            points = np.vstack((points, offsets))
        if point is not None:
            points = np.vstack((points, point))
        d.points = points
        return early_pass(d, angle)

    def test_marginal_overlap_in_both_lanes(self):
        for outer, side in [(False, -1), (True, 1)]:
            d = self.driver
            d.outer, d.shift = outer, None
            self.assertEqual(self.frame(1.39, -.20*side), 0.)
            self.assertEqual(self.frame(1.345, -.20*side), side*d.w[9])
            self.assertEqual(d.shift, d.distance)
            self.assertTrue(d.cues['edge_pass'])

    def test_seen_adjacent_lane_without_wall_still_checks_obstructions(self):
        d = self.driver
        x = np.linspace(.84, 1.07, 12)
        y = np.full_like(x, -PITCH/2)
        d.arc.paint = (np.r_[x,x], np.r_[y,y-PITCH],
                       np.repeat([[250,240,50], [240,240,240]], len(x), axis=0))
        for point in ((1.59, -.33), None):
            self.assertEqual(self.frame(1.39, hole=True), 0.)
            cmd = self.frame(1.345, hole=True, point=point)
            self.assertEqual(cmd, 0. if point else -d.w[9])

    def test_no_camera_only_blind_or_blocked_shift(self):
        for options in (dict(housing=False), dict(hole=True), dict(point=(1.59, -.33)),
                        dict(point=(.58, .05)), dict(angle=.12), dict(y=-.20), dict(y=.365)):
            with self.subTest(options=options):
                self.frame(1.39)
                angle = self.frame(1.345, **options)
                self.assertEqual(angle, options.get('angle', 0.))
                self.assertIsNone(self.driver.shift)

    def test_never_reuses_missing_or_inconsistent_measurement(self):
        self.frame(1.39)
        self.frame(1.345, hole=True)
        self.frame(1.30)
        self.frame(1.30)
        self.frame(.81)
        self.assertIsNone(self.driver.shift)

    def test_lap_one_normal_pass_and_other_phases_unchanged(self):
        for phase in ('lap_1', 'cone_gates', 'zone', 'approach_40'):
            self.driver.change(phase)
            self.frame(1.39)
            self.assertEqual(self.frame(1.345), 0.)
            self.assertIsNone(self.driver.shift)
        self.driver.change('passing')
        self.driver.shift = .4
        self.frame(1.39)
        self.assertEqual(self.frame(1.345, angle=.01), .01)
        self.assertEqual(self.driver.shift, .4)
