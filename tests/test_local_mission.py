"""Closed-loop URDF simulation and driver inputs. No device, sockets or recordings."""
import inspect
from math import radians
import unittest
from unittest.mock import patch

import numpy as np

from sim.rl import local_mission as env
from sim.rl import local_policy as policy
from sim.rl import rejoin_vision
from sim.rl.train_local import reward


class LocalDriverTest(unittest.TestCase):
    def setUp(self):
        self.driver = policy.Driver(policy.INITIAL, env.PROFILE['pitch_deg'], env.CRUISE)
        self.blank = np.zeros((240, 320, 3), np.uint8)

    def test_single_camera_argument_and_blank_start(self):
        self.assertEqual(list(inspect.signature(self.driver.update).parameters), ['rgb'])
        self.assertEqual(self.driver.update(self.blank), (0., False))
        self.assertEqual(self.driver.phase, 'start')
        self.assertIsNone(rejoin_vision.observe(self.blank, radians(26.866)))

    def test_red_and_green_are_latched_in_order(self):
        light = dict(line_m=None, red=False, green=True, sign_40=False, sign_80=False)
        with patch.object(policy.signal_vision, 'observe', return_value=light):
            self.assertTrue(self.driver.update(self.blank)[1])
            light.update(green=False, red=True)
            self.driver.update(self.blank)
            self.assertEqual(self.driver.phase, 'lap_1')
            light.update(line_m=.54)
            self.driver.update(self.blank)
            self.assertEqual(self.driver.phase, 'red_light')
            light.update(line_m=None, red=False)
            for _ in range(30):
                moving = self.driver.update(self.blank)[1]
            self.assertFalse(moving)
            self.assertEqual(self.driver.phase, 'wait_green')
            light.update(green=True)
            self.assertTrue(self.driver.update(self.blank)[1])
            self.assertEqual(self.driver.phase, 'find_block')
            self.assertIsNone(self.driver.block)
            self.driver.update(self.blank)
            self.assertNotEqual(self.driver.phase, 'cone_gates')

    def test_exit_line_does_not_release_early(self):
        self.driver.change('approach_40')
        light = dict(line_m=.6, red=False, green=False, sign_40=True, sign_80=False)
        with patch.object(policy.signal_vision, 'observe', return_value=light):
            self.driver.update(self.blank)
            light.update(line_m=None, sign_40=False)
            for _ in range(20):
                self.driver.update(self.blank)
            self.assertEqual(self.driver.phase, 'zone')
            light.update(line_m=.56, sign_80=True)
            self.driver.update(self.blank)
            light.update(line_m=None, sign_80=False)
            for _ in range(20):
                moving = self.driver.update(self.blank)[1]
            self.assertFalse(moving)
            self.assertEqual(self.driver.phase, 'zone')
            for _ in range(20*policy.FPS):
                self.driver.update(self.blank)
            self.assertEqual(self.driver.phase, 'finish')

    def test_world_state_changes_only_the_reward(self):
        record = dict(status='complete', gates=9, pairs=7, events={'stop_x': -.63},
                      elapsed_s=170., overlap_s=0., longest_overlap_s=0.,
                      min_margin_m=.02, min_obstacle_m=.05)
        self.assertGreater(reward(record), reward(dict(record, elapsed_s=175.)))
        self.assertGreater(reward(record), reward(dict(record, min_margin_m=-.02)))
        self.assertGreater(reward(record), reward(dict(record, status='speed_zone_short')))

    def test_physical_command_rate_and_field_fit(self):
        plant = env.Plant(91, 0.)
        self.assertAlmostEqual(plant.speed, .224, places=3)
        self.assertEqual(len(plant.queue), 4)
        self.assertEqual(env.HZ % policy.FPS, 0)
        self.assertNotEqual(env.Plant(91, 1.).left, env.Plant(91, 1.).right)

    def test_mission_policy_rejects_unrelated_checkpoints(self):
        with self.assertRaises(ValueError):
            env.load_policy(env.ROOT/'sim/rl/policy_surface.json')
        with self.assertRaises(ValueError):
            policy.Driver([0.]*9, 26.866, env.CRUISE)
        with self.assertRaises(ValueError):
            policy.Driver([float('nan')]*11, 26.866, env.CRUISE)

    def test_no_first_lap_bypass_even_after_blockers_are_raised(self):
        road = env.Road(env.domain(91, 0.))
        self.assertFalse(env.yellow_crossed((2.2, env.LOW, 0.), road))
        self.assertTrue(env.yellow_crossed((2.2, env.LOW-.1, 0.), road))


class LocalMissionTest(unittest.TestCase):
    def test_two_laps_without_lidar_or_path_controller(self):
        env.init_worker()
        self.addCleanup(env.car.close)
        self.addCleanup(env.camera.close)
        with patch('sim.scene.lidar_ranges', side_effect=AssertionError), \
                patch('sim.rl.mission_path.pursue', side_effect=AssertionError):
            r = env.episode((policy.INITIAL, 91, True, 0., None, False))
        self.assertEqual(r['status'], 'complete', r)
        self.assertEqual(r['gates'], 9)
        self.assertEqual(r['pairs'], len(env.PAIRS))
        self.assertGreater(r['min_obstacle_m'], 0)
        self.assertGreaterEqual(r['speed_zone_s'], 20)
        self.assertAlmostEqual(r['elapsed_s'], sum(r['lap_times_s']))
        times = [r['events'][key] for key in ('stop','green','restart','pair_1','pair_7',
                                              'rejoined','pass_1','pass_2','zone_in','zone_out')]
        self.assertEqual(times, sorted(times))
        self.assertEqual(list(r['phases'])[-1], 'finish')

    def test_trained_outer_first(self):
        env.init_worker()
        self.addCleanup(env.car.close)
        self.addCleanup(env.camera.close)
        w = env.load_policy(env.RESULTS/'mission.json')
        r = env.episode((w, 910000, False, 0., None, False))
        self.assertEqual(r['status'], 'complete', r)
        self.assertEqual(r['overlap_s'], 0.)
        self.assertLess(r['phases']['wait_green'], r['events']['stop'])
        self.assertLessEqual(r['events']['green'], r['phases']['find_block'])
        self.assertLess(r['phases']['cone_gates'], r['events']['pair_1'])
        self.assertLess(r['phases']['passing'], r['events']['pass_1'])
        self.assertLess(abs(r['phases']['zone']-r['events']['zone_in']), .6)
        self.assertLess(abs(r['phases']['finish']-r['events']['zone_out']), .6)
