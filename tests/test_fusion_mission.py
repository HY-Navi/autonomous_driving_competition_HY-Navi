"""Regression checks for the shared simulator and Jetson inference policy."""
import inspect
from math import dist, pi
import unittest

import numpy as np

from sim.rl import fusion_scene as scene, fusion_policy as policy, local_mission as env
from src.vehicle.mission_adapter import MissionAdapter


class FusionMissionTest(unittest.TestCase):
    def test_random_spacing_and_independent_colours(self):
        widths, colours = [], set()
        for seed in range(50):
            layout = scene.layout(seed)
            self.assertEqual(layout, scene.layout(seed))
            pairs, cones, block, palette = layout
            self.assertEqual(len(pairs),7)
            self.assertEqual(len(palette),17)
            colours.add(palette[-3])
            self.assertTrue(all(dist(p,q)>.133 for i,p in enumerate(cones) for q in cones[:i]))
            widths.extend(dist(*ends) for _,_,_,ends in pairs)
        self.assertTrue(.558 <= min(widths) < .57 < .70 < max(widths) <= .72)
        self.assertEqual(colours,set(range(len(scene.PALETTE))))

    def test_projection_and_coordinate_frame(self):
        rays = [float('inf'),1,1,1,float('nan')]
        xy = policy.project(rays, -pi, pi/2)
        np.testing.assert_allclose(xy,[[.28,1],[-.72,0],[.28,-1]],atol=1e-12)
        np.testing.assert_allclose(policy.project([1],pi,.01),[[1.28,0]],atol=1e-12)
        with self.assertRaises(ValueError):
            policy.project(rays,0.,0.)

    def test_ambiguous_or_single_green_does_not_release(self):
        driver = MissionAdapter.from_file().driver
        samples = [(True,False),(True,True),(True,False),(True,False),(True,False)]
        self.assertEqual([driver.green_ready(dict(green=g,red=r)) for g,r in samples],
                         [False,False,False,True,False])

    def test_actual_checkpoint_and_no_simulator_inputs(self):
        onboard = MissionAdapter.from_file()
        self.assertEqual(list(onboard.driver.w),env.fusion_weights())
        self.assertEqual(list(inspect.signature(onboard.driver.update).parameters),['rgb','points'])
        with self.assertRaises(ValueError):
            env.fusion_weights(env.RESULTS/'mission.json')
        self.assertEqual([policy.steering_code(a,env.FIT) for a in (.5,-.5)],[50,130])

    def test_closed_loop_two_laps(self):
        env.init_worker(True)
        self.addCleanup(env.car.close)
        self.addCleanup(env.camera.close)
        result = env.episode((env.fusion_weights(),1060000,True,0.,None,False,'fusion'))
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['pairs'],7)
        self.assertIn('pass_2',result['events'])
        self.assertGreaterEqual(result['speed_zone_s'],20)
        self.assertGreater(result['min_obstacle_m'],0)
        self.assertGreater(result['laser_frames'],0)

    def test_closed_loop_protected_mission_and_blind_start(self):
        env.init_worker(True)
        self.addCleanup(env.car.close)
        self.addCleanup(env.camera.close)
        job = (env.fusion_weights(),1100000,True,0.,None,False)
        blind = env.episode((*job,'guarded_open'))
        self.assertEqual(blind['status'],'protection_stop')
        self.assertTrue(blind['protection']['neutral'])
        self.assertEqual(blind['protection']['motor_ticks'],0)
        result = env.episode((*job,'guarded'))
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['gates'],9)
        self.assertEqual(result['pairs'],7)
        self.assertIn('pass_2',result['events'])
        self.assertGreaterEqual(result['speed_zone_s'],20.)
        self.assertGreater(result['min_obstacle_m'],0)
        self.assertTrue(result['protection']['neutral'])
        self.assertIsNone(result['protection']['failure'])
        self.assertGreater(result['protection']['close_scans'],0)
