"""Visual mission cue tests. No vehicle, network or ROS connection."""
from dataclasses import replace
from math import pi
import unittest

import cv2
import numpy as np

from sim import scene
from sim.rl.mission_scene import add_obstacles, activate
from sim.rl.mission_vision import detect
from sim.rl.surface import Surface, SurfaceCamera, decorate as room
import mujoco as mj


class MissionVisionTest(unittest.TestCase):
    def test_lamps_and_cones(self):
        for width in (320, 640):
            s = width//320
            frame = np.full((240*s, width, 3), 27, np.uint8)
            cv2.circle(frame, (237*s, 60*s), 7*s, (235, 8, 3), -1)
            cv2.circle(frame, (280*s, 73*s), 17*s, (238, 14, 18), 4*s)
            for x, colour in ((140, (248, 25, 10)), (180, (138, 235, 31)),
                              (92, (138, 235, 31))):
                polygon = np.int32([(x, 62), (x-11, 128), (x+11, 128)])*s
                cv2.fillConvexPoly(frame, polygon, colour)
            noise = np.random.default_rng(1).normal(0, 10, frame.shape)
            dim = np.clip(frame*.55 + noise, 0, 255).astype(np.uint8)
            self.assertEqual(detect(dim), dict(red_light=True, green_light=False,
                                               red_cone=True, green_cones=2))
            frame[:] = 30
            cv2.circle(frame, (255*s, 97*s), 6*s, (10, 244, 50), -1)
            self.assertEqual(detect(frame), dict(red_light=False, green_light=True,
                                                 red_cone=False, green_cones=0))

    def test_off_and_round_sign(self):
        rgb = np.zeros((240, 320, 3), np.uint8)
        for radius in (8, 14, 28):
            cv2.circle(rgb, (245, 76), radius, (238, 14, 18), max(2, radius//3))
            self.assertFalse(any(detect(rgb).values()))
            rgb[:] = 0
        with self.assertRaises(ValueError):
            detect(rgb[:, :, 0])

    def test_rendered_approach_and_stop(self):
        def shift(root):
            root.find(".//body[@name='traffic_light']").set('pos', '-1.63 2.44 .24')

        for x, decorate in ((.60, None), (-.655, shift)):
            model, data = scene.load(x=x, yaw=pi, signal='off', decorate=decorate)
            for width in (320, 640):
                with mj.Renderer(model, height=width*3//4, width=width) as camera:
                    for state in ('off', 'red', 'green'):
                        with self.subTest(x=x, width=width, signal=state):
                            scene.set_signal(model, state)
                            camera.update_scene(data, camera='front')
                            result = detect(camera.render())
                            self.assertEqual(result, dict(red_light=state=='red',
                                green_light=state=='green', red_cone=False, green_cones=0))

    def test_cones_and_signal_together(self):
        def mission(root):
            root.find(".//body[@name='traffic_light']").set('pos', '-1.63 2.44 .24')
            room(root)
            add_obstacles(root, [(-1.80, 1.75), (-2.32, 1.78), (-2.32, 1.30)],
                          (-2.3, 2.06), [(-1.25, -1.72), (1., -2.1)])

        for width in (320, 640):
            model, data = scene.load(x=-.655, signal='red', decorate=mission)
            camera = SurfaceCamera(model, width)
            try:
                camera.reset(replace(Surface.sample(180001), drop=0.))
                mj.mj_forward(model, data)
                for state in ('red', 'green'):
                    scene.set_signal(model, state)
                    if state == 'green':
                        activate(model, data)
                    camera.update_scene(data)
                    result = detect(camera.render())
                    with self.subTest(width=width, signal=state):
                        self.assertEqual(result['red_light'], state=='red', result)
                        self.assertEqual(result['green_light'], state=='green', result)
                        self.assertEqual(result['red_cone'], state=='green', result)
                        self.assertGreaterEqual(result['green_cones'], 2, result)
            finally:
                camera.close()
