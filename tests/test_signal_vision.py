"""Rendered mission observations at the estimated field camera mount."""
from dataclasses import replace
from math import degrees, pi, radians
import unittest

import numpy as np

from sim import scene
from sim.rl.adaptive import NOMINAL
from sim.rl.drive import Car
from sim.rl.mission_path import corridor, positions, RED
from sim.rl.mission_scene import add_obstacles, activate, CAR_HALF_X
from sim.rl.park_vision import observe as parked
from sim.rl.racing import PROFILE
from sim.rl.signal_vision import observe
from sim.rl.surface import Surface, SurfaceCamera, decorate, read_field_profile
from sim.track.build import START_Y, STOP_X

PITCH = radians(26.866)


class MissionVisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cars = positions(123, True)

        def build(root):
            decorate(root)
            scene.add_static(root, scene.FIXTURES)
            root.find(".//body[@name='traffic_light']").set('pos', '-1.63 2.44 .24')
            green = [p for *_, ends in corridor()[1] for p in ends]
            add_obstacles(root, green, RED, cls.cars)

        cls.car = Car(decorate=build)
        cls.addClassCleanup(cls.car.close)
        cls.camera = SurfaceCamera(cls.car.model, 320)
        cls.addClassCleanup(cls.camera.close)
        cls.domain = replace(Surface.sample(180001, read_field_profile(PROFILE)),
                             pitch_deg=degrees(PITCH-NOMINAL), yaw_deg=0., roll_deg=0.,
                             height_m=0., k1=0., drop=0.)

    def frame(self, x, y=START_Y, yaw=pi, lamp='off'):
        scene.set_signal(self.car.model, lamp)
        self.camera.reset(self.domain)
        self.car.start(x, y-START_Y, yaw-pi)
        activate(self.car.model, self.car.data)
        self.camera.update_scene(self.car.data)
        return self.camera.render()

    def test_red_light_stop_line_and_80(self):
        for distance in (1.2, .85, .55):
            cues = observe(self.frame(distance+STOP_X, lamp='red'), PITCH)
            self.assertTrue(cues['red'])
            self.assertFalse(cues['green'] or cues['sign_40'])
            self.assertAlmostEqual(cues['line_m'], distance, delta=.025)
            if distance == 1.2:
                self.assertTrue(cues['sign_80'])

    def test_stopped_green_and_off_ignore_cones_and_checker(self):
        for state in ('green', 'off'):
            cues = observe(self.frame(-.64, lamp=state), PITCH)
            self.assertEqual(cues['green'], state == 'green')
            self.assertFalse(cues['red'])
            self.assertIsNone(cues['line_m'])

    def test_40_and_start_of_speed_zone(self):
        cues = observe(self.frame(3.39, .17-1.2, pi/2), PITCH)
        self.assertTrue(cues['sign_40'])
        self.assertFalse(cues['sign_80'] or cues['green'] or cues['red'])
        self.assertAlmostEqual(cues['line_m'], 1.2, delta=.025)

    def test_nearest_car_from_rear_axle(self):
        cx, cy = self.cars[0]
        for distance in (1.4, 1.65, 1.9):
            for offset in (-.365, 0., .365):
                frame = self.frame(cx-CAR_HALF_X-distance+.135, cy-offset, 0.)
                x, y = parked(frame, PITCH)
                self.assertAlmostEqual(x, distance, delta=.115)
                self.assertAlmostEqual(y, offset, delta=.065)
        self.assertIsNone(parked(self.frame(.6, lamp='green'), PITCH))

    def test_blank_image(self):
        black = np.zeros((240, 320, 3), np.uint8)
        self.assertFalse(any(observe(black, PITCH).values()))
        self.assertIsNone(parked(black, PITCH))
