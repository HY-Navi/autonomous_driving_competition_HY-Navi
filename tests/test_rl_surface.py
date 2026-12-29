"""Offline verification of the optics actually consumed by Surface rollouts."""
from dataclasses import asdict, replace
import unittest

import numpy as np

from sim import scene
from sim.rl.drive import Car
from sim.rl.road import Road
from sim.rl.stress import Stress
from sim.rl.surface import Surface, SurfaceCamera, decorate, textures


class SurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = Car(decorate=decorate)
        cls.camera = SurfaceCamera(cls.car.model, 320)

    @classmethod
    def tearDownClass(cls):
        cls.camera.close()
        cls.car.close()

    def test_previous_stress_ranges_and_sampling(self):
        levels = []
        for seed in range(10):
            d = Surface.sample(seed)
            self.assertEqual(d, Surface.sample(seed))
            baseline = asdict(Stress.sample(seed))
            for key in baseline.keys() - {'light'}:
                self.assertEqual(baseline[key], getattr(d, key))
            self.assertLess(max(d.floor_rgb), min(d.paint_rgb))
            self.assertGreaterEqual(d.light, .86)
            self.assertLessEqual(d.light, 1.30)
            levels.append((d.floor_rgb, d.paint_rgb, d.wall_rgb))
        for samples in zip(*levels):
            self.assertEqual(len(set(samples)), 10)

    def test_grain_clouds_and_flecks(self):
        d = Surface.sample(8)
        floor, line = textures(d)
        for x, again in zip((floor, line), textures(d)):
            np.testing.assert_array_equal(x, again)
            self.assertGreater(x[:, :, 0].std(), 4)
        # A clean control keeps the same colours and all other nuisance factors.
        flat, paint = textures(replace(d, dust=0, grain=0, specks=0))
        self.assertTrue((flat == d.floor_rgb).all())
        self.assertTrue((paint == 255).all())
        self.assertGreater(np.count_nonzero(floor[:, :, 0] > d.floor_rgb[0]+65), 100)

    def reset(self, d):
        road = Road(d)
        road.apply(self.car.model, self.camera.renderer)
        self.camera.reset(d)
        self.car.start(-1.48)

    def frame(self):
        self.camera.update_scene(self.car.data)
        return self.camera.render()

    def test_visual_hall_and_ground_texture(self):
        d = replace(Surface.sample(8), pitch_deg=0, yaw_deg=0, roll_deg=0,
                    light=1, drop=0, sigma=0, shadow=0, glare=0, k1=0, phase=0,
                    paint_rgb=(200, 190, 185))
        self.reset(d)
        image = self.frame()
        self.assertEqual(len(scene.wheel_contacts(self.car.model, self.car.data)), 4)
        self.assertTrue(np.isinf(scene.lidar_ranges(self.car.model, self.car.data)).all())
        self.assertGreater(np.median(image[:60]), 130)
        self.assertLess(np.median(image[170:]), 100)
        self.reset(replace(d, dust=0, grain=0, specks=0))
        clean = self.frame()
        # Interior of dark mat and white line, with all sensor noise disabled.
        floor = clean[170:, :, 0] < 85
        paint = clean[170:, :, 0] > 145
        self.assertGreater(paint.sum(), 300)
        diff = np.abs(clean[170:].astype(float)-image[170:])
        self.assertGreater(diff[floor].mean(), 3.)
        self.assertGreater(diff[paint].mean(), 1.)

    def test_colour_drift_and_replay(self):
        d = replace(Surface.sample(1042), drop=0)
        self.reset(d)
        frames = [self.frame() for _ in range(4)]
        initial = np.copy([self.camera.floor, self.camera.paint])
        self.camera.tick = 36
        self.frame()
        later = np.copy([self.camera.floor, self.camera.paint])
        self.assertTrue((np.max(abs(initial-later), axis=1) > .005).all())
        self.reset(Surface.sample(91))
        self.frame()
        self.reset(d)
        for reference in frames:
            np.testing.assert_array_equal(reference, self.frame())
