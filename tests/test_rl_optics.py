"""Mount offsets, lens mapping, light overlays and paired camera replay."""
from dataclasses import asdict
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from sim.rl.domain import Domain
from sim.rl.drive import Car
from sim.rl.optics import Optics, radial_map


class OpticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = Car()
        cls.camera = Optics(cls.car.model, 320)

    @classmethod
    def tearDownClass(cls):
        cls.camera.close()
        cls.car.close()

    def reset(self, **options):
        spec = asdict(Domain.sample(321))
        spec.update(height_m=0., k1=0., shadow=0., glare=0., drop=0., sigma=0.)
        spec.update(options)
        self.camera.reset(SimpleNamespace(**spec))
        self.car.start()

    def render(self):
        self.camera.update_scene(self.car.data)
        return self.camera.render()

    def test_nominal_and_height(self):
        self.reset()
        d = self.car.data
        i = self.camera.index
        origin = d.cam_xpos[i].copy()
        up = d.body('base_link').xmat.reshape(3, 3)[:, 2].copy()
        original = self.render()
        for z in (.015, -.015):
            self.reset(height_m=z)
            np.testing.assert_allclose(self.car.data.cam_xpos[i], origin + z*up, atol=1e-8)
            self.assertFalse(np.array_equal(original, self.render()))
        self.reset()
        np.testing.assert_array_equal(original, self.render())

    def test_radial_mapping(self):
        for k1 in (-.18, 0., .08):
            maps = radial_map(321, 241, 60, k1)
            u, v = cv2.convertMaps(*maps, cv2.CV_32FC1)
            self.assertEqual((u[120,160], v[120,160]), (160,120))
            f = 241*np.sqrt(3)/2
            r = (u[120,280]-160)/f
            self.assertAlmostEqual(r*(1+k1*r*r)*f, 120, delta=.03)

    def test_light_overlays(self):
        for shadow, glare in ((.6, 0.), (0., .35)):
            self.reset(shadow=shadow, glare=glare)
            frames = []
            for tick in range(0, 210, 24):
                self.camera.tick = tick
                img = np.full((240,320,3), 120, np.uint8)
                frames.append(self.camera.illuminate(img))
            self.assertGreater(np.max(np.ptp(frames, axis=0)), 40)
            if shadow:
                self.assertEqual(np.max(frames), 120)
            else:
                self.assertEqual(np.min(frames), 120)

    def test_paired_sequence(self):
        settings = dict(k1=-.13, height_m=.01, shadow=.5, glare=.3, sigma=7.)
        self.reset(**settings)
        reference = [self.render() for _ in range(3)]
        self.reset(**settings)
        for before in reference:
            np.testing.assert_array_equal(before, self.render())
