"""Validate domain injection at the contact and rendered-pixel level."""
from dataclasses import replace
from math import radians
import unittest

import numpy as np

from sim.rl.adaptive import Calibrated, NOMINAL
from sim.rl.domain import Camera, Domain
from sim.rl.drive import Car


class DomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = Car()
        cls.camera = Camera(cls.car.model, 320)
        cls.base = replace(Domain.sample(101), light=1., pitch_deg=0., yaw_deg=0.,
                           roll_deg=0., sigma=0., drop=0., phase=0.)

    @classmethod
    def tearDownClass(cls):
        cls.camera.close()
        cls.car.close()

    def reset(self, d):
        self.camera.reset(d)
        self.car.start()

    def render(self):
        self.camera.update_scene(self.car.data)
        return self.camera.render()

    def test_friction_reaches_contacts(self):
        for mu in (.50, 1.30):
            self.reset(replace(self.base, friction=mu))
            self.car.advance(0)
            contacts = self.car.data.contact
            self.assertGreaterEqual(len(contacts), 6)
            for contact in contacts:
                self.assertAlmostEqual(contact.friction[0], mu)

    def test_exposure_and_mount(self):
        self.reset(self.base)
        original = self.render()
        self.reset(replace(self.base, light=.45))
        self.assertLess(self.render().mean(), original.mean() * .6)
        for key in ('pitch_deg', 'yaw_deg', 'roll_deg'):
            self.reset(replace(self.base, **{key: 1.}))
            self.assertFalse(np.array_equal(original, self.render()))
        self.reset(self.base)
        np.testing.assert_array_equal(original, self.render())

    def test_noise_and_dropout(self):
        self.reset(self.base)
        reference = self.render().astype(float)
        self.reset(replace(self.base, sigma=10.))
        noise = self.render() - reference
        self.assertAlmostEqual(noise[reference > 20].std(), 10., delta=.5)
        self.reset(replace(self.base, drop=1.))
        self.assertFalse(self.render().any())

    def test_paired_trials_share_noise_sequence(self):
        d = Domain.sample(1234)
        self.assertEqual(d, Domain.sample(1234))
        self.assertNotEqual(d, Domain.sample(1235))
        self.reset(d)
        frames = [self.render() for _ in range(3)]
        self.reset(d)
        for frame in frames:
            np.testing.assert_array_equal(frame, self.render())

    def test_pitch_from_image(self):
        for angle in (-3., 3.):
            self.reset(replace(self.base, pitch_deg=angle, light=.55, sigma=8.))
            tracker = Calibrated()
            for _ in range(8):
                self.assertIsNotNone(tracker.observe(self.render()))
            self.assertAlmostEqual(tracker.pitch, NOMINAL+radians(angle), delta=radians(.5))
