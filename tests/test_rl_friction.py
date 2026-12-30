"""Check MuJoCo contact coefficients and traction after a camera-domain reset."""
from dataclasses import replace
import unittest

import mujoco as mj
import numpy as np

from sim.rl.domain import Domain
from sim.rl.drive import Car
from sim.rl.optics import Optics
from sim.rl.stress import Stress
from sim.rl.surface import Surface, SurfaceCamera, decorate


class FrictionTest(unittest.TestCase):
    def check_traction(self, camera_type, domain, decoration=None):
        car = Car(decorate=decoration)
        self.addCleanup(car.close)
        camera = camera_type(car.model, 320)
        self.addCleanup(camera.close)
        model = car.model
        floor = model.geom('flat_floor').id
        tyres = {i for i in range(model.ngeom) if model.geom_contype[i]
                 and model.body(model.geom_bodyid[i]).name.endswith('_wheel')}
        self.assertEqual(len(tyres), 6)
        self.assertEqual(domain.friction, Domain.sample(domain.seed).friction)

        def launch(mu):
            camera.reset(replace(domain, friction=mu))
            car.start()
            mj.mj_step(model, car.data)
            np.testing.assert_allclose(model.geom_friction[list(tyres | {floor}), 0], mu)
            loaded = set()
            wrench = np.empty(6)
            for i, contact in enumerate(car.data.contact):
                if floor in contact.geom:
                    self.assertGreaterEqual(contact.dim, 3)
                    np.testing.assert_allclose(contact.friction[:2], mu)
                    mj.mj_contactForce(model, car.data, i, wrench)
                    if wrench[0] > 0:
                        loaded.update(set(contact.geom) - {floor})
            self.assertEqual(loaded, tyres)

            # Compare the first 30 Hz drive command, before wheel speeds settle.
            car.advance(0.)
            speed = np.linalg.norm(car.data.joint('base').qvel[:2])
            spin = np.mean([car.data.joint(f'rear_{side}_wheel_joint').qvel[0]
                            for side in ('left', 'right')])
            return speed, spin

        low_speed, low_spin = launch(.50)
        high_speed, high_spin = launch(1.30)
        self.assertGreater(high_speed - low_speed, .02)  # m/s
        self.assertGreater(low_spin - high_spin, 1.)  # rad/s

    def test_optics(self):
        self.check_traction(Optics, Stress.sample(180001))

    def test_surface(self):
        self.check_traction(SurfaceCamera, Surface.sample(180001), decorate)
