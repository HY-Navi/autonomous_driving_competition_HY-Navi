"""ORDA bumper localisation at the URDF scan height. No physical sensors."""
from math import pi, radians, tau
import unittest

import numpy as np

from sim import scene
from sim.rl.drive import Car
from sim.rl.fusion_policy import project
from sim.rl.local_mission import build, domain
from sim.rl.mission_path import positions
from sim.rl.mission_scene import CAR_HALF_X, activate
from sim.rl.park_vision import fused, observe
from sim.rl.surface import SurfaceCamera
from sim.track.build import START_Y


PITCH = radians(26.866)


class ParkFusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.car = Car(decorate=build)
        cls.addClassCleanup(cls.car.close)
        cls.camera = SurfaceCamera(cls.car.model, 320)
        cls.addClassCleanup(cls.camera.close)
        cls.camera.reset(domain(91, 0.))

    def view(self, d, offset, colour):
        for i in range(self.car.model.ngeom):
            geom = self.car.model.geom(i)
            if geom.name.startswith(tuple('mission_car_0_'+label for label in
                                          ('cab_', 'side_skirt_', 'camera_mount_', 'cover_plate_visual'))):
                geom.rgba[:3] = colour
        cx, cy = positions(0, True)[0]
        self.car.start(cx-CAR_HALF_X-d+.135, cy-offset-START_Y, -pi)
        activate(self.car.model, self.car.data)
        self.camera.update_scene(self.car.data)
        rgb = self.camera.render()
        ranges = scene.lidar_ranges(self.car.model, self.car.data, beams=1080)
        return rgb, project(ranges, 0., tau/1080)

    def test_alternate_cab_colours_and_occasional_missing_beams(self):
        for colour in ((.8, .1, .1), (.85, .85, .85)):
            for offset in (-.365, 0., .365):
                for d in (1.2, 1.5, 1.8):
                    with self.subTest(colour=colour, offset=offset, d=d):
                        rgb, xy = self.view(d, offset, colour)
                        self.assertIsNone(observe(rgb, PITCH))
                        # Sort into reversed scan order and drop one beam in ten.
                        xy = xy[np.arange(len(xy))%10 != 3][::-1]
                        x, y = fused(rgb, PITCH, xy)
                        self.assertAlmostEqual(x, d, delta=.025)
                        self.assertAlmostEqual(y, offset, delta=.03)

    def test_camera_fallback_for_missing_laser(self):
        rgb, _ = self.view(1.5, .365, (.08, .35, .91))
        self.assertIsNotNone(observe(rgb, PITCH))
        self.assertEqual(fused(rgb, PITCH, []), observe(rgb, PITCH))

    def test_no_housing_no_car(self):
        rgb, xy = self.view(1.5, 0., (.8, .1, .1))
        self.assertIsNone(fused(np.zeros_like(rgb), PITCH, xy))
        cone = np.column_stack([np.full(4, 1.81), np.linspace(-.015, .015, 4)])
        self.assertIsNone(fused(rgb, PITCH, np.vstack((cone, cone-[3, 0], cone+[0, 2]))))
        with self.assertRaises(ValueError):
            fused(rgb, PITCH, np.ones((2, 3)))
