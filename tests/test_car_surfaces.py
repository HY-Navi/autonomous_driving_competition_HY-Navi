"""Near-field ORDA inference from synthetic returns and parked URDF meshes."""
from math import pi, tau
from types import SimpleNamespace
import unittest

import numpy as np

from sim import scene
from sim.rl.drive import Car
from sim.rl.fusion_policy import project, read_policy
from sim.rl.local_mission import build
from sim.rl.mission_path import positions
from sim.rl.mission_scene import CAR_HALF_X, activate
from sim.track.build import START_Y
from src.vehicle.lidar_guard import LidarStop
from src.vehicle.path_guard import PathGuard, car_surfaces, housings


def scan(distance, *, flat=False):
    """Forward-facing 60 mm strip or scanner cylinder across the array seam."""
    rays = np.full(1080, 3.)
    angle = ((np.arange(1080)+540) % 1080-540)*tau/1080
    if flat:
        hit = np.abs(angle) < np.arctan(.030/distance)
        rays[hit] = distance/np.cos(angle[hit])
    else:
        hit = np.abs(angle) < np.arcsin(.031/distance)
        x = distance*np.cos(angle[hit])
        rays[hit] = x-np.sqrt(.031**2-(distance*np.sin(angle[hit]))**2)
    return SimpleNamespace(ranges=rays, angle_min=-pi, angle_increment=tau/1080,
                           range_min=.05, range_max=12., scan_time=.134)


def receive(msg):
    guard = PathGuard(read_policy()['fit'])
    points = project(msg.ranges, msg.angle_min, msg.angle_increment)
    guard.receive(msg, points, 2_000_000_000, 2_135_000_000)
    return guard


class CarSurfacesTest(unittest.TestCase):
    def test_no_vehicle_on_flat_oblique_narrow_or_reversed_faces(self):
        y = np.linspace(-.03, .03, 13)
        for x in (np.full_like(y, .68), .68+.4*y, .68-18*y*y, .68+4*y*y):
            self.assertEqual(car_surfaces(np.column_stack((x,y))).shape, (0,2))
        phi = np.linspace(-1.2, 1.2, 11)
        cone = np.column_stack((.68-.0155*np.cos(phi), .0155*np.sin(phi)))
        self.assertFalse(list(housings(cone)))

    def test_rejected_strip_keeps_every_raw_point_and_braking(self):
        msg = scan(.398, flat=True)
        guard = receive(msg)
        self.assertEqual(len(guard.points), np.count_nonzero(msg.ranges < 1))
        self.assertFalse(len(guard.hulls))
        with self.assertRaisesRegex(LidarStop, r'return · braking .*point=.*raw=-.*hull=none'):
            receive(scan(.23, flat=True))

    def test_partial_arc_can_still_project_a_hidden_bumper(self):
        phi = np.array([.95, 0., -.95])
        arc = np.column_stack((.83-.031*np.cos(phi), .031*np.sin(phi)))
        self.assertAlmostEqual(float(car_surfaces(arc)[:,0].min()), .83-.344, places=3)

    def test_hull_only_and_simultaneous_raw_and_inferred_hazards(self):
        with self.assertRaisesRegex(LidarStop, r'vehicle · bumper_20cm .*housing=.*rms=.*hull=-'):
            receive(scan(.648))
        msg = scan(.55)
        with self.assertRaisesRegex(LidarStop, r'vehicle · braking'):
            receive(msg)
        msg.ranges[22] = .20
        with self.assertRaisesRegex(LidarStop, r'return · braking .*raw=-.*hull=-'):
            receive(msg)

    def test_parked_urdf_on_axis_and_to_either_side(self):
        car = Car(decorate=build)
        self.addCleanup(car.close)
        cx, cy = positions(0, True)[0]
        for offset in (0., -.365, .365):
            with self.subTest(offset=offset):
                car.start(cx-CAR_HALF_X-.52+.135, cy-offset-START_Y, -pi)
                activate(car.model, car.data)
                rays = scene.lidar_ranges(car.model, car.data, beams=1080)
                xy = project(rays, 0., tau/1080)
                self.assertTrue(any(abs(c.x-.344-.52) < .015 and abs(c.y-offset) < .015
                                    for c in housings(xy[::-1])))
