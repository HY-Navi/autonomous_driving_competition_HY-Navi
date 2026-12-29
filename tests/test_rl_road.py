"""Verify physical markings, evaluation and map isolation for varied roads."""
from math import pi
from types import SimpleNamespace
import unittest

import numpy as np

from sim import scene
from sim.rl import course
from sim.rl.road import Road
from sim.track import build
import mujoco as mj


def road(dx=0., dy=0., dr=0., dw=0.):
    return Road(SimpleNamespace(dx_m=dx, dy_m=dy, dr_m=dr, dw_m=dw))


class RoadTest(unittest.TestCase):
    def test_nominal(self):
        r = road()
        self.assertAlmostEqual(r.length, course.LENGTH)
        self.assertAlmostEqual(r.start_y, build.START_Y)
        for pose in ((0., build.START_Y, pi), (-course.A, build.START_Y, pi)):
            self.assertAlmostEqual(r.clearance(pose), course.clearance(pose))

    def test_changed_width_and_bends(self):
        r = road(.04, -.03, -.04, -.012)
        self.assertAlmostEqual(r.start_y, build.START_Y - .03)
        self.assertAlmostEqual(r.a, course.A + .08)
        self.assertAlmostEqual(r.distance(course.A + course.R + .04, build.CENTER_Y), 0.)
        self.assertAlmostEqual(r.clearance((0., r.start_y, pi)), .046)
        self.assertLess(r.clearance((0., r.start_y + .05, pi)), 0.)

    def test_mesh_upload_and_reset(self):
        model, data = scene.load()
        original = model.mesh_vert.copy()
        with mj.Renderer(model) as renderer:
            def render(r):
                r.apply(model, renderer)
                renderer.update_scene(data, camera='front')
                return renderer.render()
            nominal = render(road())
            np.testing.assert_allclose(model.mesh_vert, original, atol=1e-6)
            varied = road(.04, -.03, -.04, -.012)
            changed = render(varied)
            # Recover actual world coordinates from MuJoCo, independently of
            # the generator. Check the top, a curved edge and the lower dashes.
            for name, indices in [('white_lines_and_checker', (0, 8 + 37*4 + 2)),
                                  ('yellow_dashes', (2,))]:
                geom = model.geom(name).id
                start = model.mesh_vertadr[model.geom_dataid[geom]]
                for idx in indices:
                    xyz = data.geom_xmat[geom].reshape(3, 3) @ model.mesh_vert[start + idx]
                    x, y, z = xyz + data.geom_xpos[geom]
                    self.assertAlmostEqual(z, .0005, places=6)
                    self.assertAlmostEqual(varied.distance(x, y), varied.black/2, places=6)
            self.assertGreater(np.count_nonzero(nominal != changed), 1000)
            np.testing.assert_array_equal(nominal, render(road()))
        self.assertAlmostEqual(build.BLACK, .33)
        self.assertAlmostEqual(build.START_Y, 2.06)
