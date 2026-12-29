"""Measure the complete car in MuJoCo at zero yaw and steering."""
import unittest

import numpy as np

from sim import scene
import mujoco as mj


def world_bounds(model, data, i):
    """Tight world-space bounds of a mesh or collision primitive, in mm."""
    center = data.geom_xpos[i]
    rotation = data.geom_xmat[i].reshape(3, 3)
    kind = model.geom_type[i]
    size = model.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        world = vertices @ rotation.T + center
        return 1000 * np.array([world.min(axis=0), world.max(axis=0)])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        extent = abs(rotation) @ size
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        # Project the circular cross-section and the half-axis separately.
        extent = size[0] * np.linalg.norm(rotation[:, :2], axis=1) + size[1] * abs(rotation[:, 2])
    else:
        raise ValueError(f"Unsupported vehicle geometry: {model.geom(i).name}")
    return 1000 * np.array([center - extent, center + extent])


class VehicleBoundsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.settled = scene.load(x=0, y=0, yaw=0)
        # Measure before gravity introduces a slight pitch through tire compression.
        neutral = mj.MjData(cls.model)
        mj.mj_forward(cls.model, neutral)
        cls.bounds = {i: world_bounds(cls.model, neutral, i)
                      for i, group in enumerate(cls.model.geom_group) if group in (1, 2)}

    def test_overall_dimensions_mm(self):
        for group, label in ((1, "visual"), (2, "collision")):
            with self.subTest(group=label):
                boxes = np.array([b for i, b in self.bounds.items() if self.model.geom_group[i] == group])
                dimensions = boxes[:, 1].max(axis=0) - boxes[:, 0].min(axis=0)
                # A lock on the meshes and their transforms, not a claim about
                # the car, which taped out at 430 x 180. Length was 460 until
                # camera_joint took the measured 27.16 deg of down tilt: the
                # camera body swings with its lens axis and reaches 4.1 mm
                # further forward. Nothing touches it, so only this lock moved.
                np.testing.assert_allclose(dimensions, [464.092, 190, 270], atol=0.001, rtol=0)

    def test_round_tires_match_contact_surfaces(self):
        model = self.model
        wheels = [i for i in self.bounds if model.body(model.geom_bodyid[i]).name.endswith("_wheel")]
        visual = [i for i in wheels if model.geom_group[i] == 1]
        physical = [i for i in wheels if model.geom_group[i] == 2]
        self.assertEqual((len(visual), len(physical)), (6, 6))
        # A dual wheel has two tires on one link. Match them by lateral position.
        def tire_key(i):
            return model.geom_bodyid[i], self.bounds[i][0, 1]

        for mesh, tire in zip(sorted(visual, key=tire_key), sorted(physical, key=tire_key)):
            with self.subTest(tire=model.geom(tire).name):
                self.assertEqual(model.geom_type[tire], mj.mjtGeom.mjGEOM_CYLINDER)
                lo, hi = self.bounds[mesh]
                self.assertAlmostEqual(hi[0] - lo[0], hi[2] - lo[2], delta=0.001)
                np.testing.assert_allclose(self.bounds[mesh], self.bounds[tire], atol=0.001, rtol=0)
        floor = model.geom("flat_floor").id
        touching = {g for c in self.settled.contact if floor in c.geom for g in c.geom if g != floor}
        self.assertEqual(touching, set(physical))
