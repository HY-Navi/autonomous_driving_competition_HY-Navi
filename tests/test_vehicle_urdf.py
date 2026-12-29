"""Check the CAD dimensions and the articulated vehicle in MuJoCo."""
import math
import struct
import unittest
from xml.etree import ElementTree

import numpy as np

from sim.vehicle.mjcf import URDF, add_vehicle
import mujoco as mj


def stl_bounds(path):
    data = path.read_bytes()
    count, = struct.unpack_from("<I", data, 80)
    if not count or len(data) != 84 + 50 * count:
        raise ValueError(f"Invalid binary STL: {path}")
    triangles = struct.iter_unpack("<12x9f2x", data[84:])
    points = (tri[i:i + 3] for tri in triangles for i in (0, 3, 6))
    return [(round(min(axis), 6), round(max(axis), 6)) for axis in zip(*points)]


class VehicleDimensionsTest(unittest.TestCase):
    def setUp(self):
        self.robot = ElementTree.parse(URDF)
        self.joints = {j.get("name"): j for j in self.robot.findall("joint")}

    def xyz(self, joint):
        return tuple(map(float, self.joints[joint].find("origin").get("xyz").split()))

    def test_cad_scale_and_origin(self):
        paths = {URDF.parent / m.get("filename") for m in self.robot.findall(".//mesh")}
        bounds = {path.name: stl_bounds(path) for path in paths}
        self.assertEqual(bounds["cab.stl"], [(0.075, 0.235), (-0.095, 0.095), (-0.02, 0.175)])
        self.assertEqual(bounds["chassis.stl"][0][0], -0.205)
        self.assertEqual(bounds["wheel.stl"], [(-0.04, 0.04), (-0.01, 0.01), (-0.04, 0.04)])

    def test_six_tires_and_two_steering_pivots(self):
        for side, sign in (("left", 1), ("right", -1)):
            front = self.xyz(f"front_{side}_steering_joint")
            rear = self.xyz(f"rear_{side}_wheel_joint")
            self.assertEqual(front, (0.135, sign * 0.085, 0))
            self.assertEqual(rear, (-0.135, sign * 0.0725, 0))
            for axle, offsets in (("front", [0]), ("rear", [-0.0125, 0.0125])):
                name = f"{axle}_{side}_wheel"
                link = self.robot.find(f"link[@name='{name}']")
                self.assertEqual(self.joints[name + "_joint"].get("type"), "continuous")
                tires = link.findall("collision")
                self.assertEqual(sorted(float(c.find("origin").get("xyz", "0 0 0").split()[1])
                                        for c in tires), offsets)
                for tire in tires:
                    cylinder = tire.find("geometry/cylinder")
                    self.assertEqual(float(cylinder.get("radius")), 0.04)
                    self.assertEqual(float(cylinder.get("length")), 0.02)

    def test_sensor_frames(self):
        self.assertEqual(self.xyz("camera_joint"), (0.2522447894, 0, 0.19))
        self.assertEqual(self.xyz("laser_joint"), (0.145, 0, 0.22))
        for name, expected in (("camera_joint", (0, 0.4740314248416599, 0)),
                               ("camera_optical_joint", (-math.pi / 2, 0, -math.pi / 2)),
                               ("laser_joint", (0, 0, math.pi))):
            rpy = self.joints[name].find("origin").get("rpy")
            for angle, target in zip(map(float, rpy.split()), expected):
                self.assertAlmostEqual(angle, target)


class VehicleDynamicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ElementTree.fromstring("""
            <mujoco>
              <compiler angle="radian" eulerseq="XYZ"/>
              <option timestep="0.004166666666666667" integrator="implicitfast"/>
              <asset/>
              <worldbody>
                <geom name="ground" type="box" size="2 2 0.01" pos="0 0 -0.01"/>
              </worldbody>
              <actuator/>
            </mujoco>""")
        add_vehicle(root, 0, 0, 0)
        cls.model = mj.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))

    def test_mjcf_mass_and_axes(self):
        model = self.model
        self.assertAlmostEqual(model.body("base_link").subtreemass[0], 2.5)
        self.assertEqual(model.joint("base").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(model.nmesh, 13)
        self.assertEqual(model.nu, 4)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        np.testing.assert_allclose(data.body("laser").xpos, [0.145, 0, 0.262], atol=1e-7)
        np.testing.assert_allclose(data.body("laser").xmat[::3], [-1, 0, 0], atol=1e-7)
        camera = data.cam("front")
        np.testing.assert_allclose(camera.xpos, [0.2522447894, 0, 0.232], atol=1e-7)
        # MuJoCo uses camera -Z as forward and +X as right. The axis is
        # 27.16 deg below horizontal, measured on the car; it read 10.58 for as
        # long as camera_joint carried the STEP lens axis.
        np.testing.assert_allclose(-camera.xmat[2::3], [0.889735, 0, -0.456477], atol=1e-6)
        np.testing.assert_allclose(camera.xmat[::3], [0, -1, 0], atol=1e-7)

    def test_contact_and_idle_drift(self):
        model = self.model
        data = mj.MjData(model)
        mj.mj_step(model, data, nstep=600)
        mj.mj_forward(model, data)
        ground = model.geom("ground").id
        tire_ids = set()
        for contact in data.contact:
            self.assertIn(ground, contact.geom)
            tire_ids.update(set(contact.geom) - {ground})
        self.assertEqual(len(tire_ids), 6)
        for i in tire_ids:
            self.assertTrue(model.body(model.geom_bodyid[i]).name.endswith("_wheel"))
        np.testing.assert_allclose(data.body("base_link").xpos, [0, 0, 0.04], atol=0.0005)

    def test_ground_contact_and_steering(self):
        for angle in (0, 0.3, -0.3):
            with self.subTest(angle=angle):
                data = mj.MjData(self.model)
                mj.mj_step(self.model, data, nstep=120)
                for side in ("left", "right"):
                    data.actuator("steering_" + side).ctrl[0] = angle
                    data.actuator("drive_" + side).ctrl[0] = 8
                mj.mj_step(self.model, data, nstep=360)
                mj.mj_forward(self.model, data)
                base = data.body("base_link")
                yaw = math.atan2(base.xmat[3], base.xmat[0])
                self.assertGreater(base.xpos[0], 0.25)
                self.assertAlmostEqual(base.xpos[2], 0.04, delta=0.002)
                if angle:
                    self.assertGreater(angle * yaw, 0.03)
                else:
                    self.assertLess(abs(base.xpos[1]), 0.01)
                    self.assertLess(abs(yaw), 0.03)
