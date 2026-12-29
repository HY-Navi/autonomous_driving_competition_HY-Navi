"""Episode-local road markings and evaluation geometry. The policy map stays fixed."""
from importlib.util import module_from_spec, spec_from_file_location
from math import cos, hypot, pi, sin

import numpy as np

from sim.track import build
from .course import A, B, EDGES, R

import mujoco as mj


class Road:
    center_y = build.CENTER_Y

    def __init__(self, d):
        # Length errors refer to the overall centreline envelope. A radius
        # change shifts the tangent points without stretching the envelope.
        self.a = A + d.dx_m - d.dr_m
        self.b = B + d.dy_m - d.dr_m
        self.radius = R + d.dr_m
        self.black = build.BLACK + d.dw_m
        self.start_y = self.center_y + self.b + self.radius
        self.length = 4*(self.a+self.b) + 2*pi*self.radius

    def distance(self, x, y):
        return hypot(max(abs(x) - self.a, 0.),
                     max(abs(y - self.center_y) - self.b, 0.)) - self.radius

    def clearance(self, pose):
        x, y, yaw = pose
        c, s = cos(yaw), sin(yaw)
        worst = max(abs(self.distance(x + c*u - s*v, y + s*u + c*v)) for u, v in EDGES)
        return self.black / 2 - worst - .001

    def _paint(self):
        # The repository generator uses module-level dimensions. Isolate its
        # globals so no rollout changes the nominal map or the source assets.
        spec = spec_from_file_location('_road_builder', build.__file__)
        painter = module_from_spec(spec)
        spec.loader.exec_module(painter)
        painter.BLACK = self.black
        painter.PITCH = self.black + painter.LINE
        painter.LANE_WIDTH = painter.PITCH + painter.LINE
        painter.RADIUS = self.radius + painter.LANE_WIDTH/2
        painter.WIDTH = 2*(self.a + painter.RADIUS)
        painter.HEIGHT = 2*(self.b + painter.RADIUS)
        painter.TOP = self.center_y + painter.HEIGHT/2
        painter.BOTTOM = self.center_y - painter.HEIGHT/2
        return painter.markings()

    def apply(self, model, renderer):
        """Replace the two visual-only OBJ decals in their compiled mesh frames."""
        # MuJoCo 3.17 Renderer exposes no public mesh-refresh wrapper.
        if renderer._gl_context:
            renderer._gl_context.make_current()
        names = ('white_lines_and_checker', 'yellow_dashes')
        for name, paint in zip(names, self._paint()):
            g = model.geom(name).id
            i = model.geom_dataid[g]
            start = model.mesh_vertadr[i]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[i]]
            if len(vertices) != len(paint.vertices):
                raise ValueError(f'Unexpected track mesh topology for {name}')
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, model.mesh_quat[i])
            xyz = np.zeros(vertices.shape)
            xyz[:, :2] = paint.vertices
            vertices[:] = (xyz - model.mesh_pos[i]) @ rot.reshape(3, 3)
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            model.geom_aabb[g, :3] = (hi + lo)/2
            model.geom_aabb[g, 3:] = (hi - lo)/2
            model.geom_size[g] = np.maximum(abs(lo), abs(hi))
            model.geom_rbound[g] = np.linalg.norm(model.geom_size[g])
            mj.mjr_uploadMesh(model, renderer._mjr_context, i)
