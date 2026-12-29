"""URDF mat with world-fixed dust, coloured paint and a light indoor surround."""
from dataclasses import asdict, dataclass
import json
from math import degrees, tau
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from .adaptive import NOMINAL
from .drive import HZ
from .optics import Optics
from .stress import Stress

N = 512


def read_field_profile(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    pitch = data.get('pitch_deg') if isinstance(data, dict) else None
    if type(pitch) not in (float, int) or not 0 <= pitch < 90:
        raise ValueError('Expected a downward pitch_deg in [0, 90)')
    profile = dict(pitch_deg=pitch)
    for key in ('floor_rgb', 'paint_rgb'):
        values = data.get(key)
        if (not isinstance(values, list) or len(values) != 3
                or any(type(v) not in (float, int) or not 0 <= v <= 255 for v in values)):
            raise ValueError(f'Expected {key} with three RGB values in [0, 255]')
        profile[key] = values
    return profile


@dataclass(frozen=True)
class Surface(Stress):
    floor_rgb: tuple
    paint_rgb: tuple
    wall_rgb: tuple
    grain: float
    dust: float
    specks: float
    colour_change: float

    @classmethod
    def sample(cls, seed, field_profile=None):
        base = asdict(Stress.sample(seed))
        rng = np.random.default_rng([seed, 23041])
        u = rng.uniform

        def colour(low, high, shift, key=None):
            v = u(low, high) + u(-shift, shift, 3)
            if field_profile is not None and key is not None:
                v += np.asarray(field_profile[key]) - (low + high)/2
            return tuple(np.rint(v.clip(0, 255)).astype(int).tolist())

        if field_profile is not None:
            # Camera.reset rotates relative to the URDF optical axis.
            base['pitch_deg'] += field_profile['pitch_deg'] - degrees(NOMINAL)
        base['light'] = u(.86, 1.30)
        return cls(**base, floor_rgb=colour(21, 56, 8, 'floor_rgb'),
                   paint_rgb=colour(182, 243, 14, 'paint_rgb'),
                   wall_rgb=colour(184, 233, 12), grain=u(4, 14), dust=u(10, 46),
                   specks=u(.003, .022), colour_change=u(.035, .115))


def numbers(seq):
    return ' '.join(map(str, seq))


def decorate(root):
    """Only add visual shapes outside the course and materials on existing geoms."""
    asset = root.find('asset')
    for name, geom in [('powder', 'mat'), ('wear', 'white_lines_and_checker')]:
        ET.SubElement(asset, 'texture', name=name, type='2d', builtin='flat',
                      width=str(N), height=str(N), rgb1='1 1 1')
        ET.SubElement(asset, 'material', name=name, texture=name, specular='0',
                      texuniform='true', texrepeat='.65 .65')
        root.find(f".//geom[@name='{geom}']").set('material', name)
    world = root.find('worldbody')

    def panel(name, pos, size, value):
        ET.SubElement(world, 'geom', name=name, type='box', pos=numbers(pos), size=numbers(size),
                      rgba=numbers([value]*3+[1]), group='2', contype='0', conaffinity='0')

    panel('hall_floor', (0, 0, -.036), (5.8, 4.4, .03), .63)
    panel('hall_ceiling', (0, 0, 3.35), (5.8, 4.4, .03), .91)
    for i, (x, y) in enumerate([(5.75, 0), (-5.75, 0), (0, 4.35), (0, -4.35)]):
        thin = (.04, 4.4) if x else (5.8, .04)
        panel(f'hall_wall{i}', (x, y, 1.65), (*thin, 1.68), .85)
        for j, (z, dz, shade) in enumerate([(.08, .08, .49), (2.43, .035, .68), (2.52, .04, 1.)]):
            panel(f'trim{i}_{j}', (.996*x, .996*y, z), (*thin, dz), shade)
        for j in range(-2, 3):
            loc = (.995*x, j*1.75, 1.30) if x else (j*2.1, .995*y, 1.30)
            panel(f'post{i}_{j}', loc, (.06, .06, 1.30), .68)


def textures(d):
    """Generate a repeatable tile of dust clouds, grains and isolated bright flecks."""
    rng = np.random.default_rng([d.seed, 38063])

    def field(size):
        z = rng.standard_normal((size, size), dtype=np.float32)
        return cv2.resize(z, (N, N), interpolation=cv2.INTER_CUBIC)

    haze = (.55*field(8) + .33*field(31) + .23*field(120) + .36).clip(0, 1.6)
    spots = rng.random((N, N), dtype=np.float32) < d.specks
    flecks = spots * rng.uniform(55., 153., (N, N)).astype(np.float32)
    flecks += .6 * cv2.GaussianBlur(flecks, (5, 5), 1.)
    grain = field(N)*d.grain
    powder = (d.dust*haze + flecks + grain)[:, :, None]
    floor = np.asarray(d.floor_rgb, np.float32) + powder * np.array([1., .96, .87], np.float32)
    wear = (255 - .55*d.dust*haze - .65*flecks + .75*grain).clip(0, 255).astype(np.uint8)
    return floor.clip(0, 255).astype(np.uint8), cv2.cvtColor(wear, cv2.COLOR_GRAY2RGB)


class SurfaceCamera(Optics):
    def reset(self, domain):
        super().reset(domain)
        model = self.model
        if self.renderer._gl_context:
            self.renderer._gl_context.make_current()
        for name, pixels in zip(('powder', 'wear'), textures(domain)):
            i = model.texture(name).id
            start = model.tex_adr[i]
            model.tex_data[start:start + pixels.size] = pixels.ravel()
            mj.mjr_uploadTexture(model, self.renderer._mjr_context, i)
        for i in range(4):
            model.geom(f'hall_wall{i}').rgba[:3] = np.array(domain.wall_rgb)/255
        self.floor = model.geom('mat').rgba[:3]
        self.paint = model.geom('white_lines_and_checker').rgba[:3]
        self.ink = np.array(domain.paint_rgb)/255
        rng = np.random.default_rng([domain.seed, 6275])
        self.phase = rng.uniform(0, tau, (2, 3))
        self.freq = tau / (HZ * rng.uniform(.8, 4.2, (2, 3)))
        self.colours()

    def colours(self):
        # Independent smooth RGB fluctuations on top of per-pixel sensor noise.
        change = self.domain.colour_change * np.sin(self.phase + self.freq*self.tick)
        self.floor[:] = .91 + .75*change[0]
        self.paint[:] = np.clip(self.ink + .58*change[1], 0, 1)

    def update_scene(self, data, camera='front'):
        self.colours()
        super().update_scene(data, camera)
