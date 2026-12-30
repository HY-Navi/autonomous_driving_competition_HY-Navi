"""Episode-local obstacle geometry and noisy simulated scans, never used onboard."""
from math import cos, hypot, sin, tau

import mujoco as mj
import numpy as np

from sim import scene
from .course import distance
from .fusion_policy import project
from .mission_path import GAP, RED, corridor

CAR_PALETTE = ((.98,.10,.04),(.54,.92,.12),(.9,.57,.04),(.04,.42,.95),(.7,.07,.78),
               (.07,.79,.72),(.95,.25,.55),(.95,.95,.95),(.18,.18,.18))
RED_SHADES = ((.94,.15,.10),(.79,.09,.12),(.68,.15,.10),(.92,.28,.20))
GREEN_SHADES = ((.12,.79,.19),(.24,.69,.18),(.14,.56,.23),(.38,.88,.26))
# The video overlay and MuJoCo both use the indices returned by layout().
PALETTE = CAR_PALETTE + RED_SHADES + GREEN_SHADES
RED_IDS = tuple(range(len(CAR_PALETTE), len(CAR_PALETTE)+len(RED_SHADES)))
GREEN_IDS = tuple(range(len(CAR_PALETTE)+len(RED_SHADES), len(PALETTE)))
BASE = corridor()[1]


def layout(seed):
    rng = np.random.default_rng([seed, 679])
    # Jitter along and across the corridor. Keep lap one passable, with
    # disjoint cone footprints even along the inside radius of a turn.
    pairs, cones = [], []
    for x,y,a,_ in BASE:
        for _ in range(300):
            advance, lateral = rng.uniform(-.052,.052), rng.uniform(-.018,.018)
            half = rng.uniform(GAP-.036, GAP+.045)
            u = x+advance*cos(a)-lateral*sin(a)
            v = y+advance*sin(a)+lateral*cos(a)
            ends = [(u-s*half*sin(a), v+s*half*cos(a)) for s in (-1,1)]
            if all(distance(*p)<-.275 and all(hypot(p[0]-q[0],p[1]-q[1])>.133
                   for q in cones) for p in ends):
                pairs.append((u,v,a,ends))
                cones.extend(ends)
                break
        else:
            raise ValueError(f'No feasible gate, seed {seed}')
    block = (RED[0]+rng.uniform(-.02,.02), RED[1]+rng.uniform(-.05,.05))
    # Retain the original vehicle colour draws for each seed. Give cones a
    # separate stream so changes to their shades do not affect the course.
    cars = rng.integers(len(CAR_PALETTE), size=len(cones)+3)[-2:].tolist()
    paint = np.random.default_rng([seed, 679, 1])
    # Both families occur in the corridor, with no fixed order or side.
    gates = [paint.choice(RED_IDS), paint.choice(GREEN_IDS)]
    gates.extend(paint.choice(RED_IDS+GREEN_IDS, size=len(cones)-2))
    paint.shuffle(gates)
    colours = [*map(int, gates), int(paint.choice(RED_IDS)), *cars]
    return pairs, cones, block, colours


def apply(car, seed):
    pairs, cones, block, colours = layout(seed)
    m, d = car.model, car.data
    for i,xy in enumerate([*cones,block]):
        name = f'mission_green_{i}' if i<len(cones) else 'mission_red'
        body = m.body(name)
        index = m.body_mocapid[body.id]
        if index < 0:
            raise ValueError('Expected movable cone geometry')
        d.mocap_pos[index,:2] = xy
        for part in ('rim','shell','foot'):
            m.geom(name+'_'+part).rgba[:3] = PALETTE[colours[i]]
    for i, colour in enumerate(colours[-2:]):
        for j in range(m.ngeom):
            g = m.geom(j)
            if g.name.startswith(tuple(f'mission_car_{i}_'+s for s in
                                       ('cab_', 'side_skirt_', 'camera_mount_', 'cover_plate_visual'))):
                g.rgba[:3] = PALETTE[colour]
    mj.mj_forward(m,d)
    return pairs, cones, block, colours


def scan(car, rng, scale):
    r = scene.lidar_ranges(car.model, car.data, beams=1080)
    if scale:
        r[rng.random(len(r)) < .06*scale] = np.inf
        r += rng.normal(0, .003*scale, len(r))
    return project(r, 0., tau/len(r))
