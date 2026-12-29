"""Stationary OT lap-two obstacles for the MuJoCo scene, in metres.

The cones have a conservative cylindrical collision envelope. Parked cars
reuse the URDF visuals with fixed steering and a rectangular contact hull.
Both provide actual surface returns to the simulated laser (group zero).
"""
from math import cos, sin, tau
from xml.etree import ElementTree as ET

import mujoco as mj


CONE_RADIUS = .065
CAR_HALF_X = .224
CAR_HALF_Y = .095
GREEN = '.54 .92 .12 1'
RED = '.98 .10 .04 1'
BLUE = '.08 .35 .91 1'
_STAGED = ('mission_red', 'mission_car_0', 'mission_car_1')


def _hull(body, kind, pos, size):
    # Ego collision geoms have contype 2. Do not collide with the floor,
    # other stationary objects or the visual paint.
    ET.SubElement(body, 'geom', name='mission_hit_' + body.get('name'),
                  type=kind, group='3', pos=pos, size=size, rgba='0 0 0 0',
                  contype='0', conaffinity='2')


def _cone(body, colour):
    for label, params in (
        ('foot', dict(type='cylinder', pos='0 0 .007', size=f'{CONE_RADIUS} .007')),
        ('rim', dict(type='cylinder', pos='0 0 .018', size='.055 .005')),
        ('shell', dict(type='mesh', mesh='mission_cone')),
    ):
        ET.SubElement(body, 'geom', name=body.get('name')+'_'+label, **params,
                      rgba=colour, group='0', contype='0', conaffinity='0')
    _hull(body, 'cylinder', '0 0 .145', f'{CONE_RADIUS} .145')


def _parked_car(body, source):
    """Freeze the already compiled-in XML poses of the ORDA wheel and body meshes."""
    prefix = body.get('name') + '_'

    def copy_visuals(src, dst):
        for geom in src.findall("geom[@group='1']"):
            attrs = dict(geom.attrib)
            name = attrs['name']
            if name.startswith(('cab_', 'side_skirt_', 'camera_mount_')):
                attrs['rgba'] = BLUE
            elif name == 'cover_plate_visual':
                attrs['rgba'] = '.14 .39 .76 .86'
            attrs.update(name=prefix+name, group='0')
            ET.SubElement(dst, 'geom', **attrs)
        for sub in src.findall('body'):
            attrs = dict(sub.attrib)
            attrs['name'] = prefix+attrs['name']
            copy_visuals(sub, ET.SubElement(dst, 'body', **attrs))

    # base_link is 40 mm above the ground and aft of the body centre.
    chassis = ET.SubElement(body, 'body', name=prefix+'chassis', pos='-.025 0 .04')
    copy_visuals(source, chassis)
    _hull(body, 'box', '0 0 .135', f'{CAR_HALF_X} {CAR_HALF_Y} .135')


def add_obstacles(root, green, red, cars):
    """Place permanent green cones. Stage the red cone and both cars below the mat."""
    if len(cars) != 2:
        raise ValueError('Two parked vehicle centres required')
    world = root.find('worldbody')
    source = world.find("body[@name='base_link']")
    if source is None:
        raise ValueError('Build the vehicle from the ORDA URDF before adding obstacles')
    vertices = []
    for radius, height in ((.052, .019), (.011, .290)):
        for i in range(24):
            angle = tau*i/24
            vertices.extend((radius*cos(angle), radius*sin(angle), height))
    ET.SubElement(root.find('asset'), 'mesh', name='mission_cone',
                  vertex=' '.join(map(str, vertices)))
    for i, (x, y) in enumerate(green):
        body = ET.SubElement(world, 'body', name=f'mission_green_{i}', pos=f'{x} {y} 0')
        _cone(body, GREEN)
    for name, (x, y) in zip(_STAGED, (red, *cars), strict=True):
        body = ET.SubElement(world, 'body', name=name, pos=f'{x} {y} -.60', mocap='true')
        if name == 'mission_red':
            _cone(body, RED)
        else:
            _parked_car(body, source)


def activate(model, data):
    """Raise the staged blockers once without changing the ego vehicle state."""
    for name in _STAGED:
        index = model.body_mocapid[model.body(name).id]
        if index < 0:
            raise ValueError(f'Expected mocap body: {name}')
        data.mocap_pos[index, 2] = 0.
    mj.mj_forward(model, data)


def is_collision(model, data):
    """Check the current physics contacts against all mission hulls."""
    for contact in data.contact:
        for geom in contact.geom:
            if model.geom_group[geom] == 3 and model.geom(geom).name.startswith('mission_hit_'):
                return True
    return False


if __name__ == '__main__':
    from sim import scene
    from sim.track.build import START_Y
    from .surface import decorate

    def setup(root):
        decorate(root)
        add_obstacles(root, [(0., 1.)], (-.6, START_Y), [(2., START_Y), (1., -2.)])

    model, data = scene.load(signal='red', decorate=setup)
    assert not is_collision(model, data)
    initial = scene.lidar_ranges(model, data)
    activate(model, data)
    scan = scene.lidar_ranges(model, data)
    assert .9 < scan[180] < 1.1 and scan[180] < initial[180]
    assert 1.3 < scan[0] < 1.8 and scan[0] < initial[0]
    assert not is_collision(model, data)
    for xy in ((-.6, START_Y), (0., 1.), (2., START_Y), (1., -2.)):
        data.joint('base').qpos[:2] = xy
        mj.mj_forward(model, data)
        assert is_collision(model, data), xy
    print('Mission blockers: visibility, lidar returns, activation and contacts passed')
