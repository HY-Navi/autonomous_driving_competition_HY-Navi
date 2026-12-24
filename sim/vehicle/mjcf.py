"""Add the articulated ORDA vehicle to an MJCF scene in SI units."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ..static import geometry, pose


URDF = Path(__file__).resolve().with_name('orda_car.urdf')


def _inertial(body, link):
    spec = link.find('inertial')
    tensor = spec.find('inertia')
    # Preserve the supplied tensors even for the steering and optical frames
    # without collision geometry. MJCF fullinertia is xx yy zz xy xz yz.
    inertia = ' '.join(tensor.get(key) for key in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'))
    ET.SubElement(body, 'inertial', pos=pose(spec).get('pos', '0 0 0'),
                  mass=spec.find('mass').get('value'), fullinertia=inertia)


def _geoms(body, link, asset, colors):
    name = link.get('name')
    for i, visual in enumerate(link.findall('visual')):
        mesh = visual.find('geometry/mesh')
        path = URDF.parent / mesh.get('filename')
        key = f'orda_{path.stem}'
        if asset.find(f"mesh[@name='{key}']") is None:
            ET.SubElement(asset, 'mesh', name=key, file=str(path), scale=mesh.get('scale', '1 1 1'))
        rgba = colors[visual.find('material').get('name')]
        label = visual.get('name', f'{name}_{i}')
        ET.SubElement(body, 'geom', name=f'{label}_visual', type='mesh', mesh=key,
                      rgba=rgba, group='1', contype='0', conaffinity='0', **pose(visual))
    for i, collision in enumerate(link.findall('collision')):
        shape = geometry(asset, URDF.parent, collision.find('geometry')[0])
        label = collision.get('name', f'{name}_collision_{i}')
        ET.SubElement(body, 'geom', name=label, group='2', rgba='0 0 0 0',
                      contype='2', conaffinity='1', **shape, **pose(collision))


def _joint(body, spec):
    if spec.get('type') == 'fixed':
        return
    hinge = ET.SubElement(body, 'joint', type='hinge', name=spec.get('name'),
                          axis=spec.find('axis').get('xyz'),
                          damping=spec.find('dynamics').get('damping'))
    if spec.get('type') == 'revolute':
        limit = spec.find('limit')
        hinge.set('range', f"{limit.get('lower')} {limit.get('upper')}")


def _actuators(parent, robot, side, radius):
    # The reference gains were tuned with 40 mm tires. Inertia at fixed mass
    # and the wheel torque needed per rad/s of speed error both scale as r².
    gain_scale = (radius / .04) ** 2
    steering = f'front_{side}_steering_joint'
    limit = robot.find(f"joint[@name='{steering}']/limit")
    effort = limit.get('effort')
    ET.SubElement(parent, 'position', name=f'steering_{side}', joint=steering,
                  kp=str(3.5 * gain_scale), kv=str(.05 * gain_scale), forcerange=f'-{effort} {effort}',
                  ctrlrange=f"{limit.get('lower')} {limit.get('upper')}")
    drive = f'rear_{side}_wheel_joint'
    limit = robot.find(f"joint[@name='{drive}']/limit")
    effort, velocity = limit.get('effort'), limit.get('velocity')
    ET.SubElement(parent, 'velocity', name=f'drive_{side}', joint=drive,
                  kv=str(.0225 * gain_scale), forcerange=f'-{effort} {effort}',
                  ctrlrange=f'-{velocity} {velocity}')


def add_vehicle(root, x, y, yaw):
    """Append one car to a radian, fixed-axis XYZ scene, 2 mm above the road."""
    # Tight cylinder/box contact accuracy prevents idle drift on the small tires.
    root.find('option').attrib.setdefault('ccd_tolerance', '1e-10')
    robot = ET.parse(URDF)
    asset = root.find('asset')
    links = {link.get('name'): link for link in robot.findall('link')}
    colors = {m.get('name'): m.find('color').get('rgba') for m in robot.findall('.//material')
              if m.find('color') is not None}
    radius = float(links['front_left_wheel'].find('collision/geometry/cylinder').get('radius'))
    bodies = {'base_link': ET.SubElement(root.find('worldbody'), 'body', name='base_link',
                                         pos=f'{x} {y} {radius + .002}', euler=f'0 0 {yaw}')}
    ET.SubElement(bodies['base_link'], 'freejoint', name='base')
    for joint in robot.findall('joint'):
        parent = bodies[joint.find('parent').get('link')]
        child = joint.find('child').get('link')
        bodies[child] = ET.SubElement(parent, 'body', name=child, **pose(joint))
        _joint(bodies[child], joint)
    for name, body in bodies.items():
        _inertial(body, links[name])
        _geoms(body, links[name], asset, colors)
    # ROS optical +Z forward, +Y down. MuJoCo looks down -Z with +Y up.
    ET.SubElement(bodies['camera_optical_frame'], 'camera', name='front', fovy='60',
                  quat='0 1 0 0')
    for side in ('left', 'right'):
        _actuators(root.find('actuator'), robot, side, radius)
