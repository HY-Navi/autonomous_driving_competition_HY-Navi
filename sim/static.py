"""Convert the fixed bodies and painted surfaces of the two map URDFs to MJCF."""
from xml.etree import ElementTree as ET


def material_colors(robot):
    """Resolve named URDF materials shared by map and vehicle visuals."""
    return {m.get('name'): m.find('color').get('rgba') for m in robot.findall('.//material')
            if m.find('color') is not None}


def pose(element):
    origin = element.find('origin')
    if origin is None:
        return {}
    return dict(pos=origin.get('xyz', '0 0 0'), euler=origin.get('rpy', '0 0 0'))


def geometry(asset, directory, shape):
    if shape.tag == 'box':
        size = ' '.join(str(float(x) / 2) for x in shape.get('size').split())
        return dict(type='box', size=size)
    if shape.tag == 'cylinder':
        return dict(type='cylinder', size=f"{shape.get('radius')} {float(shape.get('length')) / 2}")
    if shape.tag != 'mesh':
        raise ValueError(f'Unsupported static geometry {shape.tag}')
    path = directory / shape.get('filename')
    scale = shape.get('scale', '1 1 1')
    key = f"{path.stem}_{scale.split()[0]}"
    # All the static OBJ files are flat decals. They have no enclosed volume.
    if asset.find(f"mesh[@name='{key}']") is None:
        ET.SubElement(asset, 'mesh', name=key, file=str(path), scale=scale, inertia='shell')
    result = dict(type='mesh', mesh=key)
    if path.stem == 'infield':
        ET.SubElement(asset, 'texture', name='print', file=str(path.with_suffix('.png')), type='2d')
        ET.SubElement(asset, 'material', name='print', texture='print', specular='0')
        result['material'] = 'print'
    return result


def add_static(root, path):
    """Group 0 is visible to range rays. Group 3 is collision geometry only."""
    robot = ET.parse(path)
    asset = root.find('asset')
    bodies = {}
    colors = material_colors(robot)
    joints = {j.find('child').get('link'): j for j in robot.findall('joint')}
    for link in robot.findall('link'):
        name = link.get('name')
        if name in joints:
            joint = joints[name]
            parent = bodies[joint.find('parent').get('link')]
            body = ET.SubElement(parent, 'body', name=name, **pose(joint))
        else:
            body = ET.SubElement(root.find('worldbody'), 'body', name=name)
        bodies[name] = body
        for i, visual in enumerate(link.findall('visual')):
            # The decorative print is a local crop from the event handout.
            if visual.get('name') == 'infield_print' and not (path.parent / 'infield.png').is_file():
                continue
            color = visual.find('material')
            rgba = colors[color.get('name')] if color is not None else '1 1 1 1'
            label = name if name.startswith('signal_') else visual.get('name', f'{name}_v{i}')
            ET.SubElement(body, 'geom', name=label, rgba=rgba, group='0', contype='0',
                          conaffinity='0', **pose(visual),
                          **geometry(asset, path.parent, visual.find('geometry')[0]))
        for i, collision in enumerate(link.findall('collision')):
            label = collision.get('name', f'{name}_c{i}')
            ET.SubElement(body, 'geom', name=label, rgba='0 0 0 0', group='3',
                          **pose(collision), **geometry(asset, path.parent, collision.find('geometry')[0]))
