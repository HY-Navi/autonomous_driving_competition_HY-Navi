"""MuJoCo scene assembled from the competition URDFs. No ROS or physical I/O."""
import argparse
from math import pi
import os
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

from .static import add_static
from .track.build import START_Y
from .vehicle.mjcf import add_vehicle

HERE = Path(__file__).resolve().parent
TRACK = HERE / 'track' / 'track.urdf'
FIXTURES = HERE / 'fixtures' / 'mission.urdf'
HZ = 240
LAMPS = {
    'red': ((.18, .018, .014, 1), (1, .03, .015, 1)),
    'green': ((.012, .16, .04, 1), (.04, 1, .2, 1)),
}


def lamp_colours(seed=None):
    """Dim both lit lenses by the same factor, preserving their RGB ratios."""
    brightness = .83 if seed is None else np.random.default_rng([seed, 6091]).uniform(.75, .93)
    return {lamp: (r*brightness, g*brightness, b*brightness, alpha)
            for lamp, (_, (r, g, b, alpha)) in LAMPS.items()}


def build(x=.6, y=START_Y, yaw=pi, signal=None):
    """Return MJCF as an XML tree so training code can add more equipment."""
    root = ET.Element('mujoco', model='HY-Navi')
    ET.SubElement(root, 'compiler', angle='radian', eulerseq='XYZ')
    ET.SubElement(root, 'option', timestep=str(1 / HZ), integrator='implicitfast')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1720', offheight='1184')
    ET.SubElement(visual, 'map', znear='.001', zfar='4')
    ET.SubElement(visual, 'headlight', ambient='.84 .84 .84', diffuse='.16 .16 .16', specular='0 0 0')
    ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'camera', name='top', pos='0 0 8', projection='orthographic', fovy='5.92')
    ET.SubElement(root, 'actuator')
    add_static(root, TRACK)
    if signal is not None:
        if signal not in ('off', *LAMPS):
            raise ValueError('Expected red, green or off')
        add_static(root, FIXTURES)
        if signal in LAMPS:
            lamp = root.find(f".//geom[@name='signal_{signal}']")
            lamp.set('rgba', ' '.join(map(str, lamp_colours()[signal])))
    add_vehicle(root, x, y, yaw)
    return root


def export(root, path):
    """Store portable references relative to the destination XML."""
    from copy import deepcopy
    xml = deepcopy(root)
    for item in xml.findall('.//*[@file]'):
        item.set('file', os.path.relpath(item.get('file'), path.parent))
    ET.indent(xml)
    ET.ElementTree(xml).write(path, encoding='utf-8', xml_declaration=True)


def load(x=.6, y=START_Y, yaw=pi, signal=None, *, xml_path=None, decorate=None):
    root = build(x, y, yaw, signal)
    if decorate is not None:
        decorate(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    if xml_path is not None:
        export(root, xml_path)
    data = mj.MjData(model)
    mj.mj_step(model, data, nstep=HZ // 2)
    mj.mj_forward(model, data)
    return model, data


def set_signal(model, state, *, colours=None):
    """Change the optional traffic light without reloading the scene."""
    if state not in ('red', 'green', 'off'):
        raise ValueError('Expected red, green or off')
    if colours is None:
        colours = lamp_colours()
    for lamp, (dark, _) in LAMPS.items():
        model.geom('signal_' + lamp).rgba[:] = colours[lamp] if lamp == state else dark


def camera_rgb(model, data, width=640, height=480):
    """Optical frame and vertical FOV are defined by the 'front' camera."""
    with mj.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera='front')
        return renderer.render()


def overhead(model, data, *, hide_vehicle=False):
    options = mj.MjvOption()
    if hide_vehicle:
        options.geomgroup[1:3] = 0
    with mj.Renderer(model, height=1184, width=1720) as renderer:
        renderer.update_scene(data, camera='top', scene_option=options)
        return renderer.render()


def lidar_ranges(model, data, beams=360, max_m=12.0, *, diagnostic_ids=False):
    """360° in /scan order. Mask vehicle geoms so no rays hit the housing."""
    laser = data.body('laser')
    angles = np.arange(beams) * (2 * pi / beams)
    rays = np.column_stack((np.cos(angles), np.sin(angles))) @ laser.xmat.reshape(3, 3)[:, :2].T
    distances = np.empty(beams)
    geomids = np.empty(beams, dtype=np.int32)
    visible = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    mj.mj_multiRay(model, data, laser.xpos, rays.ravel(), visible, True, -1, geomids,
                   distances, None, beams, max_m)
    distances[(distances < 0) | (distances > max_m)] = np.inf
    ranges = distances.astype(np.float32)
    if diagnostic_ids:
        return ranges, geomids
    return ranges


def wheel_contacts(model, data):
    floor = model.geom('flat_floor').id
    contacts = set()
    for contact in data.contact:
        a, b = contact.geom
        if floor in (a, b):
            other = b if a == floor else a
            contacts.add(model.body(model.geom_bodyid[other]).name)
    return contacts


def view(model, data):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 8.2
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -80
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(description='MuJoCo 차량·트랙 장면 및 카메라·라이다 저장')
    parser.add_argument('--gui', action='store_true', help='저장 후 MuJoCo 3D 창 열기')
    parser.add_argument('--signal', choices=('red', 'green', 'off'), help='표지판과 신호등 추가')
    parser.add_argument('--output', type=Path, default=Path('data/sim'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, data = load(signal=args.signal, xml_path=args.output / 'scene.xml')
    if len(wheel_contacts(model, data)) != 4:
        raise RuntimeError('바퀴와 트랙의 접촉 상태를 확인하세요.')
    Image.fromarray(overhead(model, data)).save(args.output / 'overhead.png')
    Image.fromarray(camera_rgb(model, data)).save(args.output / 'camera.png')
    ranges = lidar_ranges(model, data)
    np.save(args.output / 'scan.npy', ranges)
    print(f'MuJoCo {mj.__version__} · 바퀴 접지 확인 · 라이다 반사 '
          f'{np.isfinite(ranges).sum()}/{len(ranges)} · {args.output.resolve()}')
    if args.gui:
        view(model, data)


if __name__ == '__main__':
    main()
