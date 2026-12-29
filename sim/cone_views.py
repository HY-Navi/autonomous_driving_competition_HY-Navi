"""Draw the cone section: the layout from above and the heights from behind.

Run from the repository root, in the `mujoco` environment:

    python -m sim.cone_views

Writes data/lane/cones_top.png and data/lane/cones_side.png. Both are rendered
from the model itself, so they show what the simulator actually has rather
than what the numbers in build.py say it should have. Labels are plain ASCII
because the drawing is done with OpenCV's built in fonts.
"""
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from . import scene
from .fixtures.build import (BASE_RADIUS, CORRIDOR_HALF, HEIGHT, LANE_CONE,
                             LEFT_WALL, OBSTACLES, PLATE, RIGHT_WALL,
                             SLALOM)

OUT = Path('data/lane')
SCAN = 0.260                # the car's lidar scan plane, sim/vehicle/README.md
CAR_W, CAR_L = 0.19, 0.54
BASE = PLATE                # the square foot is what the car would hit
CORRIDOR = 2 * CORRIDOR_HALF

def facing():
    """Each left wall cone with the right wall cone across from it."""
    return [(a, min(RIGHT_WALL, key=lambda b: math.dist(a, b)))
            for a in LEFT_WALL]

WHITE, GREY = (255, 255, 255), (170, 170, 170)
GREEN, RED, AMBER = (120, 230, 120), (70, 70, 255), (0, 190, 255)


def gap_label(a, b):
    """Clear width between two cones and what is left either side of the car."""
    clear = math.dist(a, b) - BASE
    return clear, (clear - CAR_W) / 2


def top_view(path):
    """The layout from directly above, at the overhead camera's 200 px/m."""
    model, data = scene.load(-1.60, 2.06, math.pi, cones=True)
    picture = cv2.cvtColor(scene.overhead(model, data, hide_vehicle=True),
                           cv2.COLOR_RGB2BGR)
    height, width = picture.shape[:2]

    def px(x, y):
        return int(round(width / 2 + x * 200)), int(round(height / 2 - y * 200))

    for (a, b) in facing():
        clear, room = gap_label(a, b)
        cv2.line(picture, px(*a), px(*b), AMBER, 1, cv2.LINE_AA)
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        cv2.putText(picture, f'{clear*1000:.0f}mm  +-{room*1000:.0f}',
                    (px(*middle)[0] - 52, px(*middle)[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, AMBER, 1, cv2.LINE_AA)
    # The lane cone sits past the mouth as the car comes to it, so the car
    # turns in before reaching it and never drives between the two. Show how
    # far past it is, not the gap: the first layout made these two a gate with
    # -23 mm for a 190 mm car, which is what sending the car at that gap gets.
    mouth = LEFT_WALL[0], RIGHT_WALL[0]
    far = max(mouth, key=lambda c: abs(c[0] - LANE_CONE[0]))
    near = min(mouth, key=lambda c: abs(c[0] - LANE_CONE[0]))
    past = abs(LANE_CONE[0] - near[0])
    cv2.arrowedLine(picture, px(*far), px(far[0], LANE_CONE[1]), RED, 1,
                    cv2.LINE_AA, tipLength=.08)
    cv2.line(picture, px(near[0], LANE_CONE[1]), px(*LANE_CONE), RED, 2,
             cv2.LINE_AA)
    cv2.putText(picture, f'the way in is {math.dist(*mouth)*1000:.0f}mm wide;'
                f' the lane cone is {past*1000:.0f}mm past it',
                (px(*LANE_CONE)[0] - 120, px(*LANE_CONE)[1] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, RED, 1, cv2.LINE_AA)

    # The car to scale, sitting half way along the corridor.
    pair = facing()[len(LEFT_WALL) // 2]
    centre = ((pair[0][0] + pair[1][0]) / 2, (pair[0][1] + pair[1][1]) / 2)
    half_w, half_l = CAR_W / 2 * 200, CAR_L / 2 * 200
    cx, cy = px(*centre)
    cv2.rectangle(picture, (int(cx - half_w), int(cy - half_l)),
                  (int(cx + half_w), int(cy + half_l)), GREEN, 1, cv2.LINE_AA)
    cv2.putText(picture, 'car 190 x 540', (int(cx + half_w) + 6, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, GREEN, 1, cv2.LINE_AA)

    crop = picture[px(-3.80, 2.42)[1]:px(-3.80, -0.34)[1],
                   px(-3.80, 0)[0]:px(-1.26, 0)[0]]
    crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop, 'CONE CORRIDOR, FROM ABOVE   gaps are clear width after'
                f' the {BASE*1000:.0f}mm cone foot', (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop)
    print('wrote', path)


def side_view(path, *, gate=1, width=1800, tall=700, metres=0.70):
    """The car in a gate, seen from behind, with the scan plane marked.

    An orthographic camera is added to the built model rather than to
    sim/scene.py, which has no business carrying a camera used once for a
    picture. Orthographic means one scale everywhere, so a pixel is a fixed
    number of millimetres and the heights can be measured off the image.
    """
    left, right = facing()[gate]
    middle_x = (left[0] + right[0]) / 2
    centre_z = 0.20
    # Park the car in the gate, facing the way it drives: down the slalom, -y.
    root = scene.build(middle_x, (left[1] + right[1]) / 2, -math.pi / 2, cones=True)
    ET.SubElement(root.find('worldbody'), 'camera', name='behind',
                  pos=f'{middle_x} 2.75 {centre_z}', xyaxes='-1 0 0 0 0 1',
                  projection='orthographic', fovy=f'{metres}')
    # The offscreen buffer is small by default and this picture is wide. The
    # scene also clips at 4 m, which is fine for the car's own cameras and not
    # for one standing off to the side, so push the far plane back.
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    world = visual.find('global')
    if world is None:
        world = ET.SubElement(visual, 'global')
    world.set('offwidth', str(width))
    world.set('offheight', str(tall))
    clip = visual.find('map')
    if clip is None:
        clip = ET.SubElement(visual, 'map')
    clip.set('zfar', '12')
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mj.MjData(model)
    mj.mj_step(model, data, nstep=scene.HZ // 2)
    mj.mj_forward(model, data)
    with mj.Renderer(model, height=tall, width=width) as renderer:
        renderer.update_scene(data, camera='behind')
        picture = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

    scale = tall / metres                       # pixels per metre, both axes
    def px(x, z):
        # Seen from behind the car, world -x is to the right of the picture.
        return (int(round(width / 2 + (middle_x - x) * scale)),
                int(round(tall / 2 - (z - centre_z) * scale)))

    def rule(z, colour, text, dash=14, at=16, lift=7):
        y = px(0, z)[1]
        for x0 in range(0, width, dash * 2):
            cv2.line(picture, (x0, y), (min(x0 + dash, width), y), colour, 1)
        cv2.putText(picture, text, (at, y - lift), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, colour, 1, cv2.LINE_AA)

    rule(0.0, GREY, 'mat  0')
    rule(SCAN, RED, f'LIDAR SCAN PLANE  {SCAN*1000:.0f}mm', lift=-18)
    rule(HEIGHT, GREEN, f'cone apex  {HEIGHT*1000:.0f}mm')
    rule(0.27, AMBER, 'car, lidar on top  270mm', at=430, lift=9)

    # Everything in the infield lines up in an orthographic view, so say which
    # two cones are the walls here. The others are further along the corridor.
    for cone_x, side in ((left[0], 'wall'), (right[0], 'wall')):
        top, foot = px(cone_x, HEIGHT + 0.025)[1], px(cone_x, -0.02)[1]
        column = px(cone_x, 0)[0]
        for y0 in range(top, foot, 16):
            cv2.line(picture, (column, y0), (column, min(y0 + 8, foot)),
                     AMBER, 1)
        cv2.putText(picture, side, (column - 32, top - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, AMBER, 1, cv2.LINE_AA)

    # What the beam actually meets: the cone is a cone, so at 260 mm it is
    # only this wide. That is the whole reason the cones were built 350 tall.
    seen = BASE_RADIUS * 2 * (1 - SCAN / HEIGHT)
    a, b = px(left[0] - seen / 2, SCAN), px(left[0] + seen / 2, SCAN)
    cv2.line(picture, (a[0], a[1] - 30), (a[0], a[1] + 30), RED, 1, cv2.LINE_AA)
    cv2.line(picture, (b[0], b[1] - 30), (b[0], b[1] + 30), RED, 1, cv2.LINE_AA)
    cv2.putText(picture, f'the beam meets only {seen*1000:.0f}mm of cone',
                (a[0] - 300, a[1] - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                RED, 1, cv2.LINE_AA)

    clear, room = gap_label(left, right)
    edge_l, edge_r = px(right[0] + BASE / 2, 0.05), px(left[0] - BASE / 2, 0.05)
    cv2.arrowedLine(picture, edge_l, edge_r, AMBER, 1, cv2.LINE_AA, tipLength=.02)
    cv2.arrowedLine(picture, edge_r, edge_l, AMBER, 1, cv2.LINE_AA, tipLength=.02)
    cv2.putText(picture, f'corridor {clear*1000:.0f}mm clear, car 190mm,'
                f' {room*1000:.0f}mm each side',
                (edge_l[0] - 10, edge_l[1] + 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, AMBER, 1, cv2.LINE_AA)
    cv2.putText(picture, f'THE CORRIDOR AT CONE {gate + 1}, FROM BEHIND, TO SCALE'
                f'   1 px = {1000/scale:.1f} mm',
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    cv2.putText(picture, 'the other cones are further along the corridor,'
                ' and the red one is the cone in the lane', (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), picture)
    print('wrote', path)


def whole_track(path):
    """The entire mat, with the cone corridor and the two obstacle cars on it."""
    model, data = scene.load(-1.20, 2.06, math.pi, cones=True, vehicles=True)
    picture = cv2.cvtColor(scene.overhead(model, data, hide_vehicle=True),
                           cv2.COLOR_BGR2RGB if False else cv2.COLOR_RGB2BGR)
    height, width = picture.shape[:2]

    def px(x, y):
        return int(round(width / 2 + x * 200)), int(round(height / 2 - y * 200))

    # The two walls, each joined up, so the way through reads at a glance.
    for wall in (LEFT_WALL, RIGHT_WALL):
        for a, b in zip(wall, wall[1:]):
            cv2.line(picture, px(*a), px(*b), AMBER, 1, cv2.LINE_AA)
    for a, b in ((LEFT_WALL[0], RIGHT_WALL[0]), (LEFT_WALL[-1], RIGHT_WALL[-1])):
        cv2.line(picture, px(*a), px(*b), (255, 255, 255), 1, cv2.LINE_AA)
    middle = ((LEFT_WALL[0][0] + RIGHT_WALL[0][0]) / 2,
              (LEFT_WALL[0][1] + RIGHT_WALL[0][1]) / 2)
    cv2.putText(picture, 'IN', (px(*middle)[0] - 12, px(*middle)[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    middle = ((LEFT_WALL[-1][0] + RIGHT_WALL[-1][0]) / 2,
              (LEFT_WALL[-1][1] + RIGHT_WALL[-1][1]) / 2)
    cv2.putText(picture, 'OUT', (px(*middle)[0] - 46, px(*middle)[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picture, 'lane cone', (px(*LANE_CONE)[0] - 30,
                                       px(*LANE_CONE)[1] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)
    for name, x, y, _ in OBSTACLES:
        cv2.putText(picture, name.replace('obstacle_', 'car '), (px(x, y)[0] - 34,
                    px(x, y)[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 200, 120), 1, cv2.LINE_AA)
    cv2.putText(picture, 'LAP 2, THE WHOLE MAT   7.18 x 4.18 m, 200 px per metre',
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.putText(picture, f'cone corridor {len(SLALOM)} cones, '
                f'{CORRIDOR*1000:.0f}mm between the walls, '
                f'{(CORRIDOR - BASE - 0.19) / 2 * 1000:.0f}mm either side of the car',
                (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, AMBER, 1, cv2.LINE_AA)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), picture)
    print('wrote', path)


if __name__ == '__main__':
    whole_track(OUT / 'lap2_track.png')
    top_view(OUT / 'cones_top.png')
    side_view(OUT / 'cones_side.png')
