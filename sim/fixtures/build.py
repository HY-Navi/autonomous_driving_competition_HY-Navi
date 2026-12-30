"""Generate the cone mesh and the cone layout URDF, in metres.

Run from the repository root:

    python -m sim.fixtures.build

Sizes and positions are estimates read off the event's second lap diagram, the
same standing as the sign and signal placements in README.md: they are what the
picture shows, not measurements from the hall. Everything that would change
after a real measurement is a constant at the top of this file.
"""
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent

# A traffic cone of the usual proportions, with its base about 0.45 of its
# height. The height is set by the lidar, not by the drawing: the laser sweeps
# at exactly 26.0 cm, so anything shorter than that is invisible to it, and a
# 20 cm cone the size of the drawing's dots returned nothing at any distance.
# At 35 cm the cone is 4.1 cm wide where the beam crosses it and comes back
# with 34 rays at 0.4 m and still 9 at 3 m. The footprint is therefore wider
# than the 8 to 11 cm dots on the event drawing; measure a real cone before
# trusting either number.
BASE_RADIUS, HEIGHT = 0.080, 0.350
PLATE, PLATE_THICK = 0.180, 0.008
SIDES = 20

GREEN = '0.56 0.82 0.31 1'
RED = '0.85 0.15 0.12 1'

# Read off the event's second lap diagram, in metres, by locating each cone
# against the yellow dashed line. The check: the loop's left edge came out at
# -3.588 m against the -3.59 the track is built to, and the cone below landed
# on y +2.058 against a lane centre of +2.06.
#
# The lane is blocked here, on the centre line of the top straight. An official
# puts this one out once the car has passed the first corner, and it is what
# sends the car into the infield. The diagram draws it green and twice the size
# of the rest; it is red because that is what the team was told.
#
# It sits beyond the mouth in the car's direction of travel, so the car meets
# the way in first and the cone is what says not to carry on down the lane.
# The first version put it 0.23 m from the nearest green cone, leaving 0.05 m
# for a 0.19 m car: the two were never a gate and were placed as though they
# were. The car never passes between these two.
LANE_CONE = (-2.54, 2.06)

# The way through the infield: one corridor, not a row of gates.
#
# The first version of this read the event drawing as five pairs of cones, each
# pair a gate 0.54 m across with the next pair 0.225 m further on. A team photo
# of the real course says otherwise. The cones make two continuous walls that
# curve, and the car drives along between them; there is a mouth at each end,
# so it goes in at one and comes out at the other.
#
# What the photo gives, measured against the car in the middle of it, which is
# the only thing in frame whose size is known (0.19 m across, 33.1 px):
#
#   wall to wall      0.75 .. 0.85 m between cone centres, call it 0.80
#   along a wall      0.35 m from one cone to the next
#   cones             20 green and the red one
#   overall           about 2.9 m across and 1.25 m deep
#
# Measured again, properly, on 2026-12-29, because the first reading of this
# photo was 0.60 m wall to wall and that is too narrow by a third. The first
# one took pixel distances as metres. They are not: the camera looks down at
# about 55 degrees, so a metre across the photo is 150 px and a metre into it
# is 122 px, and the corridor at the car is measured into the photo while the
# car that calibrated it is measured across.
#
# What makes the two scales recoverable without knowing anything about the
# camera is that the corridor has one width: at the bend of the course the
# two walls are side by side in the photo, 114 px apart across, and at the
# bottom they are 93 px apart into it. One width, two directions, so the
# ratio of the scales follows, and the car's 0.19 m across sets the size.
# The cone spacing then comes out the same, 0.30 to 0.40 m, wherever on the
# course it is measured, which it did not before.
#
# Still plus or minus 0.1 m: it is a photograph, not a survey. One tape
# measure across the real corridor settles it, and changing CORRIDOR_HALF
# below moves every cone at once. Where the course sits on the track could
# not be recovered from the photo at all, so the route below is still the one
# read off the event drawing and the team's sketch. The photo does show the
# walls bending through about 180 degrees rather than the 90 the route makes,
# which is worth asking about before the day.
#
# The cones lean away from the camera in the photo because they are tall and
# the lens is wide, not because they are lying down. Each one's base is the end
# of its blob nearest the point the camera looks straight down at, which is why
# that point has to be found before any of this can be measured.
# Cone pairs taken off the WEST end of the course, nearest the left straight.
#
# 양유경 went through the photographs of the real course on 2026-12-30 and the
# pair that this generator puts on the left straight's inner line, at
# (-3.190, -0.130) and (-3.190, +0.750), is not there. The course stops about
# a pitch short of the lane.
#
# Taken off the finished walls rather than by shortening CENTRELINE, which is
# the obvious thing and is wrong: the last run would fall under `smooth`, the
# direction average would borrow the curve's heading, the mouth would come out
# at an angle and the walls would splay. Tried it; 17 cones became 22. The
# route is traced from the team's sketch and stays as it is. Set this to 0 to
# put the pair back.
EXIT_PAIRS_MISSING = 1

# After taking that pair off, one cone is added hard against the new last cone
# of each wall, on the far side of it, so the course ends in a doubled cone
# rather than a single one. 양유경 marked both on the overhead picture on
# 2026-12-30: they touch the cone they are beside.
#
# Touching means centres two base radii apart, 0.160 m, which puts them at
# about x -3.00. That is between the removed pair at -3.190 and the end of the
# wall at -2.85, and it matches where the marks were drawn.
EXIT_CONES_BUTTED = 1

CORRIDOR_HALF = 0.400           # path centre to cone centre
CONE_PITCH = 0.350              # along one wall
MOUTH_FLARE = 0.040             # the ends open out by this much
MOUTH_RUN = 0.350               # over this much of the wall

# Leaves the top straight at its inner line, runs down the infield, turns west
# and comes out at the inner line of the left straight.
#
# Both ends meet the lane square on, and that is the point: a mouth that meets
# it at an angle leaves one of its two cones out in the middle of the infield,
# attached to nothing. The first and last segments are therefore axis aligned,
# so each mouth's pair of cones lands on the paint together. Keep that if the
# route is ever redrawn.
# Traced from the team's own sketch over the track map, read back at the
# overhead camera's 200 px/m: the walls leave the top straight's inner line at
# about x -2.18 and -1.66, and meet the left straight's inner line at about
# y +0.61 and +0.01. So the mouths sit at x -1.92 and at y +0.31, which is
# what the arc below is built to hit. How many cones there are does not
# matter; the route does.
#
# It is shaped rather than sketched because the walls are offset from it: a
# bend tighter than CORRIDOR_HALF folds the inner wall over itself and leaves
# two cones touching. Nothing here turns inside 1.02 m.
#
#   - straight down from the top straight, which puts both entry cones on its
#     inner line together, and keeps them east of x -2.485, where that line
#     gives way to the corner
#   - a quarter circle of radius 1.02 about (-2.94, +1.33)
#   - a straight run west to the left straight's inner line, so both exit
#     cones land on it together
#
# Both end runs are longer than `smooth`. The direction is averaged over that
# distance, so a short end run borrows the curve's heading, the mouth comes
# out at an angle, and one of its two cones is left standing in the infield
# attached to nothing. That is exactly what the first version did.
CENTRELINE = [(-1.92, +1.88), (-1.92, +1.60), (-1.92, +1.33),
              (-1.982, +0.981), (-2.159, +0.674), (-2.430, +0.447),
              (-2.676, +0.345), (-2.94, +0.31), (-3.19, +0.31)]


def _resample(points, step):
    """Walk a polyline at a fixed spacing."""
    out, carry = [points[0]], 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        here = carry
        while here < length:
            t = here / length
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            here += step
        carry = here - length
    out.append(points[-1])
    return out


def _along(points):
    """Cumulative distance at each point."""
    run, total = [0.0], 0.0
    for a, b in zip(points, points[1:]):
        total += math.dist(a, b)
        run.append(total)
    return run


def corridor(centre=None, half=CORRIDOR_HALF, pitch=CONE_PITCH,
             flare=MOUTH_FLARE, run=MOUTH_RUN, step=0.004, smooth=0.18,
             drop_exit=EXIT_PAIRS_MISSING, butt_exit=EXIT_CONES_BUTTED):
    """Cones for the two walls either side of a path.

    The walls are offset from the centreline and the cones spread evenly along
    each one, so changing the width or the spacing moves every cone at once and
    nothing in the driving code has to know a coordinate. The direction is
    averaged over `smooth` metres before the offset is taken; that has to be
    wider than `half` or a turn in the centreline folds the inner wall over
    itself and two cones end up almost touching.
    """
    fine = _resample(centre or CENTRELINE, step)
    run_at = _along(fine)
    total = run_at[-1]
    reach = max(1, int(smooth / step))
    # Which way the course is pointing where it stops, for the butted pair.
    ex, ey = fine[-1][0] - fine[-1 - reach][0], fine[-1][1] - fine[-1 - reach][1]
    end_length = math.hypot(ex, ey) or 1.0
    end_dx, end_dy = ex / end_length, ey / end_length
    walls = ([], [])
    for side, wall in zip((+1, -1), walls):
        offset = []
        for i, (x, y) in enumerate(fine):
            a, b = fine[max(0, i - reach)], fine[min(len(fine) - 1, i + reach)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy) or 1.0
            # Wider at the two ends, so the car has something to aim at.
            ends = max(0.0, 1 - run_at[i] / run), max(0.0, 1 - (total - run_at[i]) / run)
            width = half + flare * max(ends)
            offset.append((x - side * dy / length * width,
                           y + side * dx / length * width))
        # Spread the cones evenly rather than walking at a fixed pitch, so
        # there is always one at each end of the wall. Both mouths have to be
        # a pair of cones on the paint; a walker that stops when it runs out
        # of wall leaves the last cone wherever the arithmetic happens to put
        # it, which is how the exit ended up floating in the infield.
        walked = _along(offset)
        steps = max(1, round(walked[-1] / pitch))
        want = [walked[-1] * i / steps for i in range(steps + 1)]
        at = 0
        for point, distance in zip(offset, walked):
            if at < len(want) and distance >= want[at]:
                wall.append((round(point[0], 3), round(point[1], 3)))
                at += 1
        last = offset[-1]
        if at < len(want):
            wall.append((round(last[0], 3), round(last[1], 3)))
        if drop_exit:
            del wall[len(wall) - drop_exit:]
        # Carry on along the CENTRELINE's heading, not the wall's own. The
        # two walls converge slightly over the last pitch, so following each
        # wall put the upper cone 0.106 m south of where 양유경 marked it and
        # squeezed the exit from 0.88 m to 0.77 m. The car then clipped it on
        # the way out. The centreline's heading keeps the pair the same width
        # apart as the pair it is doubling, which is what a doubled cone is.
        for _ in range(butt_exit if wall else 0):
            x1, y1 = wall[-1]
            gap = 2 * BASE_RADIUS
            wall.append((round(x1 + end_dx * gap, 3),
                         round(y1 + end_dy * gap, 3)))
    return walls


# Both walls as one list, which is what the fixture writer wants.
LEFT_WALL, RIGHT_WALL = corridor()
SLALOM = LEFT_WALL + RIGHT_WALL


# The two obstacle vehicles of the lane change mission, OT pages 49 and 57.
#
# They are the same model car as ours, so they are built from the ego vehicle's
# own meshes rather than new ones. base_link sits 0.04 m up, the rolling radius
# of the wheels, and the cab faces +x, the way traffic runs along the bottom.
#
# Positions read off the OT page 49 diagram the same way the cones were. The
# drawing is stretched: calibrating on the four side straight lines gives
# 346.3 px/m across and 305.5 px/m down, a 13 % difference, so the two axes
# have to be scaled separately. The anchor on each vehicle is the row of blue
# roof lights, which sits about 7 cm above the footprint in the drawing's
# perspective; both came out within 7 cm of their lane centre, which is how
# the lane each one blocks was settled. Call it +-0.2 m along the straight.
#
# OT page 57 says the real placement is drawn at random before the event,
# left or right and where along the straight. These two are a fixed stand in:
# nothing that drives the car may assume them.
VEHICLE_Z = 0.040
OBSTACLES = [
    # name, x, y, yaw. Lane 1 centre is y -1.720, lane 2 centre is y -2.085.
    ('obstacle_near', -1.12, -1.720, 0.0),
    ('obstacle_far', +1.17, -2.085, 0.0),
]

# Visual meshes of the ego car, as its URDF places them on base_link.
VEHICLE_PARTS = [
    ('cab', 'cab.stl', (0, 0, 0), 'body_ivory'),
    ('side_skirt_left', 'side_skirt_left.stl', (0, 0, 0), 'body_ivory'),
    ('side_skirt_right', 'side_skirt_right.stl', (0, 0, 0), 'body_ivory'),
    ('chassis', 'chassis.stl', (0, 0, 0), 'body_graphite'),
    ('axles', 'axles.stl', (0, 0, 0), 'body_steel'),
    ('board', 'board.stl', (0, 0, 0), 'body_graphite'),
    ('jetson', 'jetson.stl', (0, 0, 0), 'body_steel'),
    ('arduino', 'arduino_mega.stl', (0, 0, 0), 'body_steel'),
    ('cover_plate', 'cover_plate.stl', (0, 0, 0), 'body_steel'),
    ('camera_mount', 'camera_mount.stl', (0, 0, 0), 'body_ivory'),
    ('camera', 'camera.stl', (0.2522447894, 0, 0.19), 'body_black'),
    # The only part of the car the lidar can see. Our own scan plane is at
    # 0.26 m, which is exactly where this one's housing sits.
    ('lidar', 'lidar.stl', (0.145, 0, 0.22), 'body_black'),
    ('wheel_fl', 'wheel.stl', (0.135, 0.085, 0), 'body_rubber'),
    ('wheel_fr', 'wheel.stl', (0.135, -0.085, 0), 'body_rubber'),
    ('wheel_rl_outer', 'wheel.stl', (-0.135, 0.085, 0), 'body_rubber'),
    ('wheel_rl_inner', 'wheel.stl', (-0.135, 0.060, 0), 'body_rubber'),
    ('wheel_rr_outer', 'wheel.stl', (-0.135, -0.085, 0), 'body_rubber'),
    ('wheel_rr_inner', 'wheel.stl', (-0.135, -0.060, 0), 'body_rubber'),
]

# Collision boxes, copied from the ego car's base_link so the obstacle blocks
# the track as solidly as a real one, plus the lidar housing it is seen by.
VEHICLE_BOXES = [
    ('cab_upper', (0.155, 0, 0.1105), (0.16, 0.19, 0.129)),
    ('cab_front', (0.208, 0, 0.013), (0.054, 0.19, 0.066)),
    ('cab_back', (0.082, 0, 0.013), (0.014, 0.19, 0.066)),
    ('rear_frame', (-0.065, 0, 0.045), (0.28, 0.064, 0.04)),
    ('electronics', (-0.0475, 0, 0.0825), (0.235, 0.165, 0.039)),
    ('left_skirt', (-0.0045, 0.085, 0.004), (0.157, 0.02, 0.048)),
    ('right_skirt', (-0.0045, -0.085, 0.004), (0.157, 0.02, 0.048)),
    ('lidar_housing', (0.145, 0, 0.2025), (0.07, 0.07, 0.055)),
    ('camera_box', (0.2372447894, 0, 0.19), (0.03, 0.11, 0.03)),
]

VEHICLE_COLOURS = {
    'body_ivory': '1 1 0.941 1',
    'body_graphite': '0.2 0.2 0.2 1',
    'body_steel': '0.498 0.498 0.498 1',
    'body_rubber': '0.149 0.149 0.149 1',
    'body_black': '0.102 0.102 0.102 1',
}

def vehicles_urdf(path, obstacles=None):
    """Write the obstacle vehicles as fixed links, posed in track coordinates.

    obstacles: [(name, x, y, yaw)], defaulting to the layout read off the OT
        diagram. The real draw is random, so a test that moves them is the only
        way to show the driving code is not leaning on these numbers. Mesh
        paths are written relative to `path`, so the file works from anywhere.
    """
    path = Path(path)
    source = HERE.parent / 'vehicle' / 'meshes'
    try:
        meshes = os.path.relpath(source, path.parent)
    except ValueError:              # another drive on Windows
        meshes = str(source)
    meshes = meshes.replace(os.sep, '/') + '/'
    robot = ET.Element('robot', name='hy_navi_obstacles')
    for name, rgba in VEHICLE_COLOURS.items():
        ET.SubElement(ET.SubElement(robot, 'material', name=name), 'color', rgba=rgba)
    ET.SubElement(robot, 'link', name='obstacle_origin')
    for name, x, y, yaw in (OBSTACLES if obstacles is None else obstacles):
        joint = ET.SubElement(robot, 'joint', name=f'place_{name}', type='fixed')
        ET.SubElement(joint, 'parent', link='obstacle_origin')
        ET.SubElement(joint, 'child', link=name)
        ET.SubElement(joint, 'origin', xyz=f'{x:.4f} {y:.4f} {VEHICLE_Z:.4f}',
                      rpy=f'0 0 {yaw:.6f}')
        link = ET.SubElement(robot, 'link', name=name)
        for part, mesh, offset, colour in VEHICLE_PARTS:
            visual = ET.SubElement(link, 'visual', name=f'{name}_{part}')
            ET.SubElement(visual, 'origin', xyz=' '.join(f'{v:g}' for v in offset))
            ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh',
                          filename=meshes + mesh)
            ET.SubElement(visual, 'material', name=colour)
        for part, offset, size in VEHICLE_BOXES:
            collision = ET.SubElement(link, 'collision', name=f'{name}_{part}')
            ET.SubElement(collision, 'origin', xyz=' '.join(f'{v:g}' for v in offset))
            ET.SubElement(ET.SubElement(collision, 'geometry'), 'box',
                          size=' '.join(f'{v:g}' for v in size))
    ET.indent(robot)
    ET.ElementTree(robot).write(path, encoding='utf-8', xml_declaration=True)


def cone_obj(path):
    """A closed cone: apex, base ring, base cap. Normals point outward."""
    lines = ['# Generated by sim/fixtures/build.py (metres)']
    ring = [(BASE_RADIUS * math.cos(2 * math.pi * i / SIDES),
             BASE_RADIUS * math.sin(2 * math.pi * i / SIDES)) for i in range(SIDES)]
    lines.append(f'v 0 0 {HEIGHT:.6f}')                       # 1, apex
    for x, y in ring:
        lines.append(f'v {x:.6f} {y:.6f} 0')                  # 2 .. SIDES+1
    lines.append('v 0 0 0')                                   # SIDES+2, base centre
    for i in range(SIDES):
        a, b = 2 + i, 2 + (i + 1) % SIDES
        lines.append(f'f 1 {a} {b}')                          # side
        lines.append(f'f {SIDES + 2} {b} {a}')                # base, wound the other way
    path.write_text('\n'.join(lines) + '\n', encoding='ascii', newline='\n')


def cones():
    """Every cone as (name, x, y, colour)."""
    return ([('cone_lane', *LANE_CONE, RED)] +
            [(f'cone_{i:02d}', x, y, GREEN) for i, (x, y) in enumerate(SLALOM)])


def cones_urdf(path, mesh='cone.obj'):
    robot = ET.Element('robot', name='hy_navi_cones')
    ET.SubElement(ET.SubElement(robot, 'material', name='cone_green'),
                  'color', rgba=GREEN)
    ET.SubElement(ET.SubElement(robot, 'material', name='cone_red'),
                  'color', rgba=RED)
    origin = ET.SubElement(robot, 'link', name='cone_origin')
    del origin
    for name, x, y, colour in cones():
        ET.SubElement(ET.SubElement(robot, 'joint', name=f'place_{name}', type='fixed'),
                      'parent', link='cone_origin')
        joint = robot.findall('joint')[-1]
        ET.SubElement(joint, 'child', link=name)
        ET.SubElement(joint, 'origin', xyz=f'{x:.4f} {y:.4f} 0')
        link = ET.SubElement(robot, 'link', name=name)
        visual = ET.SubElement(link, 'visual', name=f'{name}_body')
        ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh', filename=mesh)
        ET.SubElement(visual, 'material',
                      name='cone_red' if colour == RED else 'cone_green')
        plate = ET.SubElement(link, 'visual', name=f'{name}_plate')
        ET.SubElement(plate, 'origin', xyz=f'0 0 {PLATE_THICK / 2:.4f}')
        ET.SubElement(ET.SubElement(plate, 'geometry'), 'box',
                      size=f'{PLATE} {PLATE} {PLATE_THICK}')
        ET.SubElement(plate, 'material',
                      name='cone_red' if colour == RED else 'cone_green')
        collision = ET.SubElement(link, 'collision', name=f'{name}_c')
        ET.SubElement(collision, 'origin', xyz=f'0 0 {HEIGHT / 2:.4f}')
        ET.SubElement(ET.SubElement(collision, 'geometry'), 'cylinder',
                      radius=f'{BASE_RADIUS}', length=f'{HEIGHT}')
    ET.indent(robot)
    ET.ElementTree(robot).write(path, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    cone_obj(HERE / 'cone.obj')
    cones_urdf(HERE / 'cones.urdf')
    print(f'{len(cones())} cones: 1 red in the lane, {len(SLALOM)} green through the infield')
    vehicles_urdf(HERE / 'vehicles.urdf')
    print(f'{len(OBSTACLES)} obstacle vehicles: '
          + ', '.join(f'{n} at ({x:+.2f}, {y:+.2f})' for n, x, y, _ in OBSTACLES))
