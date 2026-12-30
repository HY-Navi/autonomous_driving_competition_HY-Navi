"""Drive the second lap: the cone corridor, then the two parked cars.

Run from the repository root, in the `mujoco` environment:

    python -m sim.lap2
    python -m sim.lap2 --section cones
    python -m sim.lap2 --layout swapped --image data/lane/lap2.png

The car starts where the first lap stopped, between the white line and the
checkerboard, and drives until it comes back past the checkerboard. On the way
it meets the two missions this file exists to exercise, both on the lidar:

    the cone corridor    src/control/cone_run.py
    the two parked cars  src/control/lane_change.py

Everything else is the first lap's driving, unchanged: src/perception/lane.py
finds the lane and src/control/pursuit.py steers it. The traffic light, the
40/80 signs and the speed limit section are not here. The light is a camera
mission that does not exist yet, and sim/zone.py already drives the section on
its own; both belong in the sequencer that comes after this.

The verdict is the simulator's own poses and contacts, which the car never
sees: whether it touched a cone or a car, how close it came, whether all four
wheels left the mat, and whether it actually went through both mouths of the
corridor rather than round the outside of it.
"""
import argparse
import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from src.control import command
from src.control.command import speed_byte
from src.control.cone_run import CORRIDOR_CRUISE_MPS, ConeRun
from src.control.lane_change import LaneChange, shifted
from src.control.pursuit import PurePursuit, SPEED_STOP
from src.perception.lane import BirdsEye, LaneFinder
from src.perception.signal import SignalWatch
from .avoid import LAYOUTS, WIDTH, clearances, layout_file
from .fixtures.build import LEFT_WALL, OBSTACLES, PLATE, RIGHT_WALL, cones as cone_list
from .lap import HZ, draw
from .scene import set_signal, watching
from .manual import PracticeCar, WHEELBASE, wheel_rate


# Where the first lap leaves the car: base_link 0.346 m short of the
# checkerboard's middle, in the gap between it and the white line
# (src/control/finish.py). The second lap starts from rest, right here.
GRID2 = (-0.654, 2.060, math.pi)

# How the lane change is driven here. The bay gives the car 1.49 m between
# where the passing lane starts being painted and where the first parked car
# can stand, and the change has to be finished in it: the default follower
# lags a sideways step by about its own lookahead, which is most of that.
# Shortening the aim point while the change runs is what the option is for.
# `rejoin` 0.60 instead of LaneChange's own 0.90, measured 2026-12-31 across
# the five parked car draws of sim/avoid.py driven as whole laps by
# sim/layouts.py. Coming back needs the car's own length to get the overtaken
# car out of the forward window, plus `rejoin` of clear reading on top, and the
# bay's paint ends at x 2.605:
#
#     draw         last car in the loop lane   room to rejoin
#     drawn        x -1.12                     3.73 m
#     swapped      x +1.17                     1.44 m
#     same lane    x +0.90                     1.71 m
#
# At 0.90 that sum is 1.44 m and `same lane` ran out of lap: the car was still
# in the bay when the divider went and never finished. 0.60 finishes it in
# 40.63 s with its clearances unmoved. Lower is worse, not better: coming back
# sooner means coming back closer, and `one only` fell from +148 mm to +111 at
# 0.45 and +63 at 0.30.
BAY_TUNING = dict(lookahead=0.35, slope=1.4, rejoin=0.60)

# Byte to hold through the two lane section while there is a change to make.
# The bay gives the car 1.49 m between where the passing lane starts being
# painted and where the first parked car can stand, and the change has to be
# finished inside it. Swept on the drawn layout, 2026-12-31:
#
#     byte 100   0.437 m/s   40.67 s      near car  +86 mm
#     byte 101   0.527 m/s   38.63 s      near car  +62 mm
#     byte 102   0.618 m/s   37.23 s      near car  +57 mm
#     byte 103   0.708 m/s   never ends   near car  -20 mm
#     byte 104   0.798 m/s   never ends   near car  -42 mm, CONTACT
#
# Above 102 the car does not merely scrape. It starts rejoining the loop lane
# with the parked car 0.13 m ahead, wedges against it and sits there for the
# rest of the run, which is why the lap never ends. Cruise is byte 104, so
# there is no version of this section with no cap at all: the cap is the only
# room there is, exactly as the first measurement said.
#
# Swept again 2026-12-31, on all five draws through the full lap, after
# obstacles started being placed across the lane rather than across the car:
#
#     cap 100   0.437 m/s   5/5   lap 40.70 s   section 11.9 s
#     cap 101   0.527 m/s   5/5   lap 38.70 s   section  9.9 s   <- here
#     cap 102   0.618 m/s   4/5   lap 37.25 s   `swapped` never ends
#     cap 103   0.708 m/s   4/5   lap 36.20 s   `swapped` never ends
#     cap 104   0.798 m/s   4/5   lap 35.40 s   `swapped` never ends
#
# No draw touches anything at any of these, and at 102 and above `swapped`
# still clears by over 100 mm: it does not crash, it stops. So 101 is not a
# safety margin, it is the last cap the `swapped` manoeuvre finishes at.
#
# The section is 5.2 m, x -2.6 to the paint's end at 2.605, and that is the
# whole reason to care: at 100 it takes 11.9 s and at 101 it takes 9.9 s.
# --bay-speed is here to sweep it again on the car, where the real lane width
# decides.
BAY_SPEED = 101

# On the bottom straight, for --section cars. Same as sim/avoid.py.
BOTTOM = (-2.60, -1.720, 0.0)

# The car, from sim/vehicle/README.md. Used only to judge the run.
CAR_L, CAR_W = 0.54, 0.19

# The two mouths of the corridor, straight out of the fixture: the pair of
# cones at each end, so going through means passing between them. Ground
# truth for the verdict and nothing else — no controller reads this.
MOUTHS = (((LEFT_WALL[0][0] + RIGHT_WALL[0][0]) / 2,
           (LEFT_WALL[0][1] + RIGHT_WALL[0][1]) / 2),
          ((LEFT_WALL[-1][0] + RIGHT_WALL[-1][0]) / 2,
           (LEFT_WALL[-1][1] + RIGHT_WALL[-1][1]) / 2))
THROUGH = 0.30          # metres of the mouth's middle the car has to pass in

# The lap is over when the car comes back past the checkerboard on the top
# straight, having been down the bottom one. The run never tells the car.
CHECKER_X, TOP_Y, BOTTOM_Y = -1.000, 1.60, -1.00


def cone_feet():
    """Every cone as (x, y, half width of its foot), for the clearance sums."""
    return [(x, y, PLATE / 2) for _, x, y, _ in cone_list()]


def box_clearance(pose, point):
    """Metres from the car's body rectangle to a point, 0 if inside it."""
    x, y, yaw = pose
    dx, dy = point[0] - x, point[1] - y
    along = abs(math.cos(yaw) * dx + math.sin(yaw) * dy) - CAR_L / 2
    across = abs(-math.sin(yaw) * dx + math.cos(yaw) * dy) - CAR_W / 2
    return math.hypot(max(along, 0.0), max(across, 0.0))


def cone_clearances(poses):
    """Closest the car's body came to each cone's foot, nearest cone first."""
    out = []
    for x, y, foot in cone_feet():
        gap = min(box_clearance(p, (x, y)) for p in poses) - foot
        out.append((x, y, gap))
    return sorted(out, key=lambda c: c[2])


def touching(car):
    """Names of the fixtures the car is in contact with this frame."""
    model, data = car.model, car.data
    root = model.body('base_link').rootid
    names = set()
    for contact in data.contact[:data.ncon]:
        bodies = [model.body(model.geom_bodyid[g]) for g in contact.geom]
        mine = [b.rootid == root for b in bodies]
        if any(mine) and not all(mine):
            hit = bodies[1] if mine[0] else bodies[0]
            if hit.name.startswith(('cone_', 'obstacle_')):
                names.add(hit.name)
    return names


def went_through(poses):
    """Did the car pass through both mouths of the corridor, in order?"""
    at = []
    for mouth in MOUTHS:
        near = [i for i, p in enumerate(poses)
                if math.hypot(p[0] - mouth[0], p[1] - mouth[1]) < THROUGH]
        if not near:
            return False
        at.append(near[0])
    return at[0] < at[1]


# The painted mat, from sim/track/build.py: a 7.18 x 4.18 m rounded rectangle
# about y +0.17, corners of radius 1.105, with the passing bay hanging below
# the bottom straight as far as y -2.285 and x +-2.605. sim/avoid.py has the
# bottom edge and the bottom right corner of this; the cone mission ends
# alongside the left edge, so the whole outline is needed here.
MAT_X, MAT_Y, CENTRE_Y = 2.485, 0.985, 0.170
MAT_RADIUS = 1.105
BAY_HALF, BAY_Y = 2.605, -2.285


def beyond_the_mat(x, y):
    """Metres the car's centre is outside the painted mat, 0 if on it.

    Inside the loop counts as on the mat: the infield is where the cone
    corridor goes, and the only thing this measures is running off the
    outside.
    """
    dx, dy = abs(x) - MAT_X, abs(y - CENTRE_Y) - MAT_Y
    out = (math.hypot(dx, dy) if dx > 0 and dy > 0 else max(dx, dy)) - MAT_RADIUS
    if out <= 0 or (abs(x) <= BAY_HALF and y >= BAY_Y):
        return 0.0
    return out


def off_mat(poses):
    """Worst the car's centre strayed off the mat, over the whole run."""
    return max((beyond_the_mat(*p[:2]) for p in poses), default=0.0)


def drive(*, seconds=70.0, section='all', start=None, image=None, quiet=False,
          obstacles=None, vehicles=True, layout='drawn', trace=0,
          signal_green_at=None, watch=False, bay_speed=BAY_SPEED, **tuning):
    """Returns (poses, states, hits, gaps).

    `signal_green_at` drives the real start: the light is red, the car waits
    on the stop line, and the lamp goes green that many seconds in. Left None
    the light is already green and the car pulls away on frame one, which is
    what the timing sweeps want, since the wait is dead time that tells us
    nothing about the lap.
    """
    pose = start or (BOTTOM if section == 'cars' else GRID2)
    waiting = signal_green_at is not None
    car = PracticeCar(signal='red' if waiting else 'green', cones=True,
                      vehicles=vehicles, x=pose[0], y=pose[1], yaw=pose[2])
    watch = SignalWatch() if waiting else None
    finder = LaneFinder(BirdsEye(car.camera_model()))
    # One speed throughout, corners included: see src/control/cone_run.py
    # CORRIDOR_CRUISE_MPS. PurePursuit's own default holds SPEED_MAX in the
    # corners, which arrives at the corridor mouth at 2.153 m/s and jams.
    cruise = speed_byte(CORRIDOR_CRUISE_MPS)
    driver = PurePursuit(WHEELBASE, base_speed=cruise, corner_speed=cruise)
    cones = ConeRun(WHEELBASE, **tuning)
    change = LaneChange(**BAY_TUNING)
    poses, states, hits, seen_bottom = [], [], set(), False
    # The speed the controller last asked for, which is what it steers by.
    # NOT car.twist(): feeding the measured speed back deadlocks the car
    # whenever it touches something. The wheels stall, the measurement goes
    # to zero, pure pursuit's lookahead collapses to its floor and ConeRun's
    # dead reckoning stops advancing, so nothing ever asks for the manoeuvre
    # that would free it. Measured here on 2026-12-30: pinned against the
    # exit cone at full lock for 45 of the 70 seconds. src/vehicle has always
    # used the commanded byte for this reason, and the same deadlock is
    # written up in sim/avoid.py. One model of the car, not two.
    sent, sent_steer = SPEED_STOP, 0.0
    # See sim/lap.py: the window is optional and the pacing is what makes it
    # worth looking at.
    window = watching(car.model, car.data, watch)
    next_frame = time.monotonic()
    for frame in range(int(seconds * HZ)):
        if watch is not None and not watch.go:
            if frame / HZ >= signal_green_at:
                set_signal(car.model, 'green')
            watch.update(cv2.cvtColor(car.camera_rgb(), cv2.COLOR_RGB2BGR))
            if not watch.go:
                # Standing on the line. Held with the wheels straight and the
                # drive at rest, exactly as Lap2Run holds the real car.
                car.drive(0.0, 0.0)
                poses.append(car.pose())
                states.append('signal')
                window.sync()
                if watch:
                    next_frame += 1 / HZ
                    time.sleep(max(0.0, next_frame - time.monotonic()))
                continue
        velocity = command.speed_mps(sent)
        yaw_rate = command.yaw_rate(sent_steer, velocity, WHEELBASE)
        finder.follow_speed(velocity)
        lane = finder.find(cv2.cvtColor(car.camera_rgb(), cv2.COLOR_RGB2BGR))
        ranges = car.lidar()
        want = cones.update(ranges, lane, 1 / HZ, velocity, yaw_rate=yaw_rate)
        if want.driving:
            # The corridor has the car. The lane change controller is gated on
            # the yellow divider and so is already standing down, but it is
            # told to stay still rather than left to guess.
            steer, speed, state = want.steer, want.speed, want.state
        else:
            shift, cap, lane_state = change.update(lane, ranges, 1 / HZ, velocity)
            aim = want.aim if want.aim is not None else change.aim
            steer, speed = driver.update(shifted(lane, shift + want.shift, aim),
                                         1 / HZ, yaw_rate=yaw_rate, velocity=velocity)
            if lane_state != 'off':
                # In the two lane section. The bay is only 2.6 m of straight
                # either side of the middle and the first parked car can be
                # 1.5 m into it, so at full speed the change is still being
                # made as the car draws level: measured, 3 mm to spare.
                # Slower is not a tuning preference here, it is the only
                # room there is.
                speed = min(speed, bay_speed)
            for limit in (cap, want.speed):
                if limit is not None:
                    speed = min(speed, limit)
            state = (want.state if want.state not in ('off', 'done')
                     else lane_state)
        car.drive(steer, wheel_rate(speed))
        sent, sent_steer = speed, steer
        pose = car.pose()
        if trace and len(poses) % trace == 0:
            print(f'{len(poses)/HZ:5.2f}s {state:<9} x {pose[0]:+.3f} y {pose[1]:+.3f} '
                  f'yaw {math.degrees(pose[2]):+7.1f} steer {steer:+.3f} speed {speed:5.1f} '
                  f'gates {len(cones.way)}'
                  + ('' if not cones.way else
                     f' first ({cones.way[0][0]:+.2f},{cones.way[0][1]:+.2f})'
                     f' last ({cones.way[-1][0]:+.2f},{cones.way[-1][1]:+.2f})'))
        poses.append(pose)
        states.append(state)
        hits |= touching(car)
        window.sync()
        if not window.is_running():
            break
        if watch:
            next_frame += 1 / HZ
            time.sleep(max(0.0, next_frame - time.monotonic()))
        seen_bottom = seen_bottom or pose[1] < BOTTOM_Y
        if section == 'cones' and cones.done and pose[1] < 0.0:
            break
        if seen_bottom and pose[1] > TOP_Y and pose[0] < CHECKER_X:
            break
    else:
        if not quiet:
            print(f'gave up after {seconds:.0f} s without finishing')
    gaps = clearances([p[:2] for p in poses],
                      OBSTACLES if obstacles is None else obstacles)
    if image:
        draw(car, np.array([p[:2] for p in poses]), image)
    if not quiet:
        report(cones, change, poses, states, hits, gaps, section, layout)
    car.close()
    return poses, states, hits, gaps


def runs(states):
    out, last = [], None
    for index, state in enumerate(states):
        if state != last:
            out.append((state, index))
            last = state
    return out


def verdict_of(poses, hits, gaps, section):
    """Touched nothing, stayed on the mat, and went where the mission says."""
    if hits or off_mat(poses) > 0.0:
        return False
    if section != 'cars' and not went_through(poses):
        return False
    if section == 'cones':
        return True
    drew_level = [gap for _, _, _, gap, frames in gaps if frames]
    return bool(drew_level) and min(drew_level) >= WIDTH


def report(cones, change, poses, states, hits, gaps, section, layout):
    print(f'section           : {section}   layout {layout}')
    print(f'frames            : {len(poses)}  ({len(poses)/HZ:.1f} s)')
    print('states            : ' + ' '.join(f'{s}@{i/HZ:.1f}s' for s, i in runs(states)))
    print(cones.report())
    print(change.report())
    if section != 'cars':
        print(f'through the mouths: {"yes" if went_through(poses) else "NO"}'
              f'   (within {THROUGH*1000:.0f} mm of each middle, in order)')
        worst = cone_clearances(poses)[:3]
        for x, y, gap in worst:
            print(f'  cone at {x:+.2f} {y:+.2f}: body {gap*1000:+5.0f} mm clear of its foot')
    for name, x, y, gap, frames in gaps:
        if not frames:
            print(f'  {name:<14} at x {x:+.2f} y {y:+.2f}: never drew level')
            continue
        verdict = 'CRASH' if gap < WIDTH else f'clear by {(gap - WIDTH)*1000:.0f} mm'
        print(f'  {name:<14} at x {x:+.2f} y {y:+.2f}: centres {gap:.3f} m apart   {verdict}')
    print(f'contacts          : {", ".join(sorted(hits)) if hits else "none"}')
    print(f'off the mat       : {off_mat(poses)*1000:.0f} mm past the outer line')
    print(f'finished at       : x {poses[-1][0]:+.3f}  y {poses[-1][1]:+.3f}')
    passed = verdict_of(poses, hits, gaps, section)
    print('RESULT: ' + ('drove the second lap without touching anything'
                        if passed else 'FAILED'))
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=70.0,
                        help='give up after this long; a guard, not a target')
    parser.add_argument('--section', choices=('all', 'cones', 'cars'), default='all',
                        help='the whole lap, or start at one mission')
    parser.add_argument('--layout', choices=sorted(LAYOUTS), default='drawn',
                        help='which draw to park the obstacle cars in')
    parser.add_argument('--watch', action='store_true',
                        help='MuJoCo 창을 열고 실시간 속도로 주행을 보여준다')
    parser.add_argument('--signal-green-at', type=float, default=None,
                        metavar='SECONDS',
                        help='빨간불로 시작해 이 시각에 초록으로 바꾼다')
    parser.add_argument('--bay-speed', type=int, default=BAY_SPEED,
                        metavar='BYTE',
                        help=f'2차선 구간 속도 상한 (기본 {BAY_SPEED} = '
                             '0.527 m/s, 5.2 m 구간을 9.9 초에). 102 이상은 '
                             '배치에 따라 주차 차량 옆에서 멈춰 랩이 끝나지 않는다')
    parser.add_argument('--image', help='write the path over a picture of the track')
    parser.add_argument('--trace', type=int, default=0, metavar='N',
                        help='print the pose and the controller state every N frames')
    args = parser.parse_args()
    obstacles = LAYOUTS[args.layout]
    with tempfile.TemporaryDirectory() as folder:
        where = True if args.layout == 'drawn' else layout_file(obstacles, folder)
        drive(seconds=args.seconds, section=args.section, image=args.image,
              obstacles=obstacles, vehicles=where, layout=args.layout,
              trace=args.trace, signal_green_at=args.signal_green_at,
              watch=args.watch, bay_speed=args.bay_speed)
