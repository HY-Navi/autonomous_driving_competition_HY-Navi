"""Drive the bottom straight past the two obstacle vehicles.

Run from the repository root, in the `mujoco` environment:

    python -m sim.avoid
    python -m sim.avoid --image data/lane/avoid.png

The car starts in the loop lane before the two parked cars and runs sim.lap's
lane driving unchanged, with src.control.lane_change moving the point the
follower aims at. The run exists to exercise the manoeuvre alone, so it starts
on the straight rather than driving a lap to get there.

How fast the manoeuvre fits
---------------------------
The bay is painted to x 2.605 and the car has to be back in the loop lane by
then, so the manoeuvre is limited by distance, not by time. Driving the `same
lane` layout at every byte:

    byte 117   1.973 m/s   rejoins 0.162 m off the lane centre, on the mat
    byte 118   2.063 m/s   0.197 m off, and 3.5 mm outside the line
    byte 119   2.153 m/s   1.49 m off the mat

Re-measured 2026-12-31, after obstacles started being placed across the lane
rather than across the car (src/control/lane_change.py). The ceiling did not
move: 117 is still the last byte that fits. What changed is how 119 fails. It
used to carry on down the bay and rejoin past x 3.0; now it leaves the mat.

So the manoeuvre fits up to about 2.0 m/s and falls off a cliff just past it.
This used to be invisible: PurePursuit's own default of byte 119 was 0.929 m/s
under an untested speed constant, comfortably inside the limit, and measuring
the car on 2026-12-30 moved that same byte to 2.153 m/s. `speed` below is
therefore explicit rather than left to that default, and sits at 110 to keep
room: 1.340 m/s still clears the straight in 5 s.

Below about 0.5 m/s the manoeuvre does not finish at all: the car creeps up
behind the first parked car, both lanes read busy, lane_change brakes to avoid
a deadlock and then nothing ever clears. That is NOT a consequence of the speed
measurement; byte 100 hangs the same way under the old constant, at 0.320 m/s.
It matters because src/vehicle/lap2_drive.py defaults to byte 100, though the
full lap 2 in sim/lap2.py does complete at that byte with the obstacles where
the drawing puts them.

The verdict is the simulator's own poses, which the car never sees: how close
the two body boxes came, measured between centrelines across the lane, and
whether the car was back in the loop lane when the bay ran out. Both cars are
19 cm wide, so anything under 0.19 m apart is a crash.
"""
import argparse
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.control.lane_change import LANE, LaneChange, shifted
from src.control.pursuit import PurePursuit
from src.perception.lane import BirdsEye, LaneFinder
from .fixtures.build import OBSTACLES, vehicles_urdf
from .lap import HZ, draw
from .manual import PracticeCar, WHEELBASE, wheel_rate


WIDTH = 0.19                # both cars, sim/vehicle/README.md
# The car's own length, because `clearances` counts a pose as alongside a
# parked car when the two bodies overlap, and both are this model. The body
# is 440 mm and the camera's nose adds 20 mm at the front (same README), so
# 460 mm is everything that could physically touch.
#
# This read 540 mm until 2026-12-31, 80 mm longer than the car has ever been.
# Nothing drives by it -- it is only the window the clearance metric measures
# in -- but a window 80 mm too wide at each end reaches back into the moment
# the car is still cutting in and forward into the moment it is pulling out,
# which is exactly when it is closest across the lane. So the metric was
# reporting the tightest part of the manoeuvre as if it had happened level
# with the parked car. That is where `drawn` -12 mm and `late` -47 mm came
# from.
LENGTH = 0.46
CLEAR_OF_BAY = 3.10         # far enough past it to say the car rejoined.
                            # The straight ends at x 2.485 and the corner
                            # takes over, so past there the loop lane is
                            # no longer at a fixed y and only the lane
                            # error says whether the car is in it.
IN_LANE = 0.165             # half the loop lane, centre to paint
LOOP_LANE = -1.720


# A few draws other than the one the OT diagram shows. The real one is made on
# the morning of the event, so a run that only ever meets the drawn layout
# proves nothing about the driving code.
LAYOUTS = {
    'drawn': OBSTACLES,
    'swapped': [('obstacle_near', -1.12, -2.085, 0.0),
                ('obstacle_far', +1.17, -1.720, 0.0)],
    'late': [('obstacle_near', -0.30, -1.720, 0.0),
             ('obstacle_far', +1.90, -2.085, 0.0)],
    'same lane': [('obstacle_near', -1.40, -1.720, 0.0),
                  ('obstacle_far', +0.90, -1.720, 0.0)],
    'one only': [('obstacle_near', -0.60, -1.720, 0.0)],
}


def layout_file(obstacles, into):
    """Write a URDF for a draw other than the default, and return its path."""
    path = Path(into) / 'vehicles.urdf'
    vehicles_urdf(path, obstacles)
    return path


def clearances(path, obstacles=OBSTACLES):
    """Closest the car came to each parked car, across the lane and along it.

    Only poses alongside a parked car count: passing one at 2 m behind says
    nothing. Alongside means the two bodies overlap along the straight.
    """
    out = []
    for name, x, y, _ in obstacles:
        beside = [p for p in path if abs(p[0] - x) < LENGTH]
        gap = min((abs(p[1] - y) for p in beside), default=float('inf'))
        out.append((name, x, y, gap, len(beside)))
    return out


def drive(*, seconds=20.0, speed=110, start=-3.20, image=None, quiet=False,
          obstacles=None, vehicles=True, **tuning):
    """Returns (path, states, clearances)."""
    # yaw 0 is +x, the way traffic runs along the bottom straight.
    car = PracticeCar(vehicles=vehicles, x=start, y=LOOP_LANE, yaw=0.0)
    finder = LaneFinder(BirdsEye(car.camera_model()))
    # Explicit, not PurePursuit's default: see 'How fast the manoeuvre fits'.
    driver = PurePursuit(WHEELBASE, base_speed=speed, corner_speed=speed)
    change = LaneChange(**tuning)
    path, states, shifts, seen, errors = [], [], [], [], []
    for _ in range(int(seconds * HZ)):
        velocity, yaw_rate = car.twist()
        finder.follow_speed(velocity)
        # Last frame's offset: the finder names a lone line against where the
        # lane centre should be, and mid manoeuvre that is not under the car.
        finder.expect_offset(change.shift)
        lane = finder.find(cv2.cvtColor(car.camera_rgb(), cv2.COLOR_RGB2BGR))
        ranges = car.lidar()
        shift, cap, state = change.update(lane, ranges, 1 / HZ, velocity)
        steer, speed = driver.update(shifted(lane, shift, change.aim), 1 / HZ,
                                     yaw_rate=yaw_rate, velocity=velocity)
        if cap is not None:
            speed = min(speed, cap)
        car.drive(steer, wheel_rate(speed))
        path.append(car.pose()[:2])
        states.append(state)
        shifts.append((shift, LOOP_LANE - car.pose()[1]))
        seen.append(len(change.seen))
        errors.append(lane['error'] if lane['valid'] else None)
        if car.pose()[0] > CLEAR_OF_BAY:
            break
    path = np.array(path)
    gaps = clearances(path, OBSTACLES if obstacles is None else obstacles)
    if image:
        draw(car, path, image)
    if not quiet:
        report(car, change, path, states, shifts, seen, gaps)
    car.close()
    return path, states, gaps, change, errors


def report(car, change, path, states, shifts, seen, gaps):
    runs, last = [], None
    for index, state in enumerate(states):
        if state != last:
            runs.append((state, index))
            last = state
    print(f'frames            : {len(path)}  ({len(path)/HZ:.1f} s)')
    print(f'travelled         : {abs(path[-1][0] - path[0][0]):.2f} m along the straight')
    print(f'states            : ' + ' '.join(f'{s}@{i/HZ:.1f}s' for s, i in runs))
    want = [s for s, _ in shifts]
    got = [g for _, g in shifts]
    print(f'lateral commanded : {min(want):+.3f} .. {max(want):+.3f} m'
          f'   (a lane is {LANE:.3f})')
    print(f'lateral driven    : {min(got):+.3f} .. {max(got):+.3f} m')
    # The run ends in the corner, where the loop lane is no longer at a fixed
    # y, so the last frames are left out of the lag.
    straight = [(w, g) for (w, g), (x, _) in zip(shifts, path) if x < STRAIGHT_END]
    print(f'worst lag         : {max(abs(w - g) for w, g in straight):.3f} m'
          f'   (command to car, on the straight)')
    print(f'obstacles in view : {min(seen)}..{max(seen)} per frame')
    print(change.report())
    worst = float('inf')
    for name, x, y, gap, frames in gaps:
        verdict = 'never drew level' if not frames else (
            'CRASH' if gap < WIDTH else f'clear by {(gap - WIDTH)*1000:.0f} mm')
        print(f'  {name:<14} at x {x:+.2f} y {y:+.2f}: centres {gap:.3f} m apart'
              f'   {verdict}')
        if frames:
            worst = min(worst, gap)
    print(f'rejoined          : {home_at(path):.3f} m off the loop lane centre as'
          f' the bay ran out at x {PAINT_END:.2f}   (half a lane is {IN_LANE:.3f})')
    print(f'outside the loop  : {off_track(path)*1000:.0f} mm past the outer line,'
          f' after the bay stopped being painted')
    passed = verdict_of(path, gaps)
    print('RESULT: ' + ('passed every car and came back' if passed else 'FAILED'))
    return passed


# The loop's outer edge, from sim/track/build.py: the bottom line at y -1.9025
# as far as x 2.485, then the corner arc of radius 1.105 about (2.485, -0.815).
# The passing bay's own paint stops at x 2.605, so past there this line is the
# edge of the track and the car has to be inside it.
STRAIGHT_END, OUTER_Y, RADIUS = 2.485, -1.9025, 1.105
PAINT_END = 2.605


def beyond_the_edge(x, y):
    """Metres the car's centre is outside the loop's outer line, 0 if inside."""
    if x <= STRAIGHT_END:
        return max(OUTER_Y - y, 0.0)
    return max(math.hypot(x - STRAIGHT_END, y + 0.815) - RADIUS, 0.0)


def off_track(path):
    """Worst the car strayed outside the loop once the bay's paint ran out.

    This is the one that matters at the exit. Being out in the bay is fine
    while the bay is painted; after x 2.605 it is off the track.
    """
    return max((beyond_the_edge(x, y) for x, y in path if x > PAINT_END),
               default=0.0)


def home_at(path, x=PAINT_END):
    """How far from the loop lane centre the car was as the bay ran out."""
    beyond = [(abs(px - x), py) for px, py in path]
    return abs(min(beyond)[1] - LOOP_LANE) if beyond else float('inf')


def verdict_of(path, gaps):
    """Cleared every car it drew level with, and was back on the loop at the end.

    How many changes it took is not part of the verdict: a draw that leaves the
    loop lane open wants none, one that blocks it twice wants two, and one that
    blocks it twice in a row is best driven round in the bay without coming
    back in between.
    """
    drew_level = [gap for _, _, _, gap, frames in gaps if frames]
    return (bool(drew_level) and min(drew_level) >= WIDTH
            and path[-1][0] > CLEAR_OF_BAY - 0.05 and off_track(path) == 0.0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=20.0)
    parser.add_argument('--speed', type=int, default=110,
                        help='속도 바이트. 118 위로는 칠 안에 못 돌아온다')
    parser.add_argument('--start', type=float, default=-3.20,
                        help='where on the bottom straight to start, in x')
    parser.add_argument('--layout', choices=sorted(LAYOUTS), default='drawn',
                        help='which draw to park the cars in')
    parser.add_argument('--image', help='write the path over a picture of the track')
    args = parser.parse_args()
    obstacles = LAYOUTS[args.layout]
    with tempfile.TemporaryDirectory() as folder:
        where = True if args.layout == 'drawn' else layout_file(obstacles, folder)
        print(f'layout            : {args.layout}  '
              + ', '.join(f'{n} y {y:+.3f} at x {x:+.2f}' for n, x, y, _ in obstacles))
        drive(seconds=args.seconds, speed=args.speed, start=args.start,
              image=args.image, obstacles=obstacles, vehicles=where)
