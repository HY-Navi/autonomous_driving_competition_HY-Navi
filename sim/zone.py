"""Drive the lap with the speed limit section metered, and time it two ways.

Run from the repository root, in the `mujoco` environment:

    python -m sim.zone
    python -m sim.zone --margin 0.3 --image data/lane/zone.png

The car runs sim.lap's lane driving unchanged and src.control.speed_zone caps
the speed between the two white bars. Two clocks are kept:

  * what the car believes, from its own camera, which is all it will have;
  * what the track sees, from base_link crossing y +0.17 on the right straight
    and x -0.341 on the top straight. These stand in for the two infrared
    beams of OT page 58 and are the verdict.

The gap between the two is the error the `margin` has to cover.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.control.finish import FinishLine
from src.control.pursuit import PurePursuit, SPEED_STOP
from src.control.speed_zone import LIMIT, SpeedZone
from src.perception.lane import BirdsEye, LaneFinder
from .lap import HZ, WHEELS, ZONE, draw, wheel_positions
from .manual import PracticeCar, WHEELBASE, wheel_rate

# Where the paint actually is, from sim/track/build.py. The beams are assumed
# to sit on it; on the real track measure where they are instead.
GATE_START_Y = 0.17         # right straight, crossed going +y
GATE_END_X = -0.341         # top straight, crossed going -x


class Gates:
    """The two infrared beams, read off the simulator's own pose."""

    def __init__(self):
        self.start = self.end = None
        self.previous = None

    def update(self, x, y, clock):
        if self.previous is not None:
            px, py = self.previous
            if self.start is None and py < GATE_START_Y <= y and x > 2.5:
                self.start = clock
            elif (self.start is not None and self.end is None
                  and y > 1.8 and px > GATE_END_X >= x):
                self.end = clock
        self.previous = (x, y)

    @property
    def seconds(self):
        return None if None in (self.start, self.end) else self.end - self.start


def drive(*, seconds=180.0, image=None, margin=0.6, section=None, quiet=False):
    car = PracticeCar()
    finder = LaneFinder(BirdsEye(car.camera_model()))
    driver = PurePursuit(WHEELBASE)
    finish = FinishLine()
    # Armed from the start: this run exists to exercise the section alone.
    # In the real lap 2 the mission sequence arms it after the lane change.
    zone = SpeedZone(margin=margin, armed=True,
                     **({} if section is None else dict(section=section)))
    gates = Gates()
    path, trace, clock = [], [], 0.0
    for _ in range(int(seconds * HZ)):
        velocity, yaw_rate = car.twist()
        finder.follow_speed(velocity)
        lane = finder.find(cv2.cvtColor(car.camera_rgb(), cv2.COLOR_RGB2BGR))
        crossings = finder.crossings(lane['grid'], lane['fits'])
        steer, speed = driver.update(lane, 1 / HZ, yaw_rate=yaw_rate, velocity=velocity)
        capped, zone_state = zone.update(crossings, 1 / HZ, velocity)
        if capped is not None:
            speed = min(speed, capped)
        allowed, state = finish.update(crossings, 1 / HZ, velocity)
        if allowed is not None:
            speed = min(speed, allowed)
        car.drive(steer, wheel_rate(speed))
        clock += 1 / HZ
        x, y, _ = car.pose()
        gates.update(x, y, clock)
        if trace and trace[-1][3] != zone_state:
            print(f'  zone {trace[-1][3]} -> {zone_state} at '
                  f'{clock:6.2f} s   x {x:+.3f}  y {y:+.3f}')
        path.append((x, y))
        trace.append((clock, speed, velocity, zone_state))
        if state in ('stopped', 'distance_limit'):
            break
    else:
        print(f'gave up after {seconds:.0f} s without finishing')

    wheels = wheel_positions(car)
    inside = {name: ZONE[0] < p[0] < ZONE[1] for name, p in wheels.items()}
    if not quiet:
        report(zone, gates, trace, finish, inside)
    if image:
        draw(car, np.array(path), image)
    car.close()
    return zone, gates, trace


def report(zone, gates, trace, finish, inside):
    measured = gates.seconds
    inside_frames = [row for row in trace if row[3] == 'inside']
    for seen in zone.seen_bars:
        print(f'  bar reached the car: nearest camera reading '
              f'{seen["nearest"]:.3f} m, checkerboard behind it '
              f'{"yes" if seen["checkered"] else "no "}, '
              f'{"believed" if seen["believed"] else "REJECTED"}')
    print(zone.report())
    if measured is None:
        print('beams            : the car never crossed both gates')
    else:
        verdict = 'PASS' if measured >= LIMIT else 'FAIL, under the 20 s floor'
        print(f'beams            : {measured:.2f} s   {verdict}')
        if zone.exit_elapsed is not None:
            print(f'camera vs beams  : {zone.exit_elapsed - measured:+.2f} s')
    if inside_frames:
        bytes_used = sorted({int(row[1]) for row in inside_frames})
        speeds = [row[2] for row in inside_frames]
        print(f'in the section   : {len(inside_frames)} frames, '
              f'bytes {bytes_used[0]}..{bytes_used[-1]}, '
              f'{sum(speeds) / len(speeds):.3f} m/s mean, '
              f'{min(speeds):.3f} min, {max(speeds):.3f} max')
        held = sum(1 for row in inside_frames if int(row[1]) <= SPEED_STOP)
        if held:
            print(f'stopped waiting  : {held} frames ({held / HZ:.2f} s)')
    print(f'whole run        : {trace[-1][0]:.2f} s to the stop, '
          f'{finish.travelled:.2f} m')
    print('RESULT: ' + ('stopped in the zone' if all(inside.values())
                        else 'DID NOT STOP IN THE ZONE'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=180.0,
                        help='give up after this long; a guard, not a target')
    parser.add_argument('--margin', type=float, default=0.6,
                        help='seconds aimed at above the 20 s floor')
    parser.add_argument('--section', type=float,
                        help='tell the car the section is this long, to test a wrong one')
    parser.add_argument('--image', help='write the path over a picture of the track')
    args = parser.parse_args()
    drive(seconds=args.seconds, image=args.image, margin=args.margin,
          section=args.section)
