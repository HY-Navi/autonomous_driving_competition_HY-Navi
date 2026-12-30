"""Drive one lap of the practice track by camera, then stop between the markings.

Run from the repository root, in the `mujoco` environment:

    python -m sim.lap
    python -m sim.lap --image data/lane/lap.png

Perception is src.perception.lane, steering src.control.pursuit, and the stop
src.control.finish. Nothing here talks to the vehicle: this is the simulator.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.control.finish import FinishLine
from src.control.pursuit import PurePursuit
from src.perception.lane import BirdsEye, LaneFinder
from src.control.command import speed_fraction
from .manual import PracticeCar, WHEELBASE, wheel_rate

HZ = 30
# The clear lane between the two markings, from sim/track/build.py. Every wheel
# has to come to rest inside it.
ZONE = (-0.950, -0.3585)


WHEELS = ('front_left_wheel', 'front_right_wheel',
          'rear_left_wheel', 'rear_right_wheel')


def wheel_positions(car):
    """World x and y of each wheel, read from the model rather than assumed."""
    return {name: car.data.body(name).xpos[:2].copy() for name in WHEELS}


def body_extent(car):
    """Conservative x range of the car, its geoms' bounding spheres included.

    Only geoms rooted at base_link count. Taking every non world geom instead
    swept in the track meshes and reported the car as 10 m long.

    The bound is a sphere per geom, so this reads wider than the car really is;
    the four wheels above are the measurement to go by.
    """
    root = car.model.body('base_link').rootid
    low, high = 9.9, -9.9
    for i in range(car.model.ngeom):
        if car.model.body(car.model.geom_bodyid[i]).rootid != root:
            continue
        x, radius = car.data.geom_xpos[i][0], car.model.geom_rbound[i]
        low, high = min(low, x - radius), max(high, x + radius)
    return low, high


def drive(*, seconds=120.0, image=None, quiet=False, base_speed=None):
    """One lap and a stop. Returns the finish state and the wheel positions."""
    car = PracticeCar()
    finder = LaneFinder(BirdsEye(car.camera_model()))
    # The corner and lost shares are fractions of the way from a standstill up
    # to the chosen byte, and a standstill is SPEED_DEADBAND rather than
    # SPEED_STOP: see command.speed_fraction.
    driver = (PurePursuit(WHEELBASE) if base_speed is None else
              PurePursuit(WHEELBASE, base_speed=base_speed,
                          corner_speed=speed_fraction(base_speed, 0.5625),
                          lost_speed=speed_fraction(base_speed, 0.25)))
    finish = FinishLine()
    path, states, braking = [], [], []
    for _ in range(int(seconds * HZ)):
        velocity, yaw_rate = car.twist()
        finder.follow_speed(velocity)
        lane = finder.find(cv2.cvtColor(car.camera_rgb(), cv2.COLOR_RGB2BGR))
        steer, speed = driver.update(lane, 1 / HZ, yaw_rate=yaw_rate, velocity=velocity)
        allowed, state = finish.update(
            finder.crossings(lane['grid'], lane['fits']), 1 / HZ, velocity)
        if allowed is not None:
            speed = min(speed, allowed)
        car.drive(steer, wheel_rate(speed))
        path.append(car.pose()[:2])
        states.append(state)
        braking.append(finish.braking)
        if state == 'stopped':
            break
    else:
        print(f'gave up after {seconds:.0f} s without finishing')
    wheels = wheel_positions(car)
    inside = {name: ZONE[0] < p[0] < ZONE[1] for name, p in wheels.items()}
    extent = body_extent(car)
    if not quiet:
        print(finish.report())
        print(f'frames            : {len(path)}  ({len(path)/HZ:.1f} s)')
        print(f'checkerboard seen : {states.index("approach")/HZ:.1f} s'
              if 'approach' in states else 'checkerboard      : never seen')
        if True in braking:
            print(f'brakes on         : {braking.index(True)/HZ:.1f} s'
                  f'   (stopped {(len(path)-braking.index(True))/HZ:.2f} s later)')
        print(f'base_link stopped : x {car.pose()[0]:+.3f}  y {car.pose()[1]:+.3f}')
        print(f'stop zone         : x {ZONE[0]:+.3f} .. {ZONE[1]:+.3f}')
        for name in sorted(wheels):
            x, y = wheels[name]
            print(f'  {name:20s} x {x:+.3f}   '
                  f'{"inside" if inside[name] else "OUTSIDE THE ZONE"}'
                  f'   clear by {min(x - ZONE[0], ZONE[1] - x)*1000:5.0f} mm')
        print(f'car bound (wide)  : x {extent[0]:+.3f} .. {extent[1]:+.3f}')
        print('RESULT: ' + ('stopped between the white line and the checkerboard'
                           if all(inside.values()) and finish.state == 'stopped'
                           else 'DID NOT STOP IN THE ZONE'))
    if image:
        draw(car, np.array(path), image)
    car.close()
    return finish, wheels, inside


def draw(car, path, where):
    picture = cv2.cvtColor(car.track_rgb(), cv2.COLOR_RGB2BGR)
    height, width = picture.shape[:2]

    def to_px(x, y):
        return int(round(width / 2 + x * 200)), int(round(height / 2 - y * 200))

    for x, y in path:
        cv2.circle(picture, to_px(x, y), 2, (90, 230, 90), -1)
    cv2.circle(picture, to_px(*path[0]), 7, (0, 200, 255), 2)
    for edge in ZONE:
        cv2.line(picture, to_px(edge, 1.88), to_px(edge, 2.24), (0, 200, 255), 1)
    cv2.circle(picture, to_px(*path[-1]), 9, (60, 60, 255), 2)
    Path(where).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(where), picture)
    print('wrote', where)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=120.0,
                        help='give up after this long; a guard, not a target')
    parser.add_argument('--image', help='write the path over a picture of the track')
    parser.add_argument('--speed', type=float, help='speed byte on the straights, 90 stop to 119 full')
    args = parser.parse_args()
    drive(seconds=args.seconds, image=args.image, base_speed=args.speed)
