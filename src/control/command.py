"""Convert controller output in physical units to the two bytes the Arduino takes.

src.control.pursuit returns a steering angle in radians and a speed byte. The
car takes steering 45 (left) to 90 (straight) to 135 (right) and speed 90 (stop)
to 119 (full), at 30 Hz, and the serial bridge changes steering by at most 15
per write. Nothing in this repository converted between the two until now, so
every unmeasured constant on that path lives here and nowhere else.

Sign convention, from sim/manual.py and src/control/wasd.py: a byte below 90
steers left, and a positive angle in radians is also left.
"""
import math

from .pursuit import SPEED_MAX, SPEED_STOP

STEER_LEFT, STEER_STRAIGHT, STEER_RIGHT = 45, 90, 135
MAX_STEP = 15            # the serial bridge's limit on one write
# Rolling radius, metres. src/control/finish.py measured this and
# src/control/speed_zone.py quotes the 0.0396 m/s per byte unit that follows
# from it; this is the one copy, and tests/test_lap_drive.py checks they agree.
WHEEL_RADIUS = 0.0396

# NOT MEASURED ON THE CAR. One steering byte in radians. This is the value the
# simulator was tuned against, and it is a guess: it puts full lock at byte 81
# and leaves 45..80 unreachable, so the simulator only ever uses a fifth of the
# range the car accepts. A lap in MuJoCo moves the byte between 82 and 91.
#
# The competing candidate is math.radians(1), one degree per byte. Full lock on
# the car looked like roughly 45 degrees by eye, and byte 45 is 45 units from
# centre, which would make the Arduino write the byte straight to a servo in
# degrees. That is 2.2 times this value, and if it is right then every command
# leaving here is 2.2 times too weak: the 0.307 rad that traces this track's
# 0.905 m corner goes out as byte 82, which would be 8 degrees of real steering
# instead of 17.6, and the car runs wide out of the first corner.
#
# Neither number has been measured, so the simulator's stands until one is.
# Measure the angle at byte 90, 70 and 50 before any lap at speed: linear and
# one degree per byte gives 0, 20 and 40 degrees. sim/manual.py reads this
# constant rather than keeping a copy, so changing it here changes both.
RAD_PER_STEER_UNIT = 0.039

# NOT MEASURED ON THE CAR. sim/manual.py anchors byte 98 at 8.0 rad/s at the
# rear wheels, which is the only calibration point anywhere in the repository,
# and assumes the response stays linear above it. At WHEEL_RADIUS that gives
# 0.0396 m/s per byte unit, which is what src/control/speed_zone.py plans the
# 20 second section around, so byte 98 is 0.3168 m/s and byte 119 is 1.148 m/s.
# The 5.00 m of yellow dashes takes 15.8 s at byte 98 if this is right.
RAD_PER_SPEED_UNIT = 1.0


def steer_byte(angle):
    """Steering byte for a front wheel angle in radians, positive to the left."""
    byte = STEER_STRAIGHT - int(round(angle / RAD_PER_STEER_UNIT))
    return max(STEER_LEFT, min(STEER_RIGHT, byte))


def steer_angle(byte):
    """Angle a steering byte stands for, so a log can report what was sent."""
    return (STEER_STRAIGHT - byte) * RAD_PER_STEER_UNIT


def wheel_rate(speed):
    """Rear wheel rad/s for a speed byte. Same mapping as sim/manual.py."""
    return max(0.0, min(float(speed), SPEED_MAX) - SPEED_STOP) * RAD_PER_SPEED_UNIT


def speed_mps(speed):
    """Ground speed a speed byte is believed to give, in m/s.

    The lane finder grows its lookahead with speed and pure pursuit slows on the
    curvature it is driving, so both need a speed. The car has no wheel encoder
    and publishes no odometry, so this estimate stands in for one: at a fixed
    speed byte it is a constant, and it is only as good as RAD_PER_SPEED_UNIT.
    """
    return wheel_rate(speed) * WHEEL_RADIUS


def yaw_rate(angle, velocity, wheelbase):
    """Bicycle model yaw rate in rad/s, left positive, for a steering angle.

    pursuit.curvature_ramp and pursuit.corner_hold both want odometry. The IMU
    is not wired into this path, so this returns what the commanded angle should
    produce rather than what the car is doing. It cannot detect understeer, a
    stalled wheel or a kerb, which is why corner_hold stays off by default.
    """
    return velocity * math.tan(angle) / wheelbase


class CommandLimiter:
    """Hold the last steering byte so no single write moves it more than MAX_STEP.

    pursuit already rate limits in radians (3.5 rad/s, about 3 bytes per frame
    at 30 Hz), so this is a guard rather than the usual path. It matters on the
    first command after a corner hold and on the way back to neutral.
    """

    def __init__(self, steer=STEER_STRAIGHT):
        self.steer = int(steer)

    def step(self, angle, speed):
        """One command as (steering byte, speed byte), both clipped and limited."""
        target = steer_byte(angle)
        self.steer += max(-MAX_STEP, min(MAX_STEP, target - self.steer))
        speed = int(max(SPEED_STOP, min(SPEED_MAX, round(speed))))
        return self.steer, speed

    def neutral_steps(self):
        """Commands that stop and return steering to centre within the write limit.

        Always yields at least one command, so a caller can send this on any
        exit path without checking whether the wheels are already straight.
        """
        yield self.step(0.0, SPEED_STOP)
        while self.steer != STEER_STRAIGHT:
            yield self.step(0.0, SPEED_STOP)
