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

# One steering byte in radians, MEASURED ON THE CAR on 2026-12-30 with the
# front wheels lifted, using src/checks/check_vehicle.py wheel --steer and a
# folded sheet of A4 as the protractor (fold a corner onto the adjacent edge for
# 45 degrees, halve it twice for 22.5 and 11.25):
#
#     byte  45  ·  45 units from centre  ·  22.50 deg  ·  0.500 deg per unit
#     byte  70  ·  20 units from centre  ·  11.25 deg  ·  0.5625 deg per unit
#     byte  90  ·   0 units              ·   0 deg
#
# Half a degree per unit, and the linkage is linear: the 0.5625 the mid-range
# reading implies is the paper's resolution, not a bend, because 10 and 11.25
# degrees are 1.25 apart and that wedge cannot separate them. The 22.5 reading
# is over twice the angle, so it carries the scale.
#
# So the car's real maximum is 22.5 degrees, at byte 45, and no byte asks for
# more. That is enough: a MuJoCo lap peaks at 17 degrees and the avoidance
# manoeuvres cap at the 20.1 that --max-steer allows, leaving 2.4 degrees in
# hand. It is not much, and if a weak battery or a slick floor eats it the fix
# is the Arduino's 45 floor or the linkage, not this constant.
#
# Both earlier values were too strong, and each wasted a field session:
#
#     0.039 rad (2.23 deg/unit)   the simulator's original guess, 4.5x
#     radians(1) (1 deg/unit)     from seeing full lock by eye, 2x
#
# The second was mine. Full lock looked like 45 degrees and byte 45 is 45 units
# from centre, which was too tidy to doubt; eyes overestimate angles, and paper
# does not. Under it the first lane-following run asked for its full 20.1 deg
# through byte 70, got 10, and traced a 1.53 m radius where the corner needs
# 0.905. It ran wide with the controller already at its limit. Measure before
# driving on a number, even a tidy one.
#
# sim/manual.py reads this constant rather than keeping a copy, so the simulator
# and the car cannot disagree about what a byte means.
RAD_PER_STEER_UNIT = math.radians(0.5)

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
