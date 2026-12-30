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
# Rolling radius, metres, measured by src/control/finish.py. It turns the speed
# model below from rad/s at the wheel into m/s over the ground, so every module
# that needs a ground speed goes through speed_mps rather than keeping a copy.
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

# MEASURED ON THE CAR on 2026-12-30, twice, over the 5.00 m of yellow dashes in
# the lower passing lane. That is the only distance the drawing gives, so it is
# the only ruler the track has: sim/track/build.py lays 21 dashes at
# x = i * 0.25 clipped to +-2.5, so outer edge to outer edge is exactly 5.00 m.
# Held W from one end to the other with src/checks/check_wheel.py, which times
# its own drive, and read the time off its Ctrl-C report:
#
#   구동  98 · 19.51초 · 579프레임   ->  0.2563 m/s
#   구동 110 ·  3.73초 · 111프레임   ->  1.3405 m/s
#
# THOSE TWO POINTS ARE NOT ON A LINE THROUGH SPEED_STOP. Twelve more bytes
# multiplied the speed by 5.23 where a line through 90 predicts 2.50, so the
# response is not proportional to byte - 90. Fitting v = k * (byte - b0) to the
# pair instead:
#
#   b0 = (110 - 5.2306 * 98) / (1 - 5.2306) = 95.163
#   k  = 0.2563 / (98 - 95.163) = 0.09035 m/s per byte
#   RAD_PER_SPEED_UNIT = k / WHEEL_RADIUS = 2.2812 rad/s per byte
#
# b0 is a DEADBAND, and it is the good news here: the fit says nothing below
# byte 95.2 moves the car, and that is exactly what the car did on 2026-12-29,
# when byte 94 held for 20 s left it where it started while 98 rolled away. The
# deadband was never measured; two timed runs predicted it.
#
# TWO POINTS CANNOT TELL A LINE FROM A CURVE. An affine fit is the simplest
# thing that explains both readings and the stalled 94, but a motor controller
# need not be affine, and these constants are only pinned where the readings
# are. One more timed run at byte 105 would test it: this fit says 10.4 s, a
# curve bending either way says otherwise. Until then, trust the model near 98
# to 110 and treat 119 as an extrapolation.
#
# Both readings are a little conservative. Each includes the hand on Ctrl-C and
# the car's own pull away from rest, which lengthen the time, and the shorter
# run carries that error more: 0.3 s of reaction is 1.5 percent of 19.51 s but
# 8 percent of 3.73 s. So the slope is more likely too low than too high.
#
# What this replaced: RAD_PER_SPEED_UNIT was 1.0, which was never measured. It
# came from sim/manual.py anchoring byte 98 at 8.0 rad/s, zeroed at SPEED_STOP.
# Then on 2026-12-30 it was briefly 0.809, fitted to the byte 98 run alone and
# still zeroed at SPEED_STOP, which the byte 110 run then contradicted. The
# zero point moving off SPEED_STOP is the whole correction:
#
#   바이트    90에서 비례   데드밴드 1차식
#       96        0.192          0.0753
#       98        0.256          0.2563
#      100        0.320          0.4370
#      105        0.481          0.8887
#      110        0.641          1.3403
#      119        0.929          2.1534
#
# sim/manual.py drives MuJoCo through wheel_rate(), so these constants are not
# only an estimate for the controllers: they are the simulated car's speed.
# That is the point. The simulator was running a car that does not exist.
SPEED_DEADBAND = 95.163
RAD_PER_SPEED_UNIT = 2.2812


def steer_byte(angle):
    """Steering byte for a front wheel angle in radians, positive to the left."""
    byte = STEER_STRAIGHT - int(round(angle / RAD_PER_STEER_UNIT))
    return max(STEER_LEFT, min(STEER_RIGHT, byte))


def steer_angle(byte):
    """Angle a steering byte stands for, so a log can report what was sent."""
    return (STEER_STRAIGHT - byte) * RAD_PER_STEER_UNIT


def wheel_rate(speed):
    """Rear wheel rad/s for a speed byte. Same mapping as sim/manual.py.

    Zeroed at SPEED_DEADBAND, not SPEED_STOP, so every byte the car cannot move
    on reads as a standstill rather than a crawl.
    """
    return (max(0.0, min(float(speed), SPEED_MAX) - SPEED_DEADBAND)
            * RAD_PER_SPEED_UNIT)


def speed_mps(speed):
    """Ground speed a speed byte is believed to give, in m/s.

    The lane finder grows its lookahead with speed and pure pursuit slows on the
    curvature it is driving, so both need a speed. The car has no wheel encoder
    and publishes no odometry, so this estimate stands in for one: at a fixed
    speed byte it is a constant, and it is only as good as RAD_PER_SPEED_UNIT.
    """
    return wheel_rate(speed) * WHEEL_RADIUS


def speed_byte(mps):
    """Whole speed byte nearest to a wanted ground speed, SPEED_STOP for a halt.

    The inverse of speed_mps, and the only one: src/control/speed_zone.py meters
    the 40/80 section through it. Anything at or below zero is a stop, so the
    deadband is never commanded as if it were a slow crawl; above SPEED_MAX it
    saturates, because asking for more than the car has is still flat out.
    """
    if mps <= 0.0:
        return SPEED_STOP
    byte = SPEED_DEADBAND + mps / (RAD_PER_SPEED_UNIT * WHEEL_RADIUS)
    return int(max(SPEED_STOP, min(SPEED_MAX, round(byte))))


def speed_fraction(speed, fraction):
    """A byte `fraction` of the way from a standstill up to `speed`.

    Settings like "crawl at a quarter speed while the lane is lost" used to be
    written as SPEED_STOP + (speed - SPEED_STOP) * fraction. That counted from
    byte 90, which is not where a standstill is: the car does not move until
    SPEED_DEADBAND, so a quarter of the way up from 90 landed at byte 92, below
    the deadband, and asked for a crawl that is really a dead stop.

    Counting from the deadband instead restores what those fractions meant. At
    byte 100, a quarter used to be 92.5, which the old untested constant made
    0.080 m/s; from the deadband it is 96.4, which the measured model makes
    0.076 m/s. The intent survived the calibration; the arithmetic did not.
    """
    floor = SPEED_DEADBAND
    return floor + (max(float(speed), floor) - floor) * fraction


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
