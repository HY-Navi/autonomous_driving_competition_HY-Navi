"""Drive the cone corridor on the second lap, on the lidar alone.

The mission, OT page 49: part way through the second lap a red cone stands in
the lane and the way on is a corridor of green cones through the infield, in at
one mouth and out at the other. The camera cannot help inside it — there is no
paint in the infield — and the lidar cannot see colour, so the two sensors swap
roles here: the lidar drives and the camera only says when the lane is back.

The shape of the problem
------------------------
Both mouths are square on to the lane (sim/fixtures/build.py builds them that
way so that each mouth's pair of cones lands on the paint together), the
corridor is 0.42 m of clear width for a 0.19 m car, and the steering joint
stops at 0.45 rad, which is a 0.56 m turning circle. So the corridor itself is
easy — it never bends tighter than 1.02 m — and the two ends are both at the
limit of what the car can do:

    in    a quarter circle from the lane into the mouth. It has to start when
          the mouth is exactly one turning circle ahead, and the wheel has to
          stay on the stop until the car is pointing down the corridor.
    out   the same turn the other way, except that the mat ends 0.40 m past
          the mouth and the turn needs 0.56, so it has to be started from
          inside the corridor, before the last gate.

Pure pursuit drives the part in between and nothing else: tried on the two
ends it eases the wheel off as it closes on the gate it is aiming at, because
the arc through a point says nothing about the heading on arrival. Measured,
that left the car 24 mm inside the far wall's foot on the way in and 81 mm off
the mat on the way out. Both ends are therefore held turns on the stop, in the
same shape as pursuit.corner_hold: start on a measurement, hold, and end on a
measurement.

So the four states are

    approach  something is parked in the lane ahead and a way through is in
              sight beside it. The camera still steers; this only slows the
              car and asks the follower to move to the far side of the lane,
              which turns a 7 mm clearance at the near cone into 60 mm.
    enter     wheel on the stop, until the corridor runs straight ahead.
    inside    pure pursuit along the gate midpoints.
    leaving   wheel on the stop the other way, until the camera has the lane.

Then it stands down and says so, and the lane follower has the car back.

What it is told about the course
--------------------------------
Only `exit_turn`: which way the corridor rejoins the lane. Everything else is
read from the scan each frame — not where the corridor is, not how many cones
it has, not which way it bends; the way in is turned towards whichever side
the mouth is seen on. The turn out cannot be read the same way, because the
cones end before the lane begins, and it cannot be inferred from the way the
corridor bent either: this one goes in turning left, bends right through the
infield and comes out turning left again. A course walk settles it in a
second, and a wrong value is obvious the first time it runs.
"""
import math

from .pursuit import PurePursuit, SPEED_STOP
from ..perception.corridor import CorridorFinder, aim_at
from ..perception.obstacle import ObstacleFinder


# Speed byte through the corridor. 98 is 0.256 m/s, so the 2.4 m of corridor
# takes about 9 s. The corridor is 0.42 m of clear width for a 0.19 m car and
# the whole manoeuvre is two turns on the steering stop, so this is not the
# place to chase the clock; the straights either side are.
CONE_SPEED = 98

# How fast lap 2 cruises, in m/s. Written as a speed and not as a byte on
# purpose: the corridor cares about how fast the car arrives at the mouth, and
# a byte only means a speed until the car is measured again.
#
# The mouth is what sets this, not the straights. Driving the whole of lap 2
# with one speed held throughout, corners included:
#
#   0.527 m/s and below   (byte 101)      jams in the mouth, 1.6 m in 70 s
#   0.618 ~ 0.979 m/s     (byte 102-106)  finishes, 47.2 s down to 40.5 s
#   1.069 m/s and above   (byte 107+)     jams in the mouth again
#
# Too slow and the car cannot carry itself round the entry turn; too fast and
# it arrives at an angle the turn cannot recover. This sits in the middle of
# that band, two bytes clear at each end.
#
# What this replaced: corner_speed = SPEED_MAX, which made the car ACCELERATE
# into corners, because PurePursuit interpolates base -> corner on curvature
# and SPEED_MAX is above any sensible base. It was never a design, only a
# setting that happened to deliver the right speed at the mouth while an
# untested constant made byte 119 mean 0.929 m/s. Measuring the car on
# 2026-12-30 made that byte 2.153 m/s and the mission stopped finishing.
#
# Holding one speed is simpler, and it is better on both counts that matter:
# 43.10 s against 43.73 s, and 163 mm of cone clearance against 83 mm. Lap 1
# already works this way; now the two laps follow the same rule.
CORRIDOR_CRUISE_MPS = 0.80

# The steering joint stops at 0.45 rad (sim/vehicle/orda_car.urdf), which is a
# 0.56 m turning circle at this wheelbase. The lane follower never asks for
# more than 0.35 and does not need to; both ends of this mission need all of
# the joint.
MAX_STEER = 0.45
TURN_CIRCLE = 0.56

# Metres to the right of the lane centre to sit while approaching the mouth,
# and the metres the follower is told to aim at while it gets there.
#
# How square the car crosses the mouth is decided before the turn even
# starts. The turn is a 0.60 m circle, so from the lane centre the car meets
# the mouth about 44 degrees off square and its 0.50 x 0.21 body needs 0.48 m
# of the mouth's 0.72 m clear width. Every centimetre further out is a
# squarer crossing and more of that width to spare.
#
# Measured on the near mouth cone, which is the one the car brushes: 0.08 of
# shift touches it, 0.13 clears it by 23 mm, 0.20 by 37 mm, 0.26 by 59 mm.
# 0.20 is as far out as the car can sit with all four wheels still inside
# the outer line, and it is enough.
APPROACH_SHIFT = 0.20


class Drive:
    """What the controller wants this frame.

    steer: front wheel angle in radians, or None to leave the car to the lane
        follower.
    speed: the speed byte. A command while `steer` is set, and a cap on the
        follower's own choice while it is not, which is how the car arrives at
        the mouth slow enough to turn into it.
    shift: metres right of the lane centre the follower should aim for, which
        is only ever non zero while the lane follower is still driving.
    aim: metres to shorten the follower's aim point to, or None for its own.
        Pure pursuit crosses to a new offset over about its own lookahead, and
        the approach to the mouth is too short to spend that.
    """

    __slots__ = ('steer', 'speed', 'shift', 'aim', 'state')

    def __init__(self, steer, speed, shift, state, aim=None):
        self.steer, self.speed = steer, speed
        self.shift, self.state, self.aim = shift, state, aim

    @property
    def driving(self):
        return self.steer is not None

    def __repr__(self):
        return (f'Drive({self.state}, steer '
                + ('--' if self.steer is None else f'{self.steer:+.3f}')
                + f', shift {self.shift:+.2f})')


class ConeRun:
    """Take the car through the corridor and hand it back on the lane.

    wheelbase: metres, for the pure pursuit geometry.
    speed: the speed byte to use from the first turn to the last.
    approach_speed: speed byte to cap the lane follower at once the mission is
        armed, so the car is already slow when the turn starts.
    lookahead: metres ahead of the rear axle to aim at along the way, inside
        the corridor. Short, because the corridor bends in 1.02 m.
    arm_within: a blocking obstacle closer than this arms the mission, so long
        as a way through is in sight as well.
    gates: how many gate midpoints have to chain up before a way is believed.
        Two cones of one wall never make a gate, but a stray pair of returns
        can, and one gate on its own is also what a mouth looks like from
        close up, which is why arming wants more than one.
    turn_in: metres from the rear axle to the middle of the mouth when the
        turn in starts. A quarter circle moves the car forward by its radius
        and sideways by the same, so the only condition for arriving on the
        corridor's axis pointing down it is that the mouth is one radius
        ahead; how far off to the side it is decides where along the corridor
        the car lands, not whether the turn fits. 0.60 is the 0.56 m circle
        plus the 0.04 m the car travels while the servo reaches the stop.
    aside: metres. A way whose first gate is further to one side than this is
        not the mission: see _ahead.
    lidar_entry: at the turn in point, steer at the gates instead of swinging
        in blind. On means the whole mission runs off the scan: the camera
        holds the lane up to the turn in point and picks it up again after
        the corridor, and nothing in between comes from it.

        Both ways in are kept because which one works depends on how wide
        the corridor is. At 0.60 m wall to wall, which is what the course
        was first modelled at, steering at the gates clips the near cone of
        the mouth: the mouth is square on to the lane, so the car has to
        turn a right angle in little more than its own length, and pure
        pursuit will not pull that hard. The blind turn exists for that
        case. At the 0.80 m the photograph actually shows, steering at the
        gates goes in with more room than the blind turn and corrects
        itself frame by frame, so it is the default.
    beside: metres. The turn in ends when there is a cone this far either
        side of the car and no further forward or back than this, which is
        what being in the corridor looks like from inside it. Ending the turn
        on the shape of the way instead was tried and is not usable: on the
        approach the way is a line of gates running across the car's nose,
        and which end of it the chain starts from changes with the cones the
        scan happens to return, so the bearing along it says nothing about
        the car.
    exit_hug, exit_prepare: metres to move the aim point to the outside of
        the coming turn, and the distance from the last gate over which to do
        it. The same idea as the approach into the first mouth, and needed
        for the same reason. Down the middle of the corridor there is no turn
        out that works at all: clearing the near cone of the mouth wants the
        turn started no later than 0.24 m before it, staying on the mat wants
        it no earlier than 0.30 m before it, and the two do not overlap. From
        the outer side of the corridor the window opens up, and the car
        passes the cone by 124 mm and the mat's edge by 36 mm.
    exit_at: metres from the last gate at which the turn out starts, with the
        car still inside the corridor. The mat ends 0.40 m past the mouth and
        the car turns in 0.60, so a turn that waits for the corridor to run
        out finishes off the mat: measured, 81 mm off it.
    exit_turn: 'left' or 'right', which way the corridor rejoins the lane.
    exit_sweep: radians the car must turn through before the camera is allowed
        to end the turn out. Without it one valid frame of the lane across the
        car's nose ends the turn before it has started.
    recover: frames of valid lane in a row that end the turn out.
    """

    def __init__(self, wheelbase, *, speed=CONE_SPEED, approach_speed=100,
                 lookahead=0.42, arm_within=2.0, gates=2, shift=APPROACH_SHIFT,
                 approach_aim=0.45, turn_in=0.72, aside=0.60, beside=0.45,
                 lidar_entry=True,
                 enter_sweep=math.radians(60), exit_at=0.26,
                 exit_hug=0.16, exit_prepare=1.00, lost_frames=4,
                 exit_turn='left', exit_sweep=math.radians(85), recover=3,
                 max_steer=MAX_STEER, finder=None, blocker=None):
        if exit_turn not in ('left', 'right'):
            raise ValueError("exit_turn is 'left' or 'right'")
        self.speed, self.approach_speed = speed, approach_speed
        self.lookahead, self.arm_within, self.gates = lookahead, arm_within, gates
        self.shift, self.turn_in, self.beside = shift, turn_in, beside
        self.approach_aim, self.enter_sweep = approach_aim, enter_sweep
        self.aside = aside
        self.lidar_entry = lidar_entry
        # exit_at: how close the last gate gets before the car turns out of
        # the corridor. 0.38 until 2026-12-30, when the west exit pair came
        # off to match the real course and the wall ended 0.16 m sooner. The
        # car then began its blind full-lock swing while the final cone was
        # still beside it and clipped it every run. Swept on sim/lap2.py:
        # 0.90 down to 0.50 jams inside the corridor, 0.38 touches, 0.34 and
        # below are clean down to 0.14. 0.26 is the middle of that band
        # rather than its edge, and costs 1.3 s.
        self.exit_at, self.recover = exit_at, recover
        self.exit_hug, self.exit_prepare = exit_hug, exit_prepare
        self.lost_frames = lost_frames
        self.exit_sign = 1.0 if exit_turn == 'left' else -1.0
        self.exit_sweep, self.max_steer = exit_sweep, max_steer
        self.finder = finder or CorridorFinder()
        self.blocker = blocker or ObstacleFinder(reach=arm_within)
        # corner_hold is the lane follower's trick for driving blind round a
        # painted corner and has no place here; everything else it does — the
        # geometry, the jump guard, and the 3.5 rad/s rate limit that keeps
        # inside the serial bridge's 15 units a write — is wanted unchanged.
        self.pursuit = PurePursuit(wheelbase, max_steer=max_steer, corner_hold=False,
                                   base_speed=speed, corner_speed=speed,
                                   lost_speed=speed)
        self.state = 'off'
        self.way = []
        self.cones = []
        self.lost = 0            # scans in a row with no way through
        self.steer = 0.0         # what was last asked of the wheel
        self.enter_sign = 1.0    # which way the mouth was, when the turn began
        self.swept = 0.0         # radians swept since the turn in began
        self.turned = 0.0        # radians swept since the turn out began
        self.exit_frames = 0     # frames in a row that said the way ends here
        self.seen_lane = 0       # frames of valid lane in a row, while leaving
        self.widest = 0          # most gates chained at once, for the report

    @property
    def done(self):
        return self.state == 'done'

    @property
    def busy(self):
        """True once the mission has the car, so the sequencer holds off."""
        return self.state in ('enter', 'inside', 'leaving')

    def update(self, ranges, lane, dt, velocity, yaw_rate=0.0):
        """One frame. `lane` is the LaneFinder result, `ranges` the scan."""
        if self.state == 'done':
            return Drive(None, None, 0.0, 'done')
        self.cones, self.way = self.finder.look(ranges)
        self.lost = 0 if self.way else self.lost + 1
        self.widest = max(self.widest, len(self.way))
        if self.state == 'leaving':
            want = self._leave(lane, dt, yaw_rate)
        elif self.state == 'enter':
            want = self._enter(dt, yaw_rate)
        elif self.state == 'inside':
            want = self._follow(dt, velocity, yaw_rate)
        else:
            want = self._watch(ranges, dt, yaw_rate)
        if want.steer is not None:
            self.steer = want.steer
        return want

    def _watch(self, ranges, dt, yaw_rate):
        """Off or approaching: the camera drives, this one watches the scan.

        Both things have to be true to arm. A way through on its own is the
        cones seen from the lane on the way past, which happens on the first
        lap as well, because the red cone goes out mid lap. Something in the
        lane on its own is an obstacle vehicle. Together they are this mission
        and nothing else on the track looks like it.
        """
        blocked = self.blocker.blocking(ranges, reach=self.arm_within)
        if blocked is None or len(self.way) < self.gates or not self._ahead():
            self.state = 'off'
            return Drive(None, None, 0.0, 'off')
        if self.way[0][0] <= self.turn_in:
            self.enter_sign = math.copysign(1.0, self.way[0][1] or 1.0)
            if self.lidar_entry:
                # Steer at the gates from here rather than swinging in blind.
                self.state = 'inside'
                return self._follow(dt, 0.0, yaw_rate)
            self.state, self.swept = 'enter', 0.0
            return self._enter(dt, yaw_rate)
        self.state = 'approach'
        # A cap, not a command: the follower is still steering. The car
        # cruises the straight at 1.148 m/s and the turn is taken at 0.317,
        # so the braking has to start before the wheel does.
        return Drive(None, self.approach_speed, self.shift, 'approach',
                     aim=self.approach_aim)

    def _enter(self, dt, yaw_rate):
        """Wheel on the stop until the car is between the two walls.

        A cone abeam on the left and another abeam on the right means the car
        is in the corridor, whatever heading the lane had and whatever the
        turn actually traced. On its own that is not enough: crossing the
        mouth at 40 degrees puts both of the mouth's own cones abeam while
        the car is still halfway round, and letting pure pursuit have it
        there sent the car into the far wall. So the sweep has to be most of
        a right angle as well, which both mouths are by construction.

        Before that it holds the stop, including through frames where the
        scan loses the way, because the gates come back as soon as the car
        points anywhere near in.
        """
        self.swept += abs(yaw_rate) * dt
        if self.swept >= self.enter_sweep and self._between_the_walls():
            self.state = 'inside'
            return self._follow(dt, 0.0, yaw_rate)
        return Drive(self._stop_turn(self.enter_sign, dt), self.speed, 0.0, 'enter')

    def _ahead(self):
        """True when the way starts in front of the car rather than beside it.

        Without this the mission arms on the bottom straight. The corridor is
        in the infield, which the lidar sees straight across from the two lane
        section: measured from the lane, the chain reads six gates 2.0 m to
        the left and a few centimetres ahead, and a parked car ahead supplies
        the other half of the arming rule. The forward test alone passes that,
        because the gates really are level with the car. The mouth the car is
        about to drive into is never 2 m to one side.
        """
        return bool(self.way) and abs(self.way[0][1]) <= self.aside

    def _between_the_walls(self):
        """True when a cone sits abeam on each side of the car."""
        beside = [c for c in self.cones if abs(c[0]) <= self.beside]
        return (any(c[1] > 0.12 for c in beside) and
                any(c[1] < -0.12 for c in beside))

    def _follow(self, dt, velocity, yaw_rate):
        """Pure pursuit along the way, until the last gate comes up."""
        if self._at_the_exit() or self.lost >= self.lost_frames:
            return self._start_leaving(dt, yaw_rate)
        if not self.way:
            # One scan without a way is not the end of the corridor: a frame
            # where a cone or two went missing is. Waiting for a few in a row
            # matters at the exit, where a single empty frame used to start
            # the turn out 0.2 m early, which is most of the room there is.
            return Drive(self.steer, self.speed, 0.0, 'inside')
        target = aim_at(self._hugging(self.way), self.lookahead)
        steer, speed = self.pursuit.update(
            dict(valid=True, error=target[1], forward=max(target[0], 0.05),
                 curvature=0.0),
            dt, yaw_rate=yaw_rate, velocity=velocity)
        return Drive(steer, speed, 0.0, 'inside')

    def _hugging(self, way):
        """The way, moved to the outside of the turn out as the end nears.

        Only the last stretch, and only sideways: the gates still say where
        the corridor is, and this asks the car to take the outer side of it.
        """
        if math.hypot(*way[-1]) > self.exit_prepare:
            return way
        return [(f, l - self.exit_sign * self.exit_hug) for f, l in way]

    def _at_the_exit(self):
        """True once the far end of the way is close enough to turn out of it.

        The far end is the last mouth: there is nothing beyond it to find, so
        a way that ends within reach is a corridor about to run out. Two
        frames in a row, because a gate dropping out of the scan for one
        frame would otherwise start the turn early, and the turn is blind.
        """
        close = bool(self.way) and math.hypot(*self.way[-1]) <= self.exit_at
        self.exit_frames = self.exit_frames + 1 if close else 0
        return self.exit_frames >= 2

    def _start_leaving(self, dt, yaw_rate):
        self.state, self.turned, self.seen_lane = 'leaving', 0.0, 0
        return self._leave(dict(valid=False), dt, yaw_rate)

    def _leave(self, lane, dt, yaw_rate):
        """Wheel on the stop until the camera has the lane again.

        The last gate is behind the car by now and there is nothing left to
        steer at, so this is odometry and the camera, in the same shape as
        pursuit.corner_hold: sweep first, hand back only once the lane has
        been there for a few frames. A gate coming back into view does not
        take control back — that would be the mouth seen over the car's
        shoulder, and turning towards it drives into the wall.
        """
        self.turned += abs(yaw_rate) * dt
        self.seen_lane = self.seen_lane + 1 if lane.get('valid') else 0
        if self.turned >= self.exit_sweep and self.seen_lane >= self.recover:
            self.state = 'done'
            self.pursuit.output = 0.0
            return Drive(None, None, 0.0, 'done')
        return Drive(self._stop_turn(self.exit_sign, dt), self.speed, 0.0, 'leaving')

    def _stop_turn(self, sign, dt):
        """Walk the wheel to the steering stop, no faster than the bridge."""
        wanted = sign * self.max_steer
        step = self.pursuit.steering_rate * dt
        output = self.pursuit.output
        output += max(-step, min(step, wanted - output))
        self.pursuit.output = max(-self.max_steer, min(self.max_steer, output))
        return self.pursuit.output

    def report(self):
        return (f'cone run: state {self.state}, {self.widest} gates chained at once, '
                f'turn out swept {math.degrees(self.turned):.0f} deg')


def stopped(drive):
    """True if the controller is asking the car to stand still."""
    return drive.speed is not None and drive.speed <= SPEED_STOP
