"""Change lane around the obstacle vehicles on the bottom straight.

The mission, OT pages 49 and 57: after the cone section the car comes down to
the bottom straight, which is two lanes wide, and two parked cars stand in the
way. Which lane each one blocks, and where along the straight, is drawn at
random on the morning of the event. So nothing here may know a position: the
car is told only what the lidar sees and what the camera says about the lane.

Why this is a lateral offset and not a second lane follower
-----------------------------------------------------------
LaneFinder deliberately cannot see the passing bay. keep_inside_yellow() erases
every pixel beyond the yellow divider and name_by_yellow() forces the divider to
be the right hand line, because without that the car drove the whole straight
inside the bay and then lost the lane when the bay ended.

That turns out to be exactly what a lane change wants. Measured by sweeping the
car across the section with the lane finder running:

    y        -1.60   -1.72   -1.85   -1.95   -2.085   -2.20   -2.30
    error    -0.121  -0.020  +0.130  +0.230  +0.365   +0.482  +0.578

error stays valid and linear right across both lanes, because the finder always
measures against the loop lane whatever the car is doing. So the car always
knows where it is on one continuous lateral axis, with no lock to lose and no
lane to re-acquire halfway. This controller just moves the point the follower
aims at along that axis.

    position = lane['error']    metres the car sits to the RIGHT of the loop
                                lane centre, + because a + error means the
                                centre is off to the left
    loop lane = 0.0             passing bay = +LANE

The bay is to the right by construction: it is outside the loop, and on the
bottom straight outside is the right hand side.

An obstacle the lidar puts at `offset` metres to the car's left therefore sits
at `position - offset` on the same axis. That is how a lidar bearing and a
camera error together say which lane a parked car is in, with no coordinates
anywhere. Checked against the simulator: from the loop lane the car in the bay
reads -0.365 offset and lands on +0.365; from the bay the car in the loop lane
reads +0.365 and lands on 0.000.

Where it is allowed to run
--------------------------
Only while the camera has the yellow divider in view. The divider is painted on
the bottom straight and nowhere else, so that is a perceptual gate, not a count
of corners or a distance travelled, which the roadmap forbids because the
practice hall and the final hall are laid out differently. It also keeps the
controller off the cone section, where the lidar is full of cones that want a
different manoeuvre entirely.

Timing, from the measurements in sim/fixtures/README.md
-------------------------------------------------------
Lane perception dies 0.58 m behind a parked car: its ivory bodywork fills the
view. So the change has to be finished before then. At 1.148 m/s a change takes
LANE / slope = 0.46 m of travel, but the car does not arrive when the command
does: pure pursuit lags a sideways step by about its own lookahead, measured
at 0.27 m behind the command and roughly 1.4 m of travel to close. So the
whole change needs about 2 m. decide_within is 3.0 m.

The same bodywork reads as paint across the lane, at a fill the finish line
controller would call a checkerboard. Nothing here looks at crossings(), but
the mission sequencer must keep FinishLine and SpeedZone disarmed until this
controller reports that it is done.
"""
import math

from .pursuit import SPEED_STOP
from ..perception.obstacle import ObstacleFinder


# Centre to centre of the two lanes: sim/track/build.py paints both 0.365 m
# wide, PITCH, and the yellow divider sits between them.
LANE = 0.365

# Half the path the car needs, measured centreline to centreline. Both cars are
# 19 cm wide, so 0.19 m touches; the rest is for the lidar's lateral error,
# which came out inside 3 cm in the simulator.
CORRIDOR = 0.22

# A lane is only worth moving into if it is clearer than that.
CLEAR_CORRIDOR = 0.30


class LaneChange:
    """Hold a lane, and move to the other one when this one is blocked.

    lane: distance between the two lane centres, metres.
    decide_within: how close a blocking car has to be before the car commits.
    clear_within: how far ahead the other lane has to be clear to move into it.
    confirm: frames in a row that have to agree before committing. One beam is
        a real detection at this scan height, so a single frame is not enough.
    slope: metres across per metre along while changing. The default puts a
        whole lane change in 0.46 m of travel. Measured in the simulator,
        a gentler 0.83 m ramp cost 80 mm of clearance, because the
        follower's own lag is what sets the real shape of the path and
        a slow command only adds to it.
    settle: metres the car must run after finishing a change before it may
        start another, so a car going by abeam cannot start a second one.
    commit: metres the bay must read clear for before the car moves into
        it. The mirror of `rejoin`, and needed for the same reason in the
        other direction: a car parked in the bay drops out of the scan
        once it is too close, which is exactly when turning in would hit
        it. Floor is the car's own length.
    rejoin: metres the loop lane must read clear for before the car moves
        back into it. A car being overtaken leaves the forward window while
        it is still alongside, so without this the car would start coming
        home across its nose. One car length and a bit.
    stop_within: if the lane ahead is blocked this close and the other lane
        is not free to move into, give up and brake. Further out than this
        the car waits instead: the other lane is usually only busy because
        the car just overtaken is still counted as ahead, and it clears
        itself within a few frames.
    jump: a one frame step in the lane error bigger than this is the finder
        changing lanes under the car, not the car moving. See rereference().
    lookahead: metres to shorten the follower's aim point to while a change
        is running, or None to leave it alone. Pure pursuit lags a sideways
        step by roughly its own lookahead, and the straight is too short to
        spend that twice.
    """

    def __init__(self, *, lane=LANE, corridor=CORRIDOR, clear_corridor=CLEAR_CORRIDOR,
                 decide_within=3.0, clear_within=3.4, confirm=3, slope=0.80,
                 settle=0.40, rejoin=0.90, stop_within=1.0, lookahead=None,
                 jump=0.15, commit=0.60, finder=None):
        self.lane, self.corridor, self.clear_corridor = lane, corridor, clear_corridor
        self.decide_within, self.clear_within = decide_within, clear_within
        self.confirm, self.slope, self.settle = confirm, slope, settle
        self.rejoin, self.stop_within = rejoin, stop_within
        # How far the bay must have read clear before the car will move
        # into it. The floor is the car's own length, 0.54 m from
        # sim/vehicle/README.md: a parked car that drops out of the scan
        # nose to tail is still beside us until we have driven our own
        # length past it, and only then has it really gone. 0.60 m is
        # that with a little over, and it costs nothing where the bay was
        # empty all along, which is every draw but `swapped`.
        self.commit = commit
        self.lookahead, self.jump = lookahead, jump
        self.finder = finder or ObstacleFinder(reach=max(clear_within, decide_within))
        self.home = 0.0             # the loop lane, on whatever axis the
                                    # finder is currently measuring
        self.last_error = None      # to catch the axis moving under us
        self.last_divider = False
        self.jumps = 0
        self.shift = 0.0            # lateral target the follower is aiming at
        self.target = 0.0           # lateral target being ramped towards
        self.state = 'off'
        self.agreed = 0             # frames in a row that wanted the same slot
        self.wanted = 0.0           # the slot they wanted
        self.since = float('inf')   # metres since the last change finished
        self.clear_since = 0.0      # metres the loop lane has read clear for
        # The bay starts clear, not unknown: nothing has been seen in it
        # yet, so the gate below must not hold the car out of an empty
        # bay for its first `commit` metres. Same idiom as `since`.
        self.bay_clear_since = float('inf')
        self.changes = 0
        self.seen = []              # obstacles this frame, on the lane axis

    @property
    def slots(self):
        """The two places the car may sit, loop lane first."""
        return self.home, self.home + self.lane

    def rereference(self, error, divider):
        """Follow the lane finder when it changes which lane it is measuring.

        The divider is what keeps the finder measuring against the loop lane.
        The moment it drops out of view, with the car sitting in the bay, the
        finder has the bay's own two lines and locks onto those instead, and
        error steps by a whole lane in one frame: measured at the end of the
        bay it went +0.375 to 0.000 between two frames. Nothing told the
        controller, and a car that keeps steering to the old axis holds the bay
        all the way to where it runs out, and then drives off the mat. That is
        how this was found.

        The car cannot have moved a lane sideways in one frame at 4 cm a frame,
        so a step that big is the axis moving, not the car. Move everything the
        controller holds by the same amount and the meaning is kept: the slots,
        the target and the offset already commanded all stay on the car's own
        ground, and home goes on naming the loop lane even once the finder has
        stopped measuring from it.

        Only on the frame the divider comes or goes, though. The error jumps
        for other reasons too: losing one of the two lines and refitting the
        lane from the other moved it 0.35 m in one frame in a run where the
        divider never flickered at all, and treating that as an axis change
        turned the car back into the car it was overtaking. The divider is what
        decides which lane the finder measures, so a change of axis is a change
        of divider, and nothing else counts.
        """
        seen, self.last_divider = self.last_divider, divider
        if self.last_error is None:
            self.last_error = error
            return 0.0
        jump = error - self.last_error
        self.last_error = error
        if abs(jump) < self.jump or divider == seen:
            return 0.0
        self.home += jump
        self.target += jump
        self.shift += jump
        self.jumps += 1
        return jump

    def other(self, slot):
        low, high = self.slots
        return high if abs(slot - low) < abs(slot - high) else low

    def place(self, position, ranges, heading=0.0):
        """Put every obstacle ahead on the lane axis.

        Returns [(lane position, distance ahead)], nearest first.

        A lidar offset is measured across the CAR, and the slots are places
        across the LANE. The two are the same thing only while the car is
        pointing down the lane, and coming out of the bottom left corner it is
        not: measured on the `swapped` draw, the car ran 19 to 35 degrees across
        the lane for the whole entry. At 29 degrees a car parked in the bay,
        1.58 m ahead and 0.40 m to the car's left, came out at -0.20 on the lane
        axis, inside `corridor` 0.22 of the loop lane, so the controller read the
        one slot it could escape to as the one that was blocked and moved into
        the car it was trying to avoid. Turning the offset through `heading`
        first puts it at +0.365, which is the bay to the millimetre.

        `position` is where the car itself sits across the lane and `heading` is
        how far the lane runs off to its left, both from LaneFinder.pose_in_lane.
        Neither is `error`, which is a steering command measured a lookahead
        ahead of the car and carries most of that angle in it.
        """
        across, along = math.cos(heading), math.sin(heading)
        return [(position - (o.offset * across - o.distance * along), o.distance)
                for o in self.finder.find(ranges)]

    def threat(self, slot, *, corridor, within):
        """The nearest obstacle sitting in that slot, or None."""
        for place, distance in self.seen:
            if distance <= within and abs(place - slot) <= corridor:
                return distance
        return None

    def update(self, lane, ranges, dt, velocity):
        """One frame. Returns (shift, speed cap or None, state).

        lane: the LaneFinder result for this frame.
        ranges: the lidar scan, in /scan order.

        shift is in the same units and sign as lane['error']: pass the follower
        a lane whose error is `error - shift` and it will hold that offset.
        Use shifted() below rather than writing that out.

        The whole decision is one rule, worked out afresh every frame rather
        than carried in a state machine: the loop lane is where the car
        belongs, it leaves only while something is parked in it, and it comes
        back as soon as the loop lane has been clear for long enough to be
        past whatever it just overtook. confirm and settle are the only
        memory, and they are there to stop it dithering, not to sequence it.
        """
        step = abs(velocity) * dt
        if lane['valid']:
            # Before anything else: the axis the error is measured on can move,
            # and the frame it moves on is usually the frame the divider goes.
            self.rereference(lane['across'], bool(lane.get('divider')))
        else:
            self.last_error = None      # nothing to compare a blind frame with

        if not lane.get('divider'):
            # Out of the two lane section. Come back to the loop lane if the
            # car is still out of it, then stand down.
            self.target, self.seen = self.home, []
            self._ramp(step)
            self.state = 'leaving' if abs(self.shift) > 1e-6 else 'off'
            return self.shift, None, self.state

        if not lane['valid']:
            # Without an error there is no axis to place anything on. Hold the
            # offset already commanded; the follower holds its last steering.
            self._ramp(step)
            self.state = 'blind'
            return self.shift, None, self.state

        self.seen = self.place(lane['across'], ranges, lane['heading'])
        self.since += step
        home, bay = self.slots
        home_blocked = self.threat(home, corridor=self.corridor,
                                   within=self.decide_within)
        home_busy = self.threat(home, corridor=self.clear_corridor,
                                within=self.clear_within)
        bay_busy = self.threat(bay, corridor=self.clear_corridor,
                               within=self.clear_within)
        self.clear_since = 0.0 if home_busy is not None else self.clear_since + step
        # The bay needs the same memory as the loop lane, and for a sharper
        # reason. A parked car stops being a return the moment it is too
        # close to be one: inside `nearest`, or past the edge of the finder's
        # forward cone. Measured in the `swapped` draw, the car parked in the
        # bay came in at 0.32 m, closed to 0.20 m, and then vanished from one
        # frame to the next with the two cars nose to tail. Two frames later
        # the bay read clear, the controller committed to it, and the car
        # turned into the side of what it had been waiting behind. Nothing
        # moved out of the way; it only stopped being visible.
        self.bay_clear_since = (0.0 if bay_busy is not None
                                else self.bay_clear_since + step)

        want, cap, abort = home, None, False
        if home_blocked is not None:
            want = bay
            # `commit` is how far the bay has to have read clear before the
            # car will move into it, so that a slot which emptied because the
            # thing in it got too close is not mistaken for one that emptied
            # because the thing left. Already being in the bay is not moving
            # into it, and the branch below keeps the car where it is.
            if bay_busy is not None or (self.target != bay
                                        and self.bay_clear_since < self.commit):
                # Nowhere to go. Usually the bay only reads busy because a car
                # being overtaken still counts as ahead, so hold the line and
                # let it clear; brake only once the thing in front is too
                # close to wait out.
                want = self.target
                if (bay_busy is not None and self.target == bay
                        and abs(self.shift - bay) > 1e-6):
                    # Except when the change into the bay is still running and
                    # the bay has turned out to be taken. Finishing it parks the
                    # car across both lanes, where the finder cannot say which
                    # lane anything is in and every obstacle reads as dead
                    # ahead, so the car stops between the two and stays there.
                    # Going back is worse than never having left and better
                    # than arriving.
                    want, abort = home, True
                if home_blocked <= self.stop_within and self.target == home:
                    cap = SPEED_STOP
        elif (self.target != home and self.clear_since < self.rejoin
              and self.threat(self.target, corridor=self.corridor,
                              within=self.decide_within) is None):
            # The loop lane is free but the car is still drawing clear of what
            # it overtook, and there is nothing in the bay pushing it. Wait.
            # If the bay were blocked this would not apply: getting out of the
            # way beats staying tidy.
            want = self.target

        if abs(self.target - self.shift) > 1e-6 and not abort:
            want = self.target             # a change already running finishes
        self.agreed = self.agreed + 1 if want == self.wanted else 1
        self.wanted = want
        # `settle` keeps a car going by abeam from starting a second change;
        # it has no business stopping the car from giving up on the one it is
        # in the middle of, which by definition started less than `settle` ago.
        # `confirm` still applies: one frame is never enough at this scan.
        if (want != self.target and self.agreed >= self.confirm
                and (abort or self.since >= self.settle)):
            self.target, self.since, self.changes = want, 0.0, self.changes + 1

        self._ramp(step)
        if abs(self.target - self.shift) > 1e-6:
            self.state = 'changing'
        elif cap is not None:
            self.state = 'blocked'
        elif home_blocked is not None and self.target == home:
            self.state = 'waiting'
        else:
            self.state = 'hold'
        return self.shift, cap, self.state

    def _ramp(self, step):
        """Walk the commanded offset towards the target as the car travels.

        The slew is metres across per metre along, not per second, so the path
        has the same shape whatever speed the car is doing and the steering
        never has to jump when the speed controller changes its mind. Ramped
        rather than stepped because the servo takes 15 units a command.
        """
        gap = self.target - self.shift
        if not gap:
            return
        allowed = self.slope * step
        if abs(gap) <= allowed:
            self.shift = self.target
        else:
            self.shift += allowed if gap > 0 else -allowed

    def report(self):
        return (f'lane change: {self.changes} made, holding '
                f'{"the passing bay" if self.shift - self.home > self.lane / 2 else "the loop lane"} '
                f'at {self.shift:+.3f} m, state {self.state}, '
                f'{self.jumps} axis jumps')


    @property
    def aim(self):
        """Lookahead to give the follower this frame, or None for its own."""
        return self.lookahead if self.state == 'changing' else None


def shifted(lane, shift, forward=None):
    """The lane result the follower should steer on, offset sideways.

    error is how far left the lane centre is; asking for `error - shift` asks
    the car to sit `shift` metres right of that centre instead. forward, when
    given, replaces the aim point distance, which tightens the follower while
    the change is running.
    """
    if not shift and forward is None:
        return lane
    moved = dict(lane, error=lane['error'] - shift)
    if forward is not None:
        moved['forward'] = forward
    return moved
