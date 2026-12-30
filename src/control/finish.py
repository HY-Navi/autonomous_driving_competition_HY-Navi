"""Finish one lap, then stop between the white line and the checkerboard.

Both markings are painted across the lane on the top straight, and the car meets
them in that order because it runs the straight in -x. Taken from sim/track/
build.py, which generates the paint:

    white stop line   x -0.3585 .. -0.3235, middle -0.341
    checkerboard      x -1.0500 .. -0.9500, middle -1.000
    clear gap between them                  591 mm

So the two middles are 0.659 m apart, and a car whose base_link sits 0.346 m
short of the checkerboard's middle stands in the centre of the gap, with its
wheels, 270 mm apart, about 160 mm clear of the paint either side.

Only the checkerboard is used to trigger the stop, because only the checkerboard
is unique on this track. Measured with LaneFinder.crossings:

    finish stop line, top straight    fills 1.00 of the lane,  34 mm long
    checkerboard                      fills 0.51,             100 mm long
    the other white bar, right
      straight (build.py paints one
      at x 3.225..3.555, y 0.17)      fills 1.00,              34 mm long

The two plain bars read exactly alike, so a stop line is no evidence of the
finish: taking one for the finish stopped the car on the top straight at
x +2.38, a whole corner early, during testing. The checkerboard's half fill and
its 100 mm length are both unmistakable, and it is in frame from 1.50 m down to
0.60 m ahead, which is well before the 0.98 m where braking has to begin.

The lane is lost to the camera closer than about 0.52 m ahead of base_link, so
the last of the approach runs on odometry alone.

The checkerboard test above is not clean on a whole lap. Logging every frame of
one lap against the car's true position, bands passing it turned up in four
places:

    true distance   where                        strictly consecutive frames
       0.03 .. 1.15 m   the start pass, real          up to 13
       6.45 .. 7.21 m   the bottom left junction      1 to 2
      13.91 ..14.04 m   the other white bar, right    1, five separate times
      19.41 ..20.53 m   the finish pass, real         up to 17

So arm_distance was never slack: 15.0 m sat in the 5 m gap between the right
straight's false reading and the finish, and `travelled` is odometry, which
inherits the speed calibration's error in full. The window it had to land in
left the car only 7 percent faster than assumed before the gate stopped opening
in time.

The two populations separate on how long they last, not on where they are: every
false reading is one or two frames, both real passes hold six or more. So
`confirm_frames` gates entry on a run of consecutive sightings, which costs
nothing and is not odometry, and arm_distance then only has to tell the start
pass from the finish. That window is 1.0 to 19.7 m, so at 5.0 m the calibration
can be out by a factor of four either way, where before it was 7 percent.

Confirmation gates ENTRY only. Once the approach is under way single frames
still correct the distance, so the stop stays on the camera: requiring a
confirmed run throughout would drop every reading between 19.78 and 20.36 m and
leave 0.58 m of the approach on odometry. Six frames is also low enough to enter
at 19.67 m, with 0.96 m still to run, where twelve would wait for the 17 frame
run at 20.36 m and leave no room to brake.
"""
import math

from .pursuit import SPEED_STOP

LINE_TO_CHECKER = 0.659     # metres between the middles of the two markings
STOP_BEFORE = 0.346         # base_link short of the checkerboard, centre of the gap
WHEEL_RADIUS = 0.0396       # measured rolling radius, metres


def clip(value, low, high):
    return max(low, min(high, value))


class FinishLine:
    """Watch the lap go by, then bring the car to rest between the markings.

    `update` returns the speed byte to use, 90 being stop, or None while the
    driver's own choice stands. The car cruises at full speed right up to the brake point and
    then stops dead; see `braking_distance`.
    """

    def __init__(self, *, arm_distance=5.0, lap_distance=19.6, overrun=2.5,
                 confirm_frames=6,
                 checker_fill=(0.30, 0.75), checker_length=0.06,
                 stop_before=STOP_BEFORE,
                 brake_decel=2.5, brake_margin=0.02, settle_frames=4):
        self.arm_distance, self.lap_distance = arm_distance, lap_distance
        self.overrun = overrun
        self.checker_fill, self.checker_length = checker_fill, checker_length
        self.confirm_frames = confirm_frames
        self.stop_before = stop_before
        self.brake_decel, self.brake_margin = brake_decel, brake_margin
        self.settle_frames = settle_frames
        self.braking = False
        self.travelled = 0.0
        self.run = 0            # consecutive frames a checkerboard has been seen
        self.to_checker = None      # metres from base_link, once anything is seen
        self.state = 'lap'
        self.still = 0

    @property
    def armed(self):
        return self.travelled >= self.arm_distance

    def sighting(self, crossings):
        """Distance to the checkerboard, if this frame holds it.

        A band counts only when it fills about half the lane and runs long enough
        to be the seven row pattern rather than a painted bar. The nearer reading
        wins, since the car is driving at it.
        """
        seen = [band['forward'] for band in crossings
                if band['length'] >= self.checker_length
                and self.checker_fill[0] <= band['fill'] < self.checker_fill[1]]
        return min(seen) if seen else None

    def update(self, crossings, dt, velocity):
        """One 30 Hz step. Returns (speed byte or None, state)."""
        self.travelled += abs(velocity) * dt
        if self.state == 'stopped':
            return SPEED_STOP, self.state

        # Carry the last reading forward on odometry, then correct it with the
        # camera whenever a marking is actually in frame.
        if self.to_checker is not None:
            self.to_checker -= abs(velocity) * dt
        seen = self.sighting(crossings)
        self.run = self.run + 1 if seen is not None else 0
        if self.armed and seen is not None:
            if self.state != 'approach':
                # Entry: only a run of consecutive sightings gets in, which is
                # what keeps the junction and the right straight's white bar out.
                if self.run >= self.confirm_frames:
                    self.to_checker, self.state = seen, 'approach'
            elif self.to_checker is None or abs(seen - self.to_checker) < 0.35:
                self.to_checker = seen

        if self.to_checker is None:
            # Never saw the markings. Do not start another lap: stop on odometry.
            if self.armed and self.travelled >= self.lap_distance + self.overrun:
                self.state = 'stopped'
                return SPEED_STOP, self.state
            return None, self.state
        if self.state != 'approach':
            return None, self.state

        if not self.braking:
            remaining = self.to_checker - self.stop_before
            if remaining > self.braking_distance(velocity):
                return None, self.state      # still cruising, the driver decides
            self.braking = True
        self.still = self.still + 1 if abs(velocity) < 0.03 else 0
        if self.still >= self.settle_frames:
            self.state = 'stopped'
        return SPEED_STOP, self.state

    def braking_distance(self, velocity):
        """How far the car still runs after the wheels are told to stop.

        Measured by commanding zero from a steady speed on the straight:

            0.317 m/s ->  26 mm        0.753 m/s -> 105 mm
            0.475 m/s ->  48 mm        0.872 m/s -> 135 mm
            0.594 m/s ->  73 mm

        which is 2.0 to 2.8 m/s2, firmest at speed. `brake_decel` sits a little
        under what was measured at the speed the car actually laps at, so the
        error lands short of the middle of the gap rather than past it, and
        `brake_margin` covers the frame between reading the camera and the
        wheels acting on it.

        Braking this hard is what the stop was changed to: ramping the speed
        down over the last metre and creeping in took 4.0 s of a 41 s lap.
        """
        return velocity ** 2 / (2 * self.brake_decel) + self.brake_margin

    def report(self):
        return (f'{self.state}, travelled {self.travelled:.2f} m'
                + ('' if self.to_checker is None
                   else f', checkerboard {self.to_checker:+.3f} m ahead'))
