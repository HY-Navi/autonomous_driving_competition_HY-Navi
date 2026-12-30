"""Take at least 20 s between the 40 and 80 markings, and not a moment more.

OT page 58: the section runs from the "40" sign and its white line to the "80"
sign and its white line, infrared sensors time the two crossings, and the car
has to need 20 s or more. It is a floor, so every second spent above it is
thrown away, and this one section is long enough to decide the whole record: a
lap is 22.9 s and the section at the slowest passing constant speed costs
20.4 s.

What a constant speed costs
---------------------------
The section is 5.233 m along the lane centre (sim/track/build.py: up the right
straight from y +0.17, round the top right corner, along the top straight to
x -0.341). Speed comes from src/control/command.py, measured on the car over
the yellow dashes: 0.0903 m/s per byte above a deadband at byte 95.16.

    byte 119   2.153 m/s    2.43 s   full speed, extrapolated
    byte 100   0.437 m/s   11.98 s   FAILS, under 20
    byte  99   0.347 m/s   15.10 s   FAILS
    byte  98   0.256 m/s   20.42 s   passes, 0.42 s wasted   <- measured
    byte  97   0.166 m/s   31.53 s   passes, 11.53 s wasted

20.0 s exactly wants 0.2616 m/s, which is byte 98.06. There is no such byte, so
no constant command lands on the floor, but byte 98 lands 0.42 s over it and is
the best constant there is. Byte 98 being both the answer and the one byte that
was actually timed is luck, not circular reasoning: the floor fell where it did
because SECTION and LIMIT come from the track and the rules.

What the measurement changed is the SHAPE of the choice, not the winner. One
byte is now worth 0.0903 m/s rather than the 0.0320 this module was written
against, so the rungs of the ladder are nearly three times further apart: 97 and
99 are 11.5 s long and 4.9 s short of the floor, where before they were 3.3 s
and 1.9 s away. `update` still closes the gap the same way, by asking for the
speed the remaining distance and the remaining time call for and letting 30 Hz
rounding dither between neighbouring bytes, but each step of that dither now
swings the speed much further, so the metering leans on 98 and only touches its
neighbours briefly. The 0.42 s it saves is worth keeping and does not decide the
record on its own.

Which white bar is which
------------------------
Three identical plain bars would be hopeless, but the camera can tell these two
apart without counting corners or metres, which the roadmap forbids because the
practice hall and the final hall are laid out differently. The 80 bar is the
one the finish checkerboard sits behind: they are 0.659 m apart on the top
straight, and the checkerboard comes into frame at 1.50 m, when the bar is
still 0.84 m ahead. So:

    plain bar (fills the lane, about 35 mm long), nothing behind it   -> 40
    plain bar with a checkerboard band further ahead                  -> 80

The car passes the 80 bar at the start of a run as well, since it is parked on
the top straight behind it, and there one frame is not enough: from the grid
position the bar is already 0.94 m ahead and the checkerboard, 0.66 m further
on, is outside the window the bird's eye view reads. So the test is not taken
on the frame a bar appears. Each bar is tracked from the moment it is first
seen until it goes under the car, and a checkerboard appearing behind it at any
point in that time settles it as the 80 bar for good. Parked on the grid the
car sees the checkerboard about 0.1 m later, well before the bar is under it.

What else looks exactly like a bar
----------------------------------
The outer white line of a corner, seen head on from the straight before it.
It fills the lane, it is 30 to 60 mm long, and for a while it even closes at
about the rate the car travels. Dumping every band of a lap, it turns up at
all four corners. What it never does is get close: the car turns, the band
swings off to the side and the camera drops it around 1.0 m. Carry that on
odometry and it arrives under the car as a perfect counterfeit, which is how
the first version opened the section on the left straight, a third of a lap
early.

The real bars behave the other way. The bird's eye view reads from 0.55 m to
1.60 m, so a bar the car actually drives over is tracked right down to the
near edge and only then goes blind. Over one lap the nearest reading of every
plain band was:

    80 bar, from the grid        0.578 m
    40 bar, right straight       0.554 m
    80 bar, finishing the lap    0.555 m
    every corner line            no reading under 1.0 m

So a bar is only believed to have passed under the car if the camera had it
inside `must_see_within`. Nothing else separated the two cleanly.

Which lap
---------
Nothing here knows. The 40 and 80 bars are in the same place on both laps, so
a SpeedZone left running would meter lap 1 as well and throw away the 18.5 s
that lap is worth. It starts disarmed: the lap 2 mission sequence calls
`arm()` once the lane change is behind the car. Whether the section is scored
on lap 1 at all is still a question for the organisers; OT page 46 does not
list it among the lap 1 missions and page 49 lists it as lap 2 step 5.

Where the clock starts
----------------------
The sensors are infrared beams across the track and nobody has told us yet what
part of the car breaks them. It does not matter for the interval: whatever
point trips the first beam trips the second one too, so the offset cancels and
base_link may be used for both. What does not cancel is a beam that does not
sit exactly on the paint, and the car's own perception lag, which is what
`margin` is for.
"""
from .command import speed_byte
from .pursuit import SPEED_MAX, SPEED_STOP

# Lane centre from the 40 bar on the right straight to the 80 bar on the top
# straight: 0.985 m up the straight, a 1.4216 m quarter arc at radius 0.905,
# then 2.826 m along the top. Built from sim/track/build.py, not measured in
# the hall; re-measure it on the real track before trusting the open loop part.
SECTION = 5.233

# This module used to keep its own 1.148 / 29 = 0.0396 m/s per byte, and its own
# speed_byte built on it. Both are gone: src/control/command.py holds the one
# byte -> m/s model and its inverse, so the braking distance and this section's
# timing can no longer be computed for two different cars. They were, briefly,
# on 2026-12-30, and the copy here was the stale one.

LIMIT = 20.0        # seconds, OT page 58


class SpeedZone:
    """Watch for the two bars, then meter the speed between them.

    `update` returns a speed byte to cap the driver with, or None when the
    driver's own choice stands. It never raises the driver's speed: the caller
    takes the lower of the two, as sim/lap.py already does for the finish.
    """

    def __init__(self, *, limit=LIMIT, margin=0.6, section=SECTION,
                 bar_fill=0.85, bar_length=0.06,
                 checker_fill=(0.30, 0.75), checker_length=0.06,
                 checker_gap=(0.40, 0.95),
                 refresh=0.35, must_see_within=0.70, blind_close=0.7,
                 armed=False):
        self.limit, self.margin = limit, margin
        self.section = section
        self.bar_fill, self.bar_length = bar_fill, bar_length
        self.checker_fill, self.checker_length = checker_fill, checker_length
        # How far behind the bar the checkerboard has to be before it counts.
        # build.py puts it at 0.659 m. "Anywhere behind" is not enough: coming
        # out of the bottom right corner the 40 bar's own paint flickers
        # between the two classes frame to frame, and a reading 2 cm past it
        # was enough to brand the 40 bar as the 80 one and skip the section.
        self.checker_gap = checker_gap
        self.refresh = refresh
        # A bar only counts as passed if the camera had it this close at some
        # point. See the module docstring: the corner lines never get inside it.
        self.must_see_within = must_see_within
        # If the checkerboard is never seen, close the section anyway on a bar
        # met this far into it. Relative to the section, so it is not the kind
        # of track odometry the roadmap rules out.
        self.blind_close = blind_close
        self.armed = armed
        self.state = 'before'
        self.elapsed = 0.0          # since the 40 bar went under the car
        self.travelled = 0.0        # ditto, metres
        self.bar = None             # dict(forward=..., checkered=bool) being tracked
        self.exit_elapsed = None    # what the car actually took, once it is out
        self.seen_bars = []         # every bar that reached the car, for the report

    def arm(self):
        """Let the section be entered. Called when lap 2 reaches this mission."""
        self.armed = True

    @property
    def target(self):
        """The time to aim at. The floor plus whatever is being held back."""
        return self.limit + self.margin

    # -- reading the paint ------------------------------------------------

    def bars(self, crossings):
        """Split a frame's bands into (plain bars, checkerboards), nearest first."""
        plain, checker = [], []
        for band in crossings:
            if band['fill'] >= self.bar_fill and band['length'] <= self.bar_length:
                plain.append(band)
            elif (band['length'] >= self.checker_length
                  and self.checker_fill[0] <= band['fill'] < self.checker_fill[1]):
                checker.append(band)
        return plain, checker

    def track_bar(self, crossings, step):
        """Carry the bar being driven at, and gather the evidence on which it is.

        Returns the bar once it has gone under the car, else None. `checkered`
        on it is True if a checkerboard was ever seen behind it, which makes it
        the 80 bar; it is latched, never cleared, because the checkerboard
        leaves the window again as the car closes on the paint.
        """
        plain, checker = self.bars(crossings)
        if self.bar is not None:
            self.bar['forward'] -= step
        seen = plain[0]['forward'] if plain else None
        if seen is not None:
            if self.bar is None or abs(seen - self.bar['forward']) >= self.refresh:
                self.bar = dict(forward=seen, nearest=seen, checkered=False)
            else:
                self.bar['forward'] = seen
                self.bar['nearest'] = min(self.bar['nearest'], seen)
        low, high = self.checker_gap
        if self.bar is not None and any(low <= c['forward'] - self.bar['forward'] <= high
                                        for c in checker):
            self.bar['checkered'] = True
        if self.bar is not None and self.bar['forward'] <= 0.0:
            passed, self.bar = self.bar, None
            # Odometry alone is not evidence that anything went under the car.
            believed = passed['nearest'] <= self.must_see_within
            self.seen_bars.append(dict(passed, believed=believed))
            return passed if believed else None
        return None

    # -- the loop ---------------------------------------------------------

    def update(self, crossings, dt, velocity):
        """One 30 Hz step. Returns (speed byte or None, state)."""
        step = abs(velocity) * dt

        if self.state == 'done' or not self.armed:
            return None, self.state

        passed = self.track_bar(crossings, step)

        if self.state == 'before':
            # The 80 bar is met here too: the car is parked behind it. Only a
            # bar with no checkerboard behind it opens the section.
            if passed is not None and not passed['checkered']:
                self.state = 'inside'
                self.elapsed = 0.0
                # The bar is behind the car now, so the section has already begun.
                self.travelled = -passed['forward']
            return None, self.state

        self.elapsed += dt
        self.travelled += step
        if passed is not None and (passed['checkered']
                                   or self.travelled >= self.blind_close * self.section):
            self.state = 'done'
            self.exit_elapsed = self.elapsed
            return None, self.state

        # Odometry carries the estimate until the camera can do better. Once
        # the checkerboard confirms the bar ahead, about 0.97 m out, that is a
        # measurement rather than a guess and it replaces the estimate, which
        # is what makes `section` being wrong survivable.
        #
        # Only a confirmed bar counts. The top right corner is inside this
        # section, its outer line reads as a band about 1 m ahead for most of
        # the turn, and taking that for the end of the section made the car
        # crawl the whole corner and finish 1.1 s late.
        remaining = max(self.section - self.travelled, 0.0)
        if self.bar is not None and self.bar['checkered']:
            remaining = self.bar['forward']
        left = self.target - self.elapsed
        if left <= dt:
            return SPEED_MAX, self.state       # late already; nothing to gain by crawling
        if remaining <= 0.0:
            return SPEED_STOP, self.state      # at the line early: wait for the clock
        return speed_byte(remaining / left), self.state

    def report(self):
        if self.exit_elapsed is not None:
            verdict = 'PASS' if self.exit_elapsed >= self.limit else 'FAIL'
            return (f'section {self.exit_elapsed:.2f} s '
                    f'(floor {self.limit:.0f}, aimed at {self.target:.1f}) {verdict}')
        if self.state == 'inside':
            return (f'in the section, {self.elapsed:.2f} s and '
                    f'{self.travelled:.2f} m so far')
        return 'section not entered'
