"""The speed limit section metering, driven on made up camera bands.

No MuJoCo here: the point is the logic that turns two white bars into a clock
and a speed byte. The simulator check is sim/zone.py.
"""
import unittest

from src.control.pursuit import SPEED_MAX, SPEED_STOP
from src.control.speed_zone import MPS_PER_UNIT, SECTION, SpeedZone, speed_byte

CHECKER_BEHIND = 0.659      # metres from the 80 bar to the checkerboard
# What the bird's eye view actually reads, from src/perception/lane.py. The
# last 0.55 m of every approach is blind, so the tests make it blind too.
BEV_NEAR, BEV_FAR = 0.55, 1.60


def bar(forward):
    """A plain bar across the lane, as LaneFinder.crossings reports one."""
    return dict(forward=forward, fill=1.0, length=0.035)


def checker(forward):
    return dict(forward=forward, fill=0.51, length=0.100)


def frame(*bands):
    return sorted(bands, key=lambda band: band['forward'])


class ByteTest(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(speed_byte(0.0), SPEED_STOP)
        self.assertEqual(speed_byte(99.0), SPEED_MAX)
        self.assertEqual(speed_byte(MPS_PER_UNIT * 7), 97)

    def test_no_constant_byte_lands_on_twenty_seconds(self):
        """Why the loop exists: 98 is 0.4 s slow and 99 is nearly 2 s short.

        The prize shrank when RAD_PER_SPEED_UNIT was measured on the car on
        2026-12-30. At the old untested value the pair either side of the floor
        was 96 and 97, and the best constant threw away 2.0 s; now it is 98 and
        99, and the best constant throws away 0.42 s.
        """
        for byte, expected in ((98, 20.42), (99, 18.15)):
            seconds = SECTION / (MPS_PER_UNIT * (byte - SPEED_STOP))
            self.assertAlmostEqual(seconds, expected, delta=0.1)
        self.assertGreaterEqual(SECTION / (MPS_PER_UNIT * 8), 20.0)
        self.assertLess(SECTION / (MPS_PER_UNIT * 9), 20.0)


class ClassifyTest(unittest.TestCase):
    """Which bar is which, decided over the whole approach rather than a frame."""

    def approach(self, zone, from_m, *, checker_from=None, dt=1 / 30, velocity=1.0):
        """Walk a bar in from `from_m` to under the car, one frame at a time."""
        distance, states = from_m, []
        while distance > -0.05:
            bands = []
            if distance >= BEV_NEAR:
                bands.append(bar(distance))
                if checker_from is not None and distance <= checker_from:
                    bands.append(checker(distance + CHECKER_BEHIND))
            states.append(zone.update(frame(*bands), dt, velocity)[1])
            distance -= velocity * dt
        return states

    def test_disarmed_it_ignores_the_paint(self):
        """Lap 1 drives over both bars too, and must not be metered."""
        zone = SpeedZone()
        self.assertEqual(self.approach(zone, BEV_FAR)[-1], 'before')
        zone.arm()
        self.assertEqual(self.approach(zone, BEV_FAR)[-1], 'inside')

    def test_a_lone_bar_opens_the_section(self):
        zone = SpeedZone(armed=True)
        self.assertEqual(self.approach(zone, BEV_FAR)[-1], 'inside')

    def test_a_bar_with_the_checkerboard_behind_it_does_not(self):
        zone = SpeedZone(armed=True)
        self.assertEqual(self.approach(zone, BEV_FAR, checker_from=BEV_FAR)[-1],
                         'before')

    def test_parked_behind_the_finish_bar_costs_nothing(self):
        """On the grid the bar is 0.94 m off and the checkerboard not yet in view.

        It comes into view about 0.1 m later, which is what the latch is for:
        one frame of evidence is not enough here, the whole approach is.
        """
        zone = SpeedZone(armed=True)
        states = self.approach(zone, 0.941, checker_from=0.841)
        self.assertEqual(states[-1], 'before')
        self.assertNotIn('inside', states)

    def test_paint_just_behind_the_bar_is_not_the_checkerboard(self):
        """Leaving the bottom right corner, the 40 bar's own paint flickers.

        One frame it reads as a plain bar, the next as a half filled band 2 cm
        further on. Without the gap test that second reading brands the 40 bar
        as the 80 one and the section is never entered.
        """
        zone = SpeedZone(armed=True)
        distance = BEV_FAR
        while distance > -0.05:
            bands = []
            if distance >= BEV_NEAR:
                bands.append(bar(distance))
                bands.append(checker(distance + 0.02))
            zone.update(frame(*bands), 1 / 30, 1.0)
            distance -= 1.0 / 30
        self.assertEqual(zone.state, 'inside')

    def test_a_corner_line_lost_at_a_metre_does_not_open_the_section(self):
        """The counterfeit: closes like a bar, then the car turns and it is gone.

        Measured on the sim track, no corner line was ever read closer than
        1.0 m, while every real bar was read at 0.55 m.
        """
        zone = SpeedZone(armed=True)
        distance = BEV_FAR
        while distance > 1.0:                       # closes in, looking real
            zone.update([bar(distance)], 1 / 30, 1.0)
            distance -= 1.0 / 30
        for _ in range(60):                         # camera drops it, car drives on
            zone.update([], 1 / 30, 1.0)
        self.assertEqual(zone.state, 'before')

    def test_a_lane_line_is_not_a_bar(self):
        zone = SpeedZone(armed=True)
        for _ in range(60):
            zone.update([dict(forward=1.0, fill=0.2, length=0.01)], 1 / 30, 1.0)
        self.assertEqual(zone.state, 'before')


class MeteringTest(unittest.TestCase):
    """Run the controller against a car that always does what it is told."""

    def run_section(self, zone, *, dt=1 / 30, limit=90.0, see_end_within=BEV_FAR):
        """Drive from 3 m before the start bar until the section is done."""
        position, clock, bytes_used = -3.0, 0.0, []
        velocity = 1.148
        while clock < limit and zone.state != 'done':
            to_start, to_end = -position, SECTION - position
            bands = []
            if BEV_NEAR <= to_start <= BEV_FAR:
                bands.append(bar(to_start))
            if BEV_NEAR <= to_end <= BEV_FAR:
                bands.append(bar(to_end))
                if to_end <= see_end_within:
                    bands.append(checker(to_end + CHECKER_BEHIND))
            capped, _ = zone.update(frame(*bands), dt, velocity)
            speed = SPEED_MAX if capped is None else min(SPEED_MAX, capped)
            bytes_used.append(speed)
            velocity = max(0.0, speed - SPEED_STOP) * MPS_PER_UNIT
            position += velocity * dt
            clock += dt
        return zone, bytes_used

    def test_section_takes_the_target_time(self):
        zone, _ = self.run_section(SpeedZone(armed=True, margin=0.6))
        self.assertEqual(zone.state, 'done')
        self.assertGreaterEqual(zone.exit_elapsed, 20.0)
        self.assertLess(zone.exit_elapsed, 21.2)

    def test_it_mixes_the_two_bytes_a_constant_cannot_reach(self):
        _, used = self.run_section(SpeedZone(armed=True, margin=0.6))
        metered = [b for b in used if b < SPEED_MAX]
        # 98 and 99 straddle the 20 s floor at the speed measured on the car,
        # but this run aims at limit + margin = 20.6 s, and 5.233 m in 20.6 s is
        # byte 97.93, so the pair it dithers between is 97 and 98. They were 96
        # and 97 at the untested value this module was written against.
        self.assertTrue(set(metered) <= {SPEED_STOP, 97, 98},
                        f'unexpected bytes in the section: {sorted(set(metered))}')
        self.assertTrue({97, 98} <= set(metered), 'never mixed the two bytes')

    def test_a_bigger_margin_costs_exactly_that(self):
        slow, _ = self.run_section(SpeedZone(armed=True, margin=2.0))
        self.assertAlmostEqual(slow.exit_elapsed, 22.0, delta=0.3)

    def test_odometry_that_runs_short_still_passes(self):
        """Tell it the section is a metre longer than it is: it must not let go early."""
        zone, _ = self.run_section(SpeedZone(armed=True, margin=0.6, section=SECTION + 1.0))
        self.assertGreaterEqual(zone.exit_elapsed, 20.0)

    def test_odometry_that_runs_long_still_passes(self):
        """A metre short in the other direction only costs a little time.

        The car creeps for the last stretch believing it has arrived, but the
        bar is in frame by then and the nearer of the two estimates wins, so it
        never has to stand still and wait the clock out.
        """
        zone, used = self.run_section(SpeedZone(armed=True, margin=0.6, section=SECTION - 1.0))
        self.assertGreaterEqual(zone.exit_elapsed, 20.0)
        self.assertLess(zone.exit_elapsed, 22.5)
        self.assertNotIn(SPEED_STOP, used)

    def test_it_closes_the_section_even_if_the_checkerboard_is_never_seen(self):
        zone, _ = self.run_section(SpeedZone(armed=True, margin=0.6), see_end_within=-1.0)
        self.assertEqual(zone.state, 'done')
        self.assertGreaterEqual(zone.exit_elapsed, 20.0)


if __name__ == '__main__':
    unittest.main()
