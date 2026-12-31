"""The lane change controller, on made up frames and on the simulated track."""
import math
import unittest

from src.control.lane_change import LANE, LaneChange, shifted
from src.control.pursuit import SPEED_STOP


HZ, SPEED = 30.0, 1.148
STEP = SPEED / HZ                   # metres of travel per frame, about 38 mm


def frame(error=0.0, *, valid=True, divider=True, forward=0.78,
          across=None, heading=0.0):
    """A LaneFinder result with only the fields the controller reads.

    `across` is where the car sits across the lane and `error` is the steering
    command a lookahead ahead of it. Pointing down the lane the two agree, and
    these frames are square to it unless `heading` says otherwise, so `across`
    follows `error` by default.
    """
    return dict(valid=valid, error=error, divider=divider, forward=forward,
                across=error if across is None else across, heading=heading,
                fits={}, grid=None)


def scan(error, *places):
    """A 360 beam scan holding obstacles at (lane position, metres ahead).

    places are on the lane axis, the same one the controller works in: 0.0 is
    the loop lane centre and +LANE the passing bay. error is where the car is
    on that axis, so the two together give the bearing the lidar would report.
    """
    ranges = [math.inf] * 360
    for place, distance in places:
        offset = error - place              # metres to the car's left
        bearing = math.atan2(offset, distance)
        ranges[180 + round(math.degrees(bearing))] = math.hypot(offset, distance)
    return ranges


def run(change, frames, *, places=(), divider=True, error=None):
    """Feed frames in which the car tracks the commanded offset exactly.

    The real follower lags a sideways step by about its own lookahead; here it
    is perfect, so the error reads wherever the controller last asked the car
    to be. That keeps the lane axis and the car's place on it consistent with
    each other, which is what these tests are about. Pass error to override it
    and say the finder is reporting something else.
    """
    result = None
    for _ in range(frames):
        here = change.shift if error is None else error
        result = change.update(frame(here, divider=divider),
                               scan(here, *places), 1 / HZ, SPEED)
    return result


class AxisTest(unittest.TestCase):
    def test_an_obstacle_in_our_own_lane_reads_dead_ahead(self):
        # A scan built for a car sitting in the loop lane, car ahead in it too.
        finder = LaneChange()
        finder.seen = finder.place(0.0, scan(0.0, (0.0, 2.0)))
        self.assertEqual(len(finder.seen), 1)
        place, distance = finder.seen[0]
        self.assertAlmostEqual(place, 0.0, delta=0.02)
        self.assertAlmostEqual(distance, 2.0, delta=0.02)

    def test_from_the_bay_the_loop_lane_car_still_lands_on_the_loop_lane(self):
        # This is the whole point of the axis: where the car is standing must
        # not change where it thinks the other car is parked.
        finder = LaneChange()
        finder.seen = finder.place(LANE, scan(LANE, (0.0, 2.0)))
        # 20 mm, not 0: a 360 beam scan puts the nearest beam up to half a
        # degree off, which is 17 mm at two metres.
        self.assertAlmostEqual(finder.seen[0][0], 0.0, delta=0.02)

    def test_shifted_moves_the_target_and_can_shorten_the_aim(self):
        lane = frame(0.365)
        self.assertAlmostEqual(shifted(lane, LANE)['error'], 0.0, places=6)
        self.assertEqual(shifted(lane, LANE)['forward'], 0.78)
        self.assertEqual(shifted(lane, LANE, 0.55)['forward'], 0.55)
        self.assertIs(shifted(lane, 0.0), lane)


class HoldTest(unittest.TestCase):
    def test_it_does_nothing_without_the_divider(self):
        change = LaneChange()
        shift, cap, state = change.update(frame(0.0, divider=False),
                                          scan(0.0, (0.0, 1.0)), 1 / HZ, SPEED)
        self.assertEqual((shift, cap, state), (0.0, None, 'off'))
        self.assertEqual(change.changes, 0)

    def test_an_empty_lane_is_held(self):
        change = LaneChange()
        shift, cap, state = run(change, 30)
        self.assertEqual((shift, cap, state), (0.0, None, 'hold'))
        self.assertEqual(change.changes, 0)

    def test_a_car_in_the_next_lane_is_not_our_problem(self):
        change = LaneChange()
        shift, _, state = run(change, 30, places=[(LANE, 1.5)])
        self.assertEqual(shift, 0.0)
        self.assertEqual(state, 'hold')

    def test_a_car_beyond_the_horizon_is_not_acted_on(self):
        change = LaneChange(decide_within=2.0)
        shift, _, _ = run(change, 30, places=[(0.0, 2.6)])
        self.assertEqual(shift, 0.0)

    def test_one_frame_is_not_enough(self):
        change = LaneChange(confirm=5)
        change.update(frame(0.0), scan(0.0, (0.0, 2.0)), 1 / HZ, SPEED)
        self.assertEqual(change.target, 0.0)


class ChangeTest(unittest.TestCase):
    def test_a_blocked_lane_sends_the_car_to_the_bay(self):
        change = LaneChange()
        run(change, 4, places=[(0.0, 2.0)])
        self.assertAlmostEqual(change.target, LANE, places=6)
        self.assertEqual(change.changes, 1)

    def test_the_offset_is_ramped_not_stepped(self):
        change = LaneChange(slope=0.8)
        run(change, 4, places=[(0.0, 2.0)])
        self.assertGreater(change.shift, 0.0)
        self.assertLess(change.shift, LANE)
        before = change.shift
        run(change, 1, places=[(0.0, 1.9)])
        self.assertAlmostEqual(change.shift - before, 0.8 * STEP, places=4)

    def test_the_change_finishes_in_the_travel_the_slope_asks_for(self):
        change = LaneChange(slope=0.8)
        run(change, 60, places=[(0.0, 2.0)])
        self.assertAlmostEqual(change.shift, LANE, places=6)

    def test_it_will_not_move_into_a_lane_that_is_taken(self):
        change = LaneChange()
        shift, cap, state = run(change, 20, places=[(0.0, 2.0), (LANE, 2.2)])
        self.assertEqual(shift, 0.0)
        self.assertEqual(state, 'waiting')
        self.assertIsNone(cap, 'waiting is not braking')

    def test_with_both_lanes_taken_and_no_room_left_it_brakes(self):
        change = LaneChange()
        shift, cap, state = run(change, 20, places=[(0.0, 0.8), (LANE, 1.0)])
        self.assertEqual(shift, 0.0)
        self.assertEqual(state, 'blocked')
        self.assertEqual(cap, SPEED_STOP)


class HomeTest(unittest.TestCase):
    def settled_in_the_bay(self, **kwargs):
        change = LaneChange(**kwargs)
        run(change, 60, places=[(0.0, 1.2)])    # round the car in the loop lane
        self.assertAlmostEqual(change.shift, LANE, places=6)
        return change

    def test_it_comes_back_once_the_loop_lane_has_been_clear_long_enough(self):
        change = self.settled_in_the_bay()
        run(change, 60)                  # nothing in sight any more
        self.assertAlmostEqual(change.target, 0.0, places=6)
        self.assertEqual(change.changes, 2)

    def test_it_does_not_cut_back_across_the_car_it_has_just_passed(self):
        change = self.settled_in_the_bay(rejoin=0.90)
        # Clear for only a third of the rejoin distance so far.
        run(change, 8)
        self.assertAlmostEqual(change.target, LANE, places=6)

    def test_but_a_blocked_bay_beats_waiting_to_look_tidy(self):
        change = self.settled_in_the_bay(rejoin=0.90)
        run(change, 8, places=[(LANE, 2.0)])
        self.assertAlmostEqual(change.target, 0.0, places=6)

    def test_two_cars_in_a_row_in_the_loop_lane_are_driven_round_in_one_go(self):
        change = self.settled_in_the_bay()
        # The second one is already in sight while the first is being passed.
        run(change, 40, places=[(0.0, 2.3)])
        self.assertAlmostEqual(change.target, LANE, places=6)
        self.assertEqual(change.changes, 1)

    def test_leaving_the_section_in_the_bay_steers_back_to_the_loop_lane(self):
        change = self.settled_in_the_bay()
        # The divider goes while the car is out in the bay: the finder starts
        # measuring from the bay, so the error drops a lane in one frame.
        shift, _, state = change.update(frame(0.0, divider=False), scan(0.0),
                                        1 / HZ, SPEED)
        self.assertEqual(state, 'leaving')
        self.assertAlmostEqual(change.target, -LANE, delta=0.01)
        self.assertGreater(shifted(frame(0.0), shift)['error'], 0.0,
                           'should be steering back to the left')


class AxisJumpTest(unittest.TestCase):
    """The finder changes which lane it measures when the divider goes."""

    def settled_in_the_bay(self):
        change = LaneChange()
        run(change, 60, places=[(0.0, 1.2)])
        return change

    def test_the_axis_moving_moves_everything_with_it(self):
        change = self.settled_in_the_bay()
        run(change, 2)
        # The divider goes and the finder locks onto the bay: error falls a
        # whole lane in one frame while the car has not moved.
        change.update(frame(0.0, divider=False), scan(0.0), 1 / HZ, SPEED)
        self.assertEqual(change.jumps, 1)
        self.assertAlmostEqual(change.home, -LANE, delta=0.01)
        # Still asking to be a lane left of where the finder now measures.
        self.assertLess(change.shift, 0.05)

    def test_a_dropped_line_is_not_an_axis_change(self):
        change = self.settled_in_the_bay()
        run(change, 2)
        # Same size of jump, but the divider is still there, so this is the
        # finder refitting the lane from one line and the controller holds.
        change.update(frame(0.0), scan(0.0), 1 / HZ, SPEED)
        self.assertEqual(change.jumps, 0)
        self.assertEqual(change.home, 0.0)

    def test_a_blind_frame_does_not_count_as_a_jump(self):
        change = self.settled_in_the_bay()
        run(change, 2)
        change.update(frame(0.0, valid=False), scan(0.0), 1 / HZ, SPEED)
        change.update(frame(LANE, divider=False), scan(LANE), 1 / HZ, SPEED)
        self.assertEqual(change.jumps, 0)


class TrackTest(unittest.TestCase):
    """The whole thing, driven down the simulated bottom straight."""

    @classmethod
    def setUpClass(cls):
        global avoid
        from sim import avoid

    def drive(self, layout):
        import contextlib
        import io
        import tempfile
        obstacles = avoid.LAYOUTS[layout]
        with tempfile.TemporaryDirectory() as folder:
            where = (True if obstacles is avoid.OBSTACLES
                     else avoid.layout_file(obstacles, folder))
            with contextlib.redirect_stdout(io.StringIO()):
                return avoid.drive(seconds=20.0, quiet=True,
                                   obstacles=obstacles, vehicles=where)

    def check(self, layout, *, changes=None):
        path, states, gaps, change, errors = self.drive(layout)
        level = [(name, gap) for name, _, _, gap, frames in gaps if frames]
        self.assertTrue(level, 'never drew level with anything')
        for name, gap in level:
            self.assertGreaterEqual(gap, avoid.WIDTH,
                                    f'{layout}: hit {name}, centres {gap:.3f} m apart')
        self.assertEqual(avoid.off_track(path), 0.0,
                         f'{layout}: outside the loop after the bay stopped being painted')
        self.assertTrue(avoid.verdict_of(path, gaps), f'{layout}: failed')
        if changes is not None:
            self.assertEqual(change.changes, changes)
        return path, change

    def test_the_layout_the_diagram_shows(self):
        self.check('drawn', changes=2)

    def test_the_same_two_cars_with_the_lanes_swapped(self):
        # Nothing in the driving code knows where they are, so a different
        # draw has to work with no change to anything but the fixtures.
        self.check('swapped')

    def test_two_in_the_loop_lane_one_after_the_other(self):
        """One move out, stay in the bay past both, then come home.

        changes counts 2 because the homeward move passes through `changing` for
        13 frames on its way to `leaving`; the car does not weave between the
        two obstacles, which is what the state counts show (hold 102, leaving 33,
        changing 13, waiting 2). It counted 1 while the URDF carried the CAD
        camera tilt and the car reached `leaving` straight out of `hold`. Every
        safety figure improved when the camera took its measured angle and
        BirdsEye.near came down to match: the far car is cleared by 174 mm
        rather than 56, and worst command-to-car lag is 0.670 m rather than
        10.897. The assertions above are the ones that say the car was safe;
        this number is state machine bookkeeping.

        The rejoin lands 0.182 m off the lane centre at the harness's byte 110,
        just outside the 0.165 half lane. That figure is where the ramp happens
        to finish rather than a trend: over bytes 105 to 117 it wanders between
        0.146 and 0.196 with no slope, and touching the lane carries no penalty.
        What does have a cliff is the distance the manoeuvre needs; sim/avoid.py
        documents it.
        """
        self.check('same lane', changes=2)

    def test_full_speed_still_does_not_fit_inside_the_painted_bay(self):
        """The manoeuvre is limited by distance, and 119 is past the limit.

        Not a regression: the lane change behaves the same at a given ground
        speed as it always did. Measuring the car on 2026-12-30 moved byte 119
        from an untested 0.929 m/s to 2.153 m/s, and the bay, painted only to
        x 2.605, has no room at that speed.

        Measured again on 2026-12-31, after obstacles started being placed
        across the lane rather than across the car, on the `same lane` draw:

            byte 110   rejoins 0.177 m off the loop lane centre, on the mat
            byte 114   0.172 m, on the mat
            byte 117   0.162 m, on the mat      <- last one that fits
            byte 118   0.197 m, 3.5 mm off the line
            byte 119   1.49 m off the mat

        So the ceiling is where it was. What did change is the shape of the
        failure at 119: the car used to carry on down the bay and rejoin past
        x 3.0, and now it leaves the mat instead.

        Measured a third time the same day, once `name_drift` stopped a lone
        line from moving the name memory a half lane in one frame:

            byte 110   rejoins 0.177 m off the loop lane centre, on the mat
            byte 117   0.162 m, on the mat      <- still the last one that fits
            byte 118   0.197 m, 3 mm off the line
            byte 119   rejoins 1.433 m off, back on the mat

        The ceiling has not moved: 117 fits with the same 0.162 m it always
        did, 119 is still refused. The shape at 119 went back to the rejoin it
        had before, so `home_at` is the measure that says something about that
        run again and `off_track` is the one that does not.

        Recorded so that raising the harness or the vehicle speed cannot quietly
        reintroduce it.
        """
        import contextlib
        import io
        import tempfile
        obstacles = avoid.LAYOUTS['same lane']
        with tempfile.TemporaryDirectory() as folder:
            where = avoid.layout_file(obstacles, folder)
            with contextlib.redirect_stdout(io.StringIO()):
                fast, _, fast_gaps, _, _ = avoid.drive(
                    seconds=20.0, speed=119, quiet=True,
                    obstacles=obstacles, vehicles=where)
                fits, _, fits_gaps, _, _ = avoid.drive(
                    seconds=20.0, speed=117, quiet=True,
                    obstacles=obstacles, vehicles=where)
        self.assertGreater(avoid.home_at(fast), 1.0)
        self.assertFalse(avoid.verdict_of(fast, fast_gaps))
        # And the last byte that does fit still fits, so the test is about a
        # ceiling and not about the manoeuvre having stopped working.
        self.assertEqual(avoid.off_track(fits), 0.0)
        self.assertTrue(avoid.verdict_of(fits, fits_gaps))

    def test_an_empty_straight_is_driven_straight_down_the_middle(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            path, states, gaps, change, errors = avoid.drive(
                seconds=20.0, quiet=True, vehicles=False)
        self.assertEqual(change.changes, 0)
        self.assertEqual(avoid.off_track(path), 0.0)
        # The control for every other run here: this is the lane following
        # on its own, with the controller holding a zero offset throughout.
        self.assertLess(avoid.home_at(path), 0.08)


if __name__ == '__main__':
    unittest.main()


class BayMemoryTest(unittest.TestCase):
    """A bay that stopped being visible is not a bay that emptied.

    The lidar sees a parked car as its own lidar housing, about 7 cm across,
    and loses it once it is inside `nearest` or past the edge of the forward
    cone. Nose to tail that happens with the two cars still side by side, so
    the slot goes quiet while it is at its most occupied.
    """

    def blocked_bay(self, **kw):
        """Loop lane blocked far ahead, bay blocked close up: wait, do not move."""
        change = LaneChange(**kw)
        run(change, 12, places=((0.0, 2.4), (LANE, 0.25)))
        return change

    def test_it_waits_while_both_slots_are_taken(self):
        change = self.blocked_bay()
        self.assertEqual(change.target, 0.0)
        self.assertEqual(change.changes, 0)

    def test_the_bay_going_quiet_does_not_open_it(self):
        """The near car vanishes; the controller must not turn into it."""
        change = self.blocked_bay()
        run(change, 6, places=((0.0, 2.2),))
        self.assertEqual(change.target, 0.0)
        self.assertEqual(change.changes, 0)

    def test_it_goes_once_the_bay_has_read_clear_far_enough(self):
        change = self.blocked_bay()
        run(change, 2 + math.ceil(change.commit / STEP), places=((0.0, 2.0),))
        self.assertAlmostEqual(change.target, LANE)
        self.assertEqual(change.changes, 1)

    def test_an_empty_bay_is_available_from_the_first_frame(self):
        """Nothing has been seen in it, so the memory must not hold the car
        out of it: bay_clear_since starts at infinity, not at zero."""
        change = LaneChange()
        run(change, 6, places=((0.0, 2.0),))
        self.assertAlmostEqual(change.target, LANE)
        self.assertEqual(change.changes, 1)

    def test_being_in_the_bay_already_is_not_moving_into_it(self):
        """Arrived, not on the way: the gate must not drag the car home.

        Long enough for the change to finish. Mid-change with the bay busy is
        a different question and AbortTest asks it.
        """
        change = LaneChange()
        run(change, 40, places=((0.0, 2.0),))
        self.assertAlmostEqual(change.shift, LANE, delta=1e-6)
        run(change, 4, places=((0.0, 1.2), (LANE, 0.25)))
        self.assertAlmostEqual(change.target, LANE)

    def test_the_memory_resets_every_time_the_bay_reads_busy(self):
        change = self.blocked_bay()
        run(change, 4, places=((0.0, 2.2),))
        part = change.bay_clear_since
        self.assertGreater(part, 0.0)
        run(change, 1, places=((0.0, 2.1), (LANE, 0.25)))
        self.assertEqual(change.bay_clear_since, 0.0)


class AbortTest(unittest.TestCase):
    """A change into a slot that turns out to be taken is given up on.

    Finishing it leaves the car across both lanes, and there the finder has no
    axis worth the name: every obstacle reads as dead ahead, the brake comes on
    for something that is really in the other lane, and the car sits between
    the two until the clock runs out. That is the `swapped` draw.
    """

    def leaving_home(self):
        """Home blocked, bay clear: the car starts moving over."""
        change = LaneChange()
        run(change, 6, places=((0.0, 2.0),))
        self.assertAlmostEqual(change.target, LANE)
        self.assertGreater(change.shift, 0.0)
        self.assertLess(change.shift, LANE)      # still on its way
        return change

    def test_it_turns_back_when_the_bay_fills_mid_change(self):
        change = self.leaving_home()
        run(change, 6, places=((0.0, 1.6), (LANE, 0.25)))
        self.assertAlmostEqual(change.target, 0.0)

    def test_it_stays_put_once_the_change_has_finished(self):
        """Arrived is not mid-change: there is nothing to abort any more."""
        change = LaneChange()
        run(change, 40, places=((0.0, 2.0),))
        self.assertAlmostEqual(change.shift, LANE, delta=1e-6)
        run(change, 6, places=((0.0, 1.6), (LANE, 0.25)))
        self.assertAlmostEqual(change.target, LANE)

    def test_a_clear_bay_does_not_abort_anything(self):
        change = self.leaving_home()
        run(change, 10, places=((0.0, 1.6),))
        self.assertAlmostEqual(change.target, LANE)
