"""The lidar obstacle finder, on made up scans and on the simulated track."""
import math
import unittest

import numpy as np

from src.perception.obstacle import Obstacle, ObstacleFinder, count_seen


AHEAD = 180             # /scan index straight ahead in a 360 beam scan
LANE = 0.365            # centre to centre of the two lanes on the bottom straight


def scan(beams=()):
    """A 360 beam scan of empty air, with the given indices set to a range.

    beams: {index: range in metres}.
    """
    ranges = [math.inf] * 360
    for index, value in dict(beams).items():
        ranges[int(index)] = value
    return ranges


class PointTest(unittest.TestCase):
    def test_empty_air_has_no_obstacles(self):
        self.assertEqual(ObstacleFinder().find(scan()), [])

    def test_straight_ahead_is_index_180(self):
        found = ObstacleFinder().find(scan({AHEAD: 2.0}))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].distance, 2.0, places=3)
        self.assertAlmostEqual(found[0].offset, 0.0, places=6)
        self.assertEqual(found[0].beams, 1)

    def test_left_is_positive_and_right_is_negative(self):
        finder = ObstacleFinder()
        left = finder.find(scan({AHEAD + 20: 2.0}))[0]
        right = finder.find(scan({AHEAD - 20: 2.0}))[0]
        self.assertGreater(left.offset, 0.6)
        self.assertLess(right.offset, -0.6)
        self.assertAlmostEqual(left.offset, -right.offset, places=6)
        self.assertAlmostEqual(left.distance, right.distance, places=6)

    def test_the_rear_half_of_the_scan_is_ignored(self):
        # Index 0 is the car's own tail. An obstacle being overtaken sits there
        # and must not pull the car back into the lane it has just left.
        self.assertEqual(ObstacleFinder().find(scan({0: 0.5, 10: 0.5, 350: 0.5})), [])

    def test_bad_returns_are_dropped(self):
        ranges = scan({AHEAD: 2.0})
        ranges[AHEAD - 4] = float('nan')
        ranges[AHEAD - 3] = 0.0
        ranges[AHEAD - 2] = -1.0
        ranges[AHEAD - 1] = 0.05        # inside the bumper
        ranges[AHEAD + 1] = 11.0        # past the window
        found = ObstacleFinder().find(ranges)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].beams, 1)

    def test_a_short_scan_is_refused(self):
        with self.assertRaises(ValueError):
            ObstacleFinder().find([1.0] * 4)


class ClusterTest(unittest.TestCase):
    def test_neighbouring_beams_make_one_obstacle(self):
        found = ObstacleFinder().find(scan({AHEAD - 1: 1.0, AHEAD: 1.0, AHEAD + 1: 1.0}))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].beams, 3)
        self.assertAlmostEqual(found[0].distance, 1.0, places=3)
        self.assertLess(found[0].spread, 0.05)

    def test_two_cars_abreast_stay_apart(self):
        # One in each lane, both 1.5 m off: 0.365 m apart, far more than the gap.
        bearing = math.asin(LANE / 1.5)
        side = AHEAD + round(math.degrees(bearing))
        found = ObstacleFinder().find(scan({AHEAD: 1.5, side: 1.5}))
        self.assertEqual(len(found), 2)
        # Sorted by how far ahead they are, not by slant range, so the one off
        # to the side comes first: at the same range it is nearer the bumper.
        offsets = sorted(o.offset for o in found)
        self.assertAlmostEqual(offsets[0], 0.0, places=6)
        self.assertAlmostEqual(offsets[1], LANE, delta=0.03)

    def test_the_far_half_of_a_split_cluster_is_not_merged(self):
        found = ObstacleFinder().find(scan({AHEAD: 1.0, AHEAD + 1: 3.0}))
        self.assertEqual([o.beams for o in found], [1, 1])


class BlockingTest(unittest.TestCase):
    def test_the_next_lane_over_is_not_blocking(self):
        finder = ObstacleFinder()
        bearing = math.asin(LANE / 2.0)
        side = AHEAD + round(math.degrees(bearing))
        self.assertIsNone(finder.blocking(scan({side: 2.0})))

    def test_dead_ahead_is_blocking(self):
        found = ObstacleFinder().blocking(scan({AHEAD: 2.0}))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found.distance, 2.0, places=3)

    def test_the_nearest_one_in_the_path_wins(self):
        found = ObstacleFinder().blocking(scan({AHEAD: 3.0, AHEAD + 1: 1.2}))
        self.assertAlmostEqual(found.distance, 1.2, places=2)

    def test_a_short_horizon_hides_the_far_one(self):
        finder = ObstacleFinder()
        self.assertIsNone(finder.blocking(scan({AHEAD: 3.0}), reach=1.5))
        self.assertIsNotNone(finder.blocking(scan({AHEAD: 3.0})))


class SeenTest(unittest.TestCase):
    def test_a_steady_obstacle_builds_a_count(self):
        state = None
        for distance in (2.00, 1.96, 1.92, 1.88):
            state = count_seen(state, Obstacle(distance, 0.0, 0.0, 1, 0.0))
        self.assertEqual(state[0], 4)

    def test_a_dropped_frame_resets(self):
        state = count_seen(None, Obstacle(2.0, 0.0, 0.0, 1, 0.0))
        self.assertIsNone(count_seen(state, None))

    def test_a_jump_restarts_the_count(self):
        state = count_seen(None, Obstacle(2.0, 0.0, 0.0, 1, 0.0))
        state = count_seen(state, Obstacle(0.8, 0.0, 0.0, 1, 0.0))
        self.assertEqual(state[0], 1)


class TrackTest(unittest.TestCase):
    """Real scans from the simulator, at the 26 cm plane, on the real layout."""

    LANE_1, LANE_2 = -1.720, -2.085

    @classmethod
    def setUpClass(cls):
        global mj, scene
        import mujoco as mj
        from sim import scene

    def ranges(self, x, y, **flags):
        model, data = scene.load(x, y, 0.0, **flags)       # yaw 0 is +x, the way traffic runs
        mj.mj_forward(model, data)
        return scene.lidar_ranges(model, data)

    def test_the_bare_track_reflects_nothing(self):
        # No paint, sign or light reaches 26 cm, so there is no clutter to filter.
        for x in (-2.5, -1.0, 0.0, 1.5):
            self.assertEqual(ObstacleFinder().find(self.ranges(x, self.LANE_1)), [])

    def test_the_obstacle_in_our_lane_blocks_us(self):
        finder = ObstacleFinder()
        for x, expected in ((-3.0, 1.88), (-2.5, 1.38), (-2.0, 0.88)):
            found = finder.blocking(self.ranges(x, self.LANE_1, vehicles=True))
            self.assertIsNotNone(found, f'nothing seen from x {x}')
            # The housing is 14.5 cm ahead of the obstacle's axle midpoint and
            # ours the same ahead of us, so the two offsets cancel.
            self.assertAlmostEqual(found.distance, expected, delta=0.06)
            self.assertAlmostEqual(found.offset, 0.0, delta=0.03)

    def test_from_the_passing_lane_the_same_car_is_off_to_the_left(self):
        found = ObstacleFinder().blocking(self.ranges(-3.0, self.LANE_2, vehicles=True))
        self.assertIsNone(found, 'it is in the other lane, not in our path')
        seen = ObstacleFinder().find(self.ranges(-3.0, self.LANE_2, vehicles=True))
        self.assertTrue(seen)
        self.assertAlmostEqual(seen[0].offset, LANE, delta=0.05)

    def test_both_cars_are_seen_from_far_enough_back(self):
        far = ObstacleFinder(reach=6.0)
        seen = far.find(self.ranges(-3.0, self.LANE_1, vehicles=True))
        self.assertEqual(len(seen), 2)
        near, other = seen
        self.assertAlmostEqual(near.offset, 0.0, delta=0.03)
        self.assertAlmostEqual(other.offset, -LANE, delta=0.06)
        self.assertGreater(other.distance - near.distance, 2.0)

    def test_the_infield_cones_are_not_mistaken_for_a_car(self):
        # 21 cones stand in the infield through the whole of lap 2. They give
        # 10 to 16 returns from the bottom straight, all of them abeam.
        finder = ObstacleFinder()
        for x in (-2.6, -2.0, 0.0, 1.0, 2.0):
            self.assertIsNone(finder.blocking(self.ranges(x, self.LANE_1, cones=True)),
                              f'a cone read as a blocking car from x {x}')

    def test_cones_and_cars_together_still_leave_the_car_blocking(self):
        found = ObstacleFinder().blocking(
            self.ranges(-2.5, self.LANE_1, cones=True, vehicles=True))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found.distance, 1.38, delta=0.06)


if __name__ == '__main__':
    unittest.main()
