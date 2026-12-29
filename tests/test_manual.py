"""Exercise the keyboard practice vehicle without a display or physical vehicle."""
import math
import unittest

from sim.manual import PracticeCar


class PracticeCarTest(unittest.TestCase):
    def setUp(self):
        self.car = PracticeCar()
        self.addCleanup(self.car.close)

    def advance(self, steer, speed, frames=30):
        for _ in range(frames):
            self.car.step(steer, speed)
        return self.car.pose()

    def test_forward_brake_and_reset(self):
        start = self.car.pose()
        # The car starts on the top straight facing negative X.
        x, y, _ = self.advance(90, 98)
        self.assertAlmostEqual(start[0] - x, 0.28, delta=0.05)
        self.assertAlmostEqual(y, start[1], delta=0.01)
        stopped = self.advance(90, 90, 15)
        self.assertLess(abs(stopped[0] - x), 0.08)
        self.assertLess(math.dist(stopped[:2], self.advance(90, 90)[:2]), 0.002)
        self.car.reset()
        self.assertEqual(self.car.pose(), start)

    def test_both_turns(self):
        """Each byte turns the right way, and a bigger offset turns harder.

        The floor is only "it clearly turned". It used to be 0.1 rad, which was
        calibrated against a steering scale 2.2 times too strong: byte 85 is five
        units from centre, so under one degree per byte it is a five degree turn,
        and a second of it is 0.089 rad by the bicycle model. The ordering check
        below is what actually guards the mapping, and unlike a magnitude floor
        it does not quietly pass if the scale changes again.
        """
        turns = {}
        for steer, direction in ((80, 1), (85, 1), (95, -1), (100, -1)):
            with self.subTest(steer=steer):
                self.car.reset()
                _, y0, yaw0 = self.car.pose()
                _, y, yaw = self.advance(steer, 98)
                turns[steer] = direction * math.remainder(yaw - yaw0, math.tau)
                self.assertGreater(turns[steer], 0.05)
                self.assertGreater(direction * (y0 - y), 0.02)
        self.assertGreater(turns[80], turns[85])
        self.assertGreater(turns[100], turns[95])

    def test_empty_track_preserves_pose(self):
        start = self.car.pose()
        rgb = self.car.track_rgb()
        self.assertEqual(rgb.shape, (1184, 1720, 3))
        self.assertEqual(self.car.pose(), start)
        col = round(860 + start[0] * 200)
        row = round(592 - start[1] * 200)
        # The starting lane should show dark asphalt under the entire cab.
        self.assertLess(rgb[row-6:row+6, col-35:col+10].max(), 70)
