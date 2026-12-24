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
        for steer, direction in ((80, 1), (85, 1), (95, -1), (100, -1)):
            with self.subTest(steer=steer):
                self.car.reset()
                _, y0, yaw0 = self.car.pose()
                _, y, yaw = self.advance(steer, 98)
                self.assertGreater(direction * math.remainder(yaw - yaw0, math.tau), 0.1)
                self.assertGreater(direction * (y0 - y), 0.02)

    def test_empty_track_preserves_pose(self):
        start = self.car.pose()
        rgb = self.car.track_rgb()
        self.assertEqual(rgb.shape, (1184, 1720, 3))
        self.assertEqual(self.car.pose(), start)
        col = round(860 + start[0] * 200)
        row = round(592 - start[1] * 200)
        # The starting lane should show dark asphalt under the entire cab.
        self.assertLess(rgb[row-6:row+6, col-35:col+10].max(), 70)
