"""Drive the local keyboard simulator without opening a desktop window."""
import math
import unittest

from sim.manual import PracticeKeys
from sim.rl.course import A, B, R
from sim.track.build import BLACK, CENTER_Y
from sim.wasd import Display, HEIGHT, Practice, VIEWS, WIDTH


class KeyboardTest(unittest.TestCase):
    def test_hold_release_and_focus_loss(self):
        keys = PracticeKeys()
        self.assertEqual(keys.command(), (90, 90))
        keys.press('w')
        keys.press('a')
        self.assertEqual(keys.command(), (83, 98))
        keys.press('d')
        self.assertEqual(keys.command(), (90, 98))
        keys.release('a')
        self.assertEqual(keys.command(), (97, 98))
        keys.release('w')
        self.assertEqual(keys.command(), (97, 90))
        keys.clear()
        self.assertEqual(keys.command(), (90, 90))

    def test_stop_requires_a_fresh_press(self):
        for stop in ('s', 'space'):
            keys = PracticeKeys()
            keys.press('w')
            keys.press(stop)
            keys.press('d')
            self.assertEqual(keys.command(), (90, 90))
            keys.release(stop)
            keys.press('w')  # Keyboard auto-repeat
            self.assertEqual(keys.command(), (90, 90))
            keys.release('w')
            keys.press('w')
            self.assertEqual(keys.command(), (90, 98))


class WasdTest(unittest.TestCase):
    def setUp(self):
        self.practice = Practice()
        self.addCleanup(self.practice.car.close)

    def test_keys_move_turn_and_stop(self):
        p = self.practice
        for turn, side in (('a', -1), ('d', 1)):
            p.reset()
            x0, y0, _ = p.car.pose()
            p.keys.press('w')
            p.keys.press(turn)
            for _ in range(45):
                p.step()
            x, y, _ = p.car.pose()
            self.assertLess(x, x0 - .3)
            self.assertGreater((y - y0) * side, .03)
            p.keys.press('space')
            p.keys.release('space')
            for _ in range(20):
                p.step()
            self.assertEqual(p.keys.command(), (90, 90))
            self.assertLess(abs(p.car.data.qvel[0]), .01)

    def test_mat_edge_and_reset(self):
        p = self.practice
        p.keys.press('w')
        for _ in range(600):
            p.step()
        self.assertTrue(p.at_edge)
        self.assertEqual(p.keys.command(), (90, 90))
        self.assertGreater(p.car.pose()[0], -4.25)
        p.reset()
        self.assertFalse(p.at_edge)
        self.assertEqual(p.distance, 0)
        self.assertFalse(p.trail)
        self.assertAlmostEqual(p.car.pose()[0], .6, places=3)

    def test_first_corner_with_continuous_left_input(self):
        p = self.practice
        p.keys.press('w')
        for _ in range(400):
            p.step()
            if p.car.pose()[0] <= -A:
                break
        p.keys.press('a')
        floor = p.car.model.geom('flat_floor').id
        for _ in range(161):
            p.step()
            x, y, yaw = p.car.pose()
            self.assertAlmostEqual(math.hypot(x + A, y - CENTER_Y - B), R, delta=.05)
            # Distance to the corner centre, clamped at the two straight sections.
            for contact in p.car.data.contact:
                if floor in contact.geom:
                    cx, cy = contact.pos[:2]
                    r = math.hypot(max(-cx - A, 0), max(cy - CENTER_Y - B, 0))
                    self.assertLess(abs(r-R), BLACK/2, f'tire outside black lane at {cx}, {cy}')
        self.assertAlmostEqual(yaw, -math.pi / 2, delta=.08)

    def test_switch_view_while_moving(self):
        p = self.practice
        display = Display(p)
        self.addCleanup(display.renderer.close)
        p.keys.press('w')
        for _ in range(10):
            p.step()
        views = []
        for p.view in range(len(VIEWS)):
            image = display.frame()
            self.assertEqual(image.size, (WIDTH, HEIGHT))
            views.append(image.crop((150, 150, 550, 550)).tobytes())
        self.assertEqual(len(set(views)), len(VIEWS))
        self.assertGreater(len(p.trail), 1)
