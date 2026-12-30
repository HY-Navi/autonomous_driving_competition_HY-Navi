"""The parked car draw harness: its judgement and the scenes it writes."""
import pathlib
import tempfile
import unittest

from sim.avoid import LAYOUTS
from sim.layouts import judge, scenes


def gaps(*clearances):
    """(name, x, y, centre gap, frames alongside) rows, as avoid.clearances."""
    return [(f'obstacle_{i}', 0.0, 0.0, gap, frames)
            for i, (gap, frames) in enumerate(clearances)]


class JudgeTest(unittest.TestCase):
    """Physics decides, not the clearance figure."""

    def test_a_clean_run_passes(self):
        ok, seconds, off, clear = judge([(0, 0, 0)], ['on'] * 300, set(),
                                        gaps((0.30, 5)), limit=90.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(seconds, 10.0)
        self.assertAlmostEqual(clear, 110.0)

    def test_a_contact_fails_however_good_the_gap_looks(self):
        ok, _, _, clear = judge([(0, 0, 0)], ['on'] * 300, {'obstacle_near'},
                                gaps((0.40, 5)), limit=90.0)
        self.assertFalse(ok)
        self.assertGreater(clear, 0.0)

    def test_running_out_of_time_fails(self):
        ok, seconds, _, _ = judge([(0, 0, 0)], ['on'] * 2700, set(),
                                  gaps((0.30, 5)), limit=90.0)
        self.assertFalse(ok)
        self.assertAlmostEqual(seconds, 90.0)

    def test_leaving_the_mat_fails(self):
        """Out past the side, not out past the top: beyond_the_mat lets the
        bay's own strip off, so a pose straight up the middle reads as on."""
        ok, _, off, _ = judge([(99.0, 0.0, 0.0)], ['on'] * 300, set(),
                              gaps((0.30, 5)), limit=90.0)
        self.assertFalse(ok)
        self.assertGreater(off, 0.0)

    def test_a_car_never_drawn_level_with_is_not_counted(self):
        """frames 0 means the run never came alongside it."""
        _, _, _, clear = judge([(0, 0, 0)], ['on'] * 300, set(),
                               gaps((0.30, 5), (0.01, 0)), limit=90.0)
        self.assertAlmostEqual(clear, 110.0)


class ScenesTest(unittest.TestCase):
    def test_every_draw_gets_its_own_file(self):
        """One folder for all of them would leave each pointing at the last."""
        with tempfile.TemporaryDirectory() as folder:
            where = scenes(folder)
            self.assertEqual(set(where), set(LAYOUTS))
            paths = [p for p in where.values() if p is not True]
            self.assertEqual(len(paths), len(set(paths)), paths)
            for path in paths:
                self.assertTrue(pathlib.Path(path).is_file(), path)

    def test_the_drawn_draw_uses_the_scene_already_on_disk(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIs(scenes(folder)['drawn'], True)

    def test_each_file_holds_its_own_draw(self):
        with tempfile.TemporaryDirectory() as folder:
            where = scenes(folder)
            for name, obstacles in LAYOUTS.items():
                if where[name] is True:
                    continue
                text = pathlib.Path(where[name]).read_text(encoding='utf-8')
                for _, x, y, _ in obstacles:
                    self.assertIn(f'{x}', text, (name, x))
                    self.assertIn(f'{y}', text, (name, y))


if __name__ == '__main__':
    unittest.main()
