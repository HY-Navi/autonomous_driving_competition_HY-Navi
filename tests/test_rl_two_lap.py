"""Directed two-lap progress and matched summary integrity without a simulator."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.rl.course import A, B, Lap
from sim.rl.two_report import report
from sim.track.build import CHECKER_X, CENTER_Y, START_Y


class GateTest(unittest.TestCase):
    def test_two_directed_circuits(self):
        lap = Lap(2)
        x, y = CHECKER_X, CENTER_Y
        gates = [((x+.1, START_Y), (x-.1, START_Y)), ((-A-1, y+.1), (-A-1, y-.1)),
                 ((-.1, y-B-1), (.1, y-B-1)), ((A+1, y-.1), (A+1, y+.1))]
        for i in range(9):
            a, b = gates[i % 4]
            self.assertFalse(lap.update(b, a, i+.1))
            self.assertFalse(lap.update(*gates[(i+1) % 4], i+.2))
            self.assertEqual(lap.gate, i)
            self.assertEqual(lap.update(a, b, i+1.), i == 8)
            if i == 4:
                self.assertIsNone(lap.finish)
                self.assertFalse(lap.update(a, b, i+1.05))
                self.assertEqual(lap.gate, 5)
        self.assertTrue(lap.update(*gates[1], 10))
        self.assertEqual((lap.start, lap.finish, lap.gate), (1., 9., 9))
        self.assertEqual(lap.times, list(range(1, 10)))

    def test_invalid_laps(self):
        for n in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                Lap(n)


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.one = self.root/'one'
        self.two = self.root/'two'
        first = dict(domain=dict(seed=23, floor_rgb=[21,25,28]), length_m=19.5,
                     status='complete', gates=5, lap_s=40., total_s=43., min_margin_m=.01)
        self.run = dict(first, gates=9, lap_s=81., total_s=84., laps_requested=2,
                        laps_completed=2, lap_times_s=[40.,41.], lap_min_margin_m=[.01,.012],
                        gate_times_s=[3.,12.,22.,32.,43.,52.,62.,72.,84.])
        self.base = dict(width=320, weights=[.1]*5, seed=23, completed=1,
                         tested=1, requested=1, results=[first])
        self.batch = dict(self.base, laps=2, completed_by_lap=[1,1], results=[self.run])

    def compare(self):
        for folder, data in ((self.one, self.base), (self.two, self.batch)):
            folder.mkdir(exist_ok=True)
            (folder/'summary.json').write_text(json.dumps(data))
        return report(self.one, self.two, self.root)

    def test_timed_laps_skip_approach(self):
        result = self.compare()
        self.assertEqual(result['median_two_lap_s'], 81.)
        self.assertEqual(result['median_total_s'], 84.)
        self.assertEqual(result['median_lap2_min_mm'], 12.)
        with (self.root/'paired.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual(next(csv.DictReader(f))['gate5_s'], '43.0')

    def test_second_lap_failure(self):
        self.batch.update(completed=0, completed_by_lap=[1,0])
        self.run.update(status='lane_exit', gates=6, lap_s=None, total_s=56.,
                        min_margin_m=-.001, laps_completed=1, lap_times_s=[40.],
                        lap_min_margin_m=[.01], gate_times_s=self.run['gate_times_s'][:6])
        result = self.compare()
        self.assertEqual(result['failures_by_lap'], [0,1])
        self.assertIsNone(result['median_two_lap_s'])

    def test_reject_inconsistent_reports(self):
        for owner, field, value in [(self.batch, 'weights', [.2]*5), (self.batch, 'tested', 0),
                                    (self.batch, 'completed_by_lap', [0,1]),
                                    (self.run, 'gates', 5), (self.run, 'lap_times_s', [39.,42.]),
                                    (self.run, 'lap_s', 82.), (self.run, 'domain', {'seed':24}),
                                    (self.base['results'][0], 'total_s', 44.)]:
            previous = owner[field]
            owner[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare()
            owner[field] = previous
