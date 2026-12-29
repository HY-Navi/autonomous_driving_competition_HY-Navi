"""Synthetic full-lap summaries, without rendering or vehicle I/O."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.rl.surface_report import report


def fixture(values):
    rows = []
    for seed, value in enumerate(values, 900):
        ok = not isinstance(value, str)
        rows.append(dict(domain=dict(seed=seed, floor_rgb=[21, 20, 22], dust=.1),
                         length_m=19.7, gates=5 if ok else 2, lap_s=41 if ok else None,
                         status='complete' if ok else value,
                         min_margin_m=value/1000 if ok else -.002))
    return dict(width=320, requested=len(rows), tested=len(rows), weights=[1, 2, 3, 4, 5],
                seed=900, completed=sum(r['status'] == 'complete' for r in rows), results=rows)


class SurfaceComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.old, self.new, self.out = root/'old', root/'new', root/'comparison'
        self.old.mkdir()
        self.new.mkdir()

    def compare(self, a, b):
        for folder, batch in ((self.old, a), (self.new, b)):
            (folder/'summary.json').write_text(json.dumps(batch), encoding='utf-8')
        return report(self.old, self.new, self.out)

    def test_paired_gains_and_clearance(self):
        a = fixture([12, 10, 5, 'lane_exit', 'vision_lost'])
        b = fixture([9, 15, 'timeout', 25, 'lane_exit'])
        b['results'].reverse()
        self.compare(a, b)
        s = json.loads((self.out/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual([s[k] for k in ('both', 'gained', 'lost', 'neither')], [2, 1, 1, 1])
        self.assertEqual(s['new']['failures'], {'timeout': 1, 'lane_exit': 1})
        self.assertEqual(s['old']['rate'], .6)
        self.assertEqual(s['old']['median_mm'], 10)
        self.assertEqual(s['old']['both_median_mm'], 11)
        self.assertEqual(s['old']['both_worst_mm'], 10)
        self.assertEqual(s['improved_clearance'], 1)
        self.assertEqual(s['reduced_clearance'], 1)
        self.assertAlmostEqual(s['median_delta_mm'], 1)
        self.assertAlmostEqual(s['min_delta_mm'], -3)
        with (self.out/'paired.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]['floor_rgb'], '[21, 20, 22]')
        self.assertAlmostEqual(float(rows[0]['delta_margin_mm']), -3)
        self.assertEqual(rows[2]['delta_margin_mm'], '')

    def test_no_joint_success(self):
        s = self.compare(fixture(['timeout']), fixture([13]))
        self.assertIsNone(s['old']['median_lap_s'])
        self.assertIsNone(s['new']['both_median_mm'])
        self.assertIsNone(s['median_delta_mm'])
        self.assertEqual(s['improved_clearance'], 0)

    def test_mismatches_and_partial_reports_rejected(self):
        for modify in (lambda b: b.update(width=640), lambda b: b.update(completed=1),
                       lambda b: b.update(tested=1), lambda b: b['results'].pop(),
                       lambda b: b['results'][0]['domain'].update(dust=.3),
                       lambda b: b['results'][0]['domain'].update(seed=901),
                       lambda b: b['results'][0]['domain'].pop('floor_rgb'),
                       lambda b: b['results'][0].update(gates=4),
                       lambda b: b['results'][0].update(length_m=19.8)):
            a, b = fixture([1, 2]), fixture([1, 2])
            modify(b)
            with self.assertRaises(ValueError):
                self.compare(a, b)
        self.assertFalse(self.out.exists())
