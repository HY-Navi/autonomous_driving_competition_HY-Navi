"""Offline paired racing summaries and invalid pair checks."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.rl.racing_report import report


def row(seed, elapsed=None, overlap=0.):
    return dict(domain=dict(seed=seed, friction=.7, jetson_ticks=1, servo_ticks=seed % 2),
                status='complete' if elapsed else 'unrecovered', radius_m=.9225,
                lap_s=elapsed, overlap_s=overlap, longest_overlap_s=overlap, min_margin_m=.01)


class RacingReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = self.root/'old'
        self.new = self.root/'new'
        self.out = self.root/'report'
        self.pair = ('one', self.old, self.new)

    def save(self, folder, rows, **changes):
        folder.mkdir(exist_ok=True)
        batch = dict(laps=1, nominal_geometry=False, tested=len(rows), policy={'width': 240},
                     completed=sum(r['status'] == 'complete' for r in rows), results=rows)
        batch.update(changes)
        (folder/'summary.json').write_text(json.dumps(batch))

    def test_pairs_match_by_seed_only_successes_contribute_times(self):
        self.save(self.old, [row(3, 16), row(1, 19), row(2, 20)])
        self.save(self.new, [row(1, 17), row(2, 16, .3), row(3, None, 1.05)])
        reverse = ('reverse', self.new, self.old)
        result = report([self.pair, reverse], self.out)
        self.assertEqual(result, json.loads((self.out/'comparison.json').read_text()))
        stats = result['one']
        self.assertEqual(stats['new']['failures'], {'unrecovered': 1})
        self.assertEqual(stats['new']['median_s'], 16.5)
        self.assertEqual(stats['new']['no_overlap_completed'], 1)
        self.assertEqual(stats['new']['max_recovery_s'], .3)
        self.assertEqual(stats['by_delay_ticks']['2']['new_completed'], 1)
        self.assertEqual(stats['paired_median_change_s'], -3.)
        self.assertEqual(result['reverse']['paired_median_change_s'], 3.)
        with (self.out/'paired.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual([x['seed'] for x in rows[:3]], ['1', '2', '3'])
        self.assertEqual(rows[2]['change_s'], '')

    def test_no_joint_finish(self):
        self.save(self.old, [row(1)])
        self.save(self.new, [row(1, 23)])
        stats = report([self.pair], self.out)['one']
        self.assertIsNone(stats['old']['median_s'])
        self.assertIsNone(stats['paired_median_change_s'])

    def test_inconsistent_inputs_rejected_before_writing(self):
        self.save(self.old, [row(1), row(2)])
        shifted = row(2)
        shifted['domain']['friction'] = .71
        for rows, changes in [([row(1)], {}), ([row(1), row(1)], {}),
                              ([row(1), row(3)], {}), ([row(1), shifted], {}),
                              ([row(1), row(2)], {'tested': 3}), ([row(1), row(2)], {'laps': 2})]:
            with self.subTest(rows=rows, changes=changes), self.assertRaises(ValueError):
                self.save(self.new, rows, **changes)
                report([self.pair], self.out)
        self.assertFalse(self.out.exists())
