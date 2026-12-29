"""Verify that the saved controller comes from validation, including early peaks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.rl.surface_export import ROOT, export


class SurfaceExportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.selected = self.root/'selected.json'
        weights = json.loads((ROOT/'policy_stress.json').read_text())['weights']
        self.history = [dict(epoch=i, steps=1000*(i+1), passed=10, score=score,
                             weights=[*weights[:4], weights[-1]+i/10],
                             train_domains=list(range(100000+8*i, 100008+8*i)) if i else [])
                        for i, score in enumerate((302., 325., 315.))]
        best = dict(self.history[1], domain='surface', epochs=2,
                    validation_seeds=list(range(170000, 170010)))
        best.pop('train_domains')
        (self.root/'policy.json').write_text(json.dumps(best))

    def write(self):
        (self.root/'history.json').write_text(json.dumps(self.history))
        return export(self.root, self.selected)

    def test_distinct_last_and_best(self):
        result = self.write()
        self.assertEqual(result['training_rollouts'], 32)
        self.assertEqual(result['validation_rollouts'], 30)
        self.assertEqual(json.loads(self.selected.read_text())['weights'], self.history[1]['weights'])
        self.assertEqual(json.loads((self.root/'final.json').read_text())['weights'], self.history[2]['weights'])

    def test_reject_incomplete_or_wrong_domain(self):
        self.history[1]['train_domains'][0] = 180001
        with self.assertRaises(ValueError):
            self.write()
        self.history.pop()
        with self.assertRaises(ValueError):
            self.write()
        self.assertFalse(self.selected.exists())
