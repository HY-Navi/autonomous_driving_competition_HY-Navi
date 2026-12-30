"""Camera-only lane comparison on synthetic, partially copied captures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sim.rl import lane_choice_replay as replay


class LaneChoiceReplayTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = self.root/'frames'
        self.frames.mkdir()

    def add(self, seq):
        image = np.full((480, 640, 3), (9, 152, 230), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.frames/f'{seq}.png'), image))

    def test_partial_camera_archive_and_separate_histories(self):
        policy = self.root/'choice.json'
        policy.write_text('{"lane_policy":{"gain":0.1}}')
        indices = (500, 501, 504, 508, 512)
        (self.root/'frames.csv').write_text('seq,status,file\n' + ''.join(
            f'{n},saved,frames/{n}.png\n' for n in indices))
        for n in indices:
            if n != 508:
                self.add(n)

        class Baseline(replay.Driver):
            gain = 0.

            def lane(driver, rgb):
                self.assertEqual(driver.phase, 'lap_1')
                self.assertEqual(rgb.shape, (240, 320, 3))
                np.testing.assert_array_equal(rgb[0, 0], [230, 152, 9])
                return driver.steer + driver.gain

        class Improved(Baseline):
            def __init__(self, *args, lane_policy=None):
                super().__init__(*args)
                self.gain = lane_policy['gain'] if lane_policy else .05

        with patch.object(replay, 'Driver', Baseline), patch.object(replay, 'FusionDriver', Improved):
            run = replay.report([self.root], policy)['runs'][0]
        self.assertEqual((run['listed'], run['local'], run['sampled']), (5, 4, 3))
        self.assertEqual((run['missing'], run['gaps']), (1, 1))
        self.assertEqual(run['code_changes'], dict(baseline_vs_improved=3, baseline_vs_choice=3,
                                                   improved_vs_choice=3))
        self.assertEqual([r['seq'] for r in run['examples']], [500, 504, 512])
        self.assertEqual([r['choice']['rad'] for r in run['examples']], [.1, .2, .1])
        self.assertEqual([r['improved']['rad'] for r in run['examples']], [.05, .1, .05])
        self.assertTrue(all(r['baseline']['rad'] == 0 for r in run['examples']))

    def test_default_comparison_without_trained_candidate(self):
        self.add(500)
        report = replay.report([self.root])
        self.assertIsNone(report['policy'])
        run = report['runs'][0]
        self.assertEqual(set(run['lost']), {'baseline', 'improved'})
        self.assertEqual(set(run['code_changes']), {'baseline_vs_improved'})
        self.assertNotIn('choice', run['examples'][0])

    def test_numbered_images_without_any_logs(self):
        self.add(10)
        self.add(2)
        listed, files = replay.frames(self.frames)
        self.assertEqual(listed, 2)
        self.assertEqual([seq for seq, path in files], [2, 10])
        with self.assertRaisesRegex(ValueError, 'positive stride'):
            replay.replay(self.frames, {}, 0)
        with self.assertRaisesRegex(ValueError, 'No sampled'):
            replay.replay(self.frames, {})
