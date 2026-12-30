"""Synthetic colour and replay checks without any field recordings."""
import csv
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from sim.rl import cone_vision, mission_replay


def frame(hue):
    hsv = np.zeros((480, 640, 3), np.uint8)
    cv2.fillConvexPoly(hsv, np.array([(170, 105), (132, 270), (208, 270)]), (hue, 218, 207))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class MissionReplayTest(unittest.TestCase):
    def test_field_band_is_opt_in_and_does_not_change_red_or_lime(self):
        for hue, before, after in [(44, 1, 1), (56, 0, 1), (58, 0, 1), (68, 0, 0), (4, 0, 0)]:
            image = frame(hue)
            default = cone_vision.observe(image, radians(26.866))
            field = cone_vision.observe(image, radians(26.866), field=True)
            self.assertEqual((default['green'], field['green']), (before, after))
            self.assertEqual(default['red'], hue == 4)
            self.assertEqual(default['red_m'], field['red_m'])
            if before == after:
                self.assertEqual(default, field)

    def test_sequences_split_at_gaps_and_between_runs(self):
        with TemporaryDirectory() as temp:
            folders = [Path(temp)/str(i) for i in range(2)]
            for folder in folders:
                (folder/'frames').mkdir(parents=True)
                with (folder/'frames.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['file', 'seq', 'header_ns', 'status'])
                    for seq, stamp in enumerate((0, 50, 180, 230)):
                        name = f'frames/{seq}.png'
                        self.assertTrue(cv2.imwrite(str(folder/name), frame(56)[:, :, ::-1]))
                        writer.writerow([name, seq, stamp*10**6, 'saved'])
            summary = mission_replay.report(folders, 26.866)
            self.assertEqual(summary['decoded'], 8)
            self.assertEqual(summary['runs'][0]['gaps'], 1)
            self.assertEqual(summary['cues']['green_cone'], dict(frames=0, longest=0))
            self.assertEqual(summary['cues']['green_cone_field'], dict(frames=8, longest=2))
