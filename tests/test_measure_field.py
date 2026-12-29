"""Offline camera-only field profile fixtures with known projected stripe widths."""
import csv
import json
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from sim.rl.adaptive import HEIGHT
from sim.track.build import LINE, PITCH
from src.measure.field import build, colours


def straight(angle=25):
    rgb = np.full((240, 320, 3), [84, 86, 88], np.uint8)
    f = 120 * np.sqrt(3)
    pitch = radians(angle)
    for row in range(120, 240):
        v = (row + .5 - 120) / f
        scale = f * (sin(pitch) + v*cos(pitch)) / HEIGHT
        for side in (-1, 1):
            x = 160 + side * PITCH/2 * scale
            rgb[row, round(x-LINE/2*scale):round(x+LINE/2*scale)] = (232, 231, 228)
    return rgb


class FieldTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def record(self, name, pitch=25, active=None):
        folder = self.root/name
        (folder/'frames').mkdir(parents=True)
        rgb = straight(pitch)
        with (folder/'frames.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['status', 'file', 'width', 'height', 'header_ns'])
            for i in range(10):
                file = f'frames/{i}.png'
                self.assertTrue(cv2.imwrite(str(folder/file), rgb[:, :, ::-1]))
                writer.writerow(['saved', file, 320, 240, i])
        (folder/'capture.json').write_text('{"saved":10}')
        if active is not None:
            (folder/'camera.csv').write_text(f'header_ns,active\n{active},True\n')
        return folder

    def test_multiple_runs_with_optional_camera_csv(self):
        folders = [self.record('a', active=8), self.record('b')]
        profile = build(folders, self.root/'out')
        self.assertEqual(json.loads((self.root/'out/profile.json').read_text()), profile)
        self.assertAlmostEqual(profile['pitch_deg'], 25., delta=.25)
        self.assertEqual(profile['paint_rgb'], [232, 231, 228])
        self.assertEqual(profile['floor_rgb'], [84, 86, 88])
        self.assertEqual([r['pitch_source'] for r in profile['runs']], ['before_active', 'first_20'])
        self.assertEqual([r['used'] for r in profile['runs']], [10, 10])

    def test_reject_colourful_markings_and_flat_frames(self):
        rgb = straight()
        rgb[rgb[:, :, 0] > 100] = [250, 230, 30]
        self.assertIsNone(colours(rgb, radians(25)))
        self.assertIsNone(colours(np.zeros_like(rgb), radians(25)))

    def test_reject_bad_capture_and_incompatible_mounts(self):
        a = self.record('a', active=5)
        with self.assertRaisesRegex(ValueError, '초기 영상'):
            build([a], self.root/'out')
        b = self.record('b')
        with self.assertRaisesRegex(ValueError, '하향각'):
            build([b, self.record('c', pitch=18)], self.root/'out')
        (b/'capture.json').write_text('{"saved":11}')
        with self.assertRaisesRegex(ValueError, 'capture.json'):
            build([b], self.root/'out')
        self.assertFalse((self.root/'out/profile.json').exists())
