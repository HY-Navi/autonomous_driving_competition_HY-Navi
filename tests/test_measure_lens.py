"""Synthetic pinhole views of the same 10 × 7 chessboard as the printable SVG."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from src.measure import lens


def chess(frame):
    shape = np.indices((7, 10)).sum(axis=0) % 2
    texture = cv2.resize((255*shape).astype(np.uint8), (1000, 700),
                         interpolation=cv2.INTER_NEAREST)
    camera = np.array([[480., 0., 320.], [0., 478., 240.], [0., 0., 1.]])
    corners = np.float32([[-125, -87.5, 0], [125, -87.5, 0],
                          [125, 87.5, 0], [-125, 87.5, 0]])
    rng = np.random.default_rng(frame)
    rot = rng.uniform(-.45, .45, 3)
    trans = rng.uniform([-76., -60., 390.], [76., 60., 580.])
    pts = cv2.projectPoints(corners, rot, trans, camera, None)[0].reshape(4, 2)
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [1000, 0], [1000, 700], [0, 700]]), pts)
    return cv2.warpPerspective(texture, matrix, (640, 480), borderValue=255)


def write(path, pixels):
    cv2.imencode('.png', pixels)[1].tofile(path)


class CalibrationTest(unittest.TestCase):
    def test_svg(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'board.svg'
            lens.board(path)
            svg = ET.parse(path).getroot()
            self.assertEqual(svg.attrib['width'], '297mm')
            self.assertEqual(len(svg), 36)
            self.assertEqual(svg[1].attrib['width'], '25')

    def test_calibration_and_ignored_files(self):
        with TemporaryDirectory() as name:
            folder = Path(name)/'장면'
            frames = folder/'frames'
            frames.mkdir(parents=True)
            for n in range(20):
                write(frames/f'{n:03}.png', chess(n))
            (frames/'empty.png').touch()
            result = lens.fit(folder)
            self.assertGreaterEqual(result['used'], lens.MIN_VIEWS)
            self.assertEqual((result['width'], result['height']), (640, 480))
            self.assertLess(result['rms_px'], .6)
            self.assertAlmostEqual(result['K'][0][0], 480., delta=18.)
            self.assertEqual(len(result['dist']), 5)
            self.assertTrue((folder/'lens/undistorted.png').is_file())
            self.assertIn('unreadable', (folder/'lens/views.csv').read_text(encoding='utf-8-sig'))
            saved = json.loads((folder/'lens/calibration.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['used'], result['used'])
            with self.assertRaises(ValueError):
                lens.fit(folder)

    def test_refuse_repeats_and_mixed_sizes(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            single = chess(0)
            for n in range(12):
                write(folder/f'{n:03}.png', single)
            with self.assertRaisesRegex(ValueError, '자세'):
                lens.fit(folder)
            self.assertFalse((folder/'lens/calibration.json').exists())
            write(folder/'001.png', single[::2, ::2])
            with self.assertRaisesRegex(ValueError, '해상도'):
                lens.fit(folder)
