"""Synthetic straight-edge images and ROS metadata. No ROS or device I/O."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.measure.intrinsics import check_info, export_info, fit, main
from src.measure.latency import Timing


class IntrinsicsTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(width=640, height=480, k=[450,0,320,0,450,240,0,0,1],
                         distortion_model='plumb_bob', roi=[0,0,0,0], d=[-.08,0.,0.,0.,0.])

    def test_export(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/'frames').mkdir()
            cv2.imwrite(str(root/'frames/001.png'), np.zeros((480,640,3), np.uint8))
            (root/'camera_info.json').write_text(json.dumps(self.info))
            out = root/'lens'
            result = export_info(root, out)
            self.assertEqual(result['K'][0][0], 450)
            self.assertEqual(result['dist'][0], -.08)
            self.assertTrue((out/'calibration.json').is_file())
            self.assertTrue((out/'camera_info_preview.png').is_file())
            with self.assertRaises(ValueError):
                export_info(root, out)

    def test_reject(self):
        for bad in [dict(width=320), dict(k=[0.]*9), dict(d=[1,2,3,4]),
                    dict(distortion_model='equidistant'), dict(d=[float('nan')]*5),
                    dict(roi=dict(x_offset=8))]:
            with self.assertRaises(ValueError):
                check_info(dict(self.info, **bad), (640,480))

    def test_edge_model(self):
        for k1 in (-.12, .10):
            lines = []
            for i, off in enumerate((-220., 200., -145., 112., -192., 150.)):
                p = np.column_stack([np.full(10,off), np.linspace(-190.,190.,10)])
                if i % 2:
                    p = p[:,::-1]
                raw = p*(1 + k1*np.sum((p/450)**2,axis=1,keepdims=True)) + [319.5,239.5]
                lines.append(dict(file=str(i//2), points=raw.tolist()))
            result, _ = fit(lines, (640,480), 450.)
            self.assertAlmostEqual(result['k1_if_assumed_focal_correct'], k1, places=4)
            self.assertLess(result['validation_after_px'], .01)
            self.assertNotIn('K', result)
            self.assertEqual(result['held_out_lines'], 2)
            self.assertIsNone(fit(lines, (640,480))[0]['k1_if_assumed_focal_correct'])

    def test_reject_central_lines(self):
        lines = [dict(file=str(i), points=[[320, 40*y] for y in range(7)]) for i in range(5)]
        with self.assertRaises(ValueError):
            fit(lines, (640,480))

    def test_no_info_to_straight_edges(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/'frames').mkdir()
            items = []
            for i, offset in enumerate((-220., 200., -145., 112., -192., 150.)):
                p = np.column_stack([np.full(10, offset), np.linspace(-190., 190., 10)])
                raw = p*(1-.12*np.sum((p/450)**2, axis=1, keepdims=True)) + [319.5,239.5]
                path = root/'frames'/f'{i}.png'
                img = np.zeros((480,640,3), np.uint8)
                cv2.polylines(img, [np.int32(raw)], False, (255,255,255), 3)
                cv2.imencode('.png', img)[1].tofile(path)
                items.append(dict(file=path.name, points=raw.tolist()))
            error = StringIO()
            with patch('sys.argv', ['intrinsics', 'info', name]), redirect_stderr(error):
                with self.assertRaises(SystemExit):
                    main()
            self.assertIn('src.measure.intrinsics lines', error.getvalue())
            marks = root/'points.json'
            marks.write_text(json.dumps(items))
            with patch('sys.argv', ['intrinsics', 'lines', name, '--marks', str(marks)]), redirect_stdout(StringIO()):
                main()
            partial = root/'lens/line_fit.json'
            result = json.loads(partial.read_text(encoding='utf-8'))
            self.assertIsNone(result['k1_if_assumed_focal_correct'])
            self.assertLess(result['validation_after_px'], .01)
            self.assertTrue((root/'lens/line_preview.png').exists())
            self.assertFalse((root/'lens/calibration.json').exists())
            with self.assertRaisesRegex(ValueError, '전체 보정값'):
                Timing(calibration=partial)
