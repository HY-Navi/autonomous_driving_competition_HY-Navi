"""Headless smoke tests for the combined track, wheel contact and sensor axes."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

from xml.etree import ElementTree as ET

import numpy as np

from sim import scene, sensor_demo
import mujoco as mj


class SceneTest(unittest.TestCase):
    def test_signal_brightness_changes_only_the_lit_lens(self):
        model, _ = scene.load(signal='red')
        self.assertEqual(scene.lamp_colours(28), scene.lamp_colours(28))
        self.assertNotEqual(scene.lamp_colours(28), scene.lamp_colours(29))
        for seed in (None, 28, 29):
            palette = scene.lamp_colours(seed)
            for state in ('red', 'green', 'off'):
                scene.set_signal(model, state, colours=palette)
                for lamp, (dark, bright) in scene.LAMPS.items():
                    result = model.geom('signal_' + lamp).rgba
                    if lamp != state:
                        np.testing.assert_allclose(result, dark)
                        continue
                    factor = result[:3]/bright[:3]
                    np.testing.assert_allclose(factor, factor[0], rtol=1e-6)
                    self.assertTrue(.75 <= factor[0] <= .93)
                    if seed is None:
                        self.assertAlmostEqual(factor[0], .83)
                    self.assertEqual(result[3], bright[3])

    def test_contact_and_camera(self):
        model, data = scene.load()
        self.assertEqual(scene.wheel_contacts(model, data), {
            f'{axle}_{side}_wheel' for axle in ('front', 'rear') for side in ('left', 'right')
        })
        rgb = scene.camera_rgb(model, data)
        self.assertEqual(rgb.shape, (480, 640, 3))
        row = rgb[420, :, 0]
        self.assertLess(row[320], 70)
        self.assertTrue((row[:320] > 200).any() and (row[320:] > 200).any())

    def test_lidar_mount_and_floor(self):
        model, data = scene.load()
        self.assertTrue(np.isinf(scene.lidar_ranges(model, data)).all())
        laser = data.body('laser')
        self.assertGreater(laser.xmat[0], .999)
        # The front face of a temporary target is one metre from the scanner.
        pos = laser.xpos - (1.05, 0, 0)
        xml = scene.build()
        ET.SubElement(xml.find('worldbody'), 'geom', type='box', size='.05 .1 .1',
                      pos=' '.join(map(str, pos)))
        model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        distances = scene.lidar_ranges(model, data)
        self.assertAlmostEqual(distances[180], 1, places=3)
        self.assertTrue(np.isinf(distances[0]))

    def test_optional_signs_and_switchable_light(self):
        model, data = scene.load(signal='off')
        self.assertTrue(np.isfinite(scene.lidar_ranges(model, data)).any())
        images = {}
        for state in ('off', 'red', 'green'):
            scene.set_signal(model, state)
            images[state] = scene.camera_rgb(model, data).astype(int)
        for state, channel in [('red', 0), ('green', 1)]:
            difference = images[state] - images['off']
            self.assertGreater(np.count_nonzero(difference[:, :, channel] > 100), 30)

    def test_reload_exported_scene(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'scene.xml'
            model, data = scene.load(signal='green', xml_path=path)
            assets = ET.parse(path).findall('.//*[@file]')
            self.assertTrue(assets)
            for asset in assets:
                self.assertFalse(Path(asset.get('file')).is_absolute())
            restored = mj.MjModel.from_xml_path(str(path))
            self.assertEqual(restored.ngeom, model.ngeom)
            self.assertEqual(restored.nu, 4)
            self.assertEqual(restored.ncam, 2)
            replay = mj.MjData(restored)
            mj.mj_step(restored, replay, nstep=scene.HZ // 2)
            mj.mj_forward(restored, replay)
            np.testing.assert_allclose(scene.lidar_ranges(restored, replay),
                                       scene.lidar_ranges(model, data))
            np.testing.assert_array_equal(scene.camera_rgb(restored, replay),
                                          scene.camera_rgb(model, data))

    def test_demo_locates_injected_anomalies(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            path = Path(name)
            sensor_demo.example(path)
            with (path / 'metrics.csv').open() as log:
                records = list(csv.DictReader(log))
            pixel = next(r for r in records if 'pixel_spikes' in r['events'])
            beam = next(r for r in records if 'range_spike' in r['events'])
            delay = next(r for r in records if 'old' in r['events'])
            self.assertEqual((pixel['marker'], pixel['hot_cell']), ('1', 'B3'))
            self.assertEqual((beam['marker'], float(beam['spike_deg'])), ('1', -18))
            self.assertEqual((delay['marker'], float(delay['age_ms'])), ('2', 180))
            for sample in (pixel, beam, delay):
                self.assertTrue((path / sample['snapshot']).is_file())
