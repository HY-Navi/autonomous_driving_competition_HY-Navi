"""Synthetic onboard frames and serial logs. No devices or GUI."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from src.measure import gates


class GatesTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recording = self.root/'frames.csv'
        self.recording.write_text('seq,status,rx_ns,height,width,file\n' + ''.join(
            f'{2*i},saved,{(100+i*100)*10**6},240,320,f{i}.png\n' for i in range(8)))
        self.args = SimpleNamespace(distance_m=.25, speed=94, row=180, latency_ms=10,
                                    jitter_ms=5, motor=self.root/'motor.csv')
        self.args.motor.write_text('event,before_ns,after_ns,steer,speed\n' + ''.join(
            f'write,{t*10**6},{t*10**6+1000},90,94\n' for t in range(0, 901, 30)))
        self.rows = gates.frames(self.root, self.args.row)

    def test_sequence_and_brackets(self):
        report = gates.measure(self.args, self.rows, 2, 12)
        self.assertEqual(report['mps'], .5)
        self.assertAlmostEqual(report['mps_interval'][0], .25/.61)
        self.assertAlmostEqual(report['mps_interval'][1], .25/.39)

    def test_bad_frames(self):
        for first, last in ((0, 12), (4, 2), (1, 10), (2, 4)):
            with self.assertRaises(ValueError):
                gates.measure(self.args, self.rows, first, last)
        with self.assertRaises(ValueError):
            gates.frames(self.root, 240)
        self.args.jitter_ms = 250
        with self.assertRaises(ValueError):
            gates.measure(self.args, self.rows, 2, 12)

    def test_commands_and_gap(self):
        lines = self.args.motor.read_text().splitlines(keepends=True)
        for replacement in ('', lines[10].replace(',90,94', ',80,94'),
                            lines[10].replace(',90,94', ',90,95')):
            self.args.motor.write_text(''.join(lines[:10] + [replacement] + lines[15:]))
            with self.assertRaises(ValueError):
                gates.measure(self.args, self.rows, 2, 12)
