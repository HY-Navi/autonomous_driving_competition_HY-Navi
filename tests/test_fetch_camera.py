"""Read-only camera retrieval, with both SSH and rsync mocked."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import fetch_camera


DRIVE = 'drive-20261229-180238-785437'
DRY = 'dry-20261229-180238-785437'


class CameraFetchTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.local = Path(stack.enter_context(TemporaryDirectory())) / 'measure'
        stack.enter_context(patch.object(fetch_camera, 'LOCAL', self.local))
        self.run = stack.enter_context(patch('subprocess.run'))
        self.run.return_value.returncode = 0
        self.stdout = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))

    def recording(self, name):
        root = self.local / name
        (root / 'frames').mkdir(parents=True)
        (root / 'capture.json').write_text('{"received":3,"saved":2}')
        (root / 'frames.csv').write_text('seq,status,file\n0,saved,frames/0000000.png\n'
                                         '1,queue_full,\n2,saved,frames/0000002.png\n')
        for n in (0, 2):
            (root / f'frames/{n:07}.png').write_bytes(b'PNG')
        return root

    def test_pinned_ssh_then_only_camera_files(self):
        self.recording(DRIVE)
        self.assertEqual(fetch_camera.main(['--host', '192.0.2.15', DRIVE]), 0)
        self.assertIn('2/3', self.stdout.getvalue())
        check, copy = (call.args[0] for call in self.run.call_args_list)
        source = 'autonomous_driving_competition_HY-Navi-RL/data/measure/' + DRIVE
        self.assertEqual(check[-2:], ['huins@192.0.2.15', f'test -s "$HOME/{source}/capture.json"'])
        for option in ('-oStrictHostKeyChecking=yes', '-oHostKeyAlias=192.168.100.1',
                       '-oControlPath=~/.ssh/hy-navi-rl-%C', '-oBatchMode=yes'):
            self.assertIn(option, check)
        self.assertEqual(shlex.split(copy[copy.index('-e') + 1]), check[:-2])
        self.assertEqual(copy[0], 'rsync')
        self.assertIn('--partial-dir=.rsync-partial', copy)
        self.assertEqual(copy[-2:], [f'huins@192.0.2.15:{source}/', str(self.local / DRIVE) + '/'])
        self.assertEqual([o for o in copy if o.startswith(('--include', '--exclude'))],
                         ['--include=/capture.json', '--include=/frames.csv',
                          '--include=/camera_info.json', '--include=/frames/',
                          '--include=/frames/*.png', '--exclude=*'])
        self.assertFalse(any(o.startswith('--delete') for o in copy))

    def test_unfinished_or_unreachable_skips_rsync(self):
        for code in (1, 255):
            self.run.reset_mock()
            self.run.return_value.returncode = code
            self.assertEqual(fetch_camera.main([DRY]), code)
            self.run.assert_called_once()
            self.assertFalse(self.local.exists())

    def test_invalid_inputs_never_connect(self):
        for value in (DRY + '/..', 'drive-latest', DRIVE + ';id', 'dry-20261399-200000-000000',
                      DRIVE + '\n', 'drive-20261229-180238-1'):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                fetch_camera.main([value])
        with self.assertRaises(SystemExit):
            fetch_camera.main(['--host', 'user@host', DRIVE])
        self.run.assert_not_called()

    def test_interruption_keeps_previous_frames_and_allows_retry(self):
        root = self.recording(DRY)
        self.run.side_effect = [subprocess.CompletedProcess([], 0), subprocess.CalledProcessError(23, 'rsync')]
        self.assertEqual(fetch_camera.main([DRY]), 23)
        self.assertTrue((root / 'frames/0000000.png').exists())
        self.run.side_effect = None
        self.assertEqual(fetch_camera.main([DRY]), 0)

    def test_count_and_filename_discrepancies_fail_verification(self):
        root = self.recording(DRIVE)
        extra = root / 'frames/0000003.png'
        extra.write_bytes(b'PNG')
        self.assertEqual(fetch_camera.main([DRIVE]), 1)
        extra.unlink()
        (root / 'capture.json').write_text('{"received":3,"saved":1}')
        self.assertEqual(fetch_camera.main([DRIVE]), 1)
        (root / 'capture.json').write_text('{"received":3,"saved":2}')
        (root / 'frames/0000000.png').rename(extra)
        self.assertEqual(fetch_camera.main([DRIVE]), 1)
