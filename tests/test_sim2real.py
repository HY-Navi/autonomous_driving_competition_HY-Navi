"""Test the PC launcher without SSH, sensor drivers or motor commands."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import shlex
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import sim2real


class LauncherTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.out = stack.enter_context(redirect_stdout(io.StringIO()))
        self.err = stack.enter_context(redirect_stderr(io.StringIO()))
        self.run = stack.enter_context(patch('subprocess.run'))
        self.run.return_value.returncode = 0
        self.build = stack.enter_context(patch.object(sim2real.bundle, 'build', wraps=sim2real.bundle.build))

    def test_single_pinned_connection_and_private_directory(self):
        self.assertEqual(sim2real.main([]), 0)
        self.run.assert_called_once()
        self.build.assert_called_once()
        self.assertFalse(self.build.call_args.args[0].exists())
        self.assertEqual(set(self.run.call_args.kwargs), {'input'})
        with ZipFile(io.BytesIO(self.run.call_args.kwargs['input'])) as kit:
            self.assertIn('src/measure/shadow.py', kit.namelist())
            self.assertIn('sim/rl/policy_surface.json', kit.namelist())
        command, = self.run.call_args.args
        self.assertEqual(command[0], 'ssh')
        self.assertEqual(command[-2], 'huins@192.168.100.1')
        for option in ('-T', '-oStrictHostKeyChecking=yes', '-oUpdateHostKeys=no',
                       '-oHostKeyAlias=192.168.100.1', '-oClearAllForwardings=yes'):
            self.assertIn(option, command)
        remote = command[-1]
        folder = self.out.getvalue().split('~/')[-1].split('/')[0]
        self.assertRegex(folder, r'^hy-navi-rl-[0-9a-f]+$')
        self.assertIn(f'umask 077 && mkdir "$HOME/{folder}" && cd "$HOME/{folder}"', remote)
        self.assertIn('cat > hy-measure.zip && unzip -q hy-measure.zip && ', remote)
        for prefix in ('miniforge3', 'miniconda3', 'anaconda3'):
            self.assertIn(f'$HOME/{prefix}/bin', remote)
        self.assertTrue(remote.endswith('exec conda run --no-capture-output -n mujoco '
                                       'python -m src.measure.shadow --seconds 30 --out data/shadow'))
        self.assertNotRegex(remote, 'motor|serial|drive|--start-sensors')
        self.assertEqual(sim2real.main([]), 0)
        self.assertNotIn(folder, self.run.call_args.args[0][-1])

    def test_hotspot_and_explicit_options_are_quoted(self):
        path = "/opt/Jetson's $HOME/bin/conda"
        self.assertEqual(sim2real.main(['--host', '192.0.2.5', '--conda', path,
                                       '--seconds', '12', '--start-sensors']), 0)
        command, = self.run.call_args.args
        self.assertEqual(command[-2], 'huins@192.0.2.5')
        self.assertIn('-oHostKeyAlias=192.168.100.1', command)
        self.assertNotIn('export PATH', command[-1])
        self.assertEqual(shlex.split(command[-1].split(' && exec ')[-1]), [
            path, 'run', '--no-capture-output', '-n', 'mujoco', 'python', '-m',
            'src.measure.shadow', '--seconds', '12', '--out', 'data/shadow', '--start-sensors'])

    def test_invalid_inputs_never_connect(self):
        for args in (['--host', 'user@host'], ['--conda', 'relative/bin/conda'],
                     ['--seconds', '0'], ['--seconds', '601'], ['--seconds', '1.5'],
                     ['--start'], ['--drive'], ['--neutral-serial']):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                sim2real.main(args)
        self.build.assert_not_called()
        self.run.assert_not_called()

    def test_failures_are_reported(self):
        self.run.return_value.returncode = 255
        self.assertEqual(sim2real.main([]), 255)
        self.assertIn('255', self.err.getvalue())
        self.run.side_effect = FileNotFoundError('ssh')
        self.assertEqual(sim2real.main([]), 1)
        self.assertIn('ssh', self.err.getvalue())
        self.build.side_effect = OSError('ZIP')
        self.assertEqual(sim2real.main([]), 1)
        self.assertIn('ZIP', self.err.getvalue())
        self.assertEqual(self.run.call_count, 2)
