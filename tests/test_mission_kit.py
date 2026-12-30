"""Inspect a local ZIP and mock every SSH call. Never start sensors or motors."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
from importlib import import_module
from io import BytesIO, StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import mission_kit as kit


class MissionKitTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.target = self.root/'local/jetson.zip'
        stack.enter_context(redirect_stderr(StringIO()))
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch.object(kit, 'TARGET', self.target))
        self.ssh = stack.enter_context(patch('subprocess.run'))
        self.ssh.return_value.returncode = 0

    def test_default_only_builds_and_checks_zip_dependencies_in_isolation(self):
        self.assertEqual(kit.main([]), 0)
        self.ssh.assert_not_called()
        extracted = self.root/'kit'
        with ZipFile(self.target) as archive:
            self.assertIsNone(archive.testzip())
            names = archive.namelist()
            self.assertEqual([name for name in names if not name.endswith('.py')], [kit.POLICY])
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all('..' not in Path(n).parts and not Path(n).is_absolute() for n in names))
            self.assertIn('src/checks/single_sensor.launch.py', names)
            self.assertIn('sim/rl/fusion_policy.py', names)
            self.assertIn('src/vehicle/path_guard.py', names)
            self.assertIn(b'--mission', archive.read('src/vehicle/reactive.py'))
            checkpoint = archive.read(kit.POLICY)
            self.assertEqual(sha256(checkpoint).hexdigest()[:12], kit.policy_id())
            archive.extractall(extracted)
        # Do not let a module already loaded in the checkout mask a missing dependency.
        external = [p for p in sys.path if Path(p).resolve() != kit.ROOT]
        with patch.dict(sys.modules), patch.object(sys, 'path', [str(extracted), *external]):
            for name in list(sys.modules):
                if name.split('.')[0] in ('sim', 'src', 'scripts'):
                    del sys.modules[name]
            local = import_module('scripts.mission_kit')
            self.assertEqual(local.DEFAULT, extracted/kit.POLICY)
            self.assertEqual(local.runtime_id(),kit.runtime_id())
            self.assertEqual(local.main(['--check']), 0)
            for name in ('src.vehicle.reactive', 'src.vehicle.guarded_motor', 'src.vehicle.path_guard',
                         'src.measure.shadow', 'src.checks.check_vehicle', 'sim.rl.shadow_demo',
                         'sim.rl.reactive', 'src.debug.sensors'):
                self.assertIn(extracted, Path(import_module(name).__file__).parents)
        self.ssh.assert_not_called()

    def test_only_explicit_install_and_host_can_transfer(self):
        for args in (['--host', '192.0.2.2'], ['--install'], ['--install', '--host', 'foo;ls'],
                     ['--install', '--host', '192.0.2.2', '--live'], ['--check', '--install'],
                     ['--clone'], ['--install', '--clone', '--host', '192.0.2.2'],
                     ['--check', '--policy-id', 'none'], ['--runtime-id', 'none']):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                kit.main(args)
        self.ssh.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_clone_pins_revision_and_uses_no_pc_payload(self):
        head = '7a'*20
        with patch.object(kit, '_git', side_effect=['RL', head, '', '', head]):
            self.assertEqual(kit.main(['--clone', '--host', '192.0.2.2']), 0)
        self.assertFalse(self.target.exists())
        self.ssh.assert_called_once()
        command, = self.ssh.call_args.args
        self.assertEqual(self.ssh.call_args.kwargs, {'stdin': subprocess.DEVNULL})
        self.assertEqual(command[-2], 'huins@192.0.2.2')
        self.assertIn('-oStrictHostKeyChecking=yes', command)
        self.assertIn('-oHostKeyAlias=192.168.100.1', command)
        self.assertIn('-oClearAllForwardings=yes', command)
        remote = command[-1]
        self.assertIn('git clone --branch RL --single-branch --depth 1 --filter=blob:none --sparse', remote)
        self.assertIn(str(Path(kit.POLICY).parent), remote.split('git sparse-checkout set ')[1].split(' && ')[0])
        self.assertIn(f'cd "$HOME/{kit.CLONE_PREFIX}{head}"', remote)
        self.assertIn(f'--check --policy-id {kit.policy_id()} --runtime-id {kit.runtime_id()}', remote)
        self.assertNotRegex(remote, 'git pull|git reset|jetson.zip|--live|--confirmed|src.vehicle.reactive')

    def test_local_drift_and_untrusted_identifiers_stop_before_ssh(self):
        head = 'ab'*20
        for responses in (['main'], ['RL', 'bad; echo'], ['RL', head, '', ' M changed'],
                          ['RL', head, '', '', 'cd'*20]):
            with patch.object(kit, '_git', side_effect=responses):
                self.assertEqual(kit.main(['--clone', '--host', '192.0.2.2']), 1)
        with self.assertRaises(ValueError):
            kit.clone_preflight(kit.CLONE_PREFIX+head+'; exit')
        with patch.object(kit, 'check') as load:
            for policy, runtime in (('wrong', kit.runtime_id()), (kit.policy_id(), 'wrong')):
                self.assertEqual(kit.main(['--check', '--policy-id', policy, '--runtime-id', runtime]), 1)
            load.assert_not_called()
        self.ssh.assert_not_called()

    def test_pinned_transfer_creates_fresh_folder_then_checks_adapter_only(self):
        self.ssh.return_value.returncode = 255
        self.assertEqual(kit.main(['--install', '--host', '192.0.2.2']), 255)
        self.ssh.assert_called_once()
        command, = self.ssh.call_args.args
        payload = self.ssh.call_args.kwargs['input']
        self.assertEqual(self.target.read_bytes(), payload)
        with ZipFile(BytesIO(payload)) as archive:
            identifier = sha256(archive.read(kit.POLICY)).hexdigest()[:12]
        self.assertEqual(command[0], 'ssh')
        self.assertEqual(command[-2], 'huins@192.0.2.2')
        for opt in ('-T', '-oStrictHostKeyChecking=yes', '-oHostKeyAlias=192.168.100.1',
                    '-oClearAllForwardings=yes'):
            self.assertIn(opt, command)
        remote = command[-1]
        folder = f'"$HOME/hy-navi-mission-{identifier}"'
        self.assertTrue(remote.startswith(f'umask 077 && mkdir {folder} && cd {folder} && '))
        self.assertIn(sha256(payload).hexdigest(), remote)
        self.assertIn('sha256sum -c - && unzip -nq jetson.zip', remote)
        self.assertTrue(remote.endswith('-n mujoco python -m scripts.mission_kit --check'))
        self.assertNotRegex(remote, 'motor|reactive|--live|--confirmed|--onboard|--mission')

    def test_failed_validation_preserves_previous_zip(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b'previous zip')
        with patch.object(kit, 'check', side_effect=ValueError('bad policy')):
            self.assertEqual(kit.main(['--install', '--host', '192.0.2.2']), 1)
        self.ssh.assert_not_called()
        self.assertEqual(self.target.read_bytes(), b'previous zip')


class LocalCloneTest(unittest.TestCase):
    def test_local_only_clone_idempotent_and_rejects_dirty_remote(self):
        # Exercise the actual remote command using a read-only local RL source.
        # Only file:// is allowed, and the Jetson Python invocation is excluded.
        if (not (kit.ROOT/'.git').exists() or subprocess.run(
                ['git', 'show-ref', '--verify', '--quiet', 'refs/heads/RL'], cwd=kit.ROOT).returncode):
            self.skipTest('Local RL branch not available')
        head = kit._git('rev-parse', 'refs/heads/RL')
        with (TemporaryDirectory() as tmp, patch.object(kit, 'REPOSITORY', kit.ROOT.as_uri()),
              patch.object(kit, 'runtime_id', return_value='unused')):
            home = Path(tmp)
            directory = kit.CLONE_PREFIX+head
            dest = home/directory
            env = dict(os.environ, HOME=tmp, GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_NOSYSTEM='1',
                       GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='uploadpack.allowFilter',
                       GIT_CONFIG_VALUE_0='true')
            def deploy(name):
                remote = kit.clone_command('192.0.2.2', name)[-1].split(' && exec ')[0]
                return subprocess.run(['/bin/sh', '-c', remote], cwd=home, env=env, capture_output=True)

            first = deploy(directory)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertTrue((dest/'.git').is_dir())
            self.assertFalse((dest/'results/rl/two/replay/lap.mp4').exists())
            identity = dest.stat().st_ino
            self.assertEqual(deploy(directory).returncode, 0)
            self.assertEqual(dest.stat().st_ino, identity)
            marker = dest/'untracked.py'
            marker.write_text('keep')
            self.assertNotEqual(deploy(directory).returncode, 0)
            self.assertEqual(marker.read_text(), 'keep')
            other = kit.CLONE_PREFIX+'e'*40
            self.assertNotEqual(deploy(other).returncode, 0)
            self.assertFalse((home/other).exists())
            (home/other).symlink_to(dest)
            self.assertNotEqual(deploy(other).returncode, 0)
