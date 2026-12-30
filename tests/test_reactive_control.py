"""Mocked PC supervision tests. No X display, SSH, or vehicle required."""
import contextlib
import io
import unittest
from unittest.mock import patch

from src.control import reactive
from src.vehicle import reactive as vehicle


class SupervisionTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.popen = stack.enter_context(patch.object(reactive.subprocess, 'Popen'))
        self.blocking = stack.enter_context(patch.object(reactive.os, 'set_blocking'))
        stack.enter_context(patch.object(reactive.tk, 'Label'))
        self.button = stack.enter_context(patch.object(reactive.tk, 'Button')).return_value
        self.root = stack.enter_context(patch.object(reactive.tk, 'Tk')).return_value
        self.process = self.popen.return_value
        self.process.poll.return_value = None
        self.process.stdin.write.return_value = 1
        self.panel = reactive.Panel(self.root, '192.0.2.10', False)

    def test_command_is_pinned_and_dry_unless_requested(self):
        cmd = self.panel.command
        self.assertIn('-oHostKeyAlias=192.168.100.1', cmd)
        self.assertIn('-oStrictHostKeyChecking=yes', cmd)
        self.assertIn('-oClearAllForwardings=yes', cmd)
        self.assertIn('-T', cmd)
        self.assertEqual(cmd[-2], 'huins@192.0.2.10')
        self.assertTrue(cmd[-1].endswith('-n mujoco python -m src.vehicle.reactive'))
        live = reactive.vehicle_command('192.0.2.10', True)
        self.assertEqual(live[-1], cmd[-1] + ' --live --confirmed')

    def test_no_implicit_live(self):
        for args in (['--live'], ['--confirmed'], ['--liv', '--confirmed'], ['--host', 'bad-host'],
                     ['--onboard', '--live'], ['--onboard', '--confirmed'], ['--mission'],
                     ['--mission','--onboard','--racing'], ['--mission','--onboard','--record'],
                     ['--mission','--onboard','--manual-start']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                reactive.main(args)
        self.popen.assert_not_called()

    def test_both_entrypoints_validate_speed_before_ssh_or_ros(self):
        for extra in (['--straight-code', '98'], ['--verified-speed-bound', '.6']):
            for main in (reactive.main, vehicle.main):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(['--onboard', *extra])
        for code, bound in (('97', '.6'), ('111', '.6'), ('99', None), ('110', None),
                            ('110', '.28'), ('105', '.851'), ('99', 'nan'), ('98', 'inf')):
            args = ['--mission', '--onboard', '--straight-code', code]
            if bound is not None:
                args += ['--verified-speed-bound', bound]
            for main in (reactive.main, vehicle.main):
                with self.subTest(main=main, args=args), self.assertRaises(SystemExit), \
                        contextlib.redirect_stderr(io.StringIO()):
                    main(args)
        self.popen.assert_not_called()

    def test_bound_and_limit_arrive_together_and_appear_in_window(self):
        for code, bound in ((98, .5), (101, .644), (110, .85)):
            panel = reactive.Panel(self.root, '192.0.2.10', False, onboard=True, mission=True,
                                   straight_code=code, verified_speed_bound=bound)
            self.assertTrue(panel.command[-1].endswith(
                f'--straight-code {code} --verified-speed-bound {bound}'))
            self.assertNotIn('--live', panel.command[-1])
            label = reactive.tk.Label.call_args_list[-3].kwargs['text']
            self.assertIn(str(code), label)
            self.assertIn(f'{bound} m/s', label)
        for code, bound in ((99, None), (100., .6), (110, '.62'), ('110', .62)):
            with self.assertRaises(ValueError):
                reactive.vehicle_command('192.0.2.10', onboard=True, mission=True,
                                         straight_code=code, verified_speed_bound=bound)
        self.popen.assert_not_called()

    def test_onboard_uses_deployed_repo_and_requires_explicit_live(self):
        dry = reactive.vehicle_command('192.0.2.10', onboard=True)
        self.assertEqual(dry[:-1], self.panel.command[:-1])
        self.assertIn('cd ~/autonomous_driving_competition_HY-Navi-RL &&', dry[-1])
        self.assertTrue(dry[-1].endswith('python -m src.vehicle.reactive --onboard'))
        live = reactive.vehicle_command('192.0.2.10', True, onboard=True)
        self.assertEqual(live[-1], dry[-1] + ' --live --confirmed')

    def test_onboard_sends_only_one_stop_without_heartbeat(self):
        panel = reactive.Panel(self.root, '192.0.2.10', True, onboard=True)
        panel.start()
        panel.tick()
        self.process.stdin.write.assert_not_called()
        self.process.stdin.close.assert_not_called()
        panel.stop()
        panel.tick()
        panel.stop()
        panel.start()
        self.popen.assert_called_once()
        self.process.stdin.write.assert_called_once_with(b'!')
        self.process.stdin.close.assert_called_once()
        self.process.terminate.assert_not_called()
        self.process.kill.assert_not_called()

    def test_stop_during_startup(self):
        self.panel.stop()
        self.panel.start()
        self.popen.assert_not_called()

    def test_racing_waits_for_local_start_and_sends_stop_once(self):
        panel = reactive.Panel(self.root, '192.0.2.10', True, onboard=True, racing=True)
        self.assertIsNotNone(panel.launch_button)
        self.popen.assert_not_called()
        self.assertIn('cd ~/hy-navi-racing-v3 ', panel.command[-1])
        self.assertTrue(panel.command[-1].endswith('--onboard --racing --live --confirmed'))
        panel.start()
        panel.stop()
        panel.start()
        self.popen.assert_called_once()
        self.process.stdin.write.assert_called_once_with(b'!')

    @patch('scripts.mission_kit.runtime_id', return_value='fedcba987654')
    @patch('scripts.mission_kit.policy_id', return_value='012345abcdef')
    def test_mission_pins_checkpoint_and_waits_for_operator(self, _policy_id, _runtime_id):
        reactive.tk.Button.reset_mock()
        panel = reactive.Panel(self.root, '192.0.2.10', True, onboard=True, mission=True)
        self.assertIsNotNone(panel.launch_button)
        labels = [call.kwargs['text'] for call in reactive.tk.Button.call_args_list]
        self.assertEqual(labels, ['현장 확인 완료 · 녹색 신호 대기', '정지  STOP'])
        self.popen.assert_not_called()
        dry = reactive.vehicle_command('192.0.2.10', onboard=True, mission=True)[-1]
        self.assertIn('cd ~/hy-navi-mission-012345abcdef ', dry)
        self.assertTrue(dry.endswith('--onboard --mission --policy-id 012345abcdef --runtime-id fedcba987654'))
        self.assertEqual(panel.command[-1], dry+' --live --confirmed')
        panel.start()
        panel.stop()
        panel.start()
        self.popen.assert_called_once()
        self.process.stdin.write.assert_called_once_with(b'!')

    @patch('scripts.mission_kit.clone_directory',return_value='hy-navi-mission-rl-'+'a'*40)
    def test_clone_uses_verified_checkout_and_no_command_forwarding(self, folder):
        cmd = reactive.vehicle_command('192.0.2.10',onboard=True,mission=True,clone=True)[-1]
        self.assertTrue(cmd.startswith('cd ~/'+folder.return_value+' && '))
        self.assertIn('git rev-parse HEAD',cmd)
        self.assertIn('refs/heads/RL',cmd)
        self.assertIn('--runtime-id',cmd)
        self.assertNotIn('--live',cmd)
        with self.assertRaises(ValueError):
            reactive.vehicle_command('192.0.2.10',onboard=True,clone=True)

    def test_heartbeat_then_stop(self):
        self.panel.start()
        self.blocking.assert_called_once_with(self.process.stdin.fileno(), False)
        self.root.after.assert_called_once_with(40, self.panel.tick)
        self.panel.tick()
        self.panel.stop()
        self.panel.tick()
        self.panel.stop()
        self.panel.start()
        self.popen.assert_called_once()
        self.assertEqual([c.args[0] for c in self.process.stdin.write.call_args_list], [b'.', b'.', b'!'])
        self.process.stdin.close.assert_called_once()
        self.process.kill.assert_not_called()
        self.process.terminate.assert_not_called()
        self.process.wait.assert_not_called()
        self.process.poll.return_value = 0
        self.panel.tick()
        self.root.quit.assert_called_once()

    def test_no_recovery_after_pipe_stall(self):
        self.process.stdin.write.side_effect = [None, BrokenPipeError()]
        self.panel.start()
        self.assertTrue(self.panel.stopped)
        self.assertTrue(self.panel.failed)
        self.process.stdin.close.assert_called_once()
        self.panel.tick()
        self.assertEqual(self.process.stdin.write.call_count, 2)

    def test_stop_bindings(self):
        self.root.attributes.assert_called_once_with('-topmost', True)
        for key in ('<space>', '<Escape>'):
            self.root.bind.assert_any_call(key, self.panel.stop)
        self.button.bind.assert_called_once_with('<ButtonPress-1>', self.panel.stop)
        self.root.protocol.assert_called_once_with('WM_DELETE_WINDOW', self.panel.stop)
