"""Test PC and Jetson commands without network access or profile changes."""
import contextlib
import io
import os
import shlex
import unittest
from unittest.mock import patch

from scripts import jetson

ROUTE = '[{"dev":"enp12s0","prefsrc":"192.168.100.2"}]'
PROFILE = 'enp12s0\n192.168.100.2/24\nyes\n'
IP = '192.0.2.5'


class JetsonTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.run = stack.enter_context(patch('subprocess.run'))
        self.output = stack.enter_context(patch('scripts.jetson.output'))
        self.carrier = stack.enter_context(patch('pathlib.Path.read_text', return_value='1\n'))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    @patch('socket.getaddrinfo')
    def test_find_wireless_only_or_require_explicit_ip(self, lookup):
        def result(ip):
            return (2, 1, 6, '', (ip, 0))
        lookup.return_value = [result('127.0.0.1'), result(jetson.WIRED)]
        with self.assertRaises(SystemExit):
            jetson.main(['find'])
        lookup.return_value.extend([result(IP), result(IP)])
        jetson.main(['ssh'])
        self.assertEqual(self.run.call_args.args[0][-1], 'huins@' + IP)
        lookup.return_value.append(result('192.0.2.6'))
        with self.assertRaises(SystemExit):
            jetson.main(['check'])

    def test_wired_no_carrier_or_existing_ip(self):
        self.carrier.return_value = '0\n'
        with self.assertRaises(SystemExit):
            jetson.main(['wired'])
        self.output.assert_not_called()
        self.carrier.return_value = '1\n'
        self.output.side_effect = ['192.168.100.2/24\n', ROUTE]
        jetson.main(['wired'])
        self.run.assert_not_called()

    def test_only_matching_uuid_is_activated(self):
        self.output.side_effect = [
            '', 'a:Orin-NX\nb:Orin-NX\nc:Other\nd:Orin-NX\n',
            PROFILE.replace('enp12s0', 'eth0'), PROFILE, PROFILE.replace('yes', 'no'), ROUTE,
        ]
        jetson.main(['wired'])
        self.run.assert_called_once_with(
            ['nmcli', 'connection', 'up', 'uuid', 'b', 'ifname', 'enp12s0'], check=True)

    def test_missing_or_ambiguous_profiles(self):
        for profiles in (['', ''], ['', 'a:Orin-NX\nb:Orin-NX', PROFILE, PROFILE]):
            self.output.side_effect = profiles
            with self.assertRaises(SystemExit):
                jetson.main(['wired'])
        self.run.assert_not_called()

    def test_wifi_requires_direct_route(self):
        self.output.return_value = ROUTE.replace('enp12s0', 'wlan0')
        with self.assertRaises(SystemExit):
            jetson.main(['wifi'])
        self.run.assert_not_called()
        self.output.return_value = ROUTE
        jetson.main(['wifi'])
        cmd = self.run.call_args.args[0]
        self.assertEqual(cmd[1:4], ['-t', '-b', '192.168.100.2'])
        self.assertEqual(cmd[-2], 'huins@192.168.100.1')
        self.assertEqual(shlex.split(cmd[-1]), ['python3', '-c', jetson.WIFI])

    @patch('subprocess.check_output')
    @patch('builtins.input', return_value='Phone: a b')
    def test_remote_wifi_asks_only_for_secured_ssid(self, prompt, capture):
        status = 'wlan0:wifi\neth0:ethernet\n'
        capture.side_effect = [status, 'WPA2:Other\n:Phone: a b', status,
                               'WPA2:Phone: a b', IP + '/24', status, IP + '/24']
        with self.assertRaises(SystemExit):
            exec(jetson.WIFI, {})
        self.assertEqual(self.run.call_count, 1)  # device status only
        exec(jetson.WIFI, {})
        self.run.assert_called_with(['nmcli', '--ask', 'device', 'wifi', 'connect',
                                     'Phone: a b', 'ifname', 'wlan0', 'private', 'yes'], check=True)
        prompt.return_value = ''
        exec(jetson.WIFI, {})
        self.assertEqual(self.run.call_count, 4)

    def test_host_key_and_local_tunnel(self):
        for invalid in ('huins@example', '192.0.2.1/24', '::1', '-oProxyCommand=cmd'):
            with self.assertRaises(ValueError):
                jetson.ssh_command(invalid)
        jetson.main(['ssh', IP])
        cmd = self.run.call_args.args[0]
        self.assertEqual(cmd[-1], 'huins@' + IP)
        for option in ('-oHostKeyAlias=192.168.100.1', '-oStrictHostKeyChecking=yes',
                       '-oUpdateHostKeys=no', '-oExitOnForwardFailure=yes'):
            self.assertIn(option, cmd)
        self.assertEqual(cmd[cmd.index('-L') + 1], '127.0.0.1:15902:127.0.0.1:5902')
        jetson.main(['vnc'])
        self.assertEqual(self.run.call_args.args[0][-1], '127.0.0.1::15902')

    @patch.dict(os.environ, SSH_CONNECTION='192.0.2.1 3333 192.0.2.5 22')
    @patch('subprocess.check_output', return_value='[{"ifname":"wlan0","addr_info":[{"local":"192.0.2.5"}]}]')
    @patch('socket.create_connection')
    def test_check_validates_address_and_rfb(self, connect, capture):
        jetson.main(['check', IP])
        remote = shlex.split(self.run.call_args.args[0][-1])
        self.assertEqual(remote[:2], ['python3', '-c'])
        with patch('sys.argv', ['-c', '192.0.2.4']), self.assertRaises(SystemExit):
            exec(remote[2], {})
        connect.assert_not_called()
        stream = connect.return_value.__enter__.return_value.makefile.return_value
        stream.read.side_effect = [b'HTTP/1.1 404', b'RFB 003.008\n']
        with patch('sys.argv', ['-c', remote[-1]]):
            with self.assertRaises(SystemExit):
                exec(remote[2], {})
            exec(remote[2], {})
        connect.assert_called_with(('127.0.0.1', 5902), timeout=3)
