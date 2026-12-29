"""No network, private keys, devices or GUI required."""
import io
import unittest
from unittest.mock import patch

from src.measure import clock


class ClockTest(unittest.TestCase):
    def test_fastest_round_trip_and_expiry(self):
        # Sample 1 spans local 11..13 ms and returns remote 312 ms.
        stamps = iter(t * clock.NS_MS for t in (0, 10, 11, 13, 14, 30))
        replies = io.BytesIO(b'0 303000000\n1 312000000\n2 320000000\n')
        commands = io.BytesIO()
        sync = clock.sample(replies, commands, 3, lambda: next(stamps))
        self.assertEqual(commands.getvalue(), b'0\n1\n2\n')
        self.assertEqual(sync.rtt_ns, 2 * clock.NS_MS)
        self.assertEqual(sync.display_ms(20 * clock.NS_MS), 320)
        self.assertIsNone(sync.display_ms(sync.reference_ns + clock.VALID_NS))
        self.assertIsNone(sync.display_ms(sync.reference_ns - 1))

    def test_echo(self):
        output = io.BytesIO()
        with patch.object(clock.time, 'monotonic_ns', side_effect=(9001, 9002)):
            clock.echo(io.BytesIO(b'0\n1\n'), output)
        self.assertEqual(output.getvalue(), b'0 9001\n1 9002\n')
        with self.assertRaises(ValueError):
            clock.echo(io.BytesIO(b'bad\n'), output)

    def test_reject_eof_wrong_sequence_and_non_numeric(self):
        for data in (b'', b'1 5000\n', b'0 NaN\n'):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                clock.sample(io.BytesIO(data), io.BytesIO(), count=1)

    def test_ssh(self):
        command = clock.ssh_command('user@192.0.2.10', '/opt/conda/bin/conda')
        self.assertIn('-oStrictHostKeyChecking=yes', command)
        self.assertIn('-oBatchMode=yes', command)
        self.assertIn('/opt/conda/bin/conda run -n mujoco', command[-1])
        for args in [('-oProxyCommand=x', 'conda'), ('u@host', 'conda && bad'),
                     ('u@host', '/tmp/x;bad/conda'), ('u@host\n', 'conda')]:
            with self.assertRaises(ValueError):
                clock.ssh_command(*args)
