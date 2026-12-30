"""Feed synthetic ROS messages to the onboard loop with a mock motor."""
import contextlib
import io
from math import pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import mission_kit
from src.vehicle import reactive
from src.vehicle.mission_adapter import MissionAdapter


class MissionRuntimeTest(unittest.TestCase):
    def test_mismatches_rejected_before_ros_or_hardware(self):
        common = ['reactive','--live','--confirmed','--onboard','--mission']
        for args in ([], ['--policy-id','mismatch'],
                     ['--policy-id',mission_kit.policy_id(),'--runtime-id','mismatch']):
            with (patch.object(sys,'argv',common+args), contextlib.redirect_stderr(io.StringIO()),
                  patch('src.checks.ros_env.ensure_ros') as ensure,
                  self.assertRaises(SystemExit)):
                reactive.main()
            ensure.assert_not_called()

    def test_wait_go_and_close_obstacle(self):
        callbacks = {}
        node = Mock()
        node.count_publishers.return_value = 1
        node.create_subscription.side_effect = lambda _, topic, fn, qos: callbacks.update({topic:fn})
        motor = Mock()
        launch = Mock()
        launch.poll.return_value = None
        mission = Mock(ready=True, finished=False)
        mission.scan.side_effect = MissionAdapter.from_file().scan
        mission.driver.phase, mission.driver.steer = 'start', 0.
        mission.update.side_effect = [(90,False),(76,True)]
        now = 1_000_000_000
        sequence = iter(['/scan','/camera/image_raw','/camera/image_raw','/scan'])
        def spin(node, timeout_sec):
            nonlocal now
            now += 10_000_000
            node.get_clock().now.return_value.nanoseconds = now
            msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nanosec=now-10**9)))
            topic = next(sequence)
            if topic == '/scan':
                msg.ranges = np.full(1080,2.)
                msg.angle_min, msg.angle_increment = -pi, pi/540
                msg.range_min, msg.range_max, msg.scan_time = .05,12.,.135
                if mission.update.call_count:
                    msg.ranges[0] = .25
            else:
                msg.height, msg.width, msg.encoding, msg.step = 480,640,'rgb8',1920
                msg.data = bytes(msg.step*msg.height)
            callbacks[topic](msg)
        ros = dict(rclpy=SimpleNamespace(ok=lambda:True,spin_once=spin))
        ros['rclpy.qos'] = Mock()
        ros['sensor_msgs.msg'] = Mock()
        with (TemporaryDirectory() as folder, patch.dict(sys.modules,ros),
              patch.object(reactive,'operator_input',return_value=1.),
              patch.object(reactive,'time',SimpleNamespace(monotonic_ns=lambda:now,monotonic=lambda:now*1e-9)),
              patch('src.vehicle.mission_adapter.time',reactive.time),
              self.assertRaisesRegex(reactive.LidarStop,'path_collision')):
            reactive.operate(node,motor,launch,Path(folder),False,lambda:False,
                             mission=mission,onboard=True)
        self.assertEqual(motor.scan.call_count,1)
        self.assertEqual(mission.scan.call_count,2)
        self.assertEqual([(c.args[0], c.kwargs['moving']) for c in motor.update.call_args_list],
                         [(90,False),(76,True)])
