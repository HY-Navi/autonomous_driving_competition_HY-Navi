"""Publish a stationary MuJoCo snapshot for local ROS 2 shadow tests only."""
import argparse
from array import array
from math import tau
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.checks.ros_env import ensure_ros


DOMAIN = 183  # Keep simulated data off the vehicle domain (83).

# A 640×480 BGR image exceeds the default 512 KiB Fast DDS shared memory pool.
PROFILE = """<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors><transport_descriptor>
    <transport_id>shared</transport_id><type>SHM</type><segment_size>8388608</segment_size>
  </transport_descriptor></transport_descriptors>
  <participant profile_name="sim" is_default_profile="true"><rtps>
    <userTransports><transport_id>shared</transport_id></userTransports>
    <useBuiltinTransports>false</useBuiltinTransports>
  </rtps></participant>
</profiles>"""


def snapshot(folder):
    import cv2
    import numpy as np
    from sensor_msgs.msg import Image, LaserScan

    if folder is None:
        from sim import scene
        # The optional signs provide ray intersections above the flat track.
        model, data = scene.load(signal='off')
        bgr = scene.camera_rgb(model, data)[:, :, ::-1]
        ranges = scene.lidar_ranges(model, data)
    else:
        # A Jetson can replay the PC's sim.scene output without loading MuJoCo.
        bgr = cv2.imread(str(folder/'camera.png'))
        ranges = np.load(folder/'scan.npy', allow_pickle=False)
        if bgr is None or bgr.shape != (480, 640, 3) or ranges.shape != (360,):
            raise ValueError('sim.scene의 640×480 영상 및 360방향 라이다 데이터가 필요합니다.')
    image = Image(height=480, width=640, step=640*3, encoding='bgr8',
                  data=array('B', bgr.tobytes()))
    image.header.frame_id = 'camera_optical_frame'
    step = tau / len(ranges)
    scan = LaserScan(angle_min=0., angle_max=tau-step, angle_increment=step,
                     scan_time=.2, range_min=.12, range_max=12., ranges=ranges.tolist())
    scan.header.frame_id = 'laser'
    return image, scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, help='PC에서 sim.scene --signal off로 생성한 폴더')
    parser.add_argument('--seconds', type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600:
        parser.error('seconds 1..600')
    ensure_ros(module='sim.rl.shadow_demo')
    os.environ['ROS_DOMAIN_ID'] = str(DOMAIN)
    for key in ('ROS_STATIC_PEERS', 'ROS_DISCOVERY_SERVER'):
        os.environ.pop(key, None)
    if os.environ['ROS_DISTRO'] == 'jazzy':
        os.environ.pop('ROS_LOCALHOST_ONLY', None)
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    else:
        os.environ['ROS_LOCALHOST_ONLY'] = '1'

    with NamedTemporaryFile(mode='w', suffix='.xml') as profile:
        profile.write(PROFILE)
        profile.flush()
        os.environ.update(RMW_IMPLEMENTATION='rmw_fastrtps_cpp',
                          FASTRTPS_DEFAULT_PROFILES_FILE=profile.name)
        stream(args.seconds, args.scene)


def stream(seconds, folder):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data

    image, scan = snapshot(folder)
    rclpy.init(args=[])
    node = rclpy.create_node('hy_navi_shadow_demo')
    try:
        camera = node.create_publisher(type(image), '/camera/image_raw', qos_profile_sensor_data)
        lidar = node.create_publisher(type(scan), '/scan', qos_profile_sensor_data)
        print(f'MuJoCo 정지 장면 · 로컬 도메인 {DOMAIN} · 카메라 20 Hz · 라이다 5 Hz', flush=True)
        tick = 0

        def publish():
            nonlocal tick
            image.header.stamp = node.get_clock().now().to_msg()
            camera.publish(image)
            if tick % 4 == 0:
                scan.header.stamp = image.header.stamp
                lidar.publish(scan)
            tick += 1

        node.create_timer(1/20, publish)
        while rclpy.ok() and tick < seconds * 20:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
