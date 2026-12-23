"""Read camera or LiDAR data from the competition package."""

import math
import statistics
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan


class SensorCheck(Node):
    def __init__(self, mode):
        super().__init__('hy_navi_sensor_check')
        self.times = []
        self.description = ''
        if mode == 'camera':
            self.subscription = self.create_subscription(
                Image, '/camera/image_raw', self.on_image, qos_profile_sensor_data)
        else:
            self.subscription = self.create_subscription(
                LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)

    def on_image(self, image):
        if image.width and image.height and image.step and len(image.data) >= image.step * image.height:
            self.times.append(time.monotonic())
            self.description = f'{image.width}×{image.height} {image.encoding}'

    def on_scan(self, scan):
        valid = []
        front = []
        for index, distance in enumerate(scan.ranges):
            if not math.isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
                continue
            valid.append(distance)
            # The competition package sets the vehicle front to 180 degrees.
            angle = scan.angle_min + index * scan.angle_increment
            if abs(math.remainder(angle - math.pi, math.tau)) <= math.radians(18):
                front.append(distance)
        if valid:
            self.times.append(time.monotonic())
            forward = f'{min(front):.2f} m' if front else '유효 반사점 없음'
            self.description = f'유효점 {len(valid)}/{len(scan.ranges)} · 전방 ±18° 최근접 {forward}'


def main():
    mode = sys.argv[1]
    rclpy.init(args=[])
    node = SensorCheck(mode)
    started = time.monotonic()
    next_report = started + 1
    try:
        while time.monotonic() - started < 12:
            rclpy.spin_once(node, timeout_sec=0.15)
            now = time.monotonic()
            if now >= next_report:
                received = len(node.times)
                details = node.description if received and now - node.times[-1] < 1 else '새 데이터 대기 중'
                print(f'{mode} · 누적 {received}건 · {details}', flush=True)
                next_report = now + 1
        gaps = [after - before for before, after in zip(node.times, node.times[1:])]
        if not gaps or time.monotonic() - node.times[-1] >= 1:
            print('미확인 · 종료 전까지 데이터가 연속 수신되지 않았습니다.')
            return 1
        print(f'수신 확인 · 중앙 간격 기준 {1 / statistics.median(gaps):.1f} Hz · 최대 공백 {max(gaps):.3f}초')
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
