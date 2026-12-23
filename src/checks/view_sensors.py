"""Display live camera and LiDAR side by side on the Jetson's VNC desktop."""

import os
import signal
import subprocess
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from hanyang_finals.lidar_view import LidarView, SIZE, WINDOW
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image


class SensorView(LidarView):
    """Reuse the supplied scan geometry, distance overlay and 20 Hz render timer."""

    def __init__(self):
        super().__init__()
        self.bridge = CvBridge()
        self.camera = np.zeros((SIZE, 640, 3), dtype=np.uint8)
        self.camera_at = self.scan_at = -float('inf')
        self.live = False
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos_profile_sensor_data)
        cv2.resizeWindow(WINDOW, self.camera.shape[1] + SIZE, SIZE)
        cv2.setWindowTitle(WINDOW, 'HY-Navi | Camera + LiDAR (front is up)')

    def on_image(self, message):
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        self.camera = cv2.resize(frame, (640, SIZE)) if frame.shape != self.camera.shape else frame
        self.camera_at = time.monotonic()

    def on_scan(self, scan):
        super().on_scan(scan)
        self.scan_at = time.monotonic()

    def render(self):
        now = time.monotonic()
        camera = self.camera
        lidar = self.image
        if now - self.camera_at > 1:
            camera = np.zeros_like(self.camera)
            cv2.putText(camera, 'Waiting for camera', (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (60, 180, 255), 2)
        if now - self.scan_at > 1:
            lidar = self.blank()
            cv2.putText(lidar, 'Waiting for LiDAR', (24, 44), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (60, 180, 255), 2)
        elif now - self.camera_at <= 1 and not self.live:
            print('카메라와 라이다 수신 중 · VNC 창에서 q 또는 Esc, SSH에서 Ctrl+C로 종료', flush=True)
            self.live = True
        cv2.imshow(WINDOW, np.hstack((camera, lidar)))
        key = cv2.waitKey(1)
        self.closed = key in (27, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def main():
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for event in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SensorView()
    sensors = subprocess.Popen([
        'ros2', 'launch', 'hanyang_finals', 'vehicle_test.launch.py',
        'motor_check:=false', 'show_camera:=false', 'show_lidar:=false',
    ], start_new_session=True)
    try:
        while not stopping and not node.closed and rclpy.ok():
            if sensors.poll() is not None:
                raise SystemExit('센서 실행이 종료됐습니다. 위의 장치 로그를 확인하세요.')
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        if sensors.poll() is None:
            sensors.send_signal(signal.SIGINT)
            try:
                sensors.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(sensors.pid, signal.SIGKILL)
                sensors.wait()
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
