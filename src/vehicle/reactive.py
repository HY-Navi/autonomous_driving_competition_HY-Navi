"""Supervised camera steering on Jetson. Dry run by default. One start per session."""
import argparse
from contextlib import ExitStack
import csv
from math import isfinite, radians
import os
import select
import signal
import sys
import time

from src.measure.common import json_file, make_run
from src.measure.motor import OVERLAYS


class StopRequested(Exception):
    """An explicit operator stop ends this session without rearming."""


def operator_input(last, now, *, onboard):
    # Onboard runs read only stop requests. The older supervised mode also
    # requires a stream of dots. Neither mode can restart after a stop.
    if not onboard and now-last > .25:
        raise RuntimeError('PC 응답 시간 초과')
    if select.select([0], [], [], 0)[0]:
        packet = os.read(0, 4096)
        if not packet:
            raise RuntimeError('정지 채널 연결 종료')
        if b'!' in packet or onboard:
            raise StopRequested
        if packet.strip(b'.'):
            raise RuntimeError('예상하지 못한 입력')
        return now
    return last


def clearance(scan):
    import numpy as np
    from src.debug.sensor_metrics import lidar_metrics
    _, _, (ranges, angle, valid, _) = lidar_metrics(scan)
    front = np.abs(angle) <= radians(18)
    centre = np.abs(angle) <= radians(6)
    if not np.any(angle[front] < -radians(8)) or not np.any(angle[front] > radians(8)):
        return None
    if np.count_nonzero(centre & valid) < max(3, centre.sum()//3):
        return None
    if np.count_nonzero(front & valid) < max(5, front.sum()//3):
        return None
    return float(np.min(ranges[front & valid]))


def check_scan(distance, age):
    if not 0 <= age < .32 or distance is None or not isfinite(distance) or distance < .70:
        raise RuntimeError(f'전방 여유 또는 라이다 수신 확인 필요 · {distance} m')


def operate(node, motor, launch, root, live, stopping, frames=None, scans=None, *, onboard=False):
    import cv2
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, LaserScan
    from sim.rl.reactive import steer_frame, steering_code
    from src.debug.sensors import decode_image

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    started = time.monotonic()
    last_pc = started
    last_scan = last_image = None
    front = None
    count = 0
    active = False
    stamps = {}

    def check_operator():
        nonlocal last_pc
        if stopping() or (onboard and (root / 'STOP').exists()):
            raise StopRequested
        if live or onboard:
            last_pc = operator_input(last_pc, time.monotonic(), onboard=onboard)

    def timestamp(msg, key):
        stamp = msg.header.stamp
        ns = stamp.sec*10**9 + stamp.nanosec
        age = node.get_clock().now().nanoseconds - ns
        limit = 100_000_000 if key == 'image' else 350_000_000
        if ns <= stamps.get(key, 0) or not 0 <= age < limit:
            if not active and key not in stamps:
                return None  # Discard startup backlog while stationary.
            raise RuntimeError(f'{key} 시각 지연 또는 중복')
        stamps[key] = ns
        return time.monotonic_ns() - age

    def lidar(msg):
        nonlocal front, last_scan
        captured = timestamp(msg, 'scan')
        if captured is None:
            return
        last_scan = captured * 1e-9
        if scans is not None:
            scans.receive(msg, time.monotonic_ns(), node.get_clock().now().nanoseconds)
        front = clearance(msg)
        check_scan(front, time.monotonic()-last_scan)

    def camera(msg):
        nonlocal count, active, last_image
        rx = time.monotonic_ns()
        ros = node.get_clock().now().nanoseconds
        captured = timestamp(msg, 'image')
        if captured is None:
            return
        if frames is not None:
            frames.receive(msg, rx, ros, stamps['image'])
        if (msg.width, msg.height) != (640, 480):
            raise RuntimeError('640×480 영상 필요')
        rgb = cv2.cvtColor(decode_image(msg), cv2.COLOR_BGR2RGB)
        angle = steer_frame(rgb)
        if angle is None or not isfinite(angle):
            raise RuntimeError('차선 인식 끊김')
        code = steering_code(angle, vehicle=True)
        now = time.monotonic()
        if last_scan is None:
            return
        check_scan(front, now-last_scan)
        if not active:
            if abs(angle) > .08:
                raise RuntimeError('출발 직선에 차량을 정렬하세요.')
            if last_image is None or now-last_image > .12:
                count = 0
            count += 1
            if count >= 20:
                if node.count_publishers('/camera/image_raw') != 1 or node.count_publishers('/scan') != 1:
                    raise RuntimeError('센서 발행자 수 확인 필요')
                active = True
                print('실차 전진 시작' if live else '모의 명령 시작 · 모터 미송신', flush=True)
        last_image = now
        if active:
            check_operator()
            motor.update(code, captured)
        writer.writerow((captured, angle, code, front, active, stamps['image']))

    node.create_subscription(Image, '/camera/image_raw', camera, qos)
    node.create_subscription(LaserScan, '/scan', lidar, qos)
    with (root/'camera.csv').open('w', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(('frame_ns','angle_rad','steer','front_m','active','header_ns'))
        while rclpy.ok() and not stopping():
            now = time.monotonic()
            check_operator()
            if not live and now-started >= 8.:
                if not active:
                    raise RuntimeError('주행 전 검사 미완료')
                return
            if launch.poll() is not None:
                raise RuntimeError('센서 종료')
            if active:
                check_scan(front, now-last_scan)
            elif now-started > 12.:
                raise RuntimeError('센서 준비 시간 초과')
            motor.check()
            rclpy.spin_once(node, timeout_sec=.01)
        raise StopRequested


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--live', action='store_true')
    p.add_argument('--confirmed', action='store_true')
    p.add_argument('--record', action='store_true')
    p.add_argument('--onboard', action='store_true',
                   help='Jetson 단독 제어, 표준입력이나 기록 폴더의 STOP 파일로 정지')
    args = p.parse_args()
    if args.live != args.confirmed:
        p.error('실차는 --live --confirmed 모두 필요합니다.')
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.vehicle.reactive', overlays=OVERLAYS)
    os.environ.update(ROS_LOCALHOST_ONLY='1', ROS_DOMAIN_ID='83')
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from src.measure.shadow import start_sensors
    from .guarded_motor import GuardedMotor
    stop = False

    def interrupt(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    root = make_run(None, 'drive' if args.live else 'dry')
    if args.onboard:
        print('Jetson 자체 제어 · Enter 또는 Ctrl+C로 정지 · 현장 차단 준비 필요', flush=True)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_reactive')
    try:
        with ExitStack() as data, start_sensors(node) as launch:
            if stop:
                if not args.live:
                    raise RuntimeError('주행 전 검사 중단')
                return
            frames = scans = None
            if args.record:
                from sensor_msgs.msg import CameraInfo
                from rclpy.qos import qos_profile_sensor_data
                from src.measure.capture import Recorder
                frames = Recorder(root, 1)
                data.callback(frames.close)
                if not args.onboard:
                    from src.measure.scans import ScanLog
                    scans = ScanLog(root)
                    data.callback(scans.close)
                node.create_subscription(CameraInfo, '/camera/camera_info', frames.info, qos_profile_sensor_data)
                json_file(root/'source.json', dict(topic='/camera/image_raw', scan_topic='/scan',
                          domain_id=83, live=args.live, onboard=args.onboard,
                          controller='reactive', effective_pitch_deg=27.16))
                print('카메라 기록 시작' if args.onboard else '영상·라이다 기록 시작', flush=True)
            with GuardedMotor(root, live=args.live) as motor:
                try:
                    operate(node, motor, launch, root, args.live, lambda: stop, frames, scans,
                            onboard=args.onboard)
                except StopRequested:
                    motor.stop()
                    if not args.live:
                        raise RuntimeError('주행 전 검사 중단') from None
                    print('사용자 정지 요청 수신', flush=True)
                finally:
                    motor.stop()
        if not args.live:
            print('모터 미송신 검사 통과', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        print('세션 종료 · 현장에서 정지 확인' if args.live else '모터 미송신 검사 종료', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        sys.exit(str(exc))
