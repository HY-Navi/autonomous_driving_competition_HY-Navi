"""Files and ROS subscription shared by measurement tools."""
import csv
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time


def make_run(folder, kind):
    dest = folder or Path('data/measure') / datetime.now().strftime(f'{kind}-%Y%m%d-%H%M%S-%f')
    dest.mkdir(parents=True, exist_ok=False)
    boot = Path('/proc/sys/kernel/random/boot_id')
    if boot.is_file():
        (dest/'boot.txt').write_text(boot.read_text().strip())
    print(f'기록 위치 · {dest.resolve()}', flush=True)
    return dest


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                    encoding='utf-8')


def camera_args(parser):
    parser.add_argument('--out', type=Path, help='새 기록 폴더')
    parser.add_argument('--domain-id', type=int, default=83)
    parser.add_argument('--topic', default='/camera/image_raw')
    parser.add_argument('--seconds', type=int, default=30)


def subscribe(args, receive, timer=None, *, info=None, scan=None, drivers=None):
    """One executor, latest image only. Stamps use two separate clock domains."""
    os.environ['ROS_DOMAIN_ID'] = str(args.domain_id)
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo, Image, LaserScan

    stop = False

    def finish(*_):
        nonlocal stop
        stop = True

    def callback(msg):
        rx = time.monotonic_ns()
        ros_ns = node.get_clock().now().nanoseconds
        stamp = msg.header.stamp
        receive(msg, rx, ros_ns, stamp.sec*10**9 + stamp.nanosec)

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('hy_navi_measure')
    try:
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, finish)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        if receive is not None:
            node.create_subscription(Image, args.topic, callback, qos)
        if info is not None:
            node.create_subscription(CameraInfo, args.info_topic, info, qos)
        if scan is not None:
            node.create_subscription(LaserScan, args.scan_topic,
                lambda msg: scan(msg, time.monotonic_ns(), node.get_clock().now().nanoseconds), qos)
        if timer is not None:
            node.create_timer(1/30, timer)
        print(f'{args.topic} · ROS_DOMAIN_ID={args.domain_id} · {args.seconds}초 (Ctrl+C 종료)',
              flush=True)
        with drivers(node) if drivers else nullcontext() as launch:
            start = time.monotonic()
            while not stop and rclpy.ok() and time.monotonic()-start < args.seconds:
                if launch is not None and launch.poll() is not None:
                    raise RuntimeError('센서 드라이버가 측정 도중 종료됐습니다.')
                rclpy.spin_once(node, timeout_sec=.05)
            # Record the last spin before stopping the drivers (which can take seconds).
            return not stop and rclpy.ok(), time.monotonic_ns()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def same_boot(sensors, motor):
    paths = [sensors/'boot.txt', motor.parent/'boot.txt']
    if all(p.exists() for p in paths):
        if paths[0].read_text().strip() != paths[1].read_text().strip():
            raise ValueError('다른 기기 또는 부팅 시점의 로그입니다.')
        return True
    return False
