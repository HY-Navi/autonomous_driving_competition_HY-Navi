"""Live ROS 2 subscriptions and offline CSV report. No vehicle commands."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import select
import signal
import sys
import time

# OpenCV prepends its own library directory on import. Prepare the native
# loader first. Importing Session for the simulator or a CSV report needs no ROS.
if (__name__ == '__main__' and sys.argv[1:2] != ['report']
        and not {'-h', '--help'}.intersection(sys.argv)):
    from src.checks.ros_env import ensure_ros
    try:
        ensure_ros(module='src.debug.sensors')
    except RuntimeError as exc:
        sys.exit(str(exc))

import cv2
import numpy as np

from .sensor_metrics import Timing, camera_metrics, lidar_metrics
from .sensor_view import WINDOW, render

COLUMNS = (
    'elapsed_s', 'marker', 'sensor', 'seq', 'received_ns', 'stamp_ns', 'arrival_ms', 'stamp_ms',
    'age_ms', 'work_ms', 'snapshot_ms', 'events', 'snapshot',
    'brightness', 'sharpness', 'change', 'hot_cell', 'hot_pct',
    'points', 'invalid_pct', 'invalid_sector_deg', 'front_m', 'spikes', 'spike_deg',
)


class Session:
    def __init__(self, stream, image_dir=None):
        self.writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.image_dir = image_dir
        self.last_image = -float('inf')
        self.clocks = {'camera': Timing(100, .4), 'lidar': Timing(350, .5)}
        self.latest = {}
        self.previous_gray = None
        self.marker = 0

    def write(self, row, elapsed):
        row.update(elapsed_s=round(elapsed, 6), marker=self.marker)
        self.writer.writerow(row)

    def mark(self, elapsed):
        self.marker += 1
        self.write(dict(sensor='marker'), elapsed)
        print(f'{elapsed:.3f}s · 구간 {self.marker} 시작', flush=True)

    def receive(self, sensor, elapsed, ros_ns, stamp_ns, decode):
        # A message can arrive just after a timeout while spin_once is waiting.
        # Check before replacing the previous timestamp, also for bag input.
        self.check(elapsed)
        started = time.monotonic()
        clock = self.clocks[sensor]
        row, events = clock.sample(elapsed, ros_ns, stamp_ns)
        try:
            data = decode()
            if sensor == 'camera':
                fields, warnings, self.previous_gray = camera_metrics(data, self.previous_gray)
            else:
                fields, warnings, data = lidar_metrics(data)
            row.update(fields)
            events.extend(warnings)
        except (ValueError, cv2.error) as exc:
            data = None
            events.append('invalid_message')
            print(f'{sensor} #{clock.count} · {exc}', file=sys.stderr)
        row.update(sensor=sensor, seq=clock.count, events='|'.join(events),
                   work_ms=round(1000 * (time.monotonic() - started), 3))
        self.latest[sensor] = (row, data)
        if self.image_dir and elapsed - self.last_image >= (.5 if events else 2):
            self.save_snapshot(row, elapsed)
        self.write(row, elapsed)

    def save_snapshot(self, row, elapsed):
        start = time.monotonic()
        path = self.image_dir / f'{elapsed:010.3f}-{row["sensor"]}.jpg'
        image = render(elapsed, self.latest, self.clocks, self.marker)
        try:
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise OSError(path)
        except (OSError, cv2.error) as exc:
            # Avoid repeated blocking writes. Keep recording CSV if possible.
            self.image_dir = None
            row['events'] = '|'.join(filter(None, (row['events'], 'snapshot_error')))
            print(f'사진 저장을 중단하고 CSV 기록을 계속합니다 · {exc}', file=sys.stderr)
        else:
            self.last_image = elapsed
            row['snapshot'] = path.name
        row['snapshot_ms'] = round(1000 * (time.monotonic() - start), 3)

    def check(self, elapsed):
        for sensor, clock in self.clocks.items():
            event = clock.check_silence(elapsed)
            if event:
                self.write(dict(sensor=sensor, events=event), elapsed)
                print(f'{elapsed:.3f}s · {sensor} {event}', flush=True)

    def status(self, elapsed):
        text = [f'{elapsed:.1f}s · 구간 {self.marker}']
        for sensor, clock in self.clocks.items():
            if not clock.count or clock.timed_out:
                text.append(f'{sensor} 대기 중')
                continue
            row, _ = self.latest[sensor]
            text.append(f'{sensor} #{clock.count} gap={row.get("arrival_ms", "-")}ms '
                        f'age={row.get("age_ms", "-")}ms {row["events"] or "OK"}')
        print(' · '.join(text), flush=True)


def write_timeline(path, rows):
    """A standalone viewer. Keep snapshots relative so the whole run can move."""
    fields = ('elapsed_s', 'sensor', 'marker', 'seq', 'stamp_ms', 'arrival_ms', 'age_ms',
              'events', 'hot_cell', 'hot_pct', 'spikes', 'spike_deg', 'invalid_pct',
              'invalid_sector_deg', 'snapshot')
    # Store each field name just once, even for a long recording.
    data = {'fields': fields, 'demo': path.name.startswith('demo-'),
            'values': [[row.get(key) or '' for key in fields] for row in rows]}
    payload = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_name('timeline.html').read_text(encoding='utf-8')
    filename = path / 'report.html'
    filename.write_text(template.replace('/*DATA*/ null', payload), encoding='utf-8')
    print(f'시간별 그래프와 이상 사진 · {filename.resolve()}')


def report(path):
    with (path / 'metrics.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row['sensor'] == 'marker':
            print(f'구간 {row["marker"]} 시작 · {row["elapsed_s"]}s')
    for sensor in ('camera', 'lidar'):
        records = [row for row in rows if row['sensor'] == sensor]
        samples = [row for row in records if row['seq']]
        print(f'{sensor} · {len(samples)}건')
        if len(samples) >= 2:
            duration = float(samples[-1]['elapsed_s']) - float(samples[0]['elapsed_s'])
            if duration > 0:
                print(f'  평균 {(len(samples) - 1) / duration:.2f} Hz')
        for field in ('stamp_ms', 'arrival_ms', 'age_ms', 'work_ms', 'snapshot_ms',
                      'hot_pct', 'invalid_pct', 'spikes'):
            usable = [r for r in samples if r.get(field)]
            if usable:
                values = np.array([float(r[field]) for r in usable])
                peak = usable[values.argmax()]
                area = {'hot_pct': 'hot_cell', 'invalid_pct': 'invalid_sector_deg',
                        'spikes': 'spike_deg'}.get(field)
                detail = f' · {area} {peak[area]}' if peak.get(area) else ''
                print(f'  {field} · p95 {np.percentile(values, 95):.2f} · 최대 {values.max():.2f}'
                      f' @ {peak["elapsed_s"]}s #{peak["seq"]} 구간 {peak["marker"]}{detail}')
        by_type = {}
        for record in records:
            if record['events']:
                for event in record['events'].split('|'):
                    by_type.setdefault(event, []).append(record)
        for event, hits in by_type.items():
            example = next((f' · 예시 {r["snapshot"]}' for r in hits if r['snapshot']), '')
            counts = Counter(r['marker'] for r in hits)
            regions = ', '.join(f'M{m} {n}회' for m, n in counts.items())
            print(f'  {event} · {len(hits)}회 · 최초 {hits[0]["elapsed_s"]}s '
                  f'· {regions}{example}')
    try:
        write_timeline(path, rows)
    except OSError as exc:
        print(f'HTML을 저장하지 못했습니다 · {exc}', file=sys.stderr)


def decode_image(message):
    """Read the raw ROS Image buffer, including per-row padding, without cv_bridge."""
    encodings = {'bgr8': (3, None), 'rgb8': (3, cv2.COLOR_RGB2BGR),
                 'bgra8': (4, cv2.COLOR_BGRA2BGR), 'rgba8': (4, cv2.COLOR_RGBA2BGR),
                 'mono8': (1, cv2.COLOR_GRAY2BGR)}
    if message.encoding not in encodings:
        raise ValueError(f'unsupported encoding {message.encoding}')
    channels, conversion = encodings[message.encoding]
    if (not message.width or not message.height or message.step < message.width * channels
            or len(message.data) < message.step * message.height):
        raise ValueError('incomplete image')
    image = np.ndarray((message.height, message.width, channels), dtype=np.uint8,
                       buffer=message.data, strides=(message.step, channels, 1))
    return image if conversion is None else cv2.cvtColor(image, conversion)


def receive_message(session, sensor, message, elapsed, received_ns):
    stamp = message.header.stamp
    session.receive(sensor, elapsed, received_ns, stamp.sec * 10**9 + stamp.nanosec,
                    lambda: decode_image(message) if sensor == 'camera' else message)


def new_run():
    path = Path('data') / datetime.now().strftime('sensors-%Y%m%d-%H%M%S-%f')
    path.mkdir(parents=True)
    print(f'기록 위치 · {path.resolve()}', flush=True)
    return path


def analyze_bag(options):
    """Read only the two sensor topics, without any playback or ROS node."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, LaserScan

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(options.directory), storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    selected = {'/camera/image_raw': ('camera', Image), '/scan': ('lidar', LaserScan)}
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for topic, (_, kind) in selected.items():
        if topic in topics and topics[topic] != f'sensor_msgs/msg/{kind.__name__}':
            raise ValueError(f'{topic} 형식을 확인하세요 · {topics[topic]}')
    if not selected.keys() & topics.keys():
        raise ValueError('기록에 /camera/image_raw 또는 /scan이 필요합니다.')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(selected)))
    path = new_run()
    with (path / 'metrics.csv').open('w', newline='') as stream:
        session = Session(stream, None if options.no_images else path)
        start = None
        while reader.has_next():
            topic, raw, received_ns = reader.read_next()
            if start is None:
                start = received_ns
            elapsed = (received_ns - start) / 1e9
            sensor, kind = selected[topic]
            receive_message(session, sensor, deserialize_message(raw, kind), elapsed, received_ns)
    report(path)
    return 0 if all(clock.count for clock in session.clocks.values()) else 1


def live(options):
    if options.domain_id is not None:
        os.environ['ROS_DOMAIN_ID'] = str(options.domain_id)
    if options.cyclone:
        os.environ['RMW_IMPLEMENTATION'] = 'rmw_cyclonedds_cpp'
    if options.show and not os.environ.get('DISPLAY'):
        from src.checks.vnc_display import setup_vnc_display
        setup_vnc_display()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image, LaserScan

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    def callback(sensor, message):
        receive_message(session, sensor, message, time.monotonic() - start,
                        node.get_clock().now().nanoseconds)

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    node = rclpy.create_node('hy_navi_sensor_debug')
    try:
        node.create_subscription(Image, '/camera/image_raw',
                                 lambda msg: callback('camera', msg), qos_profile_sensor_data)
        node.create_subscription(LaserScan, '/scan',
                                 lambda msg: callback('lidar', msg), qos_profile_sensor_data)
        if options.show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(WINDOW, 1120, 580)
        path = new_run()
        with (path / 'metrics.csv').open('w', newline='') as stream:
            session = Session(stream, None if options.no_images else path)
            start = time.monotonic()
            next_report = next_frame = 0
            keyboard = sys.stdin.isatty()
            if keyboard:
                print('터미널 Enter로 구간 표시 · Ctrl+C로 기록 종료', flush=True)
            while not stopping and rclpy.ok():
                elapsed = time.monotonic() - start
                session.check(elapsed)
                if options.seconds and elapsed >= options.seconds:
                    break
                if keyboard and select.select([sys.stdin], [], [], 0)[0]:
                    keyboard = bool(sys.stdin.readline())
                    if keyboard:
                        session.mark(elapsed)
                if elapsed >= next_report:
                    session.status(elapsed)
                    stream.flush()
                    next_report = elapsed + 1
                if options.show and elapsed >= next_frame:
                    cv2.imshow(WINDOW, render(elapsed, session.latest, session.clocks, session.marker))
                    key = cv2.waitKey(1)
                    if key == ord('m'):
                        session.mark(elapsed)
                    if (key in (27, ord('q')) or
                            cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                        break
                    next_frame = elapsed + .2
                rclpy.spin_once(node, timeout_sec=.05)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        if options.show:
            cv2.destroyAllWindows()
    report(path)
    return 0 if all(clock.count for clock in session.clocks.values()) else 1


def main():
    parser = argparse.ArgumentParser(description='카메라·라이다 수신 진단 (구독 전용)')
    parser.add_argument('--show', action='store_true', help='데스크톱이나 VNC에 진단 창 표시')
    parser.add_argument('--domain-id', type=int, help='실시간 구독용 ROS_DOMAIN_ID')
    parser.add_argument('--cyclone', action='store_true', help='실시간 구독에 CycloneDDS 사용')
    parser.add_argument('--seconds', type=int, help='지정한 초 이후 종료 (기본 Ctrl+C)')
    parser.add_argument('--no-images', action='store_true', help='사진 없이 CSV와 HTML 저장')
    commands = parser.add_subparsers(dest='command')
    commands.add_parser('report', help='기존 기록 분석').add_argument(
        'directory', type=Path, help='metrics.csv가 있는 디렉터리')
    commands.add_parser('bag', help='rosbag2를 직접 읽어 분석').add_argument(
        'directory', type=Path, help='rosbag2 디렉터리')
    options = parser.parse_args()
    if options.seconds is not None and options.seconds < 1:
        parser.error('--seconds 값은 1 이상이어야 합니다.')
    if options.command and (options.seconds or options.show or options.domain_id is not None
                            or options.cyclone):
        parser.error('--seconds, --show, --domain-id, --cyclone은 실시간 구독 전용입니다.')
    if options.command == 'report':
        if not (options.directory / 'metrics.csv').is_file():
            parser.error(f'{options.directory}에 metrics.csv가 없습니다.')
        return report(options.directory)
    if options.command == 'bag' and not options.directory.is_dir():
        parser.error(f'rosbag2 디렉터리가 없습니다 · {options.directory}')
    cv2.setNumThreads(1)
    try:
        return analyze_bag(options) if options.command == 'bag' else live(options)
    except (ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
