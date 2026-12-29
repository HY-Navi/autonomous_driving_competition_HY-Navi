"""정지한 차량에서 카메라 정책과 라이다 입력을 확인한다. 모터 연결이나 송신은 없다."""
import argparse
from contextlib import contextmanager
import json
from math import degrees
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

from .common import camera_args, json_file, make_run, subscribe, write_csv

if __name__ == '__main__' and not {'--help', '-h'}.intersection(sys.argv):
    from src.checks.ros_env import ensure_ros
    try:
        ensure_ros(module='src.measure.shadow')
    except RuntimeError as error:
        sys.exit(str(error))

from src.debug.sensor_metrics import lidar_metrics
from .latency import POLICY, Timing


@contextmanager
def start_sensors(node):
    """Use only the supplied camera and scan nodes, never the drive launch."""
    from src.checks import check_vehicle as checks

    # All freshly deployed copies must share the same Jetson lock.
    lock = Path.home()/'hy-navi-tools/src/checks/.sensor.lock'
    with checks.device_lock(lock, '센서 점검'):
        time.sleep(1.)  # Allow the ROS graph to discover existing publishers.
        if node.count_publishers('/camera/image_raw') or node.count_publishers('/scan'):
            raise RuntimeError('이미 발행 중인 센서가 있습니다. --start-sensors 없이 실행하세요.')
        env = checks.ros_environment(overlays=checks.OVERLAYS)
        from sim.rl.shadow_demo import PROFILE
        with NamedTemporaryFile(mode='w', suffix='.xml') as profile:
            profile.write(PROFILE)
            profile.flush()
            env['FASTRTPS_DEFAULT_PROFILES_FILE'] = profile.name
            with checks.sensor_launch(str(checks.HERE/'single_sensor.launch.py'),
                                      *checks.SENSORS.values(), env=env, timeout=8) as launch:
                yield launch


def stream_stats(rows, end_ns):
    times = [row['rx_ns'] for row in rows]
    gaps = [(b-a)/1e9 for a, b in zip(times, times[1:])]
    return dict(received=len(rows), hz=round(len(gaps)/sum(gaps), 2) if gaps and sum(gaps) else None,
                max_gap_s=round(max(gaps), 3) if gaps else None,
                last_age_s=round((end_ns-times[-1])/1e9, 3) if times else None)


def report(probe, scans, root, finished, end_ns):
    timing = probe.save(root)
    write_csv(root/'lidar.csv', scans)
    camera = stream_stats(probe.rows, end_ns)
    lidar = stream_stats(scans, end_ns)
    observed = [r for r in probe.rows if r['status'] == 'scheduled'
                and not r['missed'] and r['action_rad'] is not None]
    returns = [r for r in scans if r['valid_points']]
    issues = []
    if not finished:
        issues.append('측정 중단')
    if len(observed) < 8 or end_ns-observed[-1]['rx_ns'] >= 1_000_000_000:
        issues.append('최근 차선 관측과 조향 계산을 확인하세요. 출발 직선의 좌우 차선이 필요합니다.')
    if len(probe.tracker.samples) < 8:
        issues.append('양쪽 차선 간격이 일관된 영상 8장으로 투영각을 추정하지 못했습니다.')
    if len(returns) < 2 or end_ns-returns[-1]['rx_ns'] >= 1_000_000_000:
        issues.append('라이다 토픽과 반사점 수신 상태를 확인하세요.')
    actions = [r['action_rad'] for r in observed]
    summary = dict(stationary=True, mode=timing['mode'], issues=issues,
                   camera=camera, lidar=dict(**lidar, with_returns=len(returns)),
                   matched=timing['matched'], unobserved=timing['unobserved'],
                   action_range_rad=[min(actions), max(actions)] if actions else None,
                   pitch_samples=len(probe.tracker.samples),
                   effective_pitch_deg=degrees(probe.tracker.pitch) if probe.tracker.samples else None,
                   decision_ms=timing['decision_ms'],
                   slot_ms=timing['slot_ms'])
    json_file(root/'shadow.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    camera_args(parser)
    parser.add_argument('--scan-topic', default='/scan')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--policy', type=Path, default=POLICY, help='정지 점검용 5개 가중치 정책 JSON')
    parser.add_argument('--start-sensors', action='store_true', help='Jetson 기본 센서 두 개를 직접 시작하고 종료')
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= 600:
        parser.error('seconds 1..600')
    if args.start_sensors and (args.topic, args.scan_topic, args.domain_id) != ('/camera/image_raw', '/scan', 83):
        parser.error('--start-sensors는 도메인 83과 기본 토픽 전용입니다.')
    probe = Timing(calibration=args.calibration, weights_path=args.policy, stationary=True)
    scans = []

    def scan(msg, rx, ros):
        fields, _, (_, _, valid, _) = lidar_metrics(msg)
        scans.append(dict(rx_ns=rx, ros_ns=ros, points=fields['points'],
                          valid_points=int(valid.sum()), front_m=fields.get('front_m')))

    root = make_run(args.out, 'shadow')
    json_file(root/'source.json', dict(topic=args.topic, scan_topic=args.scan_topic,
              domain_id=args.domain_id, policy=args.policy.name, weights=probe.weights,
              calibration=str(args.calibration) if args.calibration else None))
    print('정지 점검 · 모터 미송신 · 출발 직선에서 양쪽 차선을 확인하세요.', flush=True)
    finished, end_ns = False, None
    try:
        finished, end_ns = subscribe(args, probe.receive, probe.tick, scan=scan,
                                     drivers=start_sensors if args.start_sensors else None)
    finally:
        result = report(probe, scans, root, finished, end_ns or time.monotonic_ns())
        print(json.dumps(result, indent=2, ensure_ascii=False))
    if result['issues']:
        sys.exit('정지 점검 미완료 · shadow.json의 issues를 확인하세요.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
