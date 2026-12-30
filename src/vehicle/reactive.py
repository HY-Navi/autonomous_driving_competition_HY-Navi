"""Supervised camera steering on Jetson. Dry run by default. One start per session."""
import argparse
from contextlib import ExitStack
import csv
from math import isfinite
import os
import select
import signal
import sys
import time

from src.measure.common import json_file, make_run
from src.measure.motor import OVERLAYS
from src.vehicle.guarded_motor import GuardedMotor, validate_speed
from src.vehicle.lidar_guard import (MAX_AGE_NS, LidarStop, assess, check_mission_wait,
                                     check_scan, clearance)


class StopRequested(Exception):
    """An explicit operator stop ends this session without rearming."""


def parse_speed_options(parser, argv):
    """Shared CLI contract for the PC supervisor and the Jetson."""
    parser.add_argument('--straight-code', type=int,
                        help='미션 직선 구간 전진 코드 상한 98~110 (기본 98)')
    parser.add_argument('--verified-speed-bound', type=float,
                        help='전진 코드 110의 실측 속도 상한(m/s), 98 초과 설정 시 필수')
    args = parser.parse_args(argv)
    if not args.mission and (args.straight_code is not None or args.verified_speed_bound is not None):
        parser.error('--straight-code와 --verified-speed-bound는 미션 전용입니다.')
    if args.straight_code is None:
        args.straight_code = 98
    try:
        validate_speed(args.straight_code, args.verified_speed_bound)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def speed_label(code, bound):
    label = '고정 전진 98' if code == 98 else f'기본 전진 98 · 직선 최대 {code}'
    return label if bound is None else f'{label} · 110 실측 상한 {bound} m/s'


def log_lidar_stop(root, error, mission):
    """Keep only the failing sweep and steering history, after motor.stop()."""
    info = dict(reason=str(error))
    if mission is not None:
        info.update(phase=mission.driver.phase, commands=list(mission.guard.commands),
                    scan_ns=mission.guard.stamp, checked_ns=mission.guard.checked_ns,
                    speed_bound_mps=mission.guard.speed_bound,
                    stopped_ns=time.monotonic_ns())
        sweep = getattr(mission, 'latest_sweep', None)
        if sweep is not None:
            from src.measure.scans import ScanLog
            try:
                log = ScanLog(root)
                log.receive(*sweep)
                log.close()
            except (OSError, ValueError, RuntimeError) as exc:
                info['scan_error'] = str(exc)
    json_file(root/'lidar_stop.json', info)


def operator_input(last, now, *, onboard):
    # Onboard runs use a stop-only channel. Supervised runs require heartbeats.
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


def operate(node, motor, launch, root, live, stopping, frames=None, scans=None, *, onboard=False,
            policy=None, mission=None):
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
        limit = 100_000_000 if key == 'image' else MAX_AGE_NS
        if ns <= stamps.get(key, 0) or not 0 <= age < limit:
            if not active and key not in stamps:
                return None  # Discard startup backlog while stationary.
            if key == 'scan':
                reason = 'timestamp' if ns <= stamps.get(key, 0) else 'stale'
                raise LidarStop(f'라이다 {reason} · 시각 역행·중복 또는 지연 {age*1e-6:.1f} ms')
            raise RuntimeError(f'{key} 시각 지연 또는 중복')
        stamps[key] = ns
        return time.monotonic_ns() - age

    def lidar(msg):
        nonlocal front, last_scan
        if mission is not None:
            mission.latest_sweep = msg, time.monotonic_ns(), node.get_clock().now().nanoseconds
        captured = timestamp(msg, 'scan')
        if captured is None:
            return
        if mission is not None and last_scan is not None:
            check_mission_wait(time.monotonic()-last_scan)
        last_scan = captured * 1e-9
        if scans is not None:
            scans.receive(msg, time.monotonic_ns(), node.get_clock().now().nanoseconds)
        if mission is not None:
            try:
                front = mission.scan(msg, captured)
            except LidarStop:
                raise
            except (RuntimeError, ValueError) as exc:
                raise LidarStop(f'라이다 mission_scan · {exc}') from exc
            motor.scan(captured)
        else:
            try:
                result = assess(msg)
            except ValueError as exc:
                raise LidarStop('라이다 invalid_geometry · 스캔 형식 오류') from exc
            front = result.require(time.monotonic()-last_scan)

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
        if mission is not None:
            if last_scan is None:
                return
            check_mission_wait(time.monotonic()-last_scan)
            code, moving = mission.update(rgb, captured)
            speed = mission.speed_code if moving else 90
            if mission.finished:
                motor.stop()
                print('미션 종료 · 구동 중립 요청', flush=True)
                raise StopRequested
            if mission.ready:
                if not active:
                    if any(node.count_publishers(t) != 1 for t in ('/camera/image_raw','/scan')):
                        raise RuntimeError('센서 발행자 수 확인 필요')
                    active = True
                    print('미션 정렬 확인 · 녹색 신호 대기', flush=True)
                check_operator()
                check_mission_wait(time.monotonic()-last_scan)
                motor.update(code, captured, moving=moving, speed_code=speed)
            cues = mission.driver.cues
            avoidance = ('path_avoid' if cues.get('path_avoid') else
                         'edge_avoid' if cues.get('edge_avoid') else
                         'edge_pass' if cues.get('edge_pass') else
                         'lane_change' if mission.driver.shift is not None else '')
            writer.writerow((captured, mission.driver.steer, code, front, active,
                             stamps['image'], mission.driver.phase, moving,
                             stamps['scan'], mission.guard.coverage_reason, avoidance, speed))
            return
        angle = policy.update(rgb) if policy is not None else steer_frame(rgb)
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
                if policy is not None and len(policy.arc.samples) < 8:
                    raise RuntimeError('출발선 양쪽 차선 확인 필요')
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
        writer.writerow(('frame_ns','angle_rad','steer','front_m','active','header_ns')+
                        (('phase','moving','scan_header_ns','lidar_coverage','avoidance','speed_code')
                         if mission is not None else ()))
        while rclpy.ok() and not stopping():
            now = time.monotonic()
            check_operator()
            if not live and now-started >= 8.:
                if not active:
                    raise RuntimeError('주행 전 검사 미완료')
                if mission is not None:
                    print(f'무구동 검사 · 현재 단계 {mission.driver.phase} · '
                          f'녹색 출발 조건 확인 {"완료" if mission.driver.phase != "start" else "안 됨"}',
                          flush=True)
                return
            if launch.poll() is not None:
                raise RuntimeError('센서 종료')
            if active:
                if mission is not None:
                    check_mission_wait(now-last_scan)
                else:
                    check_scan(front, now-last_scan)
            elif now-started > 12.:
                raise RuntimeError('센서 준비 시간 초과')
            motor.check()
            rclpy.spin_once(node, timeout_sec=.01)
        raise StopRequested


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--live', action='store_true')
    p.add_argument('--confirmed', action='store_true')
    p.add_argument('--record', action='store_true')
    p.add_argument('--racing', action='store_true', help='카메라 ARS 조향과 기존 고정 전진값')
    p.add_argument('--mission', action='store_true', help='RGB·라이다 2랩 미션')
    p.add_argument('--policy-id', help='PC에서 선택한 미션 가중치 식별자')
    p.add_argument('--runtime-id', help='PC에서 선택한 미션 코드 식별자')
    p.add_argument('--onboard', action='store_true',
                   help='Jetson 단독 제어, 표준입력이나 기록 폴더의 STOP 파일로 정지')
    args = parse_speed_options(p, argv)
    if args.live != args.confirmed:
        p.error('실차는 --live --confirmed 모두 필요합니다.')
    if args.mission and (not args.onboard or args.racing or args.record):
        p.error('미션은 --onboard 단독 모드로만 실행합니다.')
    if (args.policy_id or args.runtime_id) and not args.mission:
        p.error('--policy-id와 --runtime-id는 미션 전용입니다.')
    mission = None
    if args.mission:
        # Only standard-library imports until ensure_ros has resolved loader paths.
        from scripts import mission_kit
        policy_id = mission_kit.policy_id()
        runtime_id = mission_kit.runtime_id()
        if (args.live or args.policy_id is not None) and args.policy_id != policy_id:
            p.error('미션 가중치 식별자 확인 필요')
        if (args.live or args.runtime_id is not None) and args.runtime_id != runtime_id:
            p.error('미션 실행 코드 식별자 확인 필요')
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.vehicle.reactive', overlays=OVERLAYS)
    os.environ.update(ROS_LOCALHOST_ONLY='1', ROS_DOMAIN_ID='83')
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from src.measure.shadow import start_sensors
    policy = None
    if args.mission:
        from .mission_adapter import MissionAdapter
        mission = MissionAdapter.from_file(straight_code=args.straight_code,
                                           speed_bound=args.verified_speed_bound)
        if policy_id != mission_kit.policy_id() or runtime_id != mission_kit.runtime_id():
            raise RuntimeError('로드 도중 미션 정책 또는 코드가 변경됐습니다.')
        speed = speed_label(args.straight_code, args.verified_speed_bound)
        print(f'RGB + 라이다 · 5 Hz · {speed} · 정책 {policy_id} · 코드 {runtime_id}', flush=True)
    if args.racing:
        from sim.rl.racing_policy import CameraPolicy
        policy = CameraPolicy()
    stop = False

    def interrupt(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    root = make_run(None, 'drive' if args.live else 'dry')
    if mission is not None:
        json_file(root/'mission.json', dict(policy_id=policy_id, runtime_id=runtime_id, live=args.live,
                                            straight_code=args.straight_code,
                                            verified_speed_bound=args.verified_speed_bound))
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
            with GuardedMotor(root, live=args.live, straight_code=args.straight_code,
                              verified_speed_bound=args.verified_speed_bound) as motor:
                try:
                    operate(node, motor, launch, root, args.live, lambda: stop, frames, scans,
                            onboard=args.onboard, policy=policy, mission=mission)
                except StopRequested:
                    motor.stop()
                    if not args.live:
                        raise RuntimeError('주행 전 검사 중단') from None
                    if mission is None or not mission.finished:
                        print('사용자 정지 요청 수신', flush=True)
                except RuntimeError as exc:
                    motor.stop()
                    if isinstance(exc, LidarStop) or '라이다' in str(exc):
                        log_lidar_stop(root, exc, mission)
                    raise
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
