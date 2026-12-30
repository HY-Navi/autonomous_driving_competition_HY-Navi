"""Jetson device, sensor and wheel checks. Run from the repository root."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

from .ros_env import ros_environment
from .runtime import device_lock, motor_lock, sensor_launch
from .vnc_display import setup_vnc_display


HERE = Path(__file__).resolve().parent
OVERLAYS = ('~/ros2_ws/install', '~/hanyang_finals/install')
SENSORS = {'camera': 'camera_device:=/dev/video0', 'lidar': 'lidar_port:=/dev/ttyUSB0'}


def check_devices():
    """Inspect device permissions and ROS package indexes without opening hardware."""
    status = 0
    for name in ('/dev/video0', '/dev/ttyUSB0', '/dev/arduino'):
        device = Path(name)
        if not device.is_char_device():
            print(f'미발견  {device}')
            status = 1
        elif not os.access(device, os.R_OK | os.W_OK):
            print(f'권한 확인 필요  {device} → {device.resolve()}')
            status = 1
        else:
            print(f'경로·권한 확인  {device} → {device.resolve()}')

    packages = [(OVERLAYS[0], 'sllidar_ros2'), (OVERLAYS[1], 'hanyang_finals')]
    try:
        distro = ros_environment()['ROS_DISTRO']
        packages.insert(0, (f'/opt/ros/{distro}', 'rclpy'))
    except RuntimeError as error:
        print(error)
        status = 1
    for folder, package in packages:
        root = Path(folder).expanduser()
        marker = Path('share/ament_index/resource_index/packages') / package
        # Colcon supports both merged and per-package install trees.
        if any(os.access(prefix / marker, os.R_OK) for prefix in (root, root / package)):
            print(f'설치 확인  {package} · {root}')
        else:
            print(f'설치 또는 빌드 필요  {package} · {root}')
            status = 1
    return status


def check_sensor(mode, env):
    with sensor_launch(str(HERE / 'single_sensor.launch.py'), SENSORS[mode], env=env) as launch:
        try:
            result = subprocess.run([sys.executable, '-m', 'src.checks.check_sensor', mode],
                                    env=env, timeout=25)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('센서 점검 제한 시간 25초를 넘겼습니다.') from error
        if launch.poll() is not None:
            raise RuntimeError('센서 실행이 종료됐습니다. 위의 장치 로그를 확인하세요.')
        return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description='Jetson 장치 점검')
    commands = parser.add_subparsers(dest='mode', required=True)
    for mode in ('devices', 'camera', 'lidar', 'view', 'neutral'):
        commands.add_parser(mode)
    wheel = commands.add_parser('wheel', allow_abbrev=False)
    wheel.add_argument('direction', choices=('left', 'right', 'forward'))
    wheel.add_argument('--confirmed', action='store_true', required=True,
                       help='차체 고정, 구동륜 분리, 즉시 구동 차단 수단 확인')
    wheel.add_argument('--steer', type=int,
                       help='조향 바이트를 직접 지정한다 45~135, 90 직선')
    wheel.add_argument('--seconds', type=float,
                       help='그 각도를 유지하는 시간 초 (기본 2.0, 최대 60)')
    wheel.add_argument('--speed', type=int,
                       help='forward가 보낼 구동 바이트 90 정지 ~ 119 최대 (기본 98). '
                            '데드밴드를 재려면 바퀴를 바닥에 두고 쓴다')
    args = parser.parse_args(argv)
    if args.mode == 'devices':
        return check_devices()
    if args.mode == 'wheel' and not sys.stdin.isatty():
        parser.error('바퀴 점검은 대화형 터미널에서만 실행하세요.')

    if args.mode == 'view':
        setup_vnc_display()
    env = ros_environment(overlays=OVERLAYS)
    if args.mode == 'neutral':
        with motor_lock() as lock:
            os.set_inheritable(lock.fileno(), True)
            return os.execvpe('ros2', ['ros2', 'run', 'hanyang_finals', 'motor_check',
                                      '--port', '/dev/arduino'], env)
    if args.mode == 'wheel':
        forward = [args.direction, '--confirmed']
        if args.steer is not None:
            forward += ['--steer', str(args.steer)]
        if args.seconds is not None:
            forward += ['--seconds', str(args.seconds)]
        if args.speed is not None:
            forward += ['--speed', str(args.speed)]
        return os.execve(sys.executable,
                         [sys.executable, '-m', 'src.checks.check_wheel', *forward], env)

    env['ROS_DOMAIN_ID'] = '83'
    if env['ROS_DISTRO'] == 'jazzy':
        env.pop('ROS_LOCALHOST_ONLY', None)
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    else:
        env['ROS_LOCALHOST_ONLY'] = '1'
    with device_lock(HERE / '.sensor.lock', '센서 점검') as lock:
        if args.mode == 'view':
            # The viewer replaces this process and holds the lock until exit.
            os.set_inheritable(lock.fileno(), True)
            return os.execve(sys.executable, [sys.executable, '-m', 'src.checks.view_sensors'], env)
        return check_sensor(args.mode, env)


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
