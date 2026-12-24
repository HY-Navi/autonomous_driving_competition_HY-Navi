"""Jetson device, sensor and wheel checks. Run from the repository root."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys

from .ros_env import ros_environment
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
    launch = subprocess.Popen(
        ['ros2', 'launch', str(HERE / 'single_sensor.launch.py'), SENSORS[mode]],
        env=env, start_new_session=True)
    try:
        result = subprocess.run([sys.executable, '-m', 'src.checks.check_sensor', mode],
                                env=env, timeout=25)
        if launch.poll() is not None:
            raise RuntimeError('센서 실행이 종료됐습니다. 위의 장치 로그를 확인하세요.')
        return result.returncode
    except subprocess.TimeoutExpired as error:
        raise RuntimeError('센서 점검 제한 시간 25초를 넘겼습니다.') from error
    finally:
        if launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try:
                launch.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGKILL)
                launch.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Jetson 장치 점검')
    commands = parser.add_subparsers(dest='mode', required=True)
    for mode in ('devices', 'camera', 'lidar', 'view', 'neutral'):
        commands.add_parser(mode)
    wheel = commands.add_parser('wheel', allow_abbrev=False)
    wheel.add_argument('direction', choices=('left', 'right', 'forward'))
    wheel.add_argument('--confirmed', action='store_true', required=True,
                       help='차체 고정, 구동륜 분리, 즉시 구동 차단 수단 확인')
    args = parser.parse_args(argv)
    if args.mode == 'devices':
        return check_devices()
    if args.mode == 'wheel' and not sys.stdin.isatty():
        parser.error('바퀴 점검은 대화형 터미널에서만 실행하세요.')

    if args.mode == 'view':
        setup_vnc_display()
    env = ros_environment(overlays=OVERLAYS)
    if args.mode == 'neutral':
        return os.execvpe('ros2', ['ros2', 'run', 'hanyang_finals', 'motor_check',
                                  '--port', '/dev/arduino'], env)
    if args.mode == 'wheel':
        return os.execve(sys.executable, [sys.executable, '-m', 'src.checks.check_wheel',
                                         args.direction, '--confirmed'], env)

    env['ROS_DOMAIN_ID'] = '83'
    if env['ROS_DISTRO'] == 'jazzy':
        env.pop('ROS_LOCALHOST_ONLY', None)
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    else:
        env['ROS_LOCALHOST_ONLY'] = '1'
    with (HERE / '.sensor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('센서 점검이 이미 실행 중입니다. 기존 점검을 먼저 종료하세요.') from error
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
