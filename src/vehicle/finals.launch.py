"""The whole finals run from one command: sensors, then both laps.

    ros2 launch src/vehicle/finals.launch.py
    ros2 launch src/vehicle/finals.launch.py mode:=drive confirmed:=true

`mode:=preview` is the default on purpose. Opening the motor should be a
thing somebody typed, not the thing that happens when they get the command
slightly wrong.

The camera and the lidar come up through hanyang_finals.sensor_launch, the
same path src/checks/single_sensor.launch.py uses, so the retry logic and
the driver arguments are the competition package's and not a second copy.

FIVE THINGS THIS FILE HAS TO GET RIGHT, all of which bite silently:

  * Which devices. `sensor_arguments` defaults both device paths to '' and
    `start_sensors` reads that as "do not start this sensor", so declaring
    the arguments and leaving them unset brought the launch up with no
    sensors and no error. `sensor_devices` below supplies the car's.


  * Where `src` is. See the sys.path line below: `ros2` is a console script
    and the repository root is not on the path, so this file cannot import
    from `src` without putting it there.

  * Where the overlays are. `import hanyang_finals` needs ~/hanyang_finals
    on the path, and the sensor drivers need ~/ros2_ws. Both come from
    sourcing a setup.bash, which a login shell does not do, so the run died
    at `ModuleNotFoundError: No module named 'hanyang_finals'` unless three
    source lines were typed first. `source_overlays` below does that part in
    Python; see src/checks/ros_env.py.

  * Enter. `ros2 launch` gives its children a pipe for stdin, so a child
    that watches sys.stdin never sees the key that starts lap 1. The runner
    reads the controlling terminal by name instead; see lap_drive's
    `operator_tty`. `emulate_tty` below is about the child's OUTPUT, so that
    prints arrive a line at a time rather than in one lump at the end.

  * Which python. ROS and the `mujoco` environment are not the same
    interpreter, and `python -m src.vehicle.finals_drive` under the wrong
    one fails with ModuleNotFoundError for either `src` or `rclpy`. The
    interpreter running this file is NOT the activated environment: `ros2`
    carries its own shebang, so sys.executable here is /usr/bin/python3 even
    after `conda activate mujoco`. `interpreter` below picks the one that
    works and says which it picked; `python:=` overrides it.

The command itself is built by finals_drive.runner_command, not here: an
unset LaunchConfiguration substitutes to an empty string, which is still an
argv element, and argparse stops on it after the sensors have come up.
"""
import subprocess
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, LogInfo,
                            OpaqueFunction)
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[2]
# `src` on the path before importing from it. `ros2` is a console script, so
# sys.path[0] is /opt/ros/<distro>/bin and the repository root is nowhere on
# it; a launch file is then loaded by importlib from its own path, which adds
# nothing either. So `import src...` here raised ModuleNotFoundError no matter
# which directory the command was typed in, and the run died before the
# sensors, let alone Enter. The child process does not need this - it is
# started as `python -m` with cwd=ROOT, and -m puts cwd on the path itself.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checks.ros_env import source_overlays  # noqa: E402

# The workspaces a shell would have sourced. ~/ros2_ws carries the lidar
# driver, ~/hanyang_finals the sensor launch and the motor. /opt/ros is left
# out on purpose: without it there is no `ros2` command to have started this.
OVERLAYS = ('~/ros2_ws/install', '~/hanyang_finals/install')
PREFIXES = source_overlays(*OVERLAYS)

from hanyang_finals.sensor_launch import sensor_arguments, start_sensors  # noqa: E402
from src.vehicle.finals_drive import runner_command  # noqa: E402

# Where `conda activate mujoco` would have pointed. Resolved rather than
# trusted; see `interpreter`.
CONDA_PYTHON = '~/miniforge3/envs/mujoco/bin/python'

# The devices on the car, as src/checks/check_vehicle.py names them.
DEVICES = {'camera_device': '/dev/video0', 'lidar_port': '/dev/ttyUSB0'}

ARGUMENTS = ('camera_topic', 'lidar_topic', 'mode', 'confirmed', 'python',
             'lap1_speed', 'lap2_speed', 'cone_speed', 'bay_speed',
             'no_signal', 'log', 'save', 'save_every', 'run_id')


def interpreter():
    """The interpreter the laps run under, preferring the `mujoco` environment.

    AGENTS.md puts every module in this repository in that environment, and
    `python:=$(which python)` was the way to say so by hand - one more thing to
    remember at the start line, and `conda` is not even initialised in a plain
    ssh shell on the car, so `conda activate mujoco` there answers `command not
    found`. This looks for the environment itself instead.

    It is checked and not assumed, because the environment only works here if it
    can see rclpy, which it gets from PYTHONPATH rather than from its own
    site-packages: that depends on the overlays above and on the interpreter
    being the 3.10 that Humble was built against. A wrong guess would turn a run
    that works into ModuleNotFoundError at the start line, so when the check
    fails this falls back to the interpreter running the launch file.

    /usr/bin/python3 is a real fallback and not a last resort: measured on the
    car 2026-12-31, it imports rclpy, numpy and cv2 and carried finals_drive all
    the way to the sensor wait. mujoco itself is not installed on the car and
    nothing under src/vehicle imports it.
    """
    found = Path(CONDA_PYTHON).expanduser()
    if not found.is_file():
        return sys.executable
    try:
        probe = subprocess.run([str(found), '-c', 'import rclpy, numpy, cv2'],
                               capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return sys.executable
    return str(found) if probe.returncode == 0 else sys.executable


def sensor_devices():
    """The package's sensor arguments, with the car's devices as the defaults.

    `sensor_arguments` defaults both device paths to '', and `start_sensors`
    reads an empty path as "do not start this sensor": it returns an empty
    action list, so the launch comes up with no camera, no lidar, and no error
    of any kind. That is right for src/checks/single_sensor.launch.py, which
    picks one device on the command line to check it on its own, and wrong
    here, where the run needs both.

    Measured on the car 2026-12-31: the launch started one process, the runner,
    and died ten seconds later at `카메라, 라이다 수신 없음` while /dev/video0,
    /dev/video1, /dev/ttyUSB0 and /dev/arduino were all present and writable.
    Nothing in the log said the sensors had been skipped.

    Anything the package declares that is not a device keeps the package's own
    default. A device it stops declaring raises instead of going quiet again.
    """
    declared = {argument.name: argument for argument in sensor_arguments()}
    missing = [name for name in DEVICES if name not in declared]
    if missing:
        raise RuntimeError(
            'hanyang_finals.sensor_arguments가 ' + ', '.join(missing)
            + '를 선언하지 않습니다 · 그 센서는 조용히 안 켜집니다')
    return ([DeclareLaunchArgument(name, default_value=path,
                                   description='비우면 그 센서를 켜지 않는다')
             for name, path in DEVICES.items()]
            + [argument for name, argument in declared.items()
               if name not in DEVICES])


def start_run(context, *args, **kwargs):
    values = {name: LaunchConfiguration(name).perform(context)
              for name in ARGUMENTS}
    return [
        LogInfo(msg=f'인터프리터 {values["python"]} · 오버레이 '
                    f'{", ".join(str(p) for p in PREFIXES) or "없음"}'),
        ExecuteProcess(
            cmd=runner_command(values, python=values['python'],
                               module='src.vehicle.finals_drive'),
            cwd=str(ROOT), output='screen', emulate_tty=True),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('lidar_topic', default_value='/scan'),
        DeclareLaunchArgument('mode', default_value='preview',
                              choices=['preview', 'drive'],
                              description='preview는 모터를 열지 않는다'),
        DeclareLaunchArgument('confirmed', default_value='false',
                              choices=['true', 'false'],
                              description='mode:=drive에 필요하다'),
        DeclareLaunchArgument('no_signal', default_value='false',
                              choices=['true', 'false'],
                              description='2랩이 신호등을 기다리지 않는다'),
        DeclareLaunchArgument('python', default_value=interpreter(),
                              description='src와 rclpy가 둘 다 보이는 인터프리터'),
        DeclareLaunchArgument('lap1_speed', default_value=''),
        DeclareLaunchArgument('lap2_speed', default_value=''),
        DeclareLaunchArgument('cone_speed', default_value=''),
        DeclareLaunchArgument('bay_speed', default_value=''),
        DeclareLaunchArgument('log', default_value=''),
        DeclareLaunchArgument('save', default_value='',
                              description='주행 중 사진을 저장할 폴더'),
        DeclareLaunchArgument('save_every', default_value='',
                              description='save:= 저장 간격 초 (기본 0.5)'),
        DeclareLaunchArgument('run_id', default_value='',
                              description='CSV와 사진에 붙일 실행 시각'),
        *sensor_devices(),
        OpaqueFunction(function=start_sensors),
        OpaqueFunction(function=start_run),
    ])
