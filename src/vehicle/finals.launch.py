"""The whole finals run from one command: sensors, then both laps.

    ros2 launch src/vehicle/finals.launch.py
    ros2 launch src/vehicle/finals.launch.py mode:=drive confirmed:=true

`mode:=preview` is the default on purpose. Opening the motor should be a
thing somebody typed, not the thing that happens when they get the command
slightly wrong.

The camera and the lidar come up through hanyang_finals.sensor_launch, the
same path src/checks/single_sensor.launch.py uses, so the retry logic and
the driver arguments are the competition package's and not a second copy.

THREE THINGS THIS FILE HAS TO GET RIGHT, all of which bite silently:

  * Where `src` is. See the sys.path line below: `ros2` is a console script
    and the repository root is not on the path, so this file cannot import
    from `src` without putting it there.

  * Enter. `ros2 launch` gives its children a pipe for stdin, so a child
    that watches sys.stdin never sees the key that starts lap 1. The runner
    reads the controlling terminal by name instead; see lap_drive's
    `operator_tty`. `emulate_tty` below is about the child's OUTPUT, so that
    prints arrive a line at a time rather than in one lump at the end.
  * Which python. ROS and the `mujoco` environment are not the same
    interpreter, and `python -m src.vehicle.finals_drive` under the wrong
    one fails with ModuleNotFoundError for either `src` or `rclpy`. It
    defaults to the interpreter running this launch file, which is NOT the
    activated environment: `ros2` carries its own shebang, so sys.executable
    here is /usr/bin/python3 even after `conda activate mujoco`. That one
    does have rclpy, and needs numpy and cv2 on top to import `src`. Pass
    `python:=$(which python)` to run the laps under the conda environment
    instead, which is how every other module in this repository is run.

The command itself is built by finals_drive.runner_command, not here: an
unset LaunchConfiguration substitutes to an empty string, which is still an
argv element, and argparse stops on it after the sensors have come up.
"""
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from hanyang_finals.sensor_launch import sensor_arguments, start_sensors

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

from src.vehicle.finals_drive import runner_command  # noqa: E402

ARGUMENTS = ('camera_topic', 'lidar_topic', 'mode', 'confirmed', 'python',
             'lap1_speed', 'lap2_speed', 'cone_speed', 'bay_speed',
             'no_signal', 'log')


def start_run(context, *args, **kwargs):
    values = {name: LaunchConfiguration(name).perform(context)
              for name in ARGUMENTS}
    return [ExecuteProcess(
        cmd=runner_command(values, python=values['python'],
                           module='src.vehicle.finals_drive'),
        cwd=str(ROOT), output='screen', emulate_tty=True)]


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
        DeclareLaunchArgument('python', default_value=sys.executable,
                              description='src와 rclpy가 둘 다 보이는 인터프리터'),
        DeclareLaunchArgument('lap1_speed', default_value=''),
        DeclareLaunchArgument('lap2_speed', default_value=''),
        DeclareLaunchArgument('cone_speed', default_value=''),
        DeclareLaunchArgument('bay_speed', default_value=''),
        DeclareLaunchArgument('log', default_value=''),
        *sensor_arguments(),
        OpaqueFunction(function=start_sensors),
        OpaqueFunction(function=start_run),
    ])
