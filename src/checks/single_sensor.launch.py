"""Run only the selected sensor through the supplied driver and retry logic."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction

from hanyang_finals.sensor_launch import sensor_arguments, start_sensors


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('camera_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('lidar_topic', default_value='/scan'),
        *sensor_arguments(),
        OpaqueFunction(function=start_sensors),
    ])
