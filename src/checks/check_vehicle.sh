#!/usr/bin/env bash
set -eo pipefail

tool_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package_dir="$HOME/hanyang_finals"
mode=${1:-}
case "$mode" in
    devices) exec bash "$tool_dir/check_jetson_devices.sh" ;;
    camera|lidar|view|neutral|wheel) shift ;;
    *) echo '사용법: check_vehicle.sh {devices|camera|lidar|view|neutral|wheel {left|right|forward} --confirmed}' >&2; exit 2 ;;
esac

source /opt/ros/humble/setup.bash
source "$HOME/ros2_ws/install/setup.bash"
source "$package_dir/install/setup.bash"

case "$mode" in
    neutral) exec ros2 run hanyang_finals motor_check --port /dev/arduino ;;
    wheel) exec python3 "$tool_dir/check_wheel.py" "$@" ;;
esac

# Only one check at a time may open the camera or LiDAR.
exec 9>"$tool_dir/.sensor.lock"
flock -n 9 || { echo '센서 점검이 이미 실행 중입니다. 기존 점검을 먼저 종료하세요.' >&2; exit 1; }
export ROS_DOMAIN_ID=83
export ROS_LOCALHOST_ONLY=1
case "$mode" in
    view)
        # TigerVNC port 5902 is display :2 on the competition Jetson.
        export DISPLAY=:2 XAUTHORITY="$HOME/.Xauthority"
        if ! xdpyinfo >/dev/null 2>&1; then
            echo 'Jetson의 VNC 화면(:2)에 접근할 수 없습니다. VNC 연결을 확인하세요.' >&2
            exit 1
        fi
        exec python3 "$tool_dir/view_sensors.py"
        ;;
    camera) sensor_arg='camera_device:=/dev/video0' ;;
    lidar)  sensor_arg='lidar_port:=/dev/ttyUSB0' ;;
esac

timeout --signal=TERM --kill-after=4s 25s \
    ros2 launch hanyang_finals drive.launch.py enable_motion:=false "$sensor_arg" &
launch_pid=$!
cleanup() {
    kill -TERM "$launch_pid" 2>/dev/null || true
    wait "$launch_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 "$tool_dir/check_sensor.py" "$mode"
