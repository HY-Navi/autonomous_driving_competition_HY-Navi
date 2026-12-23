#!/usr/bin/env bash
set -u

status=0
for device in /dev/video0 /dev/ttyUSB0 /dev/arduino; do
    if [[ ! -c "$device" ]]; then
        printf '미발견  %s\n' "$device"
        status=1
    elif [[ ! -r "$device" || ! -w "$device" ]]; then
        printf '권한 확인 필요  %s → %s\n' "$device" "$(readlink -f "$device")"
        status=1
    else
        printf '경로·권한 확인  %s → %s\n' "$device" "$(readlink -f "$device")"
    fi
done

for setup in /opt/ros/humble/setup.bash "$HOME/ros2_ws/install/setup.bash" "$HOME/hanyang_finals/install/setup.bash"; do
    if [[ -r "$setup" ]]; then
        printf '설치 확인  %s\n' "$setup"
    else
        printf '설치 또는 빌드 필요  %s\n' "$setup"
        status=1
    fi
done
exit "$status"
