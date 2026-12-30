# Jetson 장치 점검

아래 명령은 **실차 Jetson**에서 실행한다. 차량 없이 보고서를 만들거나 시뮬레이션을 확인하려면 [카메라·라이다 진단](../../docs/sensors.md)과 [시뮬레이션](../../sim/README.md)을 참고한다.

## 준비

Jetson에 ROS 2 Humble, `cv_bridge`와 대회 패키지의 빌드 결과 `~/ros2_ws/install`, `~/hanyang_finals/install`이 필요하다. PC의 저장소에서 아래 파일을 Jetson으로 복사한다. 장치 점검만 쓸 때는 첫 행만 필요하다.

| PC의 원본 파일 | Jetson의 대상 폴더 |
|---|---|
| `src/checks/*.py` 전체 | `~/hy-navi-tools/src/checks/` |
| `src/debug/*.py` 전체와 `src/debug/timeline.html` | `~/hy-navi-tools/src/debug/` |

Ubuntu 22.04의 Humble은 Python 3.10을 사용한다. Jetson에 해당 버전의 Conda 환경이 없다면 아래 명령으로 한 번 만든다. PC에서 시뮬레이션에 사용하는 환경은 변경하지 않는다.

```console
conda create -n mujoco -c conda-forge python=3.10 "numpy<2" opencv pyserial pyyaml
```

Jetson의 터미널마다 환경을 활성화하고 프로젝트 최상위로 이동한다. ROS 경로는 [ros_env.py](ros_env.py)가 실행 프로세스에 설정한다.

```console
conda activate mujoco
cd ~/hy-navi-tools
python -m src.checks.check_vehicle devices
```

`devices`는 장치를 열지 않고 카메라 `/dev/video0`, 라이다 `/dev/ttyUSB0`, Arduino `/dev/arduino`의 경로와 읽기·쓰기 권한을 확인한다. ROS 패키지 색인에서 `rclpy`, `sllidar_ros2`, `hanyang_finals` 설치 여부도 확인한다.

## 카메라와 라이다

`camera`, `lidar`, `view`는 **한 번에 하나씩** 실행한다. 센서 점검은 모터 노드를 시작하지 않는다. ROS 도메인 83과 로컬 탐색을 사용한다.

```console
python -m src.checks.check_vehicle camera
python -m src.checks.check_vehicle lidar
```

각 명령은 선택한 센서를 약 12초간 측정하고 수신률과 최대 공백을 출력한다. 카메라는 해상도와 색 형식을 확인한다. 라이다는 센서 높이에 평평한 판을 두고 정면 0.5 m와 1 m에서 전방 최근접 거리가 실제 거리와 함께 바뀌는지 본다.

두 센서를 함께 보려면 차량의 TigerVNC 데스크톱 `:2`를 열고 다음 명령을 실행한다. `xdpyinfo`로 해당 화면의 인증을 확인한다.

```console
python -m src.checks.check_vehicle view
```

왼쪽이 카메라 영상, 오른쪽이 위에서 본 라이다 화면이다. 위쪽은 차량 정면, 원 간격은 1 m다. `Front`는 전방 ±18° 안의 최근접 거리다. 센서 입력이 1초 넘게 끊기면 해당 화면에 `Waiting`이 나타난다. 입력이 돌아오면 자동으로 갱신한다. 화면에서 `q` 또는 `Esc`, 터미널에서 `Ctrl+C`를 누르면 창과 센서가 함께 종료된다.

## 바퀴

중립·바퀴 점검과 [실차 WASD](../control/README.md)는 같은 잠금을 사용한다. 이전 버전에서 갱신할 때는 `runtime.py`를 포함한 `src/checks/*.py` 전체를 복사한다.

정지 상태에서 `python -m src.checks.check_vehicle neutral`로 Arduino 연결을 확인한다. 응답 여부만으로 실제 바퀴 작동 여부를 판단할 수 없다.

다른 차량 제어 프로그램을 종료한다. 승인된 방법으로 차량을 고정하고 구동륜을 띄운 상태에서 현장의 구동 차단 수단을 준비한다. **다음 명령은 실제로 바퀴를 움직인다.** 대화형 터미널에서 한 번에 한 방향만 실행하고 방향과 정지를 눈으로 확인한다.

```console
python -m src.checks.check_vehicle wheel left --confirmed
python -m src.checks.check_vehicle wheel right --confirmed
python -m src.checks.check_vehicle wheel forward --confirmed
python -m src.checks.check_vehicle wheel forward --confirmed --speed 96 --seconds 10
```

Arduino 준비 후 1초간 중립을 보내고 선택한 동작을 2초간 유지한다. 좌우는 속도 중립에서 조향값 80 또는 100을 보내고 전진은 조향 중립에서 속도값 98을 보낸다. 정상 종료와 Ctrl+C 처리에서 0.5초간 중립 신호를 보낸다. 시리얼이 끊기면 중립 신호를 전달할 수 없으므로 현장에서 구동을 차단한다.

[첫 화면](../../README.md) · [실차 점검표](../../docs/01-first-drive.md) · [시험 기록](../../results/README.md)
