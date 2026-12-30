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


## 속도 보정: 주황 점선 5.00 m

줄자는 필요 없다. 아래 추월 차선의 주황 점선이 도면상 정확히 **5.00 m**다 — `sim/track/build.py`가 `x = i × 0.25`로 i가 −10에서 10까지 21개를 깔고 양 끝을 ±2.5에서 자르므로, 바깥 끝에서 끝까지가 5.00 m다. 간격은 0.25 m, 점 하나가 0.15 m.

차를 점선 한쪽 끝에 두고 직진으로 보낸 뒤, 반대쪽 끝을 지나는 데 걸린 시간을 잰다.

```
conda activate mujoco
python -m src.checks.check_vehicle wheel forward --confirmed --speed 98 --seconds 40
```

**점선 끝에 닿으면 `Ctrl-C`**. 그러면 실제로 구동한 시간이 찍힌다:

```
바퀴 확인 · 조향 90 (직진), 속도 98, 40.00초 · 점선 끝에서 Ctrl-C
구동 98 · 15.83초 · 475프레임
```

`src/vehicle/wasd_receiver.py`가 W를 뗄 때 쓰는 줄과 같은 형식이라 두 방법을 같게 읽으면 된다. 스톱워치는 필요 없다. `Ctrl-C`는 언제든 중립으로 돌아간다.

### 윈도우에서는 이쪽을 쓴다

[PC 조작 창](../control/README.md)은 `tkinter`의 `createfilehandler`로 젯슨 응답을 받는데 그 함수가 윈도우에 없다. 그래서 WASD 창은 리눅스 PC에서만 뜬다. 반면 이 점검은 **젯슨에서 돌고 SSH 터미널만 있으면 되므로 윈도우에서도 그대로 된다.**

```
ssh huins@<젯슨 IP>
conda activate mujoco
python -m src.checks.check_vehicle wheel forward --confirmed --speed 98 --seconds 40
```

대화형 터미널이어야 한다 (`--confirmed`가 `isatty`를 본다). 측정값은 같다 — 어느 쪽이든 모터에 실제로 간 명령만 센다.

**2026-12-30에 두 번 쟀다.**

    구동  98 · 19.51초 · 579프레임   ->  0.2563 m/s
    구동 110 ·  3.73초 · 111프레임   ->  1.3405 m/s

두 점이 **바이트 90을 지나는 직선 위에 없다.** 12바이트 올렸더니 속도가 5.23배가 됐는데, 90 기준 비례라면 2.50배여야 한다. `v = k × (바이트 − b₀)`로 맞추면:

    b₀ = (110 − 5.2306 × 98) / (1 − 5.2306) = 95.163      데드밴드
    k  = 0.2563 / (98 − 95.163) = 0.09035 m/s per byte

이 `b₀`가 데드밴드고, 그게 이 측정의 수확이다. 재기 전부터 알던 사실과 맞아떨어진다 — **2026-12-29에 바이트 94를 20초 눌렀을 때 차는 0 mm 움직였고 98은 굴렀다.** 데드밴드를 따로 재지 않고 두 번의 시간 측정이 예측한 것이다.

현재 모델이 믿는 속도:

| 바이트 | 속도 | 5.00 m 통과 |
|---|---|---|
| 94 · 95 | 0 m/s | 안 움직임 |
| 96 | 0.076 m/s | 66.1초 |
| **98** | **0.256 m/s** | **19.51초 (실측)** |
| 100 | 0.437 m/s | 11.4초 |
| 105 | 0.889 m/s | 5.6초 |
| **110** | **1.340 m/s** | **3.73초 (실측)** |
| 119 | 2.153 m/s | 2.3초 |

### 다음에 잴 것은 105 하나다

점이 두 개뿐이라 **직선인지 곡선인지 구분할 수 없다.** 1차식은 두 측정과 멈춰 있던 94를 모두 설명하는 가장 단순한 가정일 뿐, 모터 컨트롤러가 1차식이어야 할 이유는 없다.

**바이트 105를 같은 방법으로 한 번 재면 결판난다.** 지금 모델은 5.6초를 예측한다. 그보다 빠르면 위로 휜 것이고, 느리면 아래로 휜 것이다. 어느 쪽이든 `src/control/command.py`의 상수 두 개를 다시 맞추면 된다.

```console
python -m src.checks.check_vehicle wheel forward --confirmed --speed 105 --seconds 40
```

점선 끝에서 `Ctrl-C`를 누르면 실제로 구동한 시간이 찍힌다. **반드시 끝까지 가야 한다** — 중간에 끊으면 거리가 5.00 m가 아니라서 숫자를 버려야 한다.

### 왜 이게 바이트 하나보다 중요한가

`sim/manual.py`가 `wheel_rate()`로 MuJoCo를 몬다. 그래서 이 상수는 추정값이 아니라 **시뮬레이션 차의 속도 그 자체**다. 1.0에서 측정값으로 바꾸자 1랩 랩타임이 52.60초에서 47.63초로, 2랩은 아예 완주하지 못하게 됐다가 설정을 고쳐서 43.73초가 됐다. 시뮬은 존재하지 않는 차를 돌리고 있었다.

바퀴는 반드시 바닥에 둔다. 띄우면 부하가 없어 더 낮은 바이트에서도 돌기 때문에 경계가 달라진다.
