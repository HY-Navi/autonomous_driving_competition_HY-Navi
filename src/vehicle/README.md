# Jetson 실차 WASD 수신기

사용자는 [PC 조작 창](../control/README.md)에서 시작한다. [수신기](wasd_receiver.py)는 PC가 SSH로 전달하므로 Jetson에 복사하거나 직접 실행할 필요가 없다.

1. Jetson이 직전 명령을 한 바이트로 회신하면 PC가 일치 여부를 확인하고 다음 키 상태를 보낸다. 한 번에 한 요청만 처리한다. 회신은 ROS 발행을 뜻하며 차량의 실측 상태는 알 수 없다.
2. 수신기는 세션 전용 ROS 2 토픽으로 조향과 속도 목표를 보낸다. 별도 프로세스에서 대회용 `MotorSerial`을 사용한다. 자율주행 노드는 시작하지 않는다.
3. 브리지는 초당 30회 전송한다. 좌·중앙·우 목표는 69·90·111, 정지 속도는 90이고 전진 속도는 `--speed`가 정한다 (기본 98, 범위 90~119). 이 조합을 벗어나면 중립을 요청한다. 허용 조합은 `commands(speed)`가 만든 표 그 자체이므로, 96으로 띄우면 98은 더 이상 구동되지 않는다. 직전에 시리얼로 보낸 조향값과의 차이는 최대 15로 제한한다.

| 중단 상황 | 처리 |
|---|---|
| SSH 입력 종료, 잘못된 입력 또는 0.18초 이상 지연 | 수신기가 중립을 요청하고 세션 종료 |
| 수신기 발행이 0.25초 이상 중단 | 브리지가 속도를 중립으로 바꾸고 조향을 중앙으로 복귀 |
| 시리얼 분리 또는 전원 이상 | 소프트웨어로 정지를 보장할 수 없어 현장에서 구동 차단 필요 |

WASD와 [장치 점검](../checks/README.md)의 바퀴·중립 점검은 같은 사용자 계정에서 `~/hy-navi-tools/checks/.motor.lock`을 공유한다. 두 도구를 동시에 실행하지 않는다.

[첫 화면](../../README.md)


## W를 누른 시간이 곧 속도 측정이다

차에는 엔코더가 없고, 매트에서 길이를 아는 것은 아래 추월 차선의 **주황 점선 5.00 m** 하나다 (`sim/track/build.py`). 그래서 점선 한쪽 끝에서 W를 누르고 반대쪽 끝에서 떼면, 그 시간이 그 바이트의 속도다. 줄자도 스톱워치도 필요 없다.

```
python -m src.control.wasd --drive --host <젯슨 IP> --speed 98
```

W를 뗄 때마다 Jetson이 stderr로 한 줄을 남긴다. SSH를 타고 PC 터미널에 그대로 찍힌다:

```
구동 98 · 15.83초 · 475프레임
```

조작 창에도 누르고 있는 동안 같은 값이 올라가고, 떼면 `마지막 구동 98 · …`으로 굳는다. 창 쪽 시계는 SSH 왕복과 키를 누른 손까지 포함하므로 조금 길게 읽힌다. **받아 적을 값은 Jetson이 쓴 줄이다** — 모터에 실제로 간 명령만 센다.

`RAD_PER_SPEED_UNIT = 1.0`이 맞다면 바이트 98에서 15.8초다. 실측 T초로 고칠 값은 하나다:

    RAD_PER_SPEED_UNIT = 5.00 / (T × (바이트 − 90) × 0.0396)

### 데드밴드도 같은 주행에서 나온다

끝까지 못 가고 서 있으면 그 바이트는 모터를 못 돌린다. 94는 바닥에서 20초 동안 0 mm였고 98은 굴렀으니, `--speed`를 95·96·97로 바꿔가며 세 번 하면 경계가 좁혀진다. **96이 제일 중요하다** — `src/control/cone_run.py`가 콘 구간에서 쓰는 값이다.

바퀴는 바닥에 둔다. 띄우면 부하가 없어 더 낮은 바이트에서도 돌기 때문에 경계가 달라진다. 첫 구동만 띄우고 확인하는 용도로는 `python -m src.checks.check_vehicle wheel forward --confirmed --speed <바이트>`가 따로 있다.

## 본선 당일: 한 줄로 두 랩

```
ros2 launch src/vehicle/finals.launch.py                       # 모터 안 염
ros2 launch src/vehicle/finals.launch.py mode:=drive confirmed:=true
```

센서(카메라·라이다)를 `hanyang_finals.sensor_launch`로 띄우고 이어서
`src/vehicle/finals_drive.py`를 돌린다. 런치 없이 센서가 이미 떠 있다면
`python -m src.vehicle.finals_drive --drive --confirmed`도 같다.

**순서.** 차를 출발선에 세우고 **Enter 한 번** → 1랩이 돌아 정지선에
선다 → 2랩이 스스로 이어지되 **신호등 초록**까지 멈춰 있다 →
체커보드를 지나고 끝난다. 운전자는 출발 때 한 번만 누른다.

**1랩이 도착지에서 스스로 멈췄을 때만 2랩으로 넘어간다.** 제한 시간,
카메라 끊김, 차선 미검출, 운전자 Enter로 끝났으면 거기서 전체가 끝난다.
그런 경우는 차가 어디 있는지 아무도 모르는 상태이고, 2랩이 할 일은
출발이기 때문이다.

왜 두 명령이 아니라 한 프로세스인가:

- 모터 잠금과 브리지를 한 번만 잡는다. 명령을 따로 두면 그 사이에
  잠금이 풀리고 아두이노에 쓰는 사람이 없는 구간이 생기는데, 그때
  차는 주행 도중 정지선 위에 서 있다.
- 카메라·라이다를 한 번만 구독한다. `lap_drive --drive`는 시작할 때
  첫 프레임을 최대 10초 기다리는데, 그 10초가 1랩이 멈춘 뒤에 들어간다.
- Enter를 한 번만 누른다. 2랩의 출발 신호는 키가 아니라 불빛이다.

### 런치 인자

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `camera_device` | `/dev/video0` | **비우면 카메라를 안 켠다** |
| `lidar_port` | `/dev/ttyUSB0` | **비우면 라이다를 안 켠다** |
| `mode` | `preview` | `drive`여야 모터를 연다 |
| `confirmed` | `false` | `mode:=drive`에 필요 |
| `python` | `mujoco` 환경, 안 되면 런치를 돌린 인터프리터 | `src`와 `rclpy`가 둘 다 보여야 한다 |
| `lap1_speed` / `lap2_speed` / `cone_speed` | 각 랩의 기본값 | 구동 바이트 |
| `no_signal` | `false` | 2랩이 신호등을 안 기다린다 |
| `log` | 없음 | `<이름>-lap1.csv`, `<이름>-lap2.csv` |

### 런치에서 조심할 다섯 가지

**어느 장치인가.** `hanyang_finals.sensor_arguments`는 `camera_device`와
`lidar_port`를 **빈 문자열**로 선언하고, `start_sensors`는 빈 경로를 "그
센서는 켜지 말라"로 읽는다 — 그 센서 몫으로 빈 액션 리스트를 돌려준다.
그래서 인자를 선언만 하고 값을 안 주면 **카메라도 라이다도 안 뜨고 에러도
안 난다.**

2026-12-31 차에서 측정: 런치가 프로세스를 하나(러너)만 띄우고 10초 뒤
`카메라, 라이다 수신 없음`으로 죽었는데, 그때 `/dev/video0`·`/dev/video1`·
`/dev/ttyUSB0`·`/dev/arduino`가 전부 있고 권한도 맞았다. 로그 어디에도
센서를 건너뛰었다는 말이 없었다.

`single_sensor.launch.py`는 그 동작이 맞다 — 장치 하나를 명령줄로 골라
그것만 점검하는 용도다. 여기서는 둘 다 필요하므로 `sensor_devices()`가
차의 경로를 기본값으로 넣는다. 패키지가 장치 인자를 더 이상 선언하지
않게 되면 조용해지는 대신 에러를 낸다.

**`src`가 어디 있는가.** `ros2`는 콘솔 스크립트라 `sys.path[0]`이
`/opt/ros/<distro>/bin`이고, 런치 파일은 importlib가 경로로 불러오므로
파일 위치도 안 들어간다. 어느 폴더에서 치든 저장소 최상위는 둘 다에
없어서, `finals.launch.py`가 `from src.vehicle.finals_drive import ...`에서
ModuleNotFoundError로 터졌다 (2026-12-31 수정). 이제 런치 파일이
`parents[2]`를 직접 `sys.path`에 넣는다. 자식 프로세스는 `cwd=ROOT`에서
`python -m`으로 돌고 `-m`이 cwd를 넣어주므로 원래 문제가 없었다.

**오버레이가 어디 있는가.** `import hanyang_finals`에는
`~/hanyang_finals`가, 라이다 드라이버에는 `~/ros2_ws`가 필요하다. 둘 다
`setup.bash`를 source 해야 들어오는데 로그인 셸은 그걸 안 한다. 그래서
저장소로 `cd` 한 뒤에도

```
ModuleNotFoundError: No module named 'hanyang_finals'
```

로 터졌다 (2026-12-31 확인). 이제 런치 파일이 `ros_env.source_overlays`로
`AMENT_PREFIX_PATH`·`PATH`·`LD_LIBRARY_PATH`·`PYTHONPATH`를 직접 세팅하고
`sys.path`에도 넣는다. **source 세 줄을 미리 칠 필요가 없다.** 파이썬이
bash를 source 할 수는 없으니 같은 일을 파이썬으로 하는 것이고,
`LD_LIBRARY_PATH`만은 런치 프로세스 자신에게는 안 먹는다 — ld.so가 시작할
때 한 번만 읽기 때문이다. 여기서 import하는 것 중에 그게 필요한 건 없고,
센서 노드는 별도 프로세스라 환경에서 물려받는다.

`/opt/ros/<distro>`는 일부러 뺐다. 그게 없으면 `ros2` 명령 자체가 없어서
런치가 시작될 수조차 없다. 머신에 없는 워크스페이스는 건너뛰고, 있는데
빌드가 안 돼 있으면 에러를 낸다.

**Enter.** `ros2 launch`는 자식에게 stdin으로 파이프를 준다. `sys.stdin`을
보는 코드는 런치 아래에서 키를 영영 못 받는다. 그래서 `lap_drive.operator_tty`
가 제어 터미널(`/dev/tty`)을 이름으로 연다. `ExecuteProcess`는 새 세션을
만들지 않으므로 자식이 제어 터미널을 그대로 물려받고, 같은 포그라운드
프로세스 그룹이라 `/dev/tty` 읽기가 SIGTTIN에 걸리지도 않는다. 런치의
`emulate_tty`는 출력 쪽이라 이것과 다른 문제다.

**어느 파이썬인가.** ROS와 `mujoco` 환경은 같은 인터프리터가 아니다.
잘못된 쪽에서 돌리면 `src`나 `rclpy` 중 하나가 ModuleNotFoundError로
터진다. 런치를 돌린 인터프리터는 `mujoco`가 아니다 — `ros2`가 자기
셔뱅을 들고 있어서 **`conda activate mujoco`를 해도 `/usr/bin/python3`**다.
게다가 차의 맨 ssh 셸에는 conda 초기화가 안 돼 있어서 `conda activate
mujoco`가 `command not found`로 떨어진다.

그래서 `interpreter()`가 `~/miniforge3/envs/mujoco/bin/python`을 찾아보고,
**그게 `rclpy`·`numpy`·`cv2`를 실제로 import할 수 있을 때만** 쓴다.
mujoco 환경은 rclpy를 자기 site-packages가 아니라 PYTHONPATH로 보기
때문에, 위의 오버레이가 잡혔는지와 인터프리터가 Humble이 빌드된 3.10인지에
달려 있다. 추측이 틀리면 되던 주행이 출발선에서 ModuleNotFoundError가
되므로, 확인에 실패하면 런치를 돌린 인터프리터로 되돌아간다.

`/usr/bin/python3`는 궁여지책이 아니다. 2026-12-31 차에서 측정했을 때
rclpy·numpy·cv2를 다 import했고 `finals_drive`를 센서 대기까지 끌고 갔다.
mujoco 패키지 자체는 차에 안 깔려 있고 `src/vehicle` 밑에서 import하는
곳도 없다.

어느 쪽이 뽑혔는지는 런치가 한 줄로 찍는다. 직접 고르려면
`python:=$(which python)`이나 `python:=/usr/bin/python3`을 준다.
