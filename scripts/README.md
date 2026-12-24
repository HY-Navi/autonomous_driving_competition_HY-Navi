# 실행 명령

저장소 최상위에서 `conda activate mujoco`를 실행한 뒤 아래 명령을 사용한다. 실시간 진단기는 이미 발행 중인 센서 토픽만 읽는다.

| 작업 | 명령 |
|---|---|
| [실차 WASD](../src/control/README.md) · 현장 점검 후 PC에서 실행 | `python -m src.control.wasd --drive` |
| [핫스팟](../config/jetson-vnc/README.md)에서 Jetson IP 찾기 | `python -m scripts.jetson find` |
| Jetson SSH와 VNC 터널 열기 | `python -m scripts.jetson ssh` |
| PC에서 WASD 모의 주행 | `python -m sim.wasd` |
| 로컬에서 차량과 맵을 함께 확인 | `python -m sim.scene --gui` |
| 노이즈와 지연이 있는 샘플 생성 | `python -m sim.sensor_demo` |
| ROS 2 실시간 진단 창 | `python -m src.debug.sensors --show` |
| 60초 동안 CSV만 기록 | `python -m src.debug.sensors --seconds 60 --no-images` |
| 이전 진단 요약 | `python -m src.debug.sensors report data/기록폴더명` |

진단 중 터미널 Enter 또는 창에서 `m`을 눌러 시험 구간을 구분한다. 창에서 `q` 또는 Esc, 터미널에서 Ctrl+C로 진단을 종료한다. 별도로 시작한 센서와 주행 프로그램은 계속 실행된다.

[센서 설정과 해석](../docs/sensors.md) · [시뮬레이션 준비](../sim/README.md) · [기존 장치 점검](../src/checks/README.md)
