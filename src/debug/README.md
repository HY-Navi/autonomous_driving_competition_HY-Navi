# 카메라·라이다 진단

[센서 진단 가이드](../../docs/sensors.md)에서 MuJoCo 모의 입력, ROS 2 실시간 구독, rosbag2 분석, 시험 구간 표시와 판독 방법을 확인한다. 저장소 최상위에서 `conda activate mujoco` 후 실행한다.

| 작업 | 명령 |
|---|---|
| ROS 없이 모의 입력 분석 | `python -m sim.sensor_demo` |
| 현재 센서 화면과 이상 기록 | `python -m src.debug.sensors --show` |
| 기존 rosbag2 폴더 분석 | `python -m src.debug.sensors bag data/test_rosbag` |
| CSV로 시간별 보고서 재생성 | `python -m src.debug.sensors report data/sensors-20261224-120000-000000` |
| 차량·ROS 없이 단위 검사 | `python -m unittest discover -s tests -p 'test_sensor*.py' -v` |

폴더 이름은 실제 기록 경로로 바꾼다. `sensors.py`가 입력과 기록을 관리하고 `sensor_metrics.py`가 시간·화면 구역·라이다 방향별 이상 후보를 찾는다. `sensor_view.py`는 데스크톱과 사진에 같은 화면을 그린다. `timeline.html`은 결과 폴더의 `report.html`을 만드는 양식이다.

사진 저장에 실패하면 `snapshot_error`를 남기고 해당 실행에서는 추가 사진 저장을 중단한다. CSV에 쓸 수 있는 동안 센서 기록은 계속된다. 저장 공간과 폴더 권한을 확인한 뒤 다시 시작한다.

[첫 화면](../../README.md) · [장치 작동 확인](../checks/README.md)
