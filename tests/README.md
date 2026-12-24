# 로컬 반복 시험

저장소 최상위에서 [시뮬레이션 환경](../sim/README.md)을 준비한 뒤 아래 명령으로 실행한다. 차량, ROS 2와 화면은 필요 없다.

```text
conda activate mujoco
python -m unittest discover -s tests -v
```

- [센서 진단](test_sensors.py)에서 헤더·수신 시각, 지연, 누락, 노이즈 위치, CSV와 진단 사진을 검사한다.
- [차량](test_vehicle_urdf.py)에서 STL 축척, 센서 자세, 바퀴 접촉과 조향 방향을 확인한다. [외곽 검사](test_vehicle_bounds.py)에서는 MuJoCo에서 시각 메시와 충돌체가 각각 원본 크기인 460 × 190 × 270 mm와 일치하는지 검증한다.
- [트랙](test_track.py)에서 바닥과 차선 단면, 점선과 체커보드, 생성된 메시를 검사한다.
- [통합 시험](test_scene.py)에서 트랙 위 접지, 카메라 시야와 라이다 방위를 검증한다.

전체 시험은 MuJoCo 물리와 렌더링을 포함한다. 같은 Conda 환경에서 센서 진단만 검사할 때는 `python -m unittest discover -s tests -p 'test_sensor*.py' -v`를 사용한다.

[첫 화면](../README.md)
