# HY-Navi | 자율주행 경진대회 본선

## RL 브랜치에서 바로 시작하기

[다른 PC 및 Jetson 준비](docs/09-sim2real.md) · [학습 기록과 주행 영상](results/rl/README.md) · [기존 계측 ZIP](results/rl/hy-measure.zip)

**카메라·라이다 융합 미션**은 [직선 가속 학습과 Jetson 준비](docs/16-fusion-mission.md)에 정리했다. [현재 정책](results/rl/straight/mission.json)으로 [예상 경로 검사](docs/15-lidar-guard.md)를 적용해 MuJoCo 1·2랩을 연속 주행했다. 같은 기본 배치에서 98 고정과 직선 110 허용 모두 8/8회 완주했고 평균 시간은 171.75초에서 160.65초로 줄었다. 코드 110의 속도는 시뮬레이션 가정이다. 실차 기본 상한은 98이며 실측 속도 상한이 있어야 직선 가속을 켤 수 있다.

```console
conda activate mujoco
python -m sim.rl.local_mission --guarded --straight-code 110 --seed 1100000 --video --out data/rl/straight/release/inner
python -m sim.rl.local_mission --guarded --straight-code 110 --seed 1100000 --outer-first --video --out data/rl/straight/release/outer
```

**전역 위치 없이 본선 미션 1·2랩**을 실행하려면 [실차 기록 기반 동역학](docs/13-field-dynamics.md)과 [RGB 미션 학습 및 평가](docs/14-local-mission.md)를 참고한다. 전진 코드 98 조건을 모사한 로컬 MuJoCo 실험이다. 차량에는 명령을 보내지 않는다.

```console
conda activate mujoco
python -m sim.rl.local_mission --seed 910000 --video --out data/rl/mission_local/inner
python -m sim.rl.local_mission --seed 910000 --outer-first --video --out data/rl/mission_local/outer
```

**기본 차로 속도 실험**은 흰 선 중앙 반지름 110.5 cm와 74 cm를 적용해 MuJoCo에서 학습했다. [실측 코너와 마찰 실험](docs/11-camera-racing.md)에 이어 [저마찰 진입 감속과 복귀](docs/12-corner-training.md)를 시험했다. 아래 명령은 순서대로 지도 기반 46회차를 점검하고 카메라 10회차와 22회차가 장애물 없는 기본 차로를 두 바퀴 도는 영상을 만든다. 기존 [지도 기반 미션 시연](docs/08-two-lap.md)은 별도 비교용이다.

```console
conda env create -f environment.yml
conda activate mujoco
python -m sim.rl.preflight
python -m sim.rl.racing --policy results/rl/racing/selected.json --nominal --friction 0.9 0.9 --seed 180001 --laps 2 --video --out data/rl/racing/replay-selected
python -m sim.rl.racing --policy results/rl/corners/selected.json --friction 0.5 0.5 --seed 850010 --laps 2 --video --out data/rl/corners/new-curve-video
```

기존 46회차 정책은 [Jetson 정지 점검](docs/09-sim2real.md#4-jetson에서-정지-점검과-녹화-주행)에서 실제 영상으로 확인한다. 기본 실차 모드는 별도 제어기가 현재 영상으로 조향하고 라이다로 전방을 확인한다. 카메라 ARS 시험 모드에서는 10회차 조향과 기존 전진 코드 98을 사용한다. 주행 후 [실차 기록으로 시뮬레이션 오차 줄이기](docs/10-reality-gap.md)에 따라 MuJoCo의 카메라와 노면 조건을 보정하고 다시 학습할 수 있다. OT 미션 시연은 시뮬레이터가 제공하는 차량 위치와 지도에 의존한다.

## 프로젝트 개요

PC에서 [실차를 WASD로 조작](src/control/README.md)하거나 [MuJoCo 트랙에서 연습](sim/README.md#wasd-주행-연습)할 수 있다. [센서 진단](docs/sensors.md)은 카메라와 라이다를 기록하고 분석한다. 실차 카메라 단독 자율주행은 보류했다. [강화학습으로 1차로 한 바퀴 주행](docs/03-rl-lap.md)은 MuJoCo에서 시험한다.

## 차량 없이 시작하기

저장소 최상위에서 `conda env create -f environment.yml`을 한 번 실행해 [Conda 환경](environment.yml)을 만든다. 이미 `mujoco` 환경이 있다면 바로 활성화한다.

```text
conda activate mujoco
python -m sim.scene --gui
python -m sim.sensor_demo
python -m unittest discover -s tests -p "test_rl*.py" -v
python -m unittest discover -s tests -p "test_measure*.py" -v
```

`sim.scene`은 차량과 트랙 URDF를 MuJoCo 형식으로 변환해 바퀴 접지를 확인한다. `data/sim/`에는 MuJoCo가 직접 읽을 수 있는 `scene.xml`과 트랙 전경, 전방 영상, 라이다 거리가 저장된다. 화면 없이 실행할 때는 `--gui`를 뺀다.

`sim.sensor_demo`는 모의 데이터에 노이즈와 지연을 넣어 `data/demo-*/`에 CSV·진단 사진과 시간별 그래프를 담은 `report.html`을 남긴다. 위 명령은 실차와 통신하지 않는다.

## 작업별 안내

| 하고 싶은 일 | 안내 |
|---|---|
| 연속 두 바퀴와 OT 미션 시뮬레이션 | [2랩 결과와 재현 절차](docs/08-two-lap.md) · [미션 코드](sim/rl/mission.py) |
| 밝은 실내·먼지·차선 색 변화로 50회 추가 학습 | [학습과 1랩 비교](docs/07-surface-lap.md) · [시뮬레이션 가중치](sim/rl/policy_surface.json) |
| 차량 내장 카메라·라이다로 속도·등가 조향·처리 지연 수집 | [현장 계측 순서](docs/06-field-measurement.md) · [측정 모듈](src/measure/) |
| 조향·Jetson 지연, 광학 및 트랙 오차 | [기존 모델과 재학습 모델 80회 비교](docs/05-stress-lap.md) |
| 조명·마찰·카메라·잡음 변화 시험 | [재학습 및 1랩 완주율 비교](docs/04-domain-randomization.md) |
| 장애물 없는 1랩 자동 주행 | [학습·평가·논문](docs/03-rl-lap.md) · `python -m sim.rl.evaluate --camera --video --out data/rl/replay` |
| PC에서 WASD로 모의 주행 | [키보드 연습](sim/README.md#wasd-주행-연습) · `python -m sim.wasd` |
| PC 키보드로 실차 조작 | [실차 WASD 준비와 실행](src/control/README.md) · [Jetson 수신기와 모터 명령](src/vehicle/README.md) |
| 핫스팟으로 SSH와 VNC 연결 | [새 환경과 재접속 절차](https://app.notion.com/p/440243d742fa8037820bea96e8a79f36) · [Jetson 설정](config/jetson-vnc/README.md) |
| 실제 센서 토픽 또는 rosbag 분석 | [센서 진단기](src/debug/sensors.py) · [카메라·라이다 디버깅](docs/sensors.md) · [실행 명령](scripts/README.md) |
| URDF를 불러와 관측값 생성 | [시뮬레이션](sim/README.md) · [차량](sim/vehicle/README.md) · [트랙](sim/track/README.md) |
| 실차 점검과 기록 | [점검표](docs/01-first-drive.md) · [장치 확인](src/checks/README.md) · [시험 기록](results/README.md) |
| 회귀 시험과 계획 | [테스트](tests/README.md) · [대회 분석과 일정](docs/02-roadmap.md) |

**시뮬레이션 치수** · [차량](sim/vehicle/README.md)은 카메라와 라이다를 포함해 46 × 19 × 27 cm다. [트랙](sim/track/README.md)의 기본 루프는 718 × 418 cm다. 단일 차로는 흰 선 포함 40 cm이고, 검정 부분 33 cm의 중앙에 차량을 놓으면 양쪽으로 7 cm씩 여유가 남는다.

## 장치 점검

[Jetson 점검 절차](src/checks/README.md)에서 차량용 Conda 환경과 장치 확인 방법을 안내한다. 카메라와 라이다 데이터가 이미 발행되고 있다면 [센서 진단 도구](docs/sensors.md)로 직접 기록한다.

**작업 원칙** · 한 번에 한 가지를 바꾸고 변경 전후 결과를 함께 올린다. 원본 영상과 로그는 로컬 data/에 두고 공유 가능한 요약만 올린다. 계정·비밀번호, 배포 자료와 제공 코드는 공개 가능 여부를 확인하기 전까지 올리지 않는다.

실차는 Jetson의 `~/hanyang_finals`에 설치된 대회 패키지를 사용한다. PC의 `jetson/hanyang_finals`는 선택 사항인 로컬 사본으로 Git에서 제외한다. 개인 설정은 `config/local.yaml`에 보관한다. 실차 WASD는 실행할 때마다 수신기를 SSH로 전달한다. 별도 장치 점검 도구가 필요하면 [Jetson 복사 절차](src/checks/README.md)를 따른다.

[Baidu Apollo](https://github.com/ApolloAuto/apollo)의 문서·기능·실행 도구 분리와 [NVIDIA ROS 2 Benchmark](https://github.com/NVIDIA-ISAAC-ROS/ros2_benchmark)의 결과 디렉터리를 참고했다.
