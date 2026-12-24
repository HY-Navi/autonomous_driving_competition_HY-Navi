# HY-Navi | 자율주행 경진대회 본선

**첫 목표** · 장애물 없는 평지에서 카메라로 차로 중심을 따라 짧게 주행하고 멈춘다. 현재 Jetson에서 카메라·라이다 실시간 표시와 바퀴 점검 도구를 사용할 수 있다.

1. 현장에 처음 왔다면 [첫 실차 점검표](docs/01-first-drive.md)를 위에서부터 따라간다.
2. 기록 담당자는 [시험 기록 양식](results/README.md)을 복사해 성공과 실패를 모두 남긴다.
3. 다음 기능을 고를 때는 [대회 분석과 일정](docs/02-roadmap.md)을 확인한다.

## 수동조작과 원격 접속

| 작업 | 방법 |
|---|---|
| PC에서 WASD로 모의 주행 | [키보드 연습](sim/README.md#wasd-주행-연습) · `python -m sim.wasd` |
| 핫스팟으로 SSH와 VNC 연결 | [새 환경과 재접속 절차](https://app.notion.com/p/440243d742fa8037820bea96e8a79f36) · [Jetson 설정](config/jetson-vnc/README.md) |

## Jetson에서 점검하기

차량에 ROS 2 Humble과 대회 제공 패키지 `~/ros2_ws`, `~/hanyang_finals`가 빌드되어 있어야 한다. PC에서 차량용 랜선을 연결하고 TigerVNC로 접속한 뒤, 이미 도구가 설치된 차량에서는 다음 한 줄로 센서 화면을 연다.

```bash
ssh -t huins@192.168.100.1 '~/hy-navi-tools/checks/check_vehicle.sh view'
```

새 차량에 설치하거나 팀 도구를 업데이트할 때는 PC의 저장소 최상위 폴더에서 다음 명령을 실행한다. 같은 이름의 점검 파일은 로컬 버전으로 교체된다.

```bash
ssh huins@192.168.100.1 'mkdir -p ~/hy-navi-tools/checks'
scp -p src/checks/*.sh src/checks/*.py huins@192.168.100.1:hy-navi-tools/checks/
```

센서 창 종료 방법과 바퀴 점검 절차는 [장치 작동 확인](src/checks/README.md)에 정리했다.

## 무엇을 어디에 넣나요?

| 위치 | 하는 일 | 예시 |
|---|---|---|
| [docs](docs/01-first-drive.md) | 사람이 읽는 절차 | 연결 방법, 실패 시 대처 |
| [config](config/README.md) | 차량마다 바뀌는 값 | 카메라 높이, 직진 보정 |
| [src/checks](src/checks/README.md) | Jetson에서 장치 작동 확인 | 카메라 영상, 라이다 거리값, 바퀴 반응 확인 |
| [src/debug](src/debug/README.md) | 문제 원인 추적 | 영상 지연 분석, 차선 검출 과정 시각화 |
| [scripts](scripts/README.md) | 실행과 재생 도구 | 주행 프로그램 실행, 녹화 영상 재생 |
| [src/sensors](src/sensors/README.md) | 센서 읽기 | 영상, 거리, 시각 |
| [src/perception](src/perception/README.md) | 화면 해석 | 차로 중심 찾기 |
| [src/control](src/control/README.md) | 움직임 계산 | 좌우 오차 → 조향 요청 |
| [src/vehicle](src/vehicle/README.md) | 차량으로 보내기 | 명령 제한, 정지 |
| [tests](tests/README.md) | 차량 없이 다시 검사 | 영상이 끊겼을 때 정지하는지 확인 |
| [results](results/README.md) | 실험 요약 | 조건, 결과, 다음 변경점 |

**작업 원칙** · 한 번에 한 가지를 바꾸고 변경 전후 결과를 함께 올린다. 원본 영상과 로그는 로컬 data/에 두고 공유 가능한 요약만 올린다. 계정·비밀번호, 배포 자료와 제공 코드는 공개 가능 여부를 확인하기 전까지 올리지 않는다.

실차의 대회 제공 패키지는 Jetson의 `~/hanyang_finals`에 있다. 로컬 `jetson/hanyang_finals`에는 Jetson에서 가져온 소스 사본을 보관한다. 팀 장치 점검 도구는 로컬 `src/checks`와 Jetson의 `~/hy-navi-tools/checks`에 둔다.

[Baidu Apollo](https://github.com/ApolloAuto/apollo)의 문서·기능·실행 도구 분리와 [NVIDIA ROS 2 Benchmark](https://github.com/NVIDIA-ISAAC-ROS/ros2_benchmark)의 결과 디렉터리를 참고했다.
