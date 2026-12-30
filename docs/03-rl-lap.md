# 장애물 없는 1차로 한 바퀴

기존 [트랙](../sim/track/README.md)과 [차량](../sim/vehicle/README.md)을 MuJoCo에 올려 **전방 카메라와 지도로 위치를 추정하고, 강화학습 정책으로 조향**했다. 기본 출발점의 체커 간 시간은 41.30초다. 아래쪽 확장 차로는 통과하지 않는다. 계측은 모의 주행용이며 적색 신호 인식과 지정 구역 정차를 포함하는 대회 1랩은 아직 시험하지 않았다.

## 바로 실행하기

저장소 루트에서 [환경](../environment.yml)을 활성화한다. 처음 설치하는 PC에서는 먼저 `conda env create -f environment.yml`을 실행한다. 이 PC에는 환경과 [학습된 정책](../sim/rl/policy.json)이 준비돼 있다.

```powershell
conda activate mujoco
python -m sim.rl.evaluate --camera --video --out data/rl/replay
```

PowerShell에서 환경 활성화가 안 되면 같은 위치에서 아래 명령으로 실행할 수 있다.

```powershell
conda run -n mujoco --no-capture-output python -m sim.rl.evaluate --camera --video --out data/rl/replay
```

- `data/rl/replay/lap.mp4`에 전체 경로, 전방 영상, 조향각과 여유를 2배속으로 저장한다. 왼쪽 지도는 평가용 실제 위치를 표시한다. 영상은 FFmpeg와 libx264가 필요하다. 평가만 하려면 `--video`를 뺀다.
- `summary.json`은 각 주행의 성공 여부와 수치를, `trace-0.csv`는 매 제어 시점의 차체 위치와 자세, 직전 조향 명령, 횡오차, 여유, 통과 지점 수, 위치 추정 오차를 담는다. 같은 출력 폴더로 재실행하면 해당 파일들을 갱신한다.
- 기본 출발 지점은 기존 장면과 같은 (0.60, 2.06) m, 서쪽 방향이다. 맨 처음 체커에 도달하기까지의 가속 구간은 랩 기록에서 뺀다. 실제 출발 구역과 센서 판정은 별도 확인이 필요하다.
- ROS, Jetson, 시리얼 또는 모터에 연결하지 않는다. [차량 점검표](01-first-drive.md)를 거치지 않은 정책을 차량에 보내면 안 된다.

## 같은 조건에서 비교한 결과

기준 코드 `f40ad33`에 이 구현을 추가해 Windows에서 Python 3.12, MuJoCo 3.17로 측정했다. 출발 y 오차 −3, 0, +3 cm와 방향 오차 −3°, 0°, +3°를 조합했다. 모든 조건에서 바닥, 조명, 카메라 자세, 마찰과 목표 속도는 같다.

| 조향과 관측 | 완주 | 기본 출발 랩 | 기본 출발 최소 여유 | 9회 중 최소 여유 |
|---|---:|---:|---:|---:|
| 학습 전 직선 피드백 + 카메라·지도 | 0/9 | 첫 코너 이탈 | — | — |
| 학습 후 + 시뮬레이터 위치 | 9/9 | 41.30초 | 23.0 mm | 12.4 mm |
| 학습 후 + 카메라·지도 | 9/9 | 41.30초 | 12.2 mm | 8.7 mm |

카메라 모드 기본 출발에서 총 44.77초, 접근 구간 포함 21.08 m를 이동했다. 차축 사이 중점의 최대 횡오차는 20.1 mm였다. 시드 42의 정책을 기본 파일로 유지했다. 별도 시드 7과 123으로 다시 학습한 두 정책도 기본 출발 카메라 주행에서 각각 41.30초에 완주했다. 두 정책의 최소 여유는 각각 11.1, 9.0 mm였다. 고정 속도로 주행했으므로 랩타임 차이보다 완주와 여유를 우선 본다. 이번 비교로 다른 제어기보다 우수하다거나 실제 트랙에서도 같은 성공률이라고 판단할 수는 없다.

```powershell
python -m sim.rl.evaluate --suite
python -m sim.rl.evaluate --camera --suite
python -m sim.rl.evaluate --initial --camera --suite
python -m unittest discover -s tests -p test_rl_lap.py -v
```

학습 전 비교 명령은 이탈을 검출해 종료 코드 1을 반환한다. 평가 결과는 기본적으로 `data/rl/state`, `data/rl/camera`, `data/rl/camera-initial`에 쓴다. [추가 테스트](../tests/test_rl_lap.py) 7개가 통과했다. 전체 시험에서 Windows에 없는 `fcntl` 때문에 기존 장치 점검과 실차 WASD 테스트 모듈 두 개를 불러오지 못했다.

## 구현과 학습 방법

1. [장면](../sim/scene.py)은 [차량 URDF](../sim/vehicle/orda_car.urdf)와 [트랙 URDF](../sim/track/track.urdf)를 조합한다. 시설물을 빼면 수평 라이다로 바닥 도색을 감지할 수 없다. 이 실험 당시 기본 루프 중심선 반경은 0.905 m, 길이는 약 19.57 m였다. [실측 반영 후](11-camera-racing.md) 반경은 0.9225 m, 길이는 약 19.54 m다. 검정 차로 폭은 0.33 m로 같다.
2. [관측](../sim/rl/course.py)은 후륜축의 횡오차와 진행 방향 오차, 접선을 따라 18 cm와 50 cm 앞에서 계산한 굽음 정도다. 훈련에서는 시뮬레이터 위치를 쓴다. [영상 모드](../sim/rl/vision.py)는 매번 같은 명목 출발 자세에서 시작해 명령으로 다음 위치를 예측한다. 640×480 전방 RGB에서 흰색·노란색 도색을 찾고 지면으로 역투영한 뒤, 지도 차선과의 오차를 줄여 자세를 보정한다. 충분한 도색을 5프레임 연속 못 찾으면 실패 처리한다. 위치 추정에 실측한 시뮬레이터 좌표를 넣지 않는다. 실제 좌표는 이탈·완주 판정과 로그에 쓴다.
3. [정책](../sim/rl/drive.py)은 네 관측값에 학습한 가중치를 곱해 앞바퀴 각도를 결정한다. 조향은 ±0.42 rad, 제어 1회당 최대 변화는 0.10 rad, 후륜 목표는 12 rad/s로 고정했다. 30 Hz 제어 사이에 물리 계산을 8회 실행한다. 조향만 학습했다.
4. [훈련](../sim/rl/train.py)은 직선 피드백에서 시작해 ARS로 네 가중치를 모두 조정한다. 첫 코너 진입 90 cm 전부터 최대 220스텝 동안 전진 거리와 차선 여유에 보상하고, 횡오차·작은 여유·급격한 조향 변화·이탈에 감점한다. 매 세대에 같은 출발 오차로 무작위 방향 10개의 양·음 변형을 평가한다. 상위 5방향의 보상 차이를 표준편차로 정규화해 업데이트한다. 고정된 세 조건에서 평균 보상이 가장 높은 정책을 저장한다. 시드 42에서 총 28세대, 검증 포함 128,839스텝을 실행했다. 26세대에 선택된 정책의 평균 보상은 305.72였다. 초기값은 −6.92였다.
5. [평가](../sim/rl/evaluate.py)는 체커 통과(오른쪽에서 왼쪽), 좌측 하행, 하단 우행, 우측 상행, 다시 체커 통과 순서를 검사한다. 60초 초과, 차선 이탈, 영상 추적 실패 시 미완주로 기록한다. 30 Hz마다 차체 외곽과 조향 시 앞바퀴 돌출 범위를 감싼 두 사각형의 양옆을 표본화한다. 검정 차로 경계까지 남은 거리에서 표본화 여유 1 mm를 뺀다. 점선이 끊긴 부분에도 같은 가상 경계를 적용한다. 공식 심판 판정 및 연속 충돌 검사를 대체하지 않는다.

### 재학습

```powershell
python -m sim.rl.train --seed 42 --epochs 28 --workers 4
python -m sim.rl.evaluate --camera --suite --policy data/rl/train/policy.json --out data/rl/retrained
```

기본 정책과 따로 `data/rl/train/policy.json`과 `history.json`을 만든다. 새 정책을 시험하려면 위처럼 경로를 명시한다. 영상 처리와 시뮬레이션 물리는 학습 대상에서 제외했다. 다른 차량을 쓰거나 트랙 메시를 변경하면 지도, 카메라 보정, 외곽 치수, 구동 응답을 다시 대조해야 한다.

## 참고 논문과 코드

| 자료 | 적용한 부분과 적용 한계 |
|---|---|
| Mania 등, [Simple random search provides a competitive approach to reinforcement learning](https://arxiv.org/abs/1803.07055) · [ARS](https://github.com/modestyachts/ARS) | MuJoCo에서 선형 정책을 양방향 섭동으로 갱신하는 방법을 채택했다. 여기서는 관측별 고정 스케일과 점차 줄어드는 탐색 폭을 쓴다. |
| Evans 등, [Reward Signal Design for Autonomous Racing](https://arxiv.org/abs/2103.10098) · 별도 [F1TENTH 벤치마크](https://github.com/BDEvan5/f1tenth_benchmarks) | 보상과 실제 주행 지표를 나눠 비교했다. 이 트랙에서는 좁은 차로와 앞 돌출부 때문에 차체 여유도 직접 측정한다. |
| [RLPP](https://arxiv.org/html/2501.17311v1) · [구현 브랜치](https://github.com/ForzaETH/f1tenth_gym/tree/paper/rlpp) | Pure Pursuit와 학습한 보정값을 결합한다. 다음 비교 실험에서 동일 속도의 Pure Pursuit 단독과 잔차 학습을 대조할 수 있다. 현재 정책은 조향각을 직접 출력한다. |
| Kalapos 등, [Sim-to-real reinforcement learning applied to end-to-end vehicle control](https://arxiv.org/abs/2012.07461) · [Duckietown-RL](https://github.com/kaland313/Duckietown-RL) | 카메라 기반 차로 유지와 시뮬레이션 환경 변화 실험을 참고했다. 여기서는 명시적인 지도와 영상 전처리를 쓴다. 차체와 구동계가 달라 가중치를 가져오지 않았다. |

## 대회 자료와 실차 전이

- 본선 OT 38·46·51·53쪽과 [노션 OT STT 요약](https://app.notion.com/p/OT-STT-43e243d742fa803ba4f8e8e0a7624f2b)을 대조했다. 1차로 주행과 하단 노란 점선 침범 금지를 적용했다. 도면 단위는 저장소가 채택한 cm 해석을 따랐다. 체커 두 번 통과는 요청한 무장애 코스 시험을 위한 기준이다. 공식 1랩의 적색 정차, 2랩 미션과 최종 기록 산정은 구현 범위에서 제외했다. OT 59쪽과 STT 기록 산정 차이는 [기존 정리](02-roadmap.md)를 참고한다.
- 차량 Jetson 원격 접속 가이드 1~5쪽은 유선 TigerVNC 연결을 설명한다. 모터 제어 규격은 OT 50쪽에서 확인했다. 실차 조향 45~135, 명령 간 변화 최대 15, 속도 90~119는 시뮬레이터의 각도 및 바퀴 각속도와 단위가 다르다. [WASD 수신기](../src/vehicle/wasd_receiver.py)는 정해진 키 조합만 받는다. 현재 정책을 여기에 직접 연결할 수 없다.
- 먼저 실차의 카메라 왜곡·높이·피치와 실제 코스 치수를 측정한다. 저장 영상에서 그림자, 반사, 가림, 체커와 점선 때문에 추정이 틀리는지 확인한다. 이어 조향과 속도 응답·지연을 측정하고 시뮬레이션에 반영한다. 지도 오차나 가림이 누적되면 8.7 mm 여유를 잃을 수 있다. 별도 정지 수단, 통신 두절과 중립 복귀 검증은 [점검표](01-first-drive.md)를 따른다.
