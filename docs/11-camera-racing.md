# 실측 코너에서 카메라만으로 조향과 속도 학습

[10회차 정책](../results/rl/racing/selected.json)은 240 × 180 전방 RGB 영상과 직전 조향 이력을 사용한다. 차체의 전역 위치, 지도, 랩 번호, 실제 마찰계수는 입력에 없다. MuJoCo의 차체 좌표는 채점과 영상 표시용이다. 시험 범위는 장애물 없는 기본 루프다. 신호등, 차로를 막는 콘, 추월과 정차는 기존 [미션 시연](08-two-lap.md)에만 있다. Jetson의 첫 시험에는 10회차의 조향만 적용한다. 학습한 속도는 시뮬레이션 전용이며, 실차 전진은 기존 코드 98로 고정한다.

## 결과

모델 선택에 쓰지 않은 같은 조건으로 [초기 계수](../results/rl/racing/initial.json)와 학습한 계수를 비교했다. 두 정책에 같은 카메라 보정을 적용했다. 시간은 체커 통과부터 결승까지 완주한 회차의 중앙값이다. 2랩은 중간에 초기화하지 않았다.

| 평가 | 초기 완주 | 학습 후 완주 | 초기 시간 | 학습 후 시간 | 선을 밟지 않고 완주한 횟수 |
|---|---:|---:|---:|---:|---:|
| 1랩 100회 | 91 | 92 | 21.05초 | 16.60초 | 73 → 45 |
| 연속 2랩 40회 | 36 | 36 | 42.05초 | 33.15초 | 33 → 23 |

두 정책 모두 완주한 1랩 89건과 2랩 33건에서는 모두 학습 후가 더 빨랐다. 2랩 단축 시간의 중앙값은 8.90초다. 속도는 개선됐고 선에 걸치는 빈도는 늘었다. 학습 후 2랩 실패 4건은 복귀 실패 3건과 차체 전체 이탈 1건이다. 지연이 가장 긴 5틱 조건에서 6건 중 3건이 실패했다. 조건별 표본이 작아 지연의 독립적인 효과는 추가 비교가 필요하다.

**마찰만 바꾼 시험**에서는 시드 850000부터 별도의 40개 환경을 두 번씩 달렸다. 2랩 완주는 μ = 0.50에서 28건, μ = 1.30에서 31건이었다. 양쪽 28건은 모두 완주했고, 3건은 높은 마찰에서만 성공했다. 나머지 9건은 두 조건에서 모두 실패했다. 이 범위는 공학적 시험 가정이며 실차에서 측정한 마찰 분포는 아직 없다.

[평가 요약](../results/rl/racing/comparison.json) · [개별 주행 360건](../results/rl/racing/paired.csv) · [기준 트랙 영상의 기록](../results/rl/racing/replay.json)

## 학습과 판정

- [트랙 생성기](../sim/track/build.py)의 흰 선 중앙 반지름을 바깥 110.5 cm와 안쪽 74 cm로 바꾸고 [URDF](../sim/track/track.urdf)가 참조하는 도색 메시를 재생성했다. 기본 루프 외곽을 유지해 차로 중앙 반지름은 92.25 cm, 중심선 길이는 약 19.536 m다.
- [현장 영상 250장 집계](../results/rl/field/profile.json)에서 얻은 하향각 26.866°와 노면·도색 색상으로 시작한다. [영상 처리](../sim/rl/racing_vision.py)는 첫 유효 영상 최대 8장에서 양쪽 선 간격으로 하향각을 보정한다. 이후 보이는 선과 직전 각도로 가까운 원호의 곡률을 추정한다. 실차 조작 명령을 학습 정답으로 사용하지 않았다.
- [짝지은 ARS](../sim/rl/train_racing.py)로 조향 이득, 커브 보정, 영상 간 변화, 평활화, 직선 속도, 커브 감속량을 학습했다. 시드 733에서 24회 × 9방향 × 양·음 변동으로 432회 주행했다. 각 쌍은 동일한 환경을 쓴다. 주행과 검증을 합해 299,394 제어 스텝이다. 후륜 목표 속도는 시뮬레이터의 rad/s 단위다. 실제 모터 코드와 대응 관계는 측정해야 한다.
- [학습 이력](../results/rl/racing/history.json)에서 1랩 검증 18건의 완주 수, 시간 중앙값, 평균 보상 순으로 후보 4개를 골랐다. [별도 2랩 40건](../results/rl/racing/selection.json)에서 같은 순서로 평가해 37회 완주한 10회차를 선택했다. `policy.json`은 1랩 검증 1위, `selected.json`이 최종 선택이다. 위 결과표에는 이 두 검증 묶음이 들어가지 않는다.
- [채점](../sim/rl/racing.py)은 20 Hz마다 차체와 앞바퀴 외곽의 22개 점을 검사한다. 차체 전체가 한쪽 선 밖으로 나가면 실패한다. 검정 노면 안쪽까지 1 mm 여유를 두고 부분 침범을 기록한다. 복귀 허용 시간은 시뮬레이션에서 임시로 **1초**로 정했다. 이를 초과하거나 침범한 상태로 결승선을 지나면 실패한다. 인식이 누락되면 최대 2프레임 동안 조향을 유지하고 감속하며 3프레임 연속 누락은 실패로 처리한다.

## 에피소드마다 바꾸는 값

| 항목 | 적용 범위 |
|---|---|
| 코너와 차로 | 두 선에 공통으로 반지름 ±2 cm. 검정 폭 ±1.2 cm를 별도로 바꿔 두 흰 선의 중앙을 반대 방향으로 각각 최대 0.6 cm 이동. 가로·세로 반폭 ±4 cm, ±3 cm |
| 접지 | μ 0.50~1.30을 묶음 안에서 구간별로 나눠 표본 추출. 한 주행 동안 바닥과 타이어 6개에 같은 값 적용. [접촉과 가속 검사](../tests/test_rl_friction.py) |
| 출발 | 좌우 ±3 cm, 방향 ±3° |
| 카메라 | 하향각 ±3°, 좌우 ±1.5°, 롤 ±1°, 높이 ±1.5 cm, 방사 왜곡 계수 −0.18~0.08 |
| 영상 | 기본 밝기 0.86~1.30배, 시간에 따른 빛 변화, 그림자와 반사, 바닥·차선·벽 색, 먼지와 얼룩, 픽셀 잡음 표준편차 2~14, 프레임 누락률 0~2% |
| 조향·지연 | 좌우 이득 각각 0.90~1.10배, 중립 ±0.8°, 응답 시정수 30~100 ms. 연산 1~3틱과 서보 0~2틱을 합산해 30 Hz 기준 33~167 ms 지연을 240 Hz 물리 엔진에 적용 |

배터리 전압 변화, 좌우 구동 모터 편차와 구간별 마찰 변화는 포함하지 않았다. [실차와 비교할 항목](10-reality-gap.md)을 참고한다.

## 재현하기

저장소 최상위에서 실행한다. 기존 학습 결과는 `results/rl/racing/`에 보존하고 새 출력은 `data/rl/racing/`으로 분리한다. 영상은 H.264 2배속이다. 아래 기준 영상은 정렬한 출발 자세, 실측 트랙, 카메라 장착 및 렌즈 오차 0, μ = 0.90을 쓴다. 조명, 인식 누락과 조향 응답 등은 해당 시드에서 추출한다.

```console
conda activate mujoco
python -m sim.rl.racing --policy results/rl/racing/selected.json --nominal --friction 0.9 0.9 --seed 180001 --laps 2 --video --out data/rl/racing/replay-selected
```

다시 학습하고 후보를 고르는 과정은 다음과 같다. 작업자 수는 PC에 맞춰 줄여도 된다.

```console
python -m sim.rl.train_racing --seed 733 --workers 18 --epochs 24 --pairs 9 --checks 18 --friction 0.5 1.3 --jitter 0.02 --out data/rl/racing/race
python -m sim.rl.select_racing --run data/rl/racing/race --checks 40 --workers 20 --top 4
```

독립 평가에서는 시드, 묶음 크기와 마찰 범위를 함께 맞춘다. 한 건만 재생하려면 CSV의 해당 시드와 마찰계수를 사용하고 `--friction`의 하한과 상한을 같은 값으로 준다. 정확한 계수는 각 실행의 `summary.json`에 있다.

```console
python -m sim.rl.racing --policy results/rl/racing/initial.json --count 100 --seed 830000 --workers 6 --out data/rl/racing/initial-one
python -m sim.rl.racing --policy results/rl/racing/selected.json --count 100 --seed 830000 --workers 12 --out data/rl/racing/selected-one
python -m sim.rl.racing --policy results/rl/racing/initial.json --count 40 --laps 2 --seed 840000 --workers 4 --out data/rl/racing/initial-two
python -m sim.rl.racing --policy results/rl/racing/selected.json --count 40 --laps 2 --seed 840000 --workers 10 --out data/rl/racing/selected-two
python -m sim.rl.racing --policy results/rl/racing/selected.json --count 40 --laps 2 --seed 850000 --workers 9 --friction 0.5 0.5 --out data/rl/racing/friction-min
python -m sim.rl.racing --policy results/rl/racing/selected.json --count 40 --laps 2 --seed 850000 --workers 9 --friction 1.3 1.3 --out data/rl/racing/friction-max
```
