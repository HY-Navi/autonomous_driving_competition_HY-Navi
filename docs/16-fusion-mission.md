# RGB·라이다 융합 미션과 Jetson 준비

[현재 공통 가중치](../results/rl/straight/mission.json) · [정책 코드](../sim/rl/fusion_policy.py) · [실차 어댑터](../src/vehicle/mission_adapter.py) · [경로 검사](15-lidar-guard.md)

미션과 Jetson 패키지는 정책 `646113b879c9`를 사용한다. [초기 미션 12계수](../results/rl/fusion/mission.json), [차로 복귀 6계수](../results/rl/lane_choice/choice.json)에 직선 가속 조건 3개를 추가 학습했다. Jetson 탑재 후 연산 시간과 실차 회피 성능은 확인하지 않았다.

## 직선 속도와 신호등

[속도 정책](../sim/rl/straight.py)은 1랩과 2랩 단속 구간 진입 전의 직선에서만 가속한다. 작은 조향각, 양쪽 차선 기울기와 관측 거리, 차로 중앙 정렬, 전방 물체와 신호·표지·횡선 유무를 확인한다. 서로 다른 스캔과 영상이 세 차례 연속 조건을 만족하면 5Hz로 98 → 101 → 104 → 107 → 110까지 올린다. 조건을 벗어나면 그 판단에서 98을 요청한다. 정지 명령은 90이다. 콘 통로, 차로 변경, 차량 회피와 단속 구간에서는 가속하지 않는다.

[직선 학습](../sim/rl/train_straight.py)은 조향을 유지하고 5회차에 매회 6쌍씩 비교했다. [학습 4,634스텝](../results/rl/straight/history.json) 후 [별도 24구간](../results/rl/straight/report.json)에서 98 고정, 학습 전 가속, 학습 후 가속이 각각 23회 성공했다. 통과한 구간의 평균은 순서대로 17.30초, 15.43초, 15.19초였다. 학습 후 15회에 110을 사용했고, 코너 진입 시점까지 도달한 모든 경우에 98을 요청했다. 110의 속도는 0.56m/s를 중심으로 ±15%와 구동 편차를 적용한 가정이다. 98과 110 사이는 선형 보간했다.

신호등은 시뮬레이터에서 켜진 렌즈의 RGB만 기존의 75~93%로 조절했다. 실차 판정 기준은 유지했다. [100개 배치, 1,200장](../results/rl/straight/signal.json)에서 출발 녹색, 접근 적색, 정차 후 녹색을 각각 100/100 검출했다. 소등 400장에서는 신호를 인식하지 않았다. 적색은 정지선에서 61/100, 정차 위치에서 0/100이었다. 정차 위치에서 적색 렌즈가 충분히 화면에 들어온 경우는 1회였다. 접근할 때 확정한 정지 상태를 유지하고 녹색을 재확인해야 출발한다.

## 현재 정책의 1·2랩 평가

평가 한 건은 1랩과 2랩을 연속 주행한다. 1랩의 점선 침범, 신호 대기와 재출발, 2랩의 콘 통로 7개와 차량 2대, 20초 이상의 단속 구간, 결승 통과와 최종 중립을 검사한다. 벽이 없는 조건에서도 실제 미션 물체는 유지한다. 각 배치는 두 차량 순서로 반복하므로 두 번의 결과가 독립 표본은 아니다.

| 전진 설정과 배치 | 기본 완주 | 벽 제거 완주 | 최대 변동 완주 | 기본 평균 합계 |
|---|---:|---:|---:|---:|
| [98 고정](../results/rl/straight/guarded98.json) | 8/8 | 2/2 | 5/24 | 171.75초 |
| [직선 110 허용, 같은 배치](../results/rl/straight/guarded110.json) | 8/8 | 2/2 | 7/24 | 160.65초 |
| [직선 110 허용, 추가 배치](../results/rl/straight/expanded.json) | 8/8 | 2/2 | 10/24 | 158.65초 |
| [직선 110 허용, 조향 확정 뒤 새 배치](../results/rl/straight/holdout.json) | 8/8 | 2/2 | 8/24 | 159.43초 |
| 직선 110 허용 합계 | 24/24 | 6/6 | 25/72 | 159.58초 |

직선 110 허용 기본 24회에서 모두 실제로 코드 110을 요청했다. 완주 판정에는 차체 일부가 선에 걸쳐도 3.5cm 이내, 연속 1초 이내에 복귀한 경우를 포함한다. 최대 변동 72회 중 충돌 예측 정지 20회, 모터 입력 만료 16회, 정지 위치 오류 10회, 조기 중립 1회가 남았다. 시뮬레이터가 계산한 합성 시각을 사용했으며 실제 Jetson의 처리 지연은 포함하지 않는다.

같은 기본 배치에서 평균 합계 시간은 171.75초에서 160.65초로 줄었다. 두 설정 모두 단속 구간은 22.8~23.0초였다. 110 허용 초기 평가에서는 첫 콘 진입이 늦어 같은 시드의 두 순서에서 정지했다. 첫 회전이 이미 최대 조향이라 조향 지연을 고려해 진입을 최대 0.16초 앞당겼다. 회전 끝은 관측한 거리 차이로 보정한다. 새 배치에서의 결과는 아래 표에 따로 표시했다.

[속도 가정 비교](../results/rl/straight/speeds.json)에서 시드 1100000, 안쪽 차량 먼저, 직선 110의 속도를 0.56m/s로 두면 160.6초, 0.70m/s로 두면 159.2초였다. 0.40m/s로 두면 28.8초에 차선 침범이 1.2초 이어져 평가를 종료했다. 속도 변화로 각 영상이 찍히는 위치가 달라진다. 이 결과로 실차 속도와 완주 여부를 예측할 수 없다.

[직선 2m 회피](../results/rl/straight/avoidance.json)에서 빈 길, 1,080방향 전체 미반사, 스캔 한 건 누락은 각각 세 조건을 모두 통과했다. 가장자리 콘은 6회 중 5회 통과했고 저마찰 왼쪽 콘에서 보호 정지했다. 중앙을 막은 콘 앞에서는 3회 모두 접촉 전에 멈췄다. 해당 시험의 전진 코드는 98이다.

## 이전 차로 복귀 정책 평가

아래는 `64d5334789eb`에서 전진 코드를 98로 고정하고 변경 전의 신호등과 콘 색을 사용한 기록이다.

| MuJoCo 배치 | 기본 완주 | 벽 제거 완주 | 최대 변동 완주 |
|---|---:|---:|---:|
| [기존 평가](../results/rl/lane_choice/guarded.json) | 8/8 | 2/2 | 6/24 |
| [차량 회피 수정에 사용한 추가 배치](../results/rl/lane_choice/expanded.json) | 8/8 | 2/2 | 9/24 |
| [조향과 가중치 확정 후 처음 평가한 배치](../results/rl/lane_choice/holdout_mission.json) | 4/8 | 2/2 | 9/24 |
| 전체 | 20/24 | 6/6 | 24/72 |

- 기본 완주 20건의 합계 시간은 170.8~172.2초, 단속 구간은 22.8~23.0초였다. 새 기본 배치의 실패 4건은 두 가지 콘 배치에서 첫 문 직전과 세 번째 문 통과 후 충돌을 예측해 정지한 경우다.
- 벽을 제거한 6건은 스캔 8,154건 중 4,819건에 전방 반사가 없었다. 여섯 번 모두 완주했다. 매회 전 방향에 실측점이 없는 경우는 아래 2m 직선 시험에서 따로 확인했다.
- 최대 변동 실패는 충돌 예측 27회, 모터 송신 입력 만료 16회, 차선 이탈 3회, 신호 정지 위치 오류 2회였다. 이 수치로 실차 완주를 보장할 수 없다.
- [실차 센서 동시 재생](../results/rl/lane_choice/field.json)은 전방 외부의 12m 초과 실측값 때문에 58번째 스캔이 거부되던 경우다. 상한 초과 광선을 거리 계산에서 제외한 뒤 영상 250장과 스캔 95건을 모두 처리했다. 마지막 상태는 녹색 신호 대기였고 전진 요청은 없었다. MuJoCo는 기본 광선 추적에서 12m 초과 거리를 무한대로 바꾼다. 위 102회 평가 뒤 이 실차 입력 처리를 추가했으며 기본·벽 제거 각각 한 번과 직선 18회를 다시 비교했다.

## 실차에서 드러난 문제와 변경점

- 기존 1랩 조향은 영상에서 선택한 곡률 하나와 직전 곡률의 차이에 학습 계수를 적용한다. 따라서 인식 단계에서 바깥 경계가 선택되면 학습 계수가 다른 차선을 직접 선택할 수 없었다. 실차 보관 영상에는 노란 점선의 적색·녹색 채널이 모두 포화되고 청색이 220 전후인 사례가 있다. 기존 색 비율로는 이 부분이 흰 선 후보에 들어간다. 이 영상은 마지막 이탈 순간의 녹화가 아니다.
- [차선 인식](../sim/rl/racing_vision.py)은 밝게 찍힌 노란색도 분류하고 점선과 흰 선을 각각 정규화해 비교한다. 두 선이 한 차로 간격으로 나란히 이어지는 구간에서는 1랩의 바깥쪽 추가 경계를 구분한다. 복귀 조향은 현재 영상의 차선 위치와 원호로 계산한다. 조향 방향·시간을 고정한 복귀 동작은 없다.
- [회피](../sim/rl/obstacle_path.py)는 1랩 직선에서 양쪽 선과 연속된 두 스캔의 물체 위치를 확인한다. 기존 조향으로 측면이 닿을 때, 조향 지연과 차폭을 반영한 후보 중 차로 안에서 여유가 확보되는 최소 변경을 선택한다. 1랩에서 차로 전체를 막는 물체를 옆 차로로 추월하지 않는다. 2랩의 기존 차량 회피에 더해, 예측 중심에서 19~22.2cm 옆으로 치우친 차량도 영상과 원통형 반사가 일치하고 옆 차로와 이동 경로를 확인했을 때 회피 후보로 삼는다. [근접 충돌 검사](15-lidar-guard.md)는 계속 독립적으로 동작한다.
- 전진 코드 98에서 5Hz 정책의 한 주기 동안 약 4.5cm를 이동한다. 차량을 지날 때는 다음 조향까지 앞 모서리가 옆으로 이동할 거리를 추가로 확보한다. 예측과 차로 확인은 규칙 기반이며, 학습한 조향과 미션 계수 위에서 동작한다.
- [직선 2m 시험](../results/rl/lane_choice/avoidance.json)에서 마찰과 지연을 달리한 세 조건으로 빈 길, 1,080방향 전체 미반사, 스캔 한 건 누락을 각각 통과했다. 중심에서 좌우 17cm에 놓인 콘은 6회 모두 접촉 없이 통과했다. 가장 작은 콘 간격은 1.70cm였다. 차로 중앙을 막은 경우 3회 모두 접촉 전에 멈췄다. 정지 후 1초 관성 이동까지 포함했다.
- [실차 스캔 재생](../results/rl/lane_choice/scans.json)에서 시작 대기열의 오래된 한 건을 제외하면 31건 모두 통과했다. [보관 영상](../results/rl/lane_choice/replay.json)에서 194장을 뽑아 조향을 비교했다. 파일 목록 중 181장은 로컬에 없어 제외했다. 두 번째 기록 520번 영상의 조향 코드는 종전 83, 인식 수정 후 52, 추가 학습 적용 후 51이었다. 이 기록에는 정답 조향과 마지막 이탈 순간의 관측값이 없다.

### 차로 복귀 학습과 별도 평가

[구간 학습](../sim/rl/train_lane_choice.py)은 기존 계수를 유지하고 [점선 양쪽의 조향 후보와 이력](../sim/rl/lane_choice.py)에 적용할 여섯 계수를 탐색한다. 실차 조향 로그는 정답으로 쓰지 않는다. [MuJoCo 구간 환경](../sim/rl/lane_env.py)에서는 진입·바깥 차로 복귀·출구·일반 코너를 구분하고 점선 밝기와 길이, 마찰, 카메라 자세와 구동 오차를 바꾼다. 진척도, 중심 오차, 진행 방향, 조향 변화와 이탈 여부를 보상에 쓴다. 조향 학습에서만 카메라 전송 누락을 제외하며 차선 소실 시 구간을 종료한다. 전체 미션의 입력 만료 검사는 유지한다.

[학습 이력](../results/rl/lane_choice/history.json)은 12회차에 매회 12쌍, 14,025스텝이다. 성패가 갈린 훈련 사례를 다시 뽑아 양방향으로 계수를 탐색했다. [검증 60회](../results/rl/lane_choice/report.json)에서 기존과 후보 모두 51회 성공했고 평균 횡오차가 7.61cm에서 7.13cm로 줄었다. 가중치를 확정한 후 [독립 96회](../results/rl/lane_choice/holdout.json)를 평가했다. 비교 대상은 같은 인식 개선을 적용하고 추가 조향 계수만 뺀 모델이다.

| 구간 | 기존 성공 | 추가 학습 성공 | 기존 평균 횡오차 | 추가 학습 평균 횡오차 |
|---|---:|---:|---:|---:|
| 코너 중간 정지 출발 | 12/24 | 12/24 | 6.08cm | 5.99cm |
| 바깥 차로에서 복귀 | 20/24 | 21/24 | 14.99cm | 13.39cm |
| 두 차로가 끝나는 구간 | 22/24 | 22/24 | 9.10cm | 8.90cm |
| 일반 코너 | 24/24 | 24/24 | 2.60cm | 2.61cm |
| 전체 | 78/96 | 79/96 | 8.20cm | 7.72cm |

구간 성공은 1.4m 넘게 전진하고 마지막 횡오차 6cm 이내, 방향 오차 0.16rad 이내로 정렬하는 조건이다. 평균 횡오차는 출발 직후부터 종료 시점까지 계산하므로 조기 실패 시 짧은 구간만 포함된다. 추가 학습 후 차선 이탈 6회, 인식 소실 8회, 정렬 실패 3회가 남았다.

[새로 뽑은 24쌍](../results/rl/lane_choice/approach.json)에서 두 모델 모두 코너 한가운데 정지 출발은 11회, 앞 직선부터 출발하면 24회 성공했다. 후자는 점선 침범이 없었고 평균 횡오차는 2.16cm에서 2.05cm로 줄었다. 진입 전 영상과 조향 이력을 확보하는 효과와 출발 자세의 영향은 분리하지 않았다.

아래 명령은 학습 출력을 별도 경로에 기록한다. 다른 가중치를 시험할 때는 `--policy`로 경로를 지정한다.

```console
conda activate mujoco
export MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m sim.rl.train_lane_choice --robust --validation-only --epochs 12 --pairs 12 --seed 81295 --workers 8 --out data/rl/lane_choice/retrain
python -m sim.rl.train_lane_choice --robust --evaluate-policy data/rl/lane_choice/retrain/choice.json --out data/rl/lane_choice/retrain
python -m sim.rl.approach_check
python -m sim.rl.avoidance_check
python -m sim.rl.guarded_check --out data/rl/lane_choice/guarded.json
python -m sim.rl.guarded_check --seed-offset 1800000 --out data/rl/lane_choice/expanded.json
python -m sim.rl.guarded_check --seed-offset 2000000 --out data/rl/lane_choice/holdout_mission.json
python -m sim.rl.lane_choice_replay data/rl/jetson/measure/drive-20261229-180238-785437 data/rl/jetson/measure/drive-20261229-180753-446427 --policy results/rl/lane_choice/choice.json
```

## 주행과 학습

- 정책은 5Hz로 320×240 RGB 영상과 뒷차축 기준 라이다 점을 받는다. 전역 좌표와 게이트 번호는 시뮬레이터 채점용이다. 방향 전환 중에는 이전 명령과 추정 속도로 짧은 거리를 적분하므로 속도·슬립 오차의 영향을 받는다.
- 카메라로 차선, 신호, 횡선과 단속 표지를 읽는다. 출발과 재출발에는 적색 없이 연속 두 번 녹색을 확인한다. 2랩은 적색 정지와 녹색 재출발 후 길막 콘과 통로를 확인해 진입한다. 7개 문, 차선 복귀, 방해차량 2대, 40→80 단속 구간, 결승 순이다. 단속 구간은 **20초 이상**이 기준이다. 이 구간에서 전진 코드는 98이고 일찍 도착하면 출구 앞에서 기다린다.
- 콘은 수평 레이저에 잡힌 작은 군집을 기준으로 찾고, 영상에서 색상 채널 간 대비로 찾은 밑부분과 가까우면 위치를 보정한다. 특정 색상은 요구하지 않는다. 레이저 높이보다 낮거나 반사가 약한 콘은 놓칠 수 있다. 통로 한쪽만 보이면 반폭 31.5cm를 가정한다.
- 방해차량은 라이다 군집과 영상의 센서 하우징 또는 차체를 대조한다. 평행하게 선 같은 ORDA 차량 기준으로 하우징에서 후미까지 31.1cm를 보정한다. 군집이 없을 때 기존 파란 차체 검출도 보조로 쓴다. 전방 보호 검사는 별도로 항상 적용한다.
- 차단 콘은 빨간 계열 4종에서 뽑고 통로 콘 14개에는 빨간 계열 4종과 초록 계열 4종을 섞는다. 통로에도 빨간 콘이 있어 색만으로 차단을 판정하지 않는다. 정면의 작은 반사 군집이 초록 콘 밑부분과 일치하면 차단 후보에서 제외한다. 차량 2대는 9색에서 뽑는다. 각 문의 중심은 경로 방향 ±5.2cm, 횡방향 ±1.8cm, 양쪽 콘 중심 간격은 55.8~72cm 안에서 바꾼다. 차단 콘도 두 축으로 ±2cm, ±5cm 이동한다. 트랙과 콘의 간섭을 제한한다. 이 값들은 실측 범위가 없는 상태에서 정한 학습 가정이다.
- 기본 조건에서도 색·배치·노면 질감·조명과 마찰계수 0.50~1.30을 뽑는다. 최대 변동 조건은 곡률 반경 ±2cm, 출발 위치·자세, 카메라 자세·렌즈·프레임 손실, 구동 속도 ±9%, 좌우 조향 이득 ±5%·±8%, 중립 오차 ±0.006rad, 지연 220±65ms를 포함한다. 1,080방향 스캔에서 각 점을 6% 확률로 누락시키고 거리 노이즈 표준편차 3mm를 적용한다. 배터리 전압이나 라이다 회전 중 왜곡은 직접 모사하지 않았다.
- [이전 실차 로그](13-field-dynamics.md)로 속도와 조향 응답을 보정했다. 모방학습용 정답으로 사용하지 않았다. [기존 RGB 정책](14-local-mission.md)의 계수를 초기값으로 8회차 양방향 ARS 탐색 후 접촉이 있었던 학습 사례를 재사용해 후보를 좁혔다. 최종 32회 검증에서 완주, 무침범 완주, 평균 보상 순으로 선정했다.

## 보호 조건을 추가하기 전 학습과 독립 평가

[학습 166,447스텝](../results/rl/fusion/history.json) 중 ARS가 99,526스텝이다. 나머지는 [어려운 사례를 대상으로 한 추가 탐색](../results/rl/fusion/refinement.json)이다. 검증 32회에서 26회 완주, 24회 무침범 완주한 후보 11을 선택했다. 정책 식별자는 `1856d71bf68c`, 패키지 소스 식별자는 `0ef13d38d872`이다.

[독립 평가](../results/rl/fusion/report.json)는 기본 시드 1100000~1100003과 변동 시드 1110000~1110011에 대해 안쪽 차량 먼저, 바깥쪽 차량 먼저를 모두 시험했다. 같은 시드의 두 결과는 독립 표본이 아니다. 표의 시간은 완주한 경우의 중앙값이다.

| 조건 | 기존 RGB 완주 | 융합 + 기존 계수 완주 | 융합 + 새 계수 완주 | 새 계수 무침범 완주 | 2랩 합계 | 단속 구간 |
|---|---:|---:|---:|---:|---:|---:|
| [기본](../results/rl/fusion/standard_selected.json) | 0/8 | 8/8 | 8/8 | 8/8 | 172.0초 | 23.0초 |
| [최대 변동](../results/rl/fusion/stress_selected.json) | 0/24 | 13/24 | 14/24 | 10/24 | 168.4초 | 22.6초 |

기존 RGB 정책은 고정된 콘 색을 기대한다. 새 인식기와 신호 처리 등을 함께 바꿔서 라이다만의 효과를 분리할 수 없다. 새 계수의 최대 변동 실패는 접촉 6회, 차선 이탈 2회, 정지 구역 오류 2회다. 완주 시 단속 구간은 21.8~25.0초였다. 표본 수가 적고 시뮬레이터에서만 측정했다.

## 이전 정책의 실차용 보호 조건을 적용한 폐루프 평가

[Jetson 어댑터](../src/vehicle/mission_adapter.py)가 반환한 모터 코드를 MuJoCo에 적용한다. 합성 시각으로 영상 20Hz, 라이다 7.5Hz, 추론 5Hz, 모터 30Hz를 재현했다. 한 스캔은 회전 중간 시각에 광선을 쏘고 회전이 끝날 때 전달한다. 이미지 해상도는 320×240에서 640×480으로 복제하고 실차의 축소 경로를 다시 거친다. 정렬 검사는 첫 장면을 반복한다. 실제 ROS 스케줄링, USB 전송, Jetson 연산 지연과 물리적 제동은 검증 범위에 포함되지 않는다.

| 시드 1100000 | 1랩 | 2랩 | 합계 | 단속 구간 | 70cm 미만 스캔 | 차체와 장애물 최단 간격 |
|---|---:|---:|---:|---:|---:|---:|
| 안쪽 차량 먼저 | 88.8초 | 83.2초 | 172.0초 | 23.0초 | 51/1,359 | 3.61cm |
| 바깥쪽 차량 먼저 | 88.8초 | 83.4초 | 172.2초 | 23.0초 | 51/1,360 | 4.08cm |

두 경우 모두 신호 정지와 재출발, 콘 7개 문, 방해차량 2대, 단속 구간, 결승선 통과와 최종 중립 요청을 확인했다. 타이머는 첫 출발선 통과부터 센다.

- [전체 34회](../results/rl/fusion/guarded.json)에서 실내 기본 8회 중 6회 완주했다. 나머지 2회는 같은 콘 배치에서 경로 충돌을 예측해 정지했다. 실내 최대 변동 24회는 경로 예측으로 18회, 카메라 입력 만료로 6회 정지했다. 예측에 따른 보호 정지에서 실제 접촉 여부를 추론할 수 없다.
- 이전 버전의 벽 반사가 없는 대조군 2회는 출발 전 중앙 관측이 부족해 정지했다. 현재 미션은 전방 반사점 수를 정지 조건에서 제외하고 `no_front_scans`에 전방 미반사 스캔 수를 기록한다.
- 기존 궤적의 [70cm 고정 검사](../results/rl/fusion/room_inner.json)는 1랩 64.4초 표지판에서 멈춘다. 그 궤적을 [안쪽](../results/rl/fusion/adapter_inner.json)과 [바깥쪽](../results/rl/fusion/adapter_outer.json) 순서로 재생한 검사는 현재 시각 보정 때문에 예전 조향과 각각 3틱씩 다르다. 위 표는 현재 명령에 따라 매번 주행 경로를 다시 계산한 결과다.
- [실차 기록 재생](../results/rl/fusion/field.json)은 영상 250장과 스캔 95건을 원래 수신 순서로 처리했다. 정렬 통과 후 녹색 대기 상태로 끝났고 전진 요청은 없었다. 최대 시각 차이는 202.3ms로 허용치 220ms에 가깝다. 연산 부하는 포함하지 않았다. 기존 검사와 새 검사 모두 스캔 95건을 통과했다. 다른 회차에서 멈춘 원인은 해당 스캔이 없어 확인할 수 없다.

## 실행과 재현

저장소 루트에서 실행한다. 학습 재현은 배포용 가중치를 덮어쓰지 않는 별도 출력 경로를 쓴다. 현재 직선 학습은 저장소에 포함된 차로 복귀 정책을 읽는다.

```console
conda activate mujoco
export MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m sim.rl.train_straight --out data/rl/straight/retrain
python -m sim.rl.signal_check --first 3500000 --count 100
python -m sim.rl.guarded_check --out data/rl/straight/guarded98.json
python -m sim.rl.guarded_check --straight-code 110 --out data/rl/straight/guarded110.json
python -m sim.rl.guarded_check --straight-code 110 --seed-offset 4100000 --out data/rl/straight/expanded.json
python -m sim.rl.guarded_check --straight-code 110 --seed-offset 6200000 --out data/rl/straight/holdout.json
python -m sim.rl.local_mission --guarded --straight-code 110 --seed 1100000 --video --out data/rl/straight/release/inner
python -m sim.rl.local_mission --guarded --straight-code 110 --seed 1100000 --outer-first --video --out data/rl/straight/release/outer
```

초기 미션 학습, 비교 주행과 패키지 검사 명령은 다음과 같다.

```console
conda activate mujoco
MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m sim.rl.train_fusion --full --out data/rl/fusion/retrain
python -m sim.rl.local_mission --guarded --seed 1100000 --video --out data/rl/path/inner
python -m sim.rl.local_mission --guarded --seed 1100000 --outer-first --video --out data/rl/path/outer
python -m sim.rl.guarded_check
python -m sim.rl.local_mission --fusion --seed 1100000 --video --out data/rl/fusion/inner
python -m sim.rl.local_mission --fusion --seed 1100000 --outer-first --video --out data/rl/fusion/outer
python -m sim.rl.fusion_adapter_check data/rl/fusion/inner
python -m sim.rl.fusion_scan_check data/rl/fusion/inner
python -m sim.rl.fusion_scan_check data/rl/fusion/inner --room
python -m sim.rl.fusion_field_check data/rl/jetson/measure/drive-20261229-180238-785437
python -m unittest discover -s tests
python -m scripts.mission_kit
```

마지막 명령은 로컬에 `data/rl/fusion/jetson.zip`을 만들며 SSH를 열지 않는다. 계정 정보, 원본 실차 녹화, MuJoCo 학습 파일은 넣지 않는다.

## Jetson에서 점검할 때

대회 ROS 환경과 `~/miniforge3`의 mujoco 환경을 사용한다. PC와 Jetson 양쪽의 가중치 및 추론·제어 코드 식별자가 일치해야 한다. Jetson이 GitHub의 RL 브랜치를 직접 복제한다. 커밋별 새 폴더를 사용하고 같은 커밋의 깨끗한 복제본만 재사용한다. PC에서 정책·조향 명령을 스트리밍하지 않는다. 아래 두 명령은 연결 후 각각 설치와 약 8초간의 모터 미송신 검사에 사용한다. IP는 해당 연결에서 확인한 값으로 바꾼다.

```console
conda activate mujoco
python -m scripts.mission_kit --clone --host <Jetson-IP>
python -m src.control.reactive --onboard --mission --clone --host <Jetson-IP>
```

기본 전진 상한은 98이다. 실차 기록의 전진 명령 5,550건은 모두 98이었다. 직선에서 110을 사용하려면 코드 110의 실제 속도 상한을 확인한 뒤 PC 실행 인자에 `--straight-code 110 --verified-speed-bound <실측상한_m/s>`를 추가한다. 지원하는 상한은 0.28 초과 0.85m/s 이하다. 시뮬레이터 가정값을 실측값으로 사용하지 않는다. 설정은 Jetson까지 전달되며 `mission.json`에 남고 매 영상의 요청 코드는 `camera.csv`의 `speed_code`, 송신 코드는 `motor.csv`에 기록된다.

검사에서는 센서별 단일 발행자, 640×480 영상 20회 정렬, 라이다 상태, 두 센서 시각 차이와 정책 단계를 확인한다. 녹색을 보지 못해도 정렬 검사는 통과할 수 있어 터미널의 녹색 확인 결과를 따로 본다. 카메라와 라이다 처리, 추론, 모터 송신은 Jetson에서 한다. PC는 시작과 정지 요청을 담당한다.

실차 모드는 별도의 `--live --confirmed` 두 옵션과 화면 출발 버튼이 필요하다. 실차에서 녹색과 정지선 인식, 콘 반사 높이, 근접 판정, 통신과 무관한 현장 구동 차단을 확인하기 전에는 자동 주행을 검증한 것으로 취급하지 않는다. 무선이 끊기면 PC 정지 버튼이 제때 전달되지 않을 수 있다. 정지 버튼·Space·Esc 또는 세션 폴더의 STOP 파일로 종료를 요청한다. 미션 완료·오류·사용자 정지는 재출발할 수 없다. 신호 대기 중에는 새 영상과 스캔을 계속 확인하며 중립을 유지한다.
