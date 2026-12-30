# 저마찰 코너의 감속과 복귀

[10회차 카메라 정책](11-camera-racing.md)을 기준으로 전방 RGB와 이전 조향·속도 명령만 사용하는 [새 정책](../results/rl/corners/selected.json)을 비교했다. 위치, 실제 속도, 마찰계수, 지연과 렌즈 왜곡의 정답은 정책에 주지 않는다. 이번 실험은 로컬 MuJoCo에서 진행했다. Jetson용 10회차 정책, 전진 코드 98과 실차 보호 정지 조건은 그대로 두었다.

## 평가 범위와 본선 규칙

**100/100과 31.65초는 장애물 없는 기본 차로를 연속 두 바퀴 돈 시뮬레이션 결과다.** 22회차의 대회 미션 완주율과 실차 랩타임은 측정하지 않았다.

본선 OT PDF 46·49·53·55·57~59쪽 기준으로 1랩 끝에 적색 신호를 보고 정지 구역에 멈춰야 한다. 녹색 신호 후 2랩에서는 빨간 콘을 인식하고 초록 콘 사이로 주행한 뒤 트랙에 복귀해 방해 차량을 피한다. 40 표지부터 80 표지까지 20초 이상 걸려야 한다. 순위는 첫 체커 통과부터 2랩 결승까지의 시간과 벌점으로 정한다.

30.85초 영상의 환경을 다시 실행해 [미션 코드의 계측선](../sim/rl/mission.py) 위치에 맞춰 20 Hz로 확인했다. 1랩 정지 구역에서 차체 중심의 최소 속도는 약 1.40 m/s였다. 두 번째 바퀴에 시뮬레이션 시작 후 27.85초와 31.95초에 해당 위치를 통과해 **단속 구간은 4.10초**였다. 신호와 장애물이 없는 궤적에 계측선만 대입한 결과다. [기존 OT 미션 시연](08-two-lap.md)은 46회차에 시뮬레이터 위치와 미리 정한 경로를 결합한 별개 실험이다.

[Jetson의 시험 제어기](../sim/rl/racing_policy.py)는 10회차 조향만 사용하고 [전진 명령](../src/vehicle/guarded_motor.py)은 98로 고정한다. 22회차의 가변 바퀴 각속도와 감속·재가속은 실차에 적용되지 않았다. 실제 명령에 따른 속도, 조향각과 응답 지연을 측정하고 동일한 제어 경로에서 비교해야 한다.

## 장애물 없는 기본 차로 두 바퀴 독립 평가

22회차를 선택했다. 훈련과 1랩 검증을 합쳐 328,996 제어 스텝을 실행했다. [검증 후보 6개](../results/rl/corners/selection.json)가 모두 연속 2랩 40건을 완주해서 시간과 침범 비용을 합산한 값으로 순위를 결정했다. 아래는 모델 선택에 쓰지 않은 결과다.

| 마찰계수 | 10회차 → 22회차 완주 | 두 바퀴 시간 중앙값 | 선 침범 없이 완주 |
|---|---:|---:|---:|
| 0.50~1.30 무작위 | 89/100 → 100/100 | 33.25초 → 31.65초 | 41 → 77 |
| 0.50 고정 | 54/60 → 59/60 | 33.05초 → 31.55초 | 31 → 49 |
| 1.30 고정 | 53/60 → 59/60 | 33.25초 → 31.85초 | 37 → 50 |

고정 마찰 두 줄은 같은 60개 환경에서 마찰만 바꿨다. 무작위 마찰에서 두 정책이 모두 완주한 89쌍은 전부 새 정책이 빨랐다. 쌍별 단축 시간의 중앙값은 1.65초다. 무작위 마찰 100건 중 지연이 가장 긴 5틱 조건은 12건이었다. 이 조건의 완주 횟수는 7회에서 12회로 늘었다.

[독립 평가 요약](../results/rl/corners/independent/comparison.json) · [시드별 비교](../results/rl/corners/independent/paired.csv) · [과거 조건 재검사](../results/rl/corners/recheck/comparison.json)

### 남은 이탈과 원인 확인

마찰을 고정한 두 시험에서 모두 시드 940025가 두 번째 바퀴에서 이탈했다. [한 번에 한 요소를 바꾼 재생 결과](../results/rl/corners/diagnosis.json)에서 그림자 또는 노면 오염을 제거하거나 전달 지연을 3틱에서 1틱으로 줄이면 두 마찰 조건에서 완주했다. 반사를 없애거나 카메라 하향각을 기준값으로 고정해도 두 경우 모두 이탈했다. 단일 사례라 원인별 기여도는 확정할 수 없다.

기존 저마찰 40건 재검사에서는 28회에서 39회로 개선됐다. 그중 시드 850010에서 기존 정책은 [첫 바퀴에 이탈](../results/rl/corners/old-curve-video.json)했다. 새 정책은 [15.45초와 15.40초로 두 바퀴를 완주](../results/rl/corners/new-curve-video.json)했고, 최소 차선 여유는 10.9 mm였다. [실측 형상 기준 주행](../results/rl/corners/new-nominal.json)은 31.20초였다.

### 저장된 실차 영상 확인

[두 회차의 영상 재생 결과](../results/rl/corners/field.json)에서 두 정책 모두 772장에 조향값을 출력했다. 두 번째 기록에서 로컬에 없는 181장은 제외했다. 조향 제안이 한계 코드 50 또는 130에 닿은 횟수는 3회에서 9회로 늘었다. 연속 770쌍에서 코드 변화의 최댓값은 9에서 15로 증가했다. 원본 차량이 이미 지나간 경로의 영상이므로 출력 유무와 변화량만 볼 수 있다. 인식 정확도, 새 정책 적용 시 차체 반응과 실차 완주율은 검증하지 않았다.

## 비교 방법

- 트랙은 흰 선 중앙 반지름 110.5 cm와 74 cm, 공통 변화 ±2 cm를 유지했다. [기존 채점 규칙](11-camera-racing.md)도 그대로 적용한다. 차체 전체 이탈, 부분 침범 후 1초 내 복귀 실패, 침범 상태의 결승 통과는 실패다.
- [차선 인식](../sim/rl/racing_vision.py)은 하단 영상에서 빨강과 초록 중 작은 값의 98백분위수를 구한다. 이 밝기의 53%와 60 중 큰 값을 최저 밝기로 사용한 뒤 차선을 구분한다. 강한 왜곡에서 화면 가장자리와 밝은 노면의 질감이 차선으로 잘못 검출되는 현상을 줄이려는 조치다.
- [제어기](../sim/rl/racing_policy.py)는 영상에서 추정한 각도가 급변할수록 더 감속한다. 조향이 아직 풀리지 않았으면 감속을 유지한다. 이후 한 프레임에 올릴 수 있는 후륜 목표 각속도를 제한한다. 이전의 6개 계수에 이 세 동작을 제어하는 계수를 추가했다.
- [짝지은 ARS 학습](../sim/rl/train_racing.py)은 예비 실험에서 정한 초기 계수로 시작한다. 매 회차 10개 환경의 절반은 기존 무작위화 범위다. 나머지는 마찰계수 0.50~0.70에 지연 5틱 또는 강한 방사 왜곡을 결합한다. 각 환경의 양·음 방향 후보가 같은 트랙과 카메라, 마찰을 경험한다.
- 총 침범 시간, 가장 긴 연속 침범 시간과 최소 여유를 이용해 훈련 점수를 조정했다. 후보는 우선 완주 횟수로 정렬한다. 동률이면 완주 시간 중앙값에 침범 비용을 반영해 고른다. 결과 표의 시간은 비용을 더하지 않은 실제 시뮬레이션 계측값이다.
- 매 회차 1랩 검증 20건에 시드 730000부터, 최종 후보별 연속 2랩 검증 40건에 740000부터 사용했다. [선정 과정](../results/rl/corners/selection.json)에는 초기 후보도 포함한다. 930000·940000대는 학습과 선정에 사용하지 않았다. 830000·840000·850000대는 이전에 실패 원인을 조사한 조건이므로 재검사로 분리했다.

## 재현

저장소 최상위에서 실행한다. 학습과 검증에는 차량 연결이나 실차 원본 파일이 필요 없다. 작업자 수는 PC 환경에 맞춰 조절할 수 있다.

```console
conda activate mujoco
python -m sim.rl.train_racing --corners --workers 20 --pairs 10 --checks 20 --epochs 22 --seed 745 --out data/rl/corners/train
python -m sim.rl.select_racing --run data/rl/corners/train --workers 20 --top 5 --checks 40
python -m sim.rl.racing --policy results/rl/corners/selected.json --laps 2 --seed 850010 --friction 0.5 0.5 --video --out data/rl/corners/new-curve-video
```

독립 평가와 동일 조건 비교는 아래와 같다. 시드와 건수가 같아야 무작위로 배분한 마찰계수가 일치한다. 각 시드의 전체 환경값과 코너 반지름까지 대조한 뒤 집계한다.

```console
python -m sim.rl.racing --policy results/rl/racing/selected.json --laps 2 --seed 930000 --count 100 --workers 13 --out data/rl/corners/baseline-test
python -m sim.rl.racing --policy results/rl/corners/selected.json --laps 2 --seed 930000 --count 100 --workers 13 --out data/rl/corners/new-test
python -m sim.rl.racing --policy results/rl/racing/selected.json --laps 2 --seed 940000 --count 60 --friction 0.5 0.5 --workers 9 --out data/rl/corners/baseline-low
python -m sim.rl.racing --policy results/rl/corners/selected.json --laps 2 --seed 940000 --count 60 --friction 0.5 0.5 --workers 9 --out data/rl/corners/new-low
python -m sim.rl.racing --policy results/rl/racing/selected.json --laps 2 --seed 940000 --count 60 --friction 1.3 1.3 --workers 7 --out data/rl/corners/baseline-high
python -m sim.rl.racing --policy results/rl/corners/selected.json --laps 2 --seed 940000 --count 60 --friction 1.3 1.3 --workers 7 --out data/rl/corners/new-high
python -m sim.rl.racing_report --pair mixed data/rl/corners/baseline-test data/rl/corners/new-test --pair low data/rl/corners/baseline-low data/rl/corners/new-low --pair high data/rl/corners/baseline-high data/rl/corners/new-high --out data/rl/corners/independent
python -m sim.rl.corner_diagnosis --policy results/rl/corners/selected.json --seed 940025 --workers 9 --out data/rl/corners/diagnosis.json
```

로컬에 실차 녹화 폴더가 있을 때 아래 명령으로 영상만 재생한다. 장치 연결과 모터 송신은 없다.

```console
python -m sim.rl.field_replay data/rl/jetson/measure/drive-20261229-180238-785437 data/rl/jetson/measure/drive-20261229-180753-446427 --policy results/rl/racing/selected.json --policy results/rl/corners/selected.json --out data/rl/corners/field.json
```
