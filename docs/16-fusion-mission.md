# RGB·라이다 융합 미션과 Jetson 준비

[공통 가중치](../results/rl/fusion/mission.json) · [정책 코드](../sim/rl/fusion_policy.py) · [실차 어댑터](../src/vehicle/mission_adapter.py) · [전방 정지 검사](15-lidar-guard.md)

**실차용 경로 충돌 검사와 같은 가중치로 MuJoCo에서 기본 8회 중 6회 완주했다.** [보호 조건을 적용한 결과](../results/rl/fusion/guarded.json)는 가상 실내 벽 반사를 포함한다. 최대 변동 조건 24회는 모두 정지했다. 실차 성능은 미검증이다.

## 주행과 학습

- 정책은 5Hz로 320×240 RGB 영상과 뒷차축 기준 라이다 점을 받는다. 전역 좌표와 게이트 번호는 시뮬레이터 채점용이다. 방향 전환 중에는 이전 명령과 추정 속도로 짧은 거리를 적분하므로 속도·슬립 오차의 영향을 받는다.
- 카메라로 차선, 신호, 횡선과 단속 표지를 읽는다. 출발과 재출발에는 적색 없이 연속 두 번 녹색을 확인한다. 2랩은 적색 정지와 녹색 재출발 후 길막 콘과 통로를 확인해 진입한다. 7개 문, 차선 복귀, 방해차량 2대, 40→80 단속 구간, 결승 순이다. 단속 구간은 **20초 이상**이 기준이다. 전진 코드는 98로 고정하고 일찍 도착하면 출구 앞에서 기다린다. 구간별 가변 속도 제어는 없다.
- 콘은 수평 레이저에 잡힌 작은 군집을 기준으로 찾고, 영상에서 색상 채널 간 대비로 찾은 밑부분과 가까우면 위치를 보정한다. 특정 색상은 요구하지 않는다. 레이저 높이보다 낮거나 반사가 약한 콘은 놓칠 수 있다. 통로 한쪽만 보이면 반폭 31.5cm를 가정한다.
- 방해차량은 라이다 군집과 영상의 센서 하우징 또는 차체를 대조한다. 평행하게 선 같은 ORDA 차량 기준으로 하우징에서 후미까지 31.1cm를 보정한다. 군집이 없을 때 기존 파란 차체 검출도 보조로 쓴다. 전방 보호 검사는 별도로 항상 적용한다.
- 14개 통로 콘, 차단 콘, 차량 2대의 색을 9종에서 독립적으로 뽑는다. 각 문의 중심은 경로 방향 ±5.2cm, 횡방향 ±1.8cm, 양쪽 콘 중심 간격은 55.8~72cm 안에서 바꾼다. 차단 콘도 두 축으로 ±2cm, ±5cm 이동한다. 트랙과 콘의 간섭을 제한한다. 이 값들은 실측 범위가 없는 상태에서 정한 학습 가정이며, 임의의 경로와 개수로 일반화한 실험은 아니다.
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

## 실차용 보호 조건을 적용한 폐루프 평가

[Jetson 어댑터](../src/vehicle/mission_adapter.py)가 반환한 모터 코드를 MuJoCo에 적용한다. 합성 시각으로 영상 20Hz, 라이다 7.5Hz, 추론 5Hz, 모터 30Hz를 재현했다. 한 스캔은 회전 중간 시각에 광선을 쏘고 회전이 끝날 때 전달한다. 이미지 해상도는 320×240에서 640×480으로 복제하고 실차의 축소 경로를 다시 거친다. 정렬 검사는 첫 장면을 반복한다. 실제 ROS 스케줄링, USB 전송, Jetson 연산 지연과 물리적 제동은 검증 범위에 포함되지 않는다.

| 시드 1100000 | 1랩 | 2랩 | 합계 | 단속 구간 | 70cm 미만 스캔 | 차체와 장애물 최단 간격 |
|---|---:|---:|---:|---:|---:|---:|
| 안쪽 차량 먼저 | 88.8초 | 83.2초 | 172.0초 | 23.0초 | 51/1,359 | 3.61cm |
| 바깥쪽 차량 먼저 | 88.8초 | 83.4초 | 172.2초 | 23.0초 | 51/1,360 | 4.08cm |

두 경우 모두 신호 정지와 재출발, 콘 7개 문, 방해차량 2대, 단속 구간, 결승선 통과와 최종 중립 요청을 확인했다. 타이머는 첫 출발선 통과부터 센다.

- [전체 34회](../results/rl/fusion/guarded.json)에서 실내 기본 8회 중 6회 완주했다. 나머지 2회는 같은 콘 배치에서 경로 충돌을 예측해 정지했다. 실내 최대 변동 24회는 경로 예측으로 18회, 카메라 입력 만료로 6회 정지했다. 예측에 따른 보호 정지에서 실제 접촉 여부를 추론할 수 없다.
- 벽 반사가 없는 대조군 2회는 출발 전 중앙 관측이 부족해 정지했다. 실제 트랙의 벽과 반사 분포는 현장 확인이 필요하다.
- 기존 궤적의 [70cm 고정 검사](../results/rl/fusion/room_inner.json)는 1랩 64.4초 표지판에서 멈춘다. 그 궤적을 [안쪽](../results/rl/fusion/adapter_inner.json)과 [바깥쪽](../results/rl/fusion/adapter_outer.json) 순서로 재생한 검사는 현재 시각 보정 때문에 예전 조향과 각각 3틱씩 다르다. 위 표는 현재 명령에 따라 매번 주행 경로를 다시 계산한 결과다.
- [실차 기록 재생](../results/rl/fusion/field.json)은 영상 250장과 스캔 95건을 원래 수신 순서로 처리했다. 정렬 통과 후 녹색 대기 상태로 끝났고 전진 요청은 없었다. 최대 시각 차이는 202.3ms로 허용치 220ms에 가깝다. 연산 부하는 포함하지 않았다. 기존 검사와 새 검사 모두 스캔 95건을 통과했다. 다른 회차에서 멈춘 원인은 해당 스캔이 없어 확인할 수 없다.

## 실행과 재현

저장소 루트에서 실행한다. 학습 재현은 배포용 가중치를 덮어쓰지 않는 별도 출력 경로를 쓴다.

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

검사에서는 센서별 단일 발행자, 640×480 영상 20회 정렬, 라이다 상태, 두 센서 시각 차이와 정책 단계를 확인한다. 녹색을 보지 못해도 정렬 검사는 통과할 수 있어 터미널의 녹색 확인 결과를 따로 본다. 카메라와 라이다 처리, 추론, 모터 송신은 Jetson에서 한다. PC는 시작과 정지 요청을 담당한다.

실차 모드는 별도의 `--live --confirmed` 두 옵션과 화면 출발 버튼이 필요하다. 실차에서 녹색과 정지선 인식, 콘 반사 높이, 근접 판정, 통신과 무관한 현장 구동 차단을 확인하기 전에는 자동 주행을 검증한 것으로 취급하지 않는다. 무선이 끊기면 PC 정지 버튼이 제때 전달되지 않을 수 있다. 정지 버튼·Space·Esc 또는 세션 폴더의 STOP 파일로 종료를 요청한다. 미션 완료·오류·사용자 정지는 재출발할 수 없다. 신호 대기 중에는 새 영상과 스캔을 계속 확인하며 중립을 유지한다.
