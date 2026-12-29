# 차량에 장착된 센서만 사용하는 실차 계측

차량의 전방 카메라, RPLIDAR A1, Jetson의 시리얼 송신 기록을 이용한다. 외부 촬영 장비, 인쇄물, 새로 붙이는 표식은 사용하지 않는다. 별도 카메라 또는 체커보드를 전제로 했던 이전 절차를 대체한다.

| 필요한 값 | 방법과 한계 |
|---|---|
| 영상·렌즈 | 원본 PNG와 ROS CameraInfo를 기록한다. CameraInfo가 없으면 기존 직선의 휘어짐으로 방사 왜곡 한 항만 추정한다. |
| 조향·응답 | 움직이는 동안 라이다로 후륜축 이동량과 차체 방향 변화를 구한다. 궤적을 만드는 등가 조향각과 차량 회전 지연을 추정한다. 개별 바퀴 각도, 정지 상태의 움직임, 서보 자체 응답은 직접 알 수 없다. |
| 속도 | 같은 고정 벽을 관측할 수 있으면 라이다로 m/s를 추정한다. 벽이 없을 때는 실제 간격이 알려진 기존 가로 경계 두 곳의 전방 영상으로 계산한다. |
| Jetson 처리 지연 | 같은 Jetson 단조 시계로 영상 콜백과 결정 및 중립 시리얼 전송 시각을 연결한다. |

## 0. 설치 및 현장 준비

PC의 저장소 최상위에서 `conda activate mujoco`를 실행한다. 배포본 `data/hy-measure.zip`은 `python -m src.measure.bundle`로 다시 만들 수 있다. 해당 ZIP에는 측정기, 점검 도구, 정책, 오프라인 테스트와 안내가 있다. Jetson은 [기존 점검 환경](../src/checks/README.md)의 Python 3.10 Conda 환경 `mujoco`, ROS 2 Humble과 대회 패키지가 필요하다. 측정기에는 MuJoCo 물리 엔진이 필요 없다.

```powershell
scp data/hy-measure.zip USER@HOST:~/
```

호스트명과 계정은 실제 접속 정보로 바꾼다. Jetson에서 아래를 실행한다. 기존 설치가 있다면 변경 사항을 먼저 보관하고 압축 해제 시 동일한 이름의 파일을 비교한다.

```console
conda activate mujoco
mkdir -p ~/hy-navi-tools
cd ~/hy-navi-tools
unzip ~/hy-measure.zip
python -m src.checks.check_vehicle devices
python -m src.measure.motor --speed 94
```

마지막 명령은 계획만 표시한다. 모든 터미널은 해당 기기의 프로젝트 루트에서 같은 환경을 쓴다. 센서가 꺼져 있으면 정지 상태에서 Jetson VNC 터미널의 `python -m src.checks.check_vehicle view`로 시작한다. 이미 발행 중인 드라이버를 중복 기동하지 않는다. 기본 도메인은 83이고 카메라·라이다 토픽은 `/camera/image_raw`, `/scan`이다. 다르면 수집 명령에 `--domain-id`, `--topic`, `--scan-topic`으로 맞춘다.

**시험 전 [점검표](01-first-drive.md)를 따른다.** 현장 감시자와 즉시 구동을 끊는 수단을 두고, 통신 두절 시 안전하게 정지할 수 없으면 구동하지 않는다. WASD, 별도 모터 노드와 측정기는 함께 실행하지 않는다. 같은 차량에서 재부팅 없이 기록하고 각 회차에 새 폴더를 쓴다. 장치, 배터리, 바닥, 조명, 카메라 자세와 차량 번호를 남긴다.

## 1. 카메라 영상과 렌즈

Jetson의 다른 터미널에서 수집한다. 주행을 제어하지 않는 구독 전용 명령이다. 영상·라이다를 동시에 기록하려면 아래처럼 `--scan`을 사용한다.

```console
python -m src.measure.capture --seconds 30 --scan --out data/drive01
python -m src.measure.intrinsics info data/drive01
```

- 원본 크기의 무손실 PNG는 `frames/`, 시각과 저장 상태는 `frames.csv`, 수신·저장·누락 수는 `capture.json`에 남는다. `rx_ns`는 Jetson 콜백 진입 시각이다. `queue_full`이 많으면 저장 속도를 점검한다. `python -m src.measure.preview data/drive01`로 수신 간격에 맞춘 검토용 AVI를 만든다.
- `/camera/camera_info`에서 받은 값이 있으면 `camera_info.json`을 남긴다. `--info-topic`으로 변경할 수 있다. 해상도와 행렬을 확인하고 드라이버의 값이 유효할 때만 `lens/calibration.json`을 사용한다.
- 발행이 없거나 K가 0이면 PC에서 `python -m src.measure.intrinsics lines data/drive01`로 기존 직선 차선 가장자리·벽 모서리 등을 표시한다. 서로 다른 3장 이상에 직선 5개 이상, 한 선에 6점 이상을 찍는다. 검증 프레임에서 잔차가 줄어드는지 본다. `lens/line_fit.json`은 부분 추정치이므로 전체 보정 파일로 쓰지 않는다. [렌즈 분석 자세히](measure-intrinsics.md)

## 2. 속도와 등가 조향각을 위한 기록

먼저 제어기를 끄고 정지 상태에서 기존의 넓고 곧은 벽이 차량 전방에 계속 보이는지 검사한다. 벽은 원거리 관측 기준이다. 충분한 공간에서만 짧게 시험하며 벽에 접근하기 위해 주행하지 않는다. 벽을 따라 평행하게 움직이는 방식으로는 측정되지 않는다.

```console
python -m src.measure.scans --seconds 8 --out data/still
python -m src.measure.motion data/still --check
```

`stationary.json`의 유효 스캔 수, 스캔 주기와 거리·방향 흔들림을 확인한다. 정면에 벽이 없거나 사람·유리·모서리·반사면 때문에 같은 벽을 볼 수 없으면 이 방식은 보류한다. [라이다 기준·품질 검사](measure-odometry.md)를 참조한다.

**예시는 계획 확인용이다.** 다음 세 가지 중 한 회차만 선택한다. 94는 예시이고 현장에서 승인된 저속값을 사용한다. 직선 회차에서 속도와 정지 거리를 먼저 확인한다. 곡선 회차는 별도 승인된 넓은 공간과 좌우·전방 정지 여유가 있을 때만 수행한다.

```console
python -m src.measure.motor --speed 94 --seconds 3 --out data/S1
python -m src.measure.motor --speed 94 --arc-steer 85 --seconds 3 --out data/L1
python -m src.measure.motor --speed 94 --arc-steer 95 --seconds 3 --out data/R1
```

1. 먼저 센서 터미널에서 회차별로 `python -m src.measure.scans --seconds 30 --out data/scan-S1`을 실행한다. 이미 1번의 `capture --scan`을 쓰고 있다면 해당 폴더를 사용해도 된다. 차량 신호가 수집 구간 안에 모두 들어가야 한다.
2. 실제 주행은 위 계획 중 하나에만 `--live --confirmed`를 추가하고 Jetson 대화형 터미널의 확인 문구를 직접 입력한다. 직진은 `SPEED 94`, 곡선은 예를 들어 `ARC 94 85`다. 모터 송신기는 기존 모터 잠금을 사용한다.
3. 영문 소문자 w 반복 입력이 확인되면 전진한다. **곡선 회차는 w를 유지하면 직진 1.5초 후 지정한 조향으로 바뀐다.** 3초 설정이면 나머지 1.5초가 조향 구간이다. 곡선은 85~95 중 90 제외, 총 2.5~3.5초로 제한했다. 전진 속도 코드는 91~98만 지원한다. 이 범위가 실차 안전 속도를 뜻하지 않는다.
4. 다른 키 입력, w 반복 입력 중단 160 ms 또는 시간 제한 도달 시 중립을 요청한다. 키를 놓은 뒤에도 통신과 기계 지연이 있어 긴급 차단 수단을 대신하지 못한다. 회차가 끝나면 실제 정지를 확인하고 같은 조건에서 세 번 이상 반복한다.
5. 센서와 모터 폴더를 한 쌍으로 보관한다. 각 회차가 끝난 뒤 다음과 같이 분석한다.

```console
python -m src.measure.motion data/scan-S1 --motor data/S1/motor.csv
python -m src.measure.motion data/scan-L1 --motor data/L1/motor.csv
python -m src.measure.motion data/scan-R1 --motor data/R1/motor.csv
```

`motor.csv`가 있는 폴더에 `wall.csv`와 `motion.json`을 만든다. `--out`으로 별도 폴더를 선택할 수 있다. 서로 다른 부팅 기록은 거부한다. `boot.txt`가 없으면 동기화 여부를 직접 확인한다.

| 필드 | 해석 |
|---|---|
| `straight.mps`, `turn.mps` | 시작 직후 0.5초를 제외한 직진 또는 곡선 구간의 후륜축 이동량 대 시간 회귀 기울기 |
| `turn.equivalent_deg` | 휠베이스 0.270 m와 경로 곡률에서 계산한 등가 조향각. 좌회전 양수 |
| `delta_deg` | 직진 대비 곡선 구간 등가 조향각 변화 |
| `yaw_response_lag_ms` | 직진·회전의 방향각 대 경로 거리 추세선 교점을 시각으로 변환해 첫 조향 명령과 비교한 값. 서보·차체·라이다 지연이 포함된다. |
| `scan_period_ms`, `warnings` | 스캔 간격과 불확실성. 지연이 한 주기보다 작으면 정밀한 값으로 채택하지 않는다. `null`은 측정 불가다. |

직진·곡선별로 안정 표본 최소 4개, 0.4초 이상, 이동량 8 cm 이상이 필요하다. 스캔의 회전 왜곡, 미끄러짐과 벽 교체가 오차를 만든다. 좌우 각도·응답을 별도 바퀴 실측값이나 서보 시정수로 대입하지 않는다.

## 3. 벽이 보이지 않을 때의 속도 대안

같은 직선 내 기존 가로 경계 두 곳의 간격을 아는 경우에만 사용한다. 전방 영상의 같은 행을 각 경계가 처음 지나는 프레임을 선택한다. 다음 1 m는 예시이며 실제 간격으로 바꾼다. 해당 영상 구간과 모터 송신 기록은 같은 Jetson에서 동시에 수집한다.

```console
python -m src.measure.gates data/drive01 --motor data/S1/motor.csv --speed 94 --distance-m 1 --row 350
```

[영상 기반 속도 측정](measure-gates.md)에 따라 `gate-speed.json`의 추정치와 구간을 확인한다. 안정된 벽과 거리 기준이 모두 없으면 이 도구는 절대 속도나 등가 조향각을 확정하지 않는다.

## 4. Jetson 영상 수신 → 모터 명령 지연

차선이 보이는 출발 직선에서 카메라 토픽을 켠다. 영상 저장과 분리해 먼저 측정하고, 필요하면 실제 부하를 재현해 별도 기록한다. 아래 두 명령은 모터 포트를 열지 않고 조향 출력을 로그에만 저장한다. 보정값이 있으면 `--calibration data/drive01/lens/calibration.json`을 추가한다. 보정 시 별도 리맵 시간까지 포함한다.

ZIP에는 [검증 최고 정책](../sim/rl/policy_surface.json)(기본 46회차), 기존 지연 예측 정책과 50회차 정책이 포함된다. ZIP 안에서 50회차 파일 이름은 `sim/rl/policy_surface_final.json`이다. 다른 가중치를 쓸 때는 같은 형식의 JSON 파일을 Jetson으로 복사하고 `--policy`에 해당 경로를 넣는다. `weights`는 조향 계수 4개와 예측 시간 1개로 구성된다. 각 실행의 `source.json`에서 파일 이름과 실제 사용한 수치를 확인한다.

```console
python -m src.measure.latency --seconds 30 --out data/timing-dry
python -m src.measure.latency --policy sim/rl/policy_stress.json --seconds 30 --out data/timing-stress
python -m src.measure.latency --policy sim/rl/policy_surface_final.json --seconds 30 --out data/timing-final
```

**실제 시리얼 전송 구간을 측정할 때만** 차량 고정, 구동륜 분리와 차단 수단을 확인하고 아래 명령을 실행한다. 프롬프트에서 `NEUTRAL`을 입력한다. 조향과 속도는 모두 90으로 고정한다. 계산된 정책 출력은 로그에만 기록한다.

```console
python -m src.measure.latency --seconds 30 --out data/timing-tx --neutral-serial --confirmed
```

| 필드 | 기준 |
|---|---|
| `decision_ms` | Jetson ROS 콜백 진입 → 영상 변환, 선택적 렌즈 보정, 위치 추정과 정책 계산 완료 |
| `slot_ms` | 콜백 진입 → 해당 결과를 처음 소비한 30 Hz 타이머 |
| `tx_start_ms` / `tx_end_ms` | 콜백 진입 → 같은 결과에 대응하는 실제 중립 시리얼 쓰기 호출 시작 / 반환 |
| `write_ms` | 시리얼 쓰기 함수 호출부터 반환까지 |
| `matched` / `superseded` | 명령 슬롯에 연결된 유효 결과 수 / 슬롯 전에 새 프레임으로 대체된 수 |

`latency.json`의 p50·p95·p99·최대와 `matched`, `valid_actions`, `unobserved`를 함께 본다. `latency.csv`에서 `motor_seq`로 `motor.csv`의 같은 행을 찾는다. 대체되거나 추적에 실패한 결과를 성공 전송 표본에 포함하지 않는다. 시뮬레이션 Jetson 대기값에는 우선 `tx_start_ms` 분포를 사용한다. 차량 회전 지연은 라이다 지연까지 포함하므로 측정한 값을 서보 시정수로 그대로 넣지 않는다.

이 측정은 실제 카메라 토픽으로 재학습 정책을 실행하는 전용 프로세스의 지연이다. ROS 콜백 전의 노출·캡처·전송, 별도 제어 프로세스의 추가 통신, Arduino 수신과 바퀴 동작은 포함하지 않는다. 단조 시계와 ROS 헤더 시각을 서로 빼지 않는다. 추정 속도와 `action_rad`는 실차 속도·조향의 측정값이 아니다.

## 5. 백업과 재검사

PC에서 새 폴더로 복사한다. 모터 로그와 센서 폴더를 함께 보관한다. 분석 명령의 경로를 복사한 위치에 맞춘다.

```powershell
scp -r USER@HOST:~/hy-navi-tools/data ./data/jetson-car01-run01
python -m unittest discover -s tests -p 'test_measure*.py' -v
```

시험 중 예기치 않게 종료되면 로그가 완전하지 않을 수 있다. 중립 복귀와 숫자 정합성을 확인하지 못한 주행은 분석에서 제외한다. 원본은 로컬 `data/`에 유지하고 차량 식별정보·인증정보와 주변 사람의 영상이 외부에 노출되지 않도록 한다.
