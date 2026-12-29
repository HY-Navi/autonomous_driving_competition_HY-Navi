# MuJoCo에서 차량과 트랙 불러오기

[장면 코드](scene.py)가 아래 URDF를 조합해 MuJoCo 장면(MJCF)을 만든다. 차량과 트랙의 기준 치수는 각 URDF에 두고, 제어기와 카메라는 변환할 때 추가한다.

| 모델 | 내용 |
|---|---|
| [차량](vehicle/README.md) | 실측 도면과 STEP 기반 차체, 앞바퀴 조향, 뒤 복륜, 카메라와 라이다 좌표계 |
| [트랙](track/README.md) | OT 38쪽 바닥 도면에 지정된 선 두께와 차로 폭 반영. 콘 없음 |
| [선택 시설물](fixtures/README.md) | OT 49·53·58쪽을 참고해 배치를 추정한 신호등과 40·80 표지판 |

## 로컬 실행

처음에는 저장소 최상위에서 `conda env create -f environment.yml`을 한 번 실행한다. [환경 파일](../environment.yml)에는 Python 3.12와 MuJoCo 3.17, 영상 처리 및 진단 패키지가 들어 있다.

```text
conda activate mujoco
python -m sim.scene
python -m sim.scene --gui
python -m sim.scene --signal red --output data/sim-red
python -m sim.scene --signal green --output data/sim-green
python -m sim.sensor_demo
python -m unittest discover -s tests -v
```

`sim.scene`은 지면에서 2 mm 위에 차량을 놓고 240 Hz로 120번 물리를 계산해 바퀴 접지를 확인한다. 기본 출력 폴더는 `data/sim/`이다. 같은 경로로 재실행하면 다음 파일을 갱신한다.

| 파일 | 용도 |
|---|---|
| `scene.xml` | MuJoCo에서 다시 읽을 수 있는 MJCF. 메시와 텍스처는 XML에서 저장소까지의 상대 경로로 참조 |
| `overhead.png` | 위에서 본 트랙과 차량. 1 m가 200픽셀 |
| `camera.png` | 차량에 고정한 전방 카메라 영상 |
| `scan.npy` | 1° 간격으로 측정한 360개 라이다 거리(m) |

`--gui`는 저장 후 MuJoCo 뷰어를 연다. 디스플레이가 없는 Linux에서 `--gui`를 생략하면 EGL로 영상을 만든다. 직접 학습 코드를 작성할 때도 아래 예시 순서로 `sim`을 먼저 불러와야 이 설정이 적용된다.

`--signal`을 생략하면 시설물이 없어 수평 라이다가 모든 방향에서 미검출을 반환한다. `--signal off`는 시설물을 배치하고 신호등을 끈다.

## WASD 주행 연습

저장소 최상위에서 실행한다. [연습 창](wasd.py)은 이 PC 안에서만 차량을 움직인다. Jetson 연결, ROS 및 시리얼 장치가 필요 없다.

```text
conda activate mujoco
python -m sim.wasd
```

| 키 | 동작 |
|---|---|
| W | 누르는 동안 전진. 놓으면 속도 중립 |
| A / D | 왼쪽 / 오른쪽 조향. W와 함께 누르면 주행 중 회전 |
| S / Space | 중립으로 정지. 계속 누르고 있던 주행 키는 뗐다가 다시 누른다 |
| Tab | 차량 뒤 → 전방 카메라 → 트랙 전체 |
| R / Esc | 출발 위치로 초기화 / 종료 |

처음에는 W로 직진한 뒤 S로 정지해 본다. R로 초기화한 다음 W로 체커보드를 지나고 첫 곡선에서 W와 A를 함께 누른다. 오른쪽 지도에서 주황색 화살표가 차량의 방향, 녹색 선이 최근 경로다. 창을 벗어나면 입력을 해제하고 매트 끝에서는 정지한다.

초당 30회 키 상태를 읽고 매번 MuJoCo 물리를 8회 계산한다. 속도 명령 90은 정지, 98은 모의 후륜 목표 8 rad/s다. 속도계는 시뮬레이터에서 계산한 m/s를 표시한다. 조향 명령 83과 97은 앞바퀴 목표 각도 ±0.273 rad에 대응한다. 첫 커브 시험은 차축 사이의 중심이 x = −2.50 m에 도달할 때 왼쪽 조향을 시작한다. 조향각과 속도는 실차 보정 전 연습용 값이다.

## 모의 센서 진단

`sim.sensor_demo`는 ROS 없이 [센서 진단기](../docs/sensors.md)의 기록과 보고서 생성을 시험한다. 정지된 차량의 MuJoCo 영상과 라이다에 시험용 3 m 배경 거리, 영상 잡음과 아래 이상을 합성한다. 측정된 지연은 모의 값이다.

| 구간과 시각 | 넣은 이상 | 확인할 결과 |
|---|---|---|
| 1 · 1.0초 | 영상 왼쪽 아래에서 두 번째 열에 밝은 점 | `pixel_spikes`, B3 |
| 1 · 1.6초 | 차량 정면에서 오른쪽 18° 반사점의 거리 급변 | `range_spike`, −18° |
| 2 · 2.2초부터 | 두 센서 0.7초 중단 후 카메라 지연 180 ms | 두 센서의 `stale`, 카메라 `old`와 `age_ms=180` |

출력된 `data/demo-…/`에 CSV, 진단 사진과 시간별 그래프를 담은 `report.html`이 있다. `python -m src.debug.sensors report data/기록폴더명`으로 다시 생성할 수 있다.

## 학습 코드에서 제어와 관측

밝은 실내 조명, 바닥 먼지, 차선 색 변화를 넣으려면 [추가 학습과 비교 절차](../docs/07-surface-lap.md)의 `--surface` 옵션을 사용한다. 기본 URDF와 기존 시험 환경은 그대로 유지된다.

`scene.load()`는 MuJoCo의 `MjModel`과 접지까지 계산된 `MjData`를 반환한다. 초기 위치는 위쪽 직선 중앙에서 체커보드를 향하는 `x=0.6, y=2.06, yaw=π`다. 길이는 m, 시간은 초, 각도는 rad 단위다. 30 Hz 제어를 시험하려면 입력마다 물리를 8번 계산한다.

```python
from sim import scene
import mujoco as mj

model, data = scene.load(signal="red")
scene.set_signal(model, "green")
for side in ("left", "right"):
    data.actuator("steering_" + side).ctrl[0] = 0.0
    data.actuator("drive_" + side).ctrl[0] = 8.0

mj.mj_step(model, data, nstep=8)
mj.mj_forward(model, data)
rgb = scene.camera_rgb(model, data)
scan = scene.lidar_ranges(model, data)
```

- 앞바퀴 조향각은 양수가 좌회전이고 뒤 복륜의 회전 속도(rad/s)는 양수가 전진이다. [차량 문서](vehicle/README.md)에 조향 한계와 질량 등 추정값을 정리했다.
- 전방 카메라는 RGB 640 × 480, 수직 화각 60°의 핀홀 모델이다. 연속 관측 시 `with mj.Renderer(model, height=480, width=640) as renderer:` 안에서 렌더러를 재사용한다. 매 스텝 `renderer.update_scene(data, camera="front")` 다음에 `renderer.render()`를 호출한다.
- 라이다 기준인 `laser`의 0번 광선은 후방, 180번은 전방이다. 차체를 제외하고 라이다 중심부터 최대 12 m까지 검사한다. 미검출은 양의 무한대다.
- 카메라 화각과 왜곡, 센서 지연·노이즈, 마찰·질량과 모터 응답은 실차 보정 대상이다. 장애물 없는 1랩용 [학습 정책과 보상 함수](../docs/03-rl-lap.md)는 `sim/rl/`에 있다.
