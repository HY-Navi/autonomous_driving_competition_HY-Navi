# 오르다 차량 URDF

[차량 모델](orda_car.urdf)은 실측 도면과 STEP 조립품을 기준으로 만들었다. 외형은 저장소에 포함된 [STL 파일](meshes/)을 사용한다. 폴더를 옮길 때 URDF와 `meshes/`를 함께 복사한다.

![차량 URDF를 MuJoCo에서 렌더링한 모습](preview.png)

**차량 외곽은 길이 46 cm, 폭 19 cm, 높이 27 cm다.** 바퀴를 정면으로 두고 카메라와 라이다까지 포함한 도면과 STEP 원본 크기다.

## 좌표와 구동

`base_link`의 원점은 두 차축 중심의 중간점이다. X축은 앞, Y축은 왼쪽, Z축은 위를 향한다. URDF는 길이를 m, 질량을 kg, 각도를 rad로 표시한다. 아래 표는 지면에 접한 차량의 설계 치수다.

| 항목 | 모델에 반영한 값 |
|---|---|
| 차체 | 길이 440 mm, 폭 190 mm, 최저 지상고 20 mm |
| 전후 돌출부 | 앞축에서 앞면까지 100 mm, 뒤축에서 꼬리까지 70 mm. 카메라 포함 전장 460 mm |
| 축간거리 | 270 mm |
| 타이어 | 지름 80 mm, 두께 20 mm, 앞 2개와 뒤 4개 |
| 윤거 | 앞 170 mm, 뒤 복륜 각 쌍의 중심 간격 145 mm. 복륜 타이어 사이 간격 5 mm |
| APC920W | 렌즈 높이 230 mm, 앞축에서 전방 117.245 mm, STEP 렌즈 축 기준 아래로 약 10.58° |
| RPLIDAR A1 | 스캔 높이 260 mm, 앞축에서 전방 10 mm, 상단 높이 270 mm |

- `front_left_steering_joint`, `front_right_steering_joint`는 각각 Z축을 중심으로 회전한다. 양수는 좌회전이다. 두 앞바퀴의 조향각은 독립적으로 입력할 수 있다.
- `front_left_wheel_joint`, `front_right_wheel_joint`, `rear_left_wheel_joint`, `rear_right_wheel_joint`는 Y축을 중심으로 회전한다. 양의 속도가 전진이다. 뒤쪽은 한 축의 같은 쪽 타이어 2개가 함께 회전한다.
- `camera_link`의 +X와 `camera_optical_frame`의 +Z가 렌즈 방향이다. 광학 프레임의 +X는 영상 오른쪽, +Y는 아래쪽이다.
- `laser`의 +X는 차량의 뒤쪽이다. 실차의 `/scan`과 동일하게 0°가 뒤, 180°가 앞이다. [장면 코드](../scene.py)는 광선을 라이다 중심에서 시작하고 차량 자체 형상을 제외한다.

## MuJoCo에서 확인하기

[시뮬레이션 환경](../README.md)을 준비하고 저장소 최상위에서 실행한다.

```text
conda activate mujoco
python -m unittest discover -s tests -p 'test_vehicle*.py' -v
python -m sim.scene
```

[차량 시험](../../tests/test_vehicle_urdf.py)은 CAD 메시의 치수, 축 위치, 센서의 방향, 총질량, 타이어 6개의 지면 접촉, 정지 중 이동량, 직진과 좌우 회전을 검사한다. [외곽 시험](../../tests/test_vehicle_bounds.py)은 MuJoCo에서 모든 메시 꼭짓점과 충돌체 경계를 각각 측정해 원본 치수와 비교한다.

[차량 변환기](mjcf.py)의 `add_vehicle(root, x, y, yaw)`가 URDF 링크와 관절을 읽어 MuJoCo의 MJCF 장면에 추가한다. 초기 `base_link` 높이는 타이어 반지름 40 mm에 지면 여유 2 mm를 더한 42 mm다. `data.body('base_link').xpos`로 두 차축 사이의 위치를 읽는다.

| MuJoCo 이름 | 의미 |
|---|---|
| `base` | 차체의 위치와 회전을 표현하는 자유 관절 |
| `steering_left`, `steering_right` | 각 앞바퀴의 목표 조향각(rad). 양수는 좌회전 |
| `drive_left`, `drive_right` | 후륜 한 쌍씩의 목표 회전 속도(rad/s). 양수는 전진 |
| `front` | 광학 프레임에 고정한 카메라. 수직 화각을 60°로 가정 |
| `laser` | 라이다 광선의 기준이 되는 바디. 수평 광선은 바닥 차선에 닿지 않음 |

차량 외형은 그룹 1, 투명한 충돌 형상은 그룹 2에 둔다. 앞바퀴는 노면과의 접촉으로 구르고 뒤 복륜이 구동력을 낸다. 조향 제어기의 위치 이득 3.5와 속도 이득 0.05, 후륜 제어기의 속도 이득 0.0225는 시뮬레이션에 사용한 추정치다.

## 실차 보정이 필요한 값

도면에는 질량과 동역학 측정값이 없다. 초기 총질량은 2.50 kg으로 잡았다. 차체 2 kg, 타이어 6개 각 50 g, 조향부 2개 각 10 g, 카메라 80 g, 라이다 100 g이다. 차체 관성은 440 × 190 × 140 mm 균일 상자, 타이어는 균일 원통을 기준으로 계산했다. 충돌 형상은 차체와 전장품을 상자로, 타이어와 라이다를 원통으로 단순화했다. 서스펜션은 모델링하지 않았다.

조향 한계 ±0.45 rad, 관절 토크·속도 제한, 감쇠와 질량중심은 시뮬레이션 시작값이다. 실차 서보 명령 45~135를 바퀴가 꺾이는 각도로 직접 환산할 수 없다. 실차 전이 전에 좌우 최대 조향각과 명령별 선속도, 마찰, 카메라 내부 파라미터와 실제 장착각을 측정해 보정한다.

## STEP 변경 시 외형 다시 만들기

일반 실행에는 CAD 라이브러리가 필요 없다. 외형을 다시 추출할 때만 별도로 받은 원본을 저장소 최상위의 `하드웨어/orda_car.step`에 두고 Conda 환경에 OCP를 설치한다.

```text
conda install -n mujoco -c conda-forge ocp=8
conda activate mujoco
python -m sim.vehicle.export_meshes
```

[변환 코드](export_meshes.py)는 STEP 부품 이름을 읽어 링크별 좌표로 변환한다. 같은 모양의 타이어 6개는 왼쪽 앞 타이어 메시 하나를 공유한다. STEP의 축 위치나 크기가 바뀌면 변환 코드의 기준점과 URDF의 관절, 충돌 형상, 관성도 함께 수정하고 시험을 다시 실행한다.
