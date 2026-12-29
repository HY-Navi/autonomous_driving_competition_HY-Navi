# 차량 전방 카메라의 렌즈 정보 확인

차량의 기존 영상만 사용한다. 인쇄물이나 별도 촬영 장비가 필요 없다. 해상도·초점·줌·화면 잘라내기는 주행 설정을 유지한다. 아래 명령은 프로젝트 루트에서 `conda activate mujoco` 후 실행한다.

## 1. 발행 중인 카메라 정보 확인

Jetson에서 카메라가 켜진 상태로 수집한다. `--info-topic`은 기본값이 `/camera/camera_info`다. 실제 카메라 드라이버가 다른 이름으로 정보를 발행하면 해당 이름으로 바꾼다. `--every 6`은 여섯 장마다 한 장을 저장한다.

```console
python -m src.measure.capture --seconds 30 --every 6 --out data/drive01
python -m src.measure.intrinsics info data/drive01
```

- 원본 영상과 함께 같은 설정의 `camera_info.json`이 기록된 경우에만 변환된다. `plumb_bob` 5계수와 `rational_polynomial` 8계수, 영상 크기, 내부 행렬과 숫자 유효성 등을 확인한다. 해상도가 맞지 않거나 카메라 정보가 없으면 아래 2번을 쓴다.
- 출력은 `lens/calibration.json`과 `lens/camera_info_preview.png`다. 기존 보정 파일은 덮어쓰지 않는다. 별도 폴더를 지정하려면 `--out data/info-02`를 붙인다.
- 카메라 드라이버가 제공한 값이다. 다른 카메라의 정보가 섞이지 않았는지 장치와 토픽을 확인한다. 모든 계수가 0이거나 출처가 불명확하면 검증된 실측값으로 쓰지 않는다. 차선이나 문틀이 화면 끝에서도 일자로 보이는지 원본과 비교한다. 이미 보정된 영상에는 이중 보정을 피한다.
- 확인을 마친 경우에만 처리 지연 측정 명령에 `--calibration data/drive01/lens/calibration.json`을 추가한다.

## 2. 정보가 없으면 기존 직선을 사용해 휘어짐 추정

차량 전방 카메라로 찍은 원본 프레임 폴더를 PC로 옮긴다. 여러 시점의 직선 차선 가장자리, 문틀, 벽 모서리 등 실제로 곧은 선이 화면 좌우와 위아래에 다양하게 나타나야 한다. 곡선 구간이나 휘어진 물체, 그림자 경계, 화면 중앙을 정확히 가로지르는 선은 제외한다.

```console
python -m src.measure.intrinsics lines data/drive01
```

1. A/D로 이전·다음 프레임을 고른다. 원본 중 고르게 뽑은 최대 60장을 보여 준다.
2. 같은 선의 한쪽 끝부터 다른 쪽 끝까지 순서대로 고르게 6점 이상 클릭하고 Space로 등록한다. 한 선의 양쪽 테두리를 섞지 않는다. U는 방금 찍은 점을 취소한다. 찍은 점이 없으면 마지막 등록 선이 삭제된다.
3. 서로 다른 프레임 3장 이상에서 총 5개 이상의 선을 표시한다. 마지막 프레임은 검증용으로 남기므로 앞 프레임들에 최소 4개를 표시한다. 가능하면 좌우·상하를 골고루 포함해 10개 이상 등록한다. S는 계산, Esc는 취소다.
4. `lens/line_preview.png`와 `lens/line_fit.json`에서 마지막 프레임의 수직 잔차 `validation_before_px`, `validation_after_px`와 `warnings`를 확인한다. 개선이 작거나 수치가 악화되면 결과 사용을 보류하고 다른 직선을 고른다. 재실행하면 같은 출력 경로의 직선 분석 결과가 갱신된다.

결과의 `normalized_coefficient`는 화면 중앙을 주점으로 가정하고 모서리 반경을 1로 둔 1차 방사 왜곡 추정값이다. 실제 초점거리나 주점을 결정하지 못하며 접선 왜곡과 고차항도 분리하지 못한다. 전체 보정 파일로 사용하거나 OpenCV `k1`에 직접 복사할 수 없다. 픽셀 초점거리 `fx`, `fy`를 별도로 알고 있다면 `--fx`, `--fy`에 넣어 가정에 따른 `k1_if_assumed_focal_correct`를 추정한다. `--fx`만 주면 `fy=fx`로 가정한다. 기존 표시점은 `--marks data/drive01/lens/lines.json`으로 다시 불러올 수 있다.
