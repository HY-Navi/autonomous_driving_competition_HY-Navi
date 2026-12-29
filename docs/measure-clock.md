# 휴대폰 영상에 Jetson 시각 담기

> 예전 외부 촬영 방식이다. 이번 대회에서는 [차량 내장 센서 계측 절차](06-field-measurement.md)를 사용한다.

[조향 응답 측정](measure-physical.md)에서 명령이 기록된 `motor.csv`의 `before_ns`와 바퀴가 움직이는 영상 프레임을 맞출 때 사용한다. 화면의 큰 숫자는 해당 Jetson의 단조 시계 `time.monotonic_ns() // 1_000_000`이며 단위는 ms다. 측정 도중 차량을 바꾸거나 Jetson을 재부팅하면 기준이 달라진다.

## 시계 표시

[시계 모듈](../src/measure/clock.py)을 Jetson의 `~/hy-navi-tools/src/measure/`에 둔다. 사용하는 터미널마다 저장소 루트에서 `conda activate mujoco`를 실행한다.

**Jetson에 직접 연결된 모니터**에서 실행할 때는 아래 명령을 쓴다. PC에서 단독으로 실행하면 PC의 시각이 표시되어 Jetson 로그와 맞지 않는다. VNC로 전송된 화면은 추가 지연이 있어 시간 기준으로 쓰지 않는다.

```console
python -m src.measure.clock show
```

**노트북 화면**을 사용할 때는 PC의 저장소 루트에서 실행한다. `USER@HOST`를 실제 계정과 주소로 바꾼다. 호스트 키 검증과 비대화형 SSH 인증이 미리 준비되어 있어야 한다.

```console
python -m src.measure.clock show --ssh USER@HOST
```

원격 비대화형 셸에서 Conda를 찾지 못하면 Jetson 터미널의 `echo "$CONDA_EXE"` 결과를 확인하고, 실제 경로로 대체해 실행한다.

```console
python -m src.measure.clock show --ssh USER@HOST --conda /home/USER/miniconda3/bin/conda
```

한 SSH 연결에서 5초마다 9번 질의하고 왕복 시간이 가장 짧은 표본을 사용한다. 10초 이상 갱신되지 않으면 숫자를 숨긴다. `NO SYNC` 프레임은 버린다. 창은 Q 또는 Esc로 닫는다.

## 동기화와 오차

1. 휴대폰의 한 화면에 **바퀴와 시계 숫자**가 함께 들어오게 한다. 명령 전부터 복귀 후까지 촬영하고, 실제 촬영 프레임률을 기록한다. 슬로모션으로 변환된 재생 FPS를 쓰면 시간축이 틀어진다.
2. 명령 직전 숫자가 명확한 프레임 번호와 밀리초를 각각 `--sync-frame`, `--clock-ms`에 넣는다. 가령 프레임 100에 1234567이 보이면 `--sync-frame 100 --clock-ms 1234567`이다. 동기화 전후의 여러 프레임에서 숫자 증가량과 영상 경과 시간이 일치하는지 점검한다.
3. `--sync-error-ms`에는 추정한 **전체 오차**를 넣는다. SSH 화면의 `half RTT`는 동기화 표본을 얻은 순간의 통신 오차 상한일 뿐이다. 화면 갱신 간격, 그래픽 처리와 모니터 출력 지연, 휴대폰 한 프레임 시간(1000÷촬영 FPS ms), 숫자 절삭 최대 1 ms, 시계 드리프트까지 고려한다. 직접 연결해도 출력 지연은 남는다. 전체 오차를 추정할 수 없으면 `--sync-error-ms`를 생략하고 각도만 분석한다. 명령과 반응의 차이가 오차 범위 이내면 지연 차이를 분해할 수 없다.
