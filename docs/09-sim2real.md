# 다른 PC에서 시작하는 Sim2Real

이 브랜치에는 학습된 정책, MuJoCo 차량과 트랙, 학습 이력, 실험별 주행 기록, Jetson용 계측 도구가 들어 있다. [결과 목록](../results/rl/README.md)에서 바로 영상을 볼 수 있다. 원본 대회 PDF나 별도 촬영 장비, 인쇄한 보정판은 필요 없다.

## 1. 새 PC에서 확인

Git과 Conda를 준비하고 PowerShell 또는 터미널에서 실행한다. 저장소 접근 권한이 있는 GitHub 계정을 사용한다.

```console
git clone --branch RL --single-branch https://github.com/HY-Navi/autonomous_driving_competition_HY-Navi.git
cd autonomous_driving_competition_HY-Navi
conda env create -f environment.yml
conda activate mujoco
python -m sim.rl.preflight
```

이미 이 저장소를 복제했다면 작업 내용을 보관한 상태에서 `git fetch origin`, `git switch RL`, `git pull --ff-only origin RL`을 실행한다. **PC 전용** 기존 환경은 `conda env update -n mujoco -f environment.yml`로 갱신할 수 있다. PC는 Python 3.12를 사용한다. 그래픽 화면이 없는 Linux에서는 EGL을 지원하는 드라이버가 필요하다. 테스트보다 먼저 `export MUJOCO_GL=egl`을 설정한다.

[사전 검사](../sim/rl/preflight.py)는 46회차와 50회차 가중치를 학습 이력과 대조하고 ZIP에 담은 정책 3개를 검사한 뒤 320×240 전방 영상, 시드 180001로 2랩을 한 번 달린다. `1/1 complete`와 계측 시간이 보이면 성공이다. 확인 결과는 `data/rl/preflight/summary.json`에 남는다. 이 과정은 ROS나 차량에 접근하지 않는다.

영상 생성과 추가 시험은 선택 사항이다. 실행 위치는 저장소 루트다.

```console
python -m sim.rl.stress_run --surface --policy sim/rl/policy_surface.json --laps 2 --seed 180001 --count 1 --workers 1 --width 640 --video --out data/rl/my-replay
python -m sim.rl.mission --seed 180001 --width 640 --video --out data/rl/my-mission
python -m unittest discover -s tests -p "test_rl*.py" -v
python -m unittest discover -s tests -p "test_measure*.py" -v
```

[2랩 비교](08-two-lap.md)의 46/50은 장애물 없는 연속 주행이다. 미션 시연은 시뮬레이터 위치·방향, 고정 지도, 신호등 위치를 조정한 가상 코스와 Pure Pursuit 경로를 사용한다. 차량에서 미션을 자동으로 수행하는 제어기는 포함하지 않는다.

## 2. Jetson에 계측 도구 복사

**기존 정지 계측만** 필요할 때 사용하는 ZIP 배포 절차다. 최신 정책 점검, 영상 조향과 카메라 수집은 1절의 사전 검사 후 **4절**로 이동한다.

복제한 PC에서 아래 명령의 `USER`와 `HOST`를 현장 접속 정보로 바꾼다. [배포 ZIP](../results/rl/hy-measure.zip)만 복사하면 된다. 코드를 수정했다면 `python -m src.measure.bundle`로 다시 생성해 `data/hy-measure.zip`을 복사한다.

```console
scp results/rl/hy-measure.zip USER@HOST:~/
```

Jetson에는 ROS 2 Humble용 Python 3.10과 대회 장치 패키지가 필요하다. [Jetson 준비 절차](../src/checks/README.md)를 따른다. 새 장치에 해당 환경이 없을 때만 다음 명령으로 만든다.

```console
conda create -n mujoco -c conda-forge python=3.10 "numpy<2" opencv pyserial pyyaml
```

Jetson에서 빈 작업 폴더에 풀고 대상 장치를 확인한다. 기존 폴더를 보존하려면 새 이름을 쓴다.

```console
conda activate mujoco
mkdir -p ~/hy-navi-rl
cd ~/hy-navi-rl
unzip ~/hy-measure.zip
python -m src.checks.check_vehicle devices
```

## 3. 모터 송신 없이 실제 영상으로 확인

차량을 정지시키고 직선에서 좌우 차선이 보이게 둔다. 전방 카메라와 라이다가 발행 중인지 확인한다. 필요할 때만 별도 Jetson VNC 터미널에서 같은 환경과 폴더를 사용해 `python -m src.checks.check_vehicle view`를 실행한다. 기본 도메인은 83, 카메라는 `/camera/image_raw`, 라이다는 `/scan`이다.

```console
python -m src.measure.latency --seconds 30 --out data/shadow46
python -m src.measure.latency --policy sim/rl/policy_surface_final.json --seconds 30 --out data/shadow50
python -m src.measure.capture --scan --seconds 30 --out data/drive01
```

- 위 명령은 실제 주행 명령을 보내지 않는다. `latency.csv`의 `action_rad`는 모델의 조향 제안이며 서보 코드와 단위가 다르다. `latency.json`의 `matched`, `valid_actions`, `unobserved`, `decision_ms`와 `slot_ms`를 함께 확인한다. 영상이 잘 보여도 위치 추정기가 내부적으로 전진을 가정하므로 정지 시험은 처리 지연과 입출력 확인용이다.
- `source.json`에 선택한 정책과 실제 가중치가 저장된다. 각 실행에는 새 출력 폴더가 필요하다. `sim/rl/policy_surface_final.json`은 ZIP 안의 파일명이다. PC의 원본은 [50회차 JSON](../results/rl/surface/train/final.json)이다.
- 이후 [현장 계측 순서](06-field-measurement.md)를 따라 렌즈, 속도, 등가 조향각과 응답 지연을 확인한다. 실측 전에는 학습 모델의 속도와 조향을 차량에 직접 전송하지 않는다. 차량과 사람의 영상이나 개인 설정은 로컬 `data/`와 `config/local.yaml`에 보관한다.

## 4. Jetson에서 정지 점검과 녹화 주행

공용 Jetson의 ROS 2 Humble과 Miniforge Python 3.10 환경을 사용한다. [유선으로 지문 확인](../config/jetson-vnc/README.md)을 마친 Linux PC에서 시작한다. 두 기기에 Git, SSH와 rsync가 필요하다. 아래의 공유 연결은 카메라 파일을 받을 때에도 사용한다.

```console
conda activate mujoco
read -rp 'Jetson IPv4 > ' JETSON_IP
SOCK="$HOME/.ssh/hy-navi-rl-%C"
ssh -o HostKeyAlias=192.168.100.1 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o ControlMaster=auto -o ControlPersist=15m -S "$SOCK" "huins@$JETSON_IP"
```

Jetson에 아래 이름으로 최초 한 번만 복제한다. 이미 폴더가 있으면 변경 사항과 기존 기록을 보존한다. 깨끗한 RL 체크아웃에서만 `git pull --ff-only origin RL`로 갱신한다.

```console
cd ~
git clone -b RL --single-branch https://github.com/HY-Navi/autonomous_driving_competition_HY-Navi.git autonomous_driving_competition_HY-Navi-RL
cd ~/autonomous_driving_competition_HY-Navi-RL
conda activate mujoco
python -m src.measure.shadow --start-sensors --seconds 10
```

`issues`가 비어 있는지 확인한 후 아래 명령을 단독으로 실행한다.

```console
python -m src.vehicle.reactive --onboard
```

**모터 미송신 검사 통과**가 표시된 뒤 `exit`로 PC로 돌아간다.

1. 다른 구동 코드와 센서 뷰어를 종료한다. 출발 직선에 정렬한다. `shadow`는 학습된 정책의 출력, 양쪽 차선과 라이다 수신을 검사한다. `issues`가 비어 있는지 확인한다. 별도 모델은 Jetson에 복사한 뒤 `--policy 경로/policy.json`을 사용한다.
2. `reactive`는 기본적으로 모터를 열지 않고 약 8초간 점검한다. 실제 조향은 [현재 영상의 차선 곡률](../sim/rl/reactive.py)을 사용한다. 위치 추정이나 학습 가중치는 모터 명령에 사용하지 않는다. 두 점검 중 하나라도 실패하면 원인을 해결한 뒤 재검사한다.
3. PC에서 [첫 실차 점검표](01-first-drive.md)에 따라 현장 감시자, 주변 통제, 전진값 98 허용, 통신과 독립적인 구동 차단을 확인한다. **아래 명령은 센서와 직선 정렬 20프레임 확인 후 자동 전진한다.** 무선 장애 시 정지 요청이 늦거나 전달되지 않을 수 있다. 현장에서 즉시 구동을 차단할 수 있어야 한다.

```console
python -m src.control.reactive --host "$JETSON_IP" --onboard --record --live --confirmed
```

Jetson에서 센서, 조향, 30 Hz 모터 송신과 카메라 녹화를 처리한다. PC는 주기적인 주행 신호를 보내지 않는다. 정지 창의 STOP, Space, Esc로 종료하고 현장에서 정지를 확인한다. 차선 손실, 센서 지연, 전방 여유 부족, 정지 채널 종료 시 중립을 요청한다. 자동 재출발하지 않는다.

## 5. 카메라 수신과 학습 조건 보정

정지와 저장 완료 후 같은 PC 터미널에서 진행한다. 공유 연결이 만료됐다면 4절의 SSH 연결 후 `exit`로 PC로 돌아온다. 전송이 끊긴 경우 같은 회차로 다시 실행한다. 이 명령은 모터 로그와 라이다 원본을 가져오지 않는다.

```console
read -rp 'drive-로 시작하는 회차 이름 > ' RUN
python -m scripts.fetch_camera --host "$JETSON_IP" "$RUN"
ssh -S "$SOCK" -O exit "huins@$JETSON_IP"
```

파일 개수 검증까지 성공한 뒤에만 진행한다. 실험별로 다른 출력 폴더를 사용한다.

```console
D="data/rl/field/$RUN"
python -m src.measure.field "data/rl/jetson/measure/$RUN" --out "$D"
python -m sim.rl.train_stress --surface --field-profile "$D/profile.json" --epochs 50 --workers 4 --seed 725 --out "$D/train"
python -m sim.rl.stress_run --surface --field-profile "$D/profile.json" --policy sim/rl/policy_surface.json --laps 2 --seed 180000 --count 10 --workers 2 --out "$D/before"
python -m sim.rl.stress_run --surface --field-profile "$D/profile.json" --policy "$D/train/policy.json" --laps 2 --seed 180000 --count 10 --workers 2 --out "$D/after"
```

두 `summary.json`의 완주 수와 최소 차선 여유를 비교하고, 공통 완주 시드에서 랩타임을 비교한다. [영상 기반 보정의 범위](10-reality-gap.md)는 유효 하향각과 노면·도색의 RGB다. 시뮬레이션에서 재검증한 정책만 4절의 모터 미송신 점검으로 가져간다.
