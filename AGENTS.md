# HY-Navi 실행 환경

- 개발, 실행, 테스트는 [environment.yml](environment.yml)의 Conda 환경 `mujoco`에서 진행한다.
- 저장소 최상위에서 `conda activate mujoco` 후 `python -m 모듈명`으로 실행한다. 자동화에는 `conda run -n mujoco python -m 모듈명`을 사용한다.
- 별도의 Python 가상 환경이나 셸 스크립트를 통한 실행 경로를 추가하지 않는다. 문서와 예제에도 같은 기준을 적용한다.
- 차량과 트랙은 URDF를 기준으로 관리하고 시뮬레이션과 학습에는 MuJoCo를 사용한다.
