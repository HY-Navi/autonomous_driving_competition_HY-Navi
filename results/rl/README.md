# RL 실험 자료

여기는 시뮬레이션으로 생성한 결과와 [Jetson 계측 패키지](hy-measure.zip)를 보관한다. 새 시험은 저장소 루트의 `data/rl/`에 기록한다. 다른 PC에서는 [설치 및 사전 검사](../../docs/09-sim2real.md)를 먼저 실행한다.

| 학습 단계 | 가중치 | 이력과 결과 |
|---|---|---|
| 기본 ARS | [시드 42](../../sim/rl/policy.json) · [7](seed7/policy.json) · [123](seed123/policy.json) | [학습](train/history.json) · [영상 기반 평가](camera/summary.json) |
| 조명·마찰 등 무작위화 | [정책](../../sim/rl/policy_domain.json) | [학습](dr/train/history.json) · [비교](dr/paired.csv) |
| 지연·렌즈·트랙 오차 | [정책](../../sim/rl/policy_stress.json) | [학습](stress/train-v1/history.json) · [비교](stress/comparison.json) |
| 밝은 실내·먼지·차선 오염 | [검증 최고 46회차](../../sim/rl/policy_surface.json) · [마지막 50회차](surface/train/final.json) | [학습](surface/train/history.json) · [46회차 평가](surface/comparison.json) · [50회차 평가](surface/last/comparison.json) |
| 연속 2랩 | 46회차 | [요약](two/comparison.json) · [조건별 CSV](two/paired.csv) |
| 실차 영상 조건을 적용한 MuJoCo 1랩 | 기존 46회차 | [영상 250장 집계](field/profile.json) · [시드 180001 평가](field/summary.json) · [해석과 한계](../../docs/10-reality-gap.md) |
| OT 미션 2랩 | 46회차와 지도 기반 제어 | [안쪽 차량 먼저](two/mission-inner/summary.json) · [바깥 차량 먼저](two/mission-outer/summary.json) |

정책 JSON의 `weights` 앞 4개 값은 차로 조향 계수다. 5번째 값이 있는 경우 30 Hz 기준 예측 틱 수다. 모델 실행에는 차선 인식, 위치 추정, 조향 명령 이력을 포함한 [정책 코드](../../sim/rl/)가 필요하다.

## 재생 영상

[미션 2랩](two/mission-inner/mission.mp4) · [연속 2랩](two/replay/lap.mp4) · [먼지 1랩](surface/replay/lap.mp4) · [지연 시험](stress/stress-replay/lap.mp4) · [환경 변화](dr/replay/lap.mp4) · [기본 1랩](replay/lap.mp4)

![미션 주행 시뮬레이션](two/mission-inner/mission.png)

`two/try2`와 `two/outer2`는 방해 차량 활성화 시점을 수정하기 전의 개발 기록이다. 최종 성적에는 `two/mission-inner`와 `two/mission-outer`를 사용했다. 장애물 없는 연속 2랩 성공률과 미션 시연의 조건은 [결과 문서](../../docs/08-two-lap.md)에 따로 적었다.
