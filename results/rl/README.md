# RL 실험 자료

여기는 시뮬레이션으로 생성한 결과와 [Jetson 계측 패키지](hy-measure.zip)를 보관한다. 새 시험은 저장소 루트의 `data/rl/`에 기록한다. 다른 PC에서는 [설치 및 사전 검사](../../docs/09-sim2real.md)를 먼저 실행한다.

| 학습 단계 | 가중치 | 이력과 결과 |
|---|---|---|
| 융합 미션과 직선 가속 | [현재 공통 가중치](straight/mission.json) | [학습 이력](straight/history.json) · [구간 평가](straight/report.json) · [98](straight/guarded98.json) · [직선 110](straight/guarded110.json) · [추가 배치](straight/expanded.json) · [독립 평가](straight/holdout.json) · [속도 비교](straight/speeds.json) · [신호](straight/signal.json) · [회피](straight/avoidance.json) · [재현과 Jetson 준비](../../docs/16-fusion-mission.md) |
| RGB·라이다 미션 1·2랩과 1랩 차로 복귀 | [차로 복귀 정책](lane_choice/choice.json) | [학습 이력](lane_choice/history.json) · [구간 평가](lane_choice/holdout.json) · [진입 비교](lane_choice/approach.json) · [회피 시험](lane_choice/avoidance.json) · [기본 평가](lane_choice/guarded.json) · [추가 배치](lane_choice/expanded.json) · [미사용 배치](lane_choice/holdout_mission.json) · [재현과 Jetson 준비](../../docs/16-fusion-mission.md) |
| RGB·라이다 미션 초기 모델 | [기존 정책](fusion/mission.json) | [보호 조건 적용](fusion/guarded.json) · [학습 이력](fusion/history.json) · [후보 선택](fusion/refinement.json) · [독립 평가](fusion/report.json) · [실측 재생](fusion/field.json) |
| 실차 코드 98 기반 RGB 미션 1·2랩 | [최종 정책](mission_local/mission.json) | [동역학 검산](mission_local/plant_check.json) · [영상 검출](mission_local/vision_check.json) · [ARS 이력](mission_local/history.json) · [복귀 시점](mission_local/handover.json) · [독립 평가](mission_local/independent.json) · [재현 절차](../../docs/14-local-mission.md) |
| 저마찰 커브 감속·복귀 | [시뮬레이션 후보](corners/selected.json) | [학습](corners/history.json) · [선정](corners/selection.json) · [동일 환경 비교](corners/independent/comparison.json) · [실차 영상 재생](corners/field.json) · [재현 절차](../../docs/12-corner-training.md) |
| 실측 코너·카메라 단독 조향과 속도 | [2랩 검증으로 선정](racing/selected.json) | [학습 이력](racing/history.json) · [후보 비교](racing/selection.json) · [독립 평가](racing/comparison.json) · [재현 절차](../../docs/11-camera-racing.md) |
| 기본 ARS | [시드 42](../../sim/rl/policy.json) · [7](seed7/policy.json) · [123](seed123/policy.json) | [학습](train/history.json) · [영상 기반 평가](camera/summary.json) |
| 조명·마찰 등 무작위화 | [정책](../../sim/rl/policy_domain.json) | [학습](dr/train/history.json) · [비교](dr/paired.csv) |
| 지연·렌즈·트랙 오차 | [정책](../../sim/rl/policy_stress.json) | [학습](stress/train-v1/history.json) · [비교](stress/comparison.json) |
| 밝은 실내·먼지·차선 오염 | [검증 최고 46회차](../../sim/rl/policy_surface.json) · [마지막 50회차](surface/train/final.json) | [학습](surface/train/history.json) · [46회차 평가](surface/comparison.json) · [50회차 평가](surface/last/comparison.json) |
| 연속 2랩 | 46회차 | [요약](two/comparison.json) · [조건별 CSV](two/paired.csv) |
| 실차 영상 조건을 적용한 MuJoCo 1랩 | 기존 46회차 | [영상 250장 집계](field/profile.json) · [시드 180001 평가](field/summary.json) · [해석과 한계](../../docs/10-reality-gap.md) |
| OT 미션 2랩 | 46회차와 지도 기반 제어 | [안쪽 차량 먼저](two/mission-inner/summary.json) · [바깥 차량 먼저](two/mission-outer/summary.json) |

기존 지도 기반 정책 JSON의 `weights` 앞 4개 값은 차로 조향 계수다. 5번째 값이 있는 경우 30 Hz 기준 예측 틱 수다. [카메라 단독 정책](../../sim/rl/racing_policy.py)은 앞 4개 값으로 조향을 계산하고 5·6번째 값으로 직선 속도와 코너 감속량을 결정한다. 저마찰 후보의 7~9번째 계수는 각도 변화에 따른 감속, 조향이 풀리는 중의 감속 유지와 재가속 한계에 해당한다.

## 재생 영상

[미션 2랩](two/mission-inner/mission.mp4) · [연속 2랩](two/replay/lap.mp4) · [먼지 1랩](surface/replay/lap.mp4) · [지연 시험](stress/stress-replay/lap.mp4) · [환경 변화](dr/replay/lap.mp4) · [기본 1랩](replay/lap.mp4)

![미션 주행 시뮬레이션](two/mission-inner/mission.png)

`two/try2`와 `two/outer2`는 방해 차량 활성화 시점을 수정하기 전의 개발 기록이다. 최종 성적에는 `two/mission-inner`와 `two/mission-outer`를 사용했다. 장애물 없는 연속 2랩 성공률과 미션 시연의 조건은 [결과 문서](../../docs/08-two-lap.md)에 따로 적었다.
