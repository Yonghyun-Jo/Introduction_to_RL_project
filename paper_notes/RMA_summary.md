# RMA: Rapid Motor Adaptation for Legged Robots

## 기본 정보
- 저자: Ashish Kumar, Zipeng Fu, Deepak Pathak, Jitendra Malik
- 소속: UC Berkeley, Carnegie Mellon University
- 학회: RSS 2021
- arXiv: 2107.04034

## 핵심 기여
- 실시간 온라인 적응을 위한 2-phase 학습 프레임워크 제안
- Phase 1: base policy π + environment factor encoder μ를 privileged info로 공동 학습
- Phase 2: adaptation module φ를 학습하여 proprioceptive history만으로 extrinsics latent 추정
- 배포 시 adaptation module이 10Hz, base policy가 100Hz로 비동기 실행

## 방법론 요약

### Architecture
- **Base policy π**: 3-layer MLP (hidden 128), 입력 = 현재 상태 x_t (30D) + 이전 행동 a_{t-1} (12D) + extrinsics z_t (8D)
- **Env factor encoder μ**: 3-layer MLP (256, 128), e_t (17D) → z_t (8D)
- **Adaptation module φ**: 2-layer MLP + 3-layer 1D-CNN, 과거 50 step의 state-action history → ẑ_t (8D)

### Environment factors (e_t ∈ R^17)
- Mass + CoM position (3D), friction (1D), motor strength (12D), terrain height (1D)

### Training
- Phase 1: PPO로 π와 μ 공동 학습 (15,000 iter, ~24h, 1 GPU)
- Phase 2: on-policy 데이터로 φ를 supervised learning (MSE loss, 1,000 iter, ~3h)
- On-policy 학습이 핵심: randomly initialized φ로 π를 rollout → 불완전한 ẑ_t에 대한 robustness 확보

### Reward (bioenergetics-inspired)
1. Forward velocity: min(v_x, 0.35)
2. Lateral movement + rotation penalty
3. Work (τ · Δq) penalty
4. **Ground impact: -||f_t - f_{t-1}||²** ← 접촉력 변화율 penalize
5. Smoothness (τ 변화율)
6. Action magnitude, joint speed, orientation penalty
7. Foot slip penalty

### 비동기 배포
- Adaptation module: 10Hz (50 step history 처리 → 느림)
- Base policy: 100Hz (최신 ẑ_t 사용)
- 환경 변화가 상대적으로 느리므로 비동기 실행 가능

## 실험 결과
- **로봇**: Unitree A1 (12 kg, 12 actuated joints)
- **실내**: foam, mattress, 계단 (up/down), 경사면, 미끄러운 표면 — 대부분 80-100% 성공률
- **실외**: 모래, 진흙, 등산로, 자갈, 잔디 등 — 모든 terrain에서 낙상 없음
- **payload**: 체중 100% (12kg)까지 운반 가능, adaptation module 없으면 8kg 이상에서 실패
- Robust baseline (DR only) 대비: 성공률 73.5% vs 62.4%, ground impact 4.27 vs 4.20

## 한계점
- 2-phase 학습 (concurrent training 아님)
- Extrinsics z_t가 privileged encoder의 출력을 모방 → reconstruction/denoising objective 없음
- Quadruped에서만 검증 (humanoid 미적용)
- Blind locomotion (exteroception 없음)
- 접촉력 직접 제어 없음 (ground impact은 reward에서 간접적으로만 다룸)

## 우리 연구와의 관계
- **차이점**:
  - RMA: 2-phase teacher-student / 우리: concurrent single-phase 학습
  - RMA: latent mimic (MSE to teacher) / 우리: latent supervision (GT force, velocity 직접 회귀)
  - RMA: 접촉력 간접 제어 (ground impact reward) / 우리: 접촉력 직접 추정 + virtual spring reward
  - RMA: quadruped / 우리: humanoid (bipedal)
- **참고할 점**:
  - "proprioceptive history → latent estimation" 접근의 대표적 연구 중 하나 (원조는 아님 — Lee et al. 2020, Hwangbo et al. 2019 등과 병렬적 기여)
  - 학계에서는 "a prominent example" (KeyEstimation) 정도로 positioning됨
  - 비동기 배포 설계 (adaptation 10Hz + policy 100Hz)
  - On-policy 데이터로 adaptation module 학습하는 기법
  - Ground impact reward term이 우리의 contact force reward와 대비되는 간접적 접근의 예시
