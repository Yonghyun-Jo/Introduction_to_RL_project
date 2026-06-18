# Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response

## 기본 정보
- 저자: Junfeng Long*, Zirui Wang*, Quanyi Li, Jiawei Gao, Liu Cao, Jiangmiao Pang
- 소속: OpenRobotLab / Shanghai AI Laboratory, Zhejiang University, Tsinghua University
- 학회: ICLR 2024
- arXiv: 2312.11460v3

## 핵심 기여
- Internal Model Control (IMC) 원리를 RL 보행에 적용: 외부 환경(elevation map, friction 등)을 "disturbance"로 간주
- **Hybrid internal embedding** = explicit velocity estimation + implicit stability representation (16D latent)
- Implicit part를 **contrastive learning (SwAV)**으로 최적화 — reconstruction/regression loss 없음
- Teacher-student / mimic learning 단계 완전 제거 → single-stage concurrent training
- 200M frames, RTX 4090에서 1시간만에 학습 완료 (매우 효율적)

## 방법론 요약

### Architecture
- **Source encoder**: 3-layer MLP (512, 256, 128), proprioceptive history o^a_{t-H:t} → hybrid internal embedding (v̂_t, Î_t)
  - v̂_t: explicit velocity estimation (3D, supervised)
  - Î_t: implicit stability representation (16D, contrastive learning)
- **Target encoder**: successor state o^a_{t+1}로부터 target embedding 생성
- **Policy network**: partial observation o^a_t + hybrid internal embedding → action a_t
- **Critic**: privileged info (external force, elevation map) 접근 가능

### Hybrid Internal Optimization (HIO)
매 PPO iteration에서 HIM 파라미터를 먼저 업데이트, 이후 freeze하고 policy 업데이트:
1. **Velocity**: GT base velocity로 직접 regression (MSE loss)
2. **Implicit response**: SwAV contrastive learning
   - Source: history embedding l^source_t
   - Target: successor state embedding l^target_t  
   - 같은 trajectory의 pair = positive, 다른 trajectory = negative
   - L2-normalization → prototype matrix로 cluster assignment → cross-entropy

### 핵심 인사이트
- 로봇의 "response" (successor state)에는 환경 disturbance 정보가 자연스럽게 내재
- Regression으로 privileged info를 직접 예측하면 DR noise에 취약 → representation collapse
- Contrastive learning은 "어떤 환경인지 구별"만 하면 됨 → noise에 더 robust
- Batch-level information 활용 가능 (regression은 sample-level만)

### Training Details
- Isaac Gym, 4096 병렬 환경, rollout 100 steps
- 1000 rollouts (약 200M frames), RTX 4090에서 1시간
- Terrain curriculum: rough flat, slopes, stairs, discrete obstacles
- History length H = 5 (default)

## 실험 결과

### Real-world (Unitree A1, Go1, Aliengo)
| Benchmark | HIM | RMA | MoB | Built-in MPC |
|-----------|-----|-----|-----|-------------|
| Stairs (short, A1) | 100% | 60% | 0% | 0% |
| Long-range stairs (Aliengo) | 176.5 steps | 75.35 | 0 | 0 |
| Compositional terrain | 85% | 45% | 0% | 0% |
| Deformable slope | 55% | 10% | 0% | 0% |
| Vertical hit (max kg) | 8 | 7.5 | 7 | 5 |
| Payload (max kg) | 8 | 7 | 4 | 7 |

### Ablation 핵심 결과
- Velocity estimation 제거 → 성능 큰 하락
- Internal latent 제거 → 성능 하락 (특히 challenging terrain)
- Regression 방식 (DreamWaQ 등) → HIM보다 일관되게 낮은 성능
- t-SNE 시각화: HIM의 latent가 terrain type별로 더 명확하게 분리됨

## 한계점
- Quadruped에서만 검증 (humanoid 미적용)
- 접촉력 제어/추정 없음
- Blind locomotion (exteroception 없음)
- Implicit latent의 해석 가능성 제한 (무엇을 학습했는지 명시적으로 알 수 없음)

## 우리 연구와의 관계
- **차이점**:
  - HIM: contrastive learning (SwAV) / 우리: latent supervision (GT regression)
  - HIM: implicit stability representation / 우리: explicit force estimation (6D GRF)
  - HIM: velocity만 explicit / 우리: velocity + contact force + future state 모두 explicit supervision
  - HIM: quadruped / 우리: humanoid (bipedal)
  - HIM: 접촉력 다루지 않음 / 우리: 접촉력 추정 + virtual spring reward
- **참고할 점**:
  - Regression vs contrastive learning 비교 — HIM은 contrastive가 더 robust하다고 주장
  - 우리 연구의 "free latent" (z_{39:64})은 HIM의 implicit representation과 유사한 역할
  - Single-stage concurrent training의 장점 (우리도 동일 방식)
  - IMC 관점에서 환경을 disturbance로 보는 프레이밍
