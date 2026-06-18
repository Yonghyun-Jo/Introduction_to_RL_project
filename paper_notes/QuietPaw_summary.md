# QuietPaw: Learning Quadrupedal Locomotion with Versatile Noise Preference Alignment

> **학회**: IROS 2025 (2025.10.19-25, Hangzhou, China)
> **저자**: Yuyou Zhang¹, Yihang Yao¹, Shiqi Liu¹, Yaru Niu¹, Changyi Lin¹, Yuxiang Yang², Wenhao Yu², Tingnan Zhang², Jie Tan², Ding Zhao¹
> **소속**: ¹Carnegie Mellon University, ²Google DeepMind
> **로봇**: Unitree Go2 (quadruped)
> **시뮬레이터**: Isaac Gym (50 Hz policy, RTX 4090)

---

## 1. 문제 정의 및 동기

### 핵심 문제
- 사족 보행 로봇이 병원, 사무실, 주거 공간 등에서 동작할 때 foot-ground contact에 의한 **보행 소음**이 방해 요소
- 기존 locomotion policy는 agility, stability, energy efficiency에 집중 → **소음 제약(noise constraint)을 명시적으로 다루지 않음**

### 3가지 핵심 과제
1. **Trade-off**: 충격력 감소 → agility/stability/speed 저하 (Pareto front 형성)
2. **일반화**: 다양한 배포 환경(카펫 vs 하드 바닥)에서 소음 특성이 다름 → 단일 고정 정책으로는 대응 불가
3. **유연한 조절**: 사용자/환경별로 다른 noise tolerance → 재학습 없이 noise reduction level을 실시간 조절 가능해야 함

---

## 2. 제안 방법: Conditional Noise-Constrained Policy (CNCP)

### 2-1. Noise Cost Function

시뮬레이션에서 직접 소음 측정 불가 → contact force + impact velocity 기반 noise cost 설계:

```
c(s,a) = λ₁ Σᵢ exp((F_max - ‖Fᵢ‖) / σ_F) + λ₂ Σᵢ exp(-v²_impact,i / σ_v)
```

- `Fᵢ`: foot i의 contact force, `v_impact,i`: impact velocity
- `F_max`: 최대 force threshold, `σ_F = 50`, `σ_v = 0.5`, `λ₁ = λ₂ = 0.5`
- **지수 함수**로 dB 스케일의 비선형 관계 모사 → 큰 충격에 강한 penalty

### 2-2. Constrained Markov Decision Process (CMDP) 기반 Safe RL

문제를 CMDP `M = (S, A, P, r, c, μ₀)`로 정의:
- `r`: reward function (locomotion performance)
- `c`: noise cost function
- 목적: reward 최대화 + **누적 noise cost ≤ ε (constraint threshold)**

```
π* = arg max J^π_r(s₀),  s.t.  J^π_c(s₀) ≤ ε
```

### 2-3. Conditional Policy (핵심 아이디어)

고정 ε 하나에 대해 학습하면 배포 유연성 없음 → **noise reduction level ε을 conditioning variable로 사용**:

```
π*(· | s, ε),  s.t.  J^π_c(s₀) ≤ ε,  ∀ε ∈ E
```

- ε ∈ [0, 1]을 균등 분할하여 N개 환경에 각각 다른 ε_i 할당
- **단일 policy가 모든 noise constraint level에 대응** → 재학습 불필요
- 배포 시 ε을 실시간 조절하여 noise-agility trade-off 제어

### 2-4. Successor Feature (SF) 기반 Value Decomposition

#### 문제: ε을 observation에 단순 concat하면 일반화 실패
- Policy가 ε에 따른 nuanced trade-off를 학습하기 어려움

#### 해결: Critic network의 value representation을 분해

```
V^θ_f(s, ε) = ξ^π_f(s)ᵀ · w_f(ε),  f ∈ {r, c}
```

- `ξ^π_f(s)`: **state-dependent representation** (64차원) — 상태 dynamics 인코딩, constraint level에 독립
- `w_f(ε)`: **constraint-dependent weight** (64차원) — ε에 따른 가중치 조절
- Reward critic과 Cost critic 각각에 적용
- **효과**: condition-invariant 상태 표현과 constraint-dependent 적응을 **분리** → Pareto front 개선

### 2-5. Policy Training

- **PPO-Lagrangian** 사용: Lagrange multiplier λ로 cost constraint를 동적 조절
- N개 환경 각각에 개별 Lagrange multiplier λⁱ 유지
- Combined advantage estimation:

```
Â^i_t = 1/(1+λⁱ) [A^i_r(s_t, a_t, εⁱ) - λⁱ A^i_c(s_t, a_t, εⁱ)]
```

- Actor loss는 모든 ε_i에 대해 평균:

```
L_actor(θ) = 1/N Σᵢ Lⁱ(θ)
```

- Lagrange multiplier는 PID controller로 업데이트
- **2-stage curriculum**: 처음 2k step은 gait-related reward를 sigmoid decay로 감소시키며, 기본 보행 학습 → noise 최적화로 전환

---

## 3. 실험 설정

### 시뮬레이션
- Isaac Gym, 10k 환경 병렬, 4000 iterations (~5시간, RTX 4090)
- Actor: hidden [512, 256, 128]
- Critic: hidden 동일, 64D feature vector `ξ_f(s)` + 64D weight `w(ε)` 출력

### 실제 로봇
- Unitree Go2, PD gains: K_p = 25, K_d = 0.6
- 소음 측정: 스마트폰 마이크 (44.1 kHz), SPL (dB) = 20 log₁₀(RMS / P_ref)
  - P_ref = 2 × 10⁻⁵ Pa (1 kHz 기준)
  - 환경 노이즈 제거 후 locomotion-induced noise만 계산
- 속도 추적: OptiTrack PrimeX 22 (motion capture)

### Baselines
| 방법 | 유형 | 설명 |
|------|------|------|
| **CONC** | Conditioned | ε을 observation에 직접 concat |
| **R&C** | Conditioned | ε을 10회 반복하여 observation에 concat (feature expansion) |
| **Oracle SafeRL** | Oracle | 각 ε별로 별도 PPO-Lagrangian 학습 (8개 정책) → 성능 상한 |
| **Oracle MORL** | Oracle | noise를 reward signal로 사용한 PPO (8개 정책, scalarization) |

---

## 4. 실험 결과

### 4-1. Cost Violation & Tracking Error (Table I)

| Method | Even Terrain Cost↓ | Rough Terrain Cost↓ | Even Terrain Track Err↓ | Rough Terrain Track Err↓ |
|--------|---------------------|---------------------|-------------------------|--------------------------|
| CONC | 0.127±0.027 | 0.169±0.038 | 0.348±0.029 | 0.595±0.023 |
| R&C | 0.135±0.039 | 0.192±0.029 | 0.334±0.011 | 0.618±0.009 |
| Oracle MORL | 0.212±0.033 | 0.265±0.042 | 0.385±0.011 | 0.612±0.004 |
| Oracle SafeRL | 0.013±0.001 | 0.039±0.002 | 0.659±0.076 | 0.874±0.053 |
| **CNCP (ours)** | **0.107±0.018** | **0.158±0.021** | **0.298±0.007** | **0.575±0.014** |

- CNCP가 conditioned 정책 중 **가장 낮은 cost violation + 가장 낮은 tracking error** 동시 달성
- Oracle SafeRL은 cost violation 최소이지만 tracking error 최대 (8배 데이터 필요)

### 4-2. Pareto Optimality (Fig. 3, Table II)

- **Hypervolume**: CNCP가 거의 모든 속도에서 최대 → Pareto front이 가장 우세
- **Sparsity**: CNCP가 평균 최소 → Pareto front 상의 해가 가장 균일하게 분포
- CONC, R&C의 해 상당수가 CNCP에 의해 **dominated** (지배됨)

### 4-3. Real-World 결과 (Fig. 4, 5, 6)

#### ε에 따른 소음 조절 (Fig. 4)
- ε(noise reduction level) 증가 시 dB 단조 감소 → **실시간 소음 조절 성공**
- 고속(1.5 m/s) > 저속(1 m/s), 나무바닥 > 고무바닥에서 소음 더 큼
- ε 증가 시 velocity tracking error도 증가 (trade-off 확인)

#### Baseline 대비 비교 (Fig. 5)
- CNCP가 모든 noise reduction level에서 **가장 큰 dB 감소** 달성
- Unconstrained policy 대비 ~10 dB 이상 감소 가능
- Tracking error도 baseline 대비 낮거나 동등

#### 시간에 따른 동적 조절 (Fig. 6)
- 속도 0.5→1.5 m/s로 증가하면서 다양한 ε 조건에서 소음 측정
- 나무바닥, 고무바닥 모두에서 ε 높을수록 안정적으로 dB 억제

---

## 5. 한계점

1. 시뮬레이션 noise cost가 실제 소음과 정확히 대응하지 않을 수 있음 (proxy)
2. 고속에서 noise constraint를 강하게 적용하면 locomotion performance 저하
3. 향후: 더 복잡한 환경, human-in-the-loop steering for personalized noise adaptation 탐구

---

## 6. 우리 연구와의 비교 분석

### 6-1. 공통점

| 항목 | QuietPaw | Ours (KROS) |
|------|----------|-------------|
| **핵심 아이디어** | Contact force/impact velocity로 소음 모델링 → RL reward | Contact force를 추정하여 reward로 활용 |
| **Force sensor 불필요** | O (시뮬레이션 force → cost 설계, 배포 시 policy만 사용) | O (latent에서 implicit 추정) |
| **Curriculum 학습** | 2-stage (gait → noise 최적화) | (유사 접근 가능) |
| **PD controller 출력** | joint position command → PD | joint position offset → PD |
| **Pareto trade-off 인식** | 명시적 Pareto front 분석 | 유사한 trade-off 존재 |

### 6-2. 차이점

| 항목 | QuietPaw | Ours (KROS) |
|------|----------|-------------|
| **핵심 프레임워크** | **Constrained RL (CMDP + PPO-Lagrangian)** | Standard RL + reward shaping |
| **Noise constraint 조절** | **ε conditioning** → 단일 정책으로 다양한 noise level 대응 | 고정 reward weight |
| **Value decomposition** | **Successor Feature** (ξ(s)ᵀw(ε)) → state/constraint 분리 | 없음 |
| **Noise cost 설계** | `exp((F_max - ‖F‖)/σ_F)` + `exp(-v²/σ_v)` → **dB 비선형성 모사** | `\|v_z · F_z\|` → contact momentum |
| **외란 대응** | 명시적 외란 실험 없음 (정상 보행 소음에 집중) | **Push recovery 시 force peak 억제가 핵심** |
| **Actuator modeling** | 없음 (DR에 의존) | LSTM actuator network + motor parameter ID |
| **Force 추정** | 시뮬레이터 GT force를 cost 함수에 직접 사용 | Latent supervision으로 policy 내부에서 추정 |
| **로봇** | Unitree Go2 (quadruped, ~15 kg) | P73 Walker (biped, ~60 kg) |
| **배포 유연성** | ε을 실시간 변경하여 noise-agility 균형 조절 | 학습 시 고정된 weight |

### 6-3. 핵심 차별점 분석

#### (1) Constrained RL vs Reward Shaping
- **QuietPaw**: noise를 **constraint**로 정식화 (CMDP) → Lagrangian으로 최적화
  - 장점: noise budget을 명시적으로 보장, Pareto-optimal 해 도출
  - 단점: Lagrange multiplier 튜닝/안정성 이슈, 복잡한 학습 구조
- **Ours**: noise/force를 **reward term**으로 처리
  - 장점: 단순한 학습 파이프라인
  - 단점: 명시적 noise budget 보장 없음

#### (2) Conditional Policy의 배포 유연성
- **QuietPaw**: ε을 conditioning → **배포 시 사용자/환경에 맞춰 noise level 실시간 조절**
  - 이것이 이 논문의 가장 큰 기여: 재학습 없이 하나의 정책으로 다양한 noise preference 대응
- **Ours**: 학습 시 weight가 고정 → 배포 시 trade-off 조절 불가

#### (3) Successor Feature의 일반화 효과
- 단순 concat (CONC)이나 feature expansion (R&C)보다 SF decomposition이 **Pareto front 품질에서 큰 우위**
- State-dependent / constraint-dependent 분리가 핵심

#### (4) 우리 연구의 차별화 포인트
- **외란(push) 대응**: QuietPaw는 정상 보행 소음에 초점, 외란 실험 없음
- **Contact momentum reward**: stance 중 정적 하중에는 penalty 없이 충격 순간에만 반응
- **Actuator modeling**: sim-to-real gap의 다른 축을 해결
- **Biped 중량 로봇**: 60 kg biped에서의 contact force 관리는 15 kg quadruped와 물리적으로 다른 도전

---

## 7. 논문에서 인용/활용 방법 제안

### Related Work에서
```
QuietPaw [Zhang et al., 2025]는 Constrained RL 프레임워크에서 noise reduction level을
conditioning variable로 사용하여 단일 정책으로 다양한 소음 제약에 대응하는 방법을 제안하였다.
Successor Feature 기반 value decomposition으로 Pareto-optimal trade-off를 달성하였으나,
정상 보행의 소음 감소에 초점을 맞추며 외부 외란에 의한 접촉력 피크 억제는 다루지 않는다.
또한 noise cost가 force magnitude와 impact velocity의 지수함수로 설계되어
stance phase의 정상 하중에도 penalty가 존재한다.
본 연구는 contact momentum 보상으로 착지 충격에만 selective하게 반응하며,
외란 대응 시의 접촉력 관리를 핵심 기여로 다룬다.
```

### QuietWalk과의 관계
- QuietWalk (Hu et al., 2026): PINN으로 GRF 예측 → RL reward, 신발 일반화
- QuietPaw (Zhang et al., 2025): Constrained RL + conditional policy → 소음 level 조절
- **두 논문 모두 "quiet locomotion"이 목표이지만 접근이 다름**: QuietWalk은 force estimation 정확도, QuietPaw은 constraint 유연성
- 우리 연구는 "quiet"보다 **"robust + hardware-safe"**에 초점 → 외란 대응이 핵심 차별점

---

## 8. 주요 참고문헌 (QuietPaw에서 인용한 관련 논문)

- [3] Margolis & Agrawal, 2023 — "Walk these ways: Tuning robot control for generalization with multiplicity of behavior" (CoRL)
- [4] Kim et al., 2024 — "Not only rewards but also constraints: Applications on legged robot locomotion" (T-RO)
- [8] Chane-Sane et al., 2024 — "Soloparkour: Constrained RL for visual locomotion from privileged experience" (CoRL)
- [19] Yang & Narasimhan — "A generalized algorithm for multi-objective RL and policy adaptation" (NeurIPS)
- [24] Van Moffaert & Nowé, 2014 — "Multi-objective RL using sets of pareto dominating policies" (JMLR)
- [28] Watanabe et al., 2025 — "Learning quiet walking for a small home robot" (arXiv)
- [38] Yao et al., 2023 — "Constraint-conditioned policy optimization for versatile safe RL" (NeurIPS)
- [53] Stooke et al., 2020 — "Responsive safety in RL by PID Lagrangian methods" (ICML)

---

*정리일: 2026-05-26*
