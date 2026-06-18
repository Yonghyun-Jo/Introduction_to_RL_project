# QuietWalk: Physics-Informed Reinforcement Learning for Ground Reaction Force-Aware Humanoid Locomotion Under Diverse Footwear

> **arXiv**: 2604.23702v1 (2026.04.26)
> **저자**: Hanze Hu, Luying Feng, Silu Chen*, Tianjiang Zheng, Dexin Jiang, Wei Chen, Chi Zhang, Guilin Yang, Yaochu Jin*
> **소속**: Ningbo Institute of Materials Technology and Engineering (Chinese Academy of Sciences), Zhejiang Key Lab, Westlake University
> **로봇**: Unitree G1 휴머노이드
> **시뮬레이터**: Isaac Sim (500 Hz physics, 50 Hz policy)

---

## 1. 문제 정의 및 동기

### 핵심 문제
- 휴머노이드가 인간 공유 환경(가정, 병원, 사무실)에서 동작할 때, foot-ground contact에 의한 **GRF(Ground Reaction Force)**가 구조적 진동과 소음의 주요 원인
- 과도한 충격력은:
  - 불쾌한 소음 발생
  - 관절 마모 가속
  - 바닥 손상 가능

### 기존 방법의 한계 (3가지 bottleneck)
1. **Force sensor 의존**: 기존 force sensor는 noisy하고 fragile → RL reward에 직접 사용 시 학습 불안정 / 수렴 실패
2. **Kinematic proxy 의존**: foot contact velocity나 acceleration penalty로 간접 제어 → "fast/robust"와 "quiet" 사이 trade-off 해결 어려움
3. **Footwear 변화 미대응**: 신발 종류(맨발, 운동화, 하이힐 등)에 따른 contact dynamics 변화 → distribution shift → 정책 일반화 한계

---

## 2. 제안 방법 (3개 모듈)

### 2-1. Inverse-Dynamics-Constrained PINN for GRF Prediction

#### 입력/출력
- **입력**: proprioceptive history `[q, q̇, q̈]` (n=29 joints, 6 frames stacked = 0.12s, 50 Hz)
- **출력**: bilateral normal GRF `f_z = [f_z^(L), f_z^(R)]^T ∈ R^2`

#### 네트워크 구조 (Fig. 3)
두 개의 서브네트워크로 구성:

**Rigid-Net** (물리 법칙 encoding):
- **DynamicsKAN**: joint positions `q`로부터 inertia matrix `M(q) ∈ R^{n×n}` 예측 (대칭 + positive definite 보장 via factorized form)
- **PotentialKAN**: scalar potential `V(q)` 학습 → `G(q) = ∇_q V(q)` (conservative structure 보존)
- Coriolis/centrifugal `C(q, q̇)` → `M(q)`로부터 유도
- 이 구조로 rigid-body dynamics 항 `M(q)q̈ + C(q,q̇)q̇ + G(q)` 계산

**Sequence-Net** (비모델링 효과 흡수):
- Conv1d (Depthwise) → Residual → GRU → MLP
- joint dynamic friction, unmodeled non-contact effects 등을 `τ_eff ∈ R^n`으로 추정

**Contact force 계산**:
```
τ_c = M(q)q̈ + C(q,q̇)q̇ + G(q) - τ_eff      (inverse dynamics residual)
f_raw = (J_n J_n^T + λ²I)^{-1} J_n τ_c          (DLS pseudoinverse)
f_z = max(f_raw, 0)                               (unilateral constraint)
```
- `J_n ∈ R^{2×n}`: bilateral normal contact Jacobian
- `λ > 0`: damping coefficient (ill-conditioning 방지)

#### 학습 Loss (4개 항)
```
L = λ_grf · L_grf + λ_dyn · L_dyn + λ_swing · L_swing + λ_smooth · L_smooth
```
- `L_grf`: GRF supervised regression (normalized force space)
- `L_dyn`: **inverse-dynamics residual** → `‖τ_c - J_n^T f_z^pred‖²` (핵심 물리 constraint)
- `L_swing`: swing phase masking → swing 중 spurious force 억제
- `L_smooth`: temporal smoothing → high-frequency oscillation 방지

#### GRF 학습 데이터
- **실제 로봇 보행 데이터** (plantar force-sensor insole, 50 Hz)
- 4가지 기본 동작: forward walking, lateral walking, backward walking, in-place turning

#### Ablation 결과 (Table I)
| Config | Left RMSE(N) | Left R² | Right RMSE(N) | Right R² |
|--------|-------------|---------|---------------|----------|
| **C1 (Full, PM)** | **14.49** | **0.9887** | **13.99** | **0.9899** |
| C2 (w/o L_grf) | 50.11 | 0.8644 | 49.35 | 0.8745 |
| C3 (w/o L_dyn) | 106.29 | 0.3899 | 79.44 | 0.6747 |
| C4 (w/o L_swing) | 22.28 | 0.9732 | 20.28 | 0.9788 |
| C5 (w/o L_smooth) | 26.26 | 0.9628 | 22.19 | 0.9746 |

- **L_dyn 제거 시 가장 큰 성능 저하** (RMSE 6-7배 증가) → inverse-dynamics constraint가 핵심
- L_grf 없이도 dynamics constraint만으로 temporal shape는 유지되지만 magnitude calibration 실패

### 2-2. Footwear Asset Modeling and Parameterization

- Unitree G1 foot model 기반, 3종 신발 asset 구축 (Skate shoes, Athletic sneakers, High-heeled shoes)
- Blender에서 foot + shoe mesh Boolean union → URDF/MJCF/USD export
- Uniform density로 mass/inertia 재계산 → 시뮬레이터 간 일관성 보장

### 2-3. Physics-Informed Low-Impact RL (Quiet Locomotion)

#### Policy 구조
- **입력**: 6 frames proprioceptive history (0.12s)
- **출력**: joint position increments `Δq ∈ R^n`
- **제어**: `q_des = q_cur + Δq` → PD controller로 torque 명령
- **학습**: PPO (actor-critic)

#### GRF Predictor 활용
- **학습된 PINN GRF predictor를 freeze** → RL training loop에 reward critic으로 통합
- 학습 시에도 배포 시에도 동일한 GRF 예측기 사용 → **information consistency** 보장
- Force sensor 없이 배포 가능

#### Reward 구조
```
r_t = r_task + r_bonus + r_impact
```
- `r_task`: velocity tracking, stability 등 표준 보행 reward
- `r_bonus`: joint energy, motion smoothness 등 보조 regularizer
- `r_impact`: **GRF predictor 기반 충격력 penalty**
  ```
  r_impact = -α · ((f_z^(L))² + (f_z^(R))²)
  ```

#### Quiet Walk Curriculum (단계적 학습)
1. **1단계**: 작은 α로 안정적 보행 우선 학습 ("Noisy Walking")
2. **2단계**: α를 점진적으로 증가 → 충격력 감소 ("Quiet Walking")
3. Terrain randomization도 점진적 증가 (flat → rough/slope)
4. **Footwear switching**: barefoot → skate shoes → athletic sneakers → high heels → 전체 joint sampling

---

## 3. 실험 결과

### 3-1. 실험 조건
- **속도**: 1.2 m/s (forward, barefoot 기준)
- **4종 신발**: barefoot, skate shoes, athletic sneakers, high-heeled shoes
- **4종 바닥**: concrete, carpet, wood, yoga mat
- **소음 측정**: cinema-grade wireless mic, 48 kHz, 바닥에서 15 cm 높이

### 3-2. 비교 대상
- **D1 (Baseline RL)**: quiet-walking curriculum 없는 표준 RL 정책
- **D2 (Proposed Quiet RL)**: QuietWalk 제안 방법
- **D3 (Unitree Built-in)**: Unitree G1 공식 내장 컨트롤러

### 3-3. 소음 감소 결과 (barefoot, 4개 바닥 평균)
| 방법 | MNL (dBA) | PNL (dBA) |
|------|-----------|-----------|
| D1 (Baseline) | 89.47 | 104.28 |
| **D2 (QuietWalk)** | **82.30** | **99.30** |
| D3 (Built-in) | 78.13 | 96.96 |

- D1 대비 **MNL 7.17 dB 감소, PNL 4.98 dB 감소**
- D3 (상용 컨트롤러) 대비 MNL 차이 4.17 dB, PNL 차이 2.34 dB → RL 기반으로 상용 수준에 근접

### 3-4. Cross-Footwear Robustness
- 4종 신발 × 4종 바닥 = 16 조합에서 테스트
- Cushioning/damping이 큰 신발 (운동화, 스케이트)이 MNL/PNL 낮음
- High heels가 가장 높은 소음 → 높은 effective stiffness + 짧은 contact transition
- 최악-최선 조합 간 소음 차이 ~20 dB
- 야외 환경 (잔디, 자갈, 아스팔트 등)에서도 안정적 보행 유지

---

## 4. 한계점 (논문에서 명시)
1. 수직 GRF만 예측 → tangential contact force는 미모델링
2. 소음 측정은 상대 비교 목적 (절대 calibration 제한)
3. 향후 full 3D contact dynamics, acoustic-measurement calibration, 범용 배포 탐색

---

## 5. 우리 연구와의 비교 분석

### 5-1. 공통점 (핵심 철학이 동일)

| 항목 | QuietWalk | Ours (KROS) |
|------|-----------|-------------|
| **핵심 아이디어** | GRF를 추정하여 RL reward로 활용 | Contact force를 추정하여 virtual spring reward로 활용 |
| **Force sensor 불필요** | O (배포 시 proprioceptive만) | O (latent에서 implicit 추정) |
| **Proxy 탈피** | foot velocity proxy의 한계 지적 | foot velocity tracking의 한계 지적 (DWL 비교) |
| **Curriculum 학습** | α를 점진적 증가 | (유사 접근 가능) |
| **PD controller 출력** | joint position offset → PD | joint position offset → PD |
| **Sim-to-Real 목표** | O (Isaac Sim → Unitree G1) | O (IsaacLab → P73 Walker) |

### 5-2. 차이점

| 항목 | QuietWalk | Ours (KROS) |
|------|-----------|-------------|
| **GRF 추정 방법** | **외부 PINN predictor** (별도 학습 후 freeze) | **Latent supervision** (policy 학습과 동시, encoder의 latent 일부가 force 추정) |
| **물리 constraint** | Inverse-dynamics constraint (M, C, G 전체 학습) | 물리 constraint 없음 — supervised loss만 |
| **학습 데이터** | **실제 로봇 force sensor insole 데이터** (50 Hz) | **시뮬레이터 ground truth** (privileged info) |
| **GRF predictor 역할** | Reward critic (frozen, 학습 중 gradient 안 흐름) | Latent head (policy 학습과 jointly 최적화) |
| **추정 대상** | vertical GRF만 (f_z^L, f_z^R) | 6D contact force (F_x, F_y, F_z × 2 feet) |
| **Reward 설계** | `r_impact = -α(f_z^L² + f_z^R²)` (pure force penalty) | `r_contact = -w_c Σ|v_z · F_z|` (**contact momentum** = 속도×힘) + force limit |
| **목적** | 소음/진동 감소 ("quiet walking") | **외란 시 contact force peak 억제** (하드웨어 보호, 안정성) |
| **외란 대응** | 명시적 외란 실험 없음 | **Push recovery 시 force peak 억제가 핵심 기여** |
| **Actuator modeling** | 없음 (sim-to-real gap은 DR로 처리) | **LSTM actuator network + motor parameter ID** (핵심 기여 2) |
| **로봇** | Unitree G1 (경량 ~35 kg) | P73 Walker (~60 kg, 중량) |
| **신발 일반화** | 4종 신발 cross-footwear robustness | 해당 없음 |
| **네트워크 구조** | KAN (Kolmogorov-Arnold Network) + GRU | MLP history encoder (470D → 64D latent) |

### 5-3. 핵심 차별점 분석

#### (1) GRF 추정 파이프라인의 근본적 차이
- **QuietWalk**: 실제 로봇 데이터로 **별도의 PINN predictor를 사전 학습** → freeze → RL에 plug-in
  - 장점: 물리 일관성 높음 (inverse-dynamics constraint), 실측 데이터 기반
  - 단점: 별도 데이터 수집/학습 필요, predictor가 policy 학습에 영향 못 줌 (frozen)
- **Ours**: 시뮬레이터 privileged info를 latent supervision으로 사용 → **policy와 jointly 학습**
  - 장점: end-to-end 최적화, 별도 데이터 수집 불필요, policy가 force estimation을 내재화
  - 단점: 물리 constraint 명시적으로 없음, sim ground truth 의존

#### (2) Reward 설계 철학의 차이
- **QuietWalk**: `r = -α · f_z²` → **force magnitude 자체**를 penalize
  - 정상 보행 중 stance force도 penalize됨 → 보행 자체에 영향
- **Ours**: `r = -w · |v_z · F_z|` → **contact momentum** (속도 × 힘)을 penalize
  - Stance 중 정적 힘은 v_z ≈ 0이므로 penalty 없음
  - 착지 충격 순간(v_z 큼 + F_z 큼)에만 selective하게 penalize
  - 물리적으로 더 targeted한 설계

#### (3) 외란 대응 (가장 큰 차별점)
- **QuietWalk**: 정상 보행의 소음 감소에 초점 → push/외란 실험 없음
- **Ours**: **외란(push) 시의 contact force peak 억제**가 핵심 기여
  - Virtual spring이 외란에 의한 예상치 못한 접촉에서도 reactive하게 작동
  - DWL의 quintic spline이 대응 못하는 시나리오를 커버

#### (4) Actuator Modeling (우리만의 기여)
- QuietWalk은 actuator modeling을 다루지 않음 (DR에 의존)
- 우리는 **PACE 방식 parameter ID + LSTM actuator network** → sim-to-real gap의 또 다른 축 해결

---

## 6. 논문에서 인용/활용 방법 제안

### Related Work에서
```
QuietWalk [Hu et al., 2026]은 physics-informed neural network으로 GRF를 추정하고
이를 RL reward에 통합하여 저충격 보행을 달성하였다.
그러나 이 방법은 정상 보행의 소음 감소에 초점을 맞추며,
외부 외란에 의한 접촉력 피크 억제는 다루지 않는다.
또한 별도의 PINN predictor 사전 학습이 필요하며,
force magnitude 자체를 penalize하므로 stance phase의 정상 하중에도 영향을 미친다.
본 연구는 contact momentum 보상을 통해 착지 충격에만 selective하게 반응하고,
latent supervision으로 별도 학습 없이 end-to-end로 접촉력을 추정한다.
```

### Introduction에서
- 기존 "kinematic proxy" 방식의 한계를 지적할 때 QuietWalk도 같은 문제의식 공유함을 언급
- 단, QuietWalk은 "quiet walking" (소음), 우리는 "robust walking" (외란 대응)으로 목적이 다름

### Method에서
- Reward 설계 비교: force² penalty vs contact momentum penalty의 차이
- 우리 방식이 stance phase에 불필요한 penalty를 주지 않는 이유 설명

---

## 7. 주요 참고문헌 (QuietWalk에서 인용한 관련 논문)

- [3] Ahn et al., 2023 — "Learning impulse-reduced gait for quadruped robot using CMA-ES" (impulse 감소 보행)
- [7] Watanabe et al., 2025 — "Learning quiet walking for a small home robot" (ICRA 2025, foot velocity penalty)
- [11] Cao et al., 2025 — "QuietPaw: noise-constrained policy for quadruped" (adjustable quietness)
- [17] Mysteric-Net, 2025 — LNN + TCN으로 hysteretic friction 기반 force estimation
- [19] Guadarrama-Olvera et al., 2022 — "Preemptive foot compliance to lower impact during biped robot walking"
- [20] Zhu et al., 2024 — "Impedance control of a compliant robotic leg for reducing landing ground impact"

---

*정리일: 2026-05-12*
