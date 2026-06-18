# PACE (Precise Adaptation through Continuous Evolution) — 논문 정리

> **원제**: Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots
> **저자**: Filip Bjelonic, Fabian Tischhauser, Marco Hutter (ETH Zurich, Robotic Systems Lab)
> **arXiv**: 2509.06342v1 (8 Sep 2025), submitted to IJRR
> **주요 플랫폼**: TYTAN, ANYMAL (C/D), MINIMAL + 10여 종 추가 robot
> **시뮬레이터**: Isaac Gym
> **코드/데이터 공개**: https://github.com/leggedrobotics/pace-sim2real (예정)

---

## 1. 핵심 기여 (Contributions)

1. **Sim-to-real pipeline (PACE)** — Actuator + system model을 RL training에 통합한 open-source modeling pipeline.
2. **Bottom-up performance analysis** — Single actuator → full-robot in-air → full-robot on-ground locomotion 3단계 검증.
3. **Cross-platform validation** — 3개의 primary platform + 10여 종 추가 robot.
4. **Energetic assessment** — PMSM 기반 electrical + mechanical 손실의 정량 분석.

### 부가 기여

- **Hardware-protective joint position control** — Hard-limit 근처 PD term이 0이 되도록 saturate.
- **4-term reward로 충분** — 기존 10+ term 대비 대폭 단순화.
- **Physics-grounded energetic reward** — Electrical + mechanical dissipation을 동시에 최소화.
- **No dynamics randomization** — 파라미터 식별로 reality gap을 직접 메움.

### 정량 성과

- **ANYMAL D**: Full Cost of Transport (CoT) **32% 감소 → 1.27** (이전 ANYMAL C: 1.86).
- **TYTAN**: CoT **0.97**, 한 번 충전에 **6.10 km** 주행 가능.
- 식별 데이터: **단 ~20초의 in-air encoder-only 데이터**.
- 학습 시간: 단일 GPU(RTX 3080)로 robot당 **10-24시간** (N=4096 환경).

---

## 2. 문제의식 (Motivation)

### 2.1 기존 sim-to-real 접근 분류

| 카테고리 | 특징 | 대표 사례 |
|---|---|---|
| **Low-data** | Rigid-body dynamics 가정 + domain randomization | Cassie SysID, DexTreme |
| **Moderate-data** | Physics prior + learned correction | Actuator network, NAS, ASAP |
| **High-data** | Full dynamics learning, prior 최소 | DayDreamer, offline world model |

- **PACE는 "moderate-data" 범주에 위치**: 최소한의 물리적으로 의미 있는 parameter set으로 sim-real gap을 capture.
- 기존 방식의 문제점:
  - **Domain randomization**: 광범위한 randomization이 정책 보수성을 키우고 에너지 효율을 떨어뜨림.
  - **Actuator network**: torque sensor 필요, 학습 데이터 수 분 필요, joint position bias가 발생.
  - **Reward design**: 보통 10+ hand-crafted reward term → tuning 부담.

---

## 3. PACE Pipeline 개요

3단계로 구성됨:

1. **Data collection** — Joint impedance (PD) control로 chirp signal을 인가하여 real-robot trajectory 기록.
2. **Simulator alignment** — CMA-ES로 sim-trajectory가 real을 추종하도록 parameter fit.
3. **Policy learning & deployment** — 식별된 dynamics 위에서 blind locomotion policy 학습 → zero-shot deploy.

---

## 4. Data Collection (Section 2.1)

### 4.1 핵심 원칙

- **Fixed base, no contacts** — Base를 공중에 고정하여 leg/drive dynamics만 isolate.
- **Chirp signal**: 20-60 s 길이, $f_0 = 0.1$ Hz → $f_{\max}$.
- **Symmetry exploitation** — 좌우 대칭 joint trajectory로 net base wrench를 cancel.
- **Sampling rate**: 400-10,000 Hz.

---

## 5. Parameter Identification (Section 2.2)

### 5.1 식별 대상 파라미터

$$\mathbf{p} = [\mathbf{I}_a,\ \mathbf{d},\ \boldsymbol{\tau}_f,\ \tilde{\mathbf{q}}_b,\ T_d]^\top \in \mathbb{R}^{4n + 1}$$

- $I_a$: per-joint **armature/effective inertia**
- $d$: per-joint **viscous damping**
- $\tau_f$: per-joint **Coulomb friction**
- $\tilde{q}_b$: per-joint **joint position bias** (calibration offset)
- $T_d$: **global command delay** (스칼라)

→ $n$ joint robot에 대해 총 $4n + 1$ 개 파라미터.

### 5.2 CMA-ES 최적화

- $N = 4096$ parallel environments, 각자 다른 parameter $\mathbf{p}_e$로 simulation.
- Loss (joint position MSE):

$$\ell_e = \frac{1}{k} \sum_{i=1}^k \|q_i^{\text{real}} - q_{i,e}^{\text{sim}}\|^2$$

---

## 6. Learning Environment (Section 2.3)

### 6.1 POMDP & Asymmetric PPO

- **Asymmetric PPO** 사용: actor는 proprioception, critic은 privileged state 관측.
- **No dynamics randomization** — PACE가 dynamics를 식별했으므로 불필요.
- Task randomization은 유지: pushes, ground friction, terrain.

### 6.2 Observation Space

| 구분 | 항목 | 비고 |
|---|---|---|
| **Policy** | $\mathbf{v}_B$, $\boldsymbol{\omega}_B$, $\mathbf{g}_B$, command, $q$, $\dot{q}$, $a_{t-1}$ | $o_{\text{prop}} \in \mathbb{R}^{48}$ |
| **Critic** | $o_{\text{prop}}^*$ (noise-free) + base wrench + friction + contact + height scan | $s \in \mathbb{R}^{353}$ |

### 6.3 Hard-Limit Safe PD Control (Eq. 9)

Hard limit 근처에서 commanded torque가 0이 되도록 target 자체를 modify.

---

## 7. 4-Term Reward Formulation — 핵심 차별점

> DWL 등 기존 humanoid RL 논문이 10+ reward term을 사용하는 반면, PACE는 **단 4개의 reward term**만 사용. 이는 dynamics를 정확히 식별했기 때문에 가능한 simplification.

### 7.1 전체 reward

$$r = c_v r_v + c_c r_c + \kappa (c_e r_e + c_{\text{ftd}} r_{\text{ftd}})$$

여기서 $\kappa = 1 - e^{-\lambda t}$는 schedule factor.

### 7.2 (1) Velocity Tracking

$$r_v = \exp\left(-\frac{\|\hat{\mathbf{v}}_{B,xy} - \mathbf{v}_{B,xy}\|^2}{\sigma_v}\right) + \exp\left(-\frac{(\hat{\omega}_{B,\text{yaw}} - \omega_{B,\text{yaw}})^2}{\sigma_{v,\text{yaw}}}\right)$$

### 7.3 (2) Energy — physics-grounded

#### 총 power

$$P_{\text{total}} = P_{\text{el}} + P_{\text{mech}} + P_{\text{pot}}$$

#### Electrical dissipation (Joule heating)

$$P_{\text{el}} = \sum_{j=1}^n \tau_j^2 \cdot \frac{R_j}{r_j^2 k_{i,j}^2}$$

#### Mechanical power (regeneration 포함)

$$P_{\text{mech}} = \begin{cases} \boldsymbol{\tau}^\top \dot{\mathbf{q}}, & \boldsymbol{\tau}^\top \dot{\mathbf{q}} > 0 \\ k_{\text{regen}} \boldsymbol{\tau}^\top \dot{\mathbf{q}}, & \boldsymbol{\tau}^\top \dot{\mathbf{q}} < 0 \end{cases}$$

#### Gravitational potential power

$$P_{\text{pot}} = \sum_{b=1}^B m_b g v_{b,z}$$

#### Velocity-dependent normalization

$$r_e = \frac{P_{\text{total}}}{\|\hat{\mathbf{v}}_B\|_2^2 + 1}$$

### 7.4 (3) Foot Touchdown (FTD) Penalty

$$v_{j,\text{ftd}} = \begin{cases} \max_{k \in \{t-2, t-1, t\}} \|v_{j,k}^{\text{foot}}\|, & \text{touchdown at } t \\ 0, & \text{otherwise} \end{cases}$$

$$r_{\text{ftd}} = \sum_{j}^{\#\text{feet}} v_{j,\text{ftd}}$$

### 7.5 (4) Collision Penalty

$$r_c = \begin{cases} 1, & \text{collision at } t \\ 0, & \text{otherwise} \end{cases}$$

### 7.6 Reward Scaling (Table 2)

| 항목 | TYTAN | ANYMAL | MINIMAL |
|---|---|---|---|
| Velocity tracking $c_v$ | 0.2 | 0.2 | 0.2 |
| Energy $c_e$ [$\times 10^{-5}$] | -16 | -16 | -128 |
| Collisions $c_c$ | -1.0 | -1.0 | -1.0 |
| FTD $c_{\text{ftd}}$ | -0.1 | -0.1 | -0.1 |

---

## 8. Hyperparameters & PPO Settings (Table 7)

| Parameter | Value |
|---|---|
| Number of iterations | 30,000 |
| Value loss coefficient | 1.0 |
| Clipping $\epsilon$ | 0.2 |
| Entropy coefficient | $2 \times 10^{-3} \to 5 \times 10^{-4}$ |
| Learning epochs | 5 |
| Mini-batches | 10 |
| Learning rate | $10^{-3}$ (adaptive) |
| Discount $\gamma$ | 0.99 |
| GAE $\lambda$ | 0.95 |
| Actor/Critic hidden | [256, 256, 256, 128] |
| Steps per env | 24 |

---

## 9. 실험 결과

### 9.1 ANYMAL — Actuator Network vs PACE

| 기준 | URDF-only | Actuator Network | **PACE** |
|---|---|---|---|
| In-air phase portrait error | 큼 | 중간, bias ~5° | **(0,0) 근처 집중** |
| 전진 보행 (1 m/s) | **실패** | 성공 | 성공 |
| 데이터 요구량 | 0 | ~4 min torqued data | **~20 s encoder-only** |
| Joint torque sensor | 불필요 | **필요** | 불필요 |

### 9.2 Energetic Running-Track (Table 3, 4)

| 지표 | ANYMAL C | **ANYMAL D** | **TYTAN** |
|---|---|---|---|
| Distance [m] | 2640 | **4120** | **6100** |
| Avg. speed [m/s] | 0.740 | 0.850 | 0.978 |
| Avg. power [W] | 723 | 556 | 504 |
| **CoT** | **1.86** | **1.27** | **0.97** |

#### CoT 분해 (Table 4)

| Platform | CoE | CoD | CoL | **CoT** |
|---|---|---|---|---|
| ANYMAL C | 0.50 | 0.24 | 1.12 | **1.86** |
| **ANYMAL D** | 0.50 | 0.24 | **0.53** | **1.27** |
| **TYTAN** | 0.29 | 0.21 | **0.47** | **0.97** |
| Dogs | 0.25 | 0.23 | 0.48 | 0.96 |

- **30 kg 강아지와 거의 동등한 CoT 분포 달성**.

---

## 10. Discussion — 핵심 인사이트

1. **Inner loop은 거의 unit-gain torque source** (346 Hz vs policy 25 Hz Nyquist).
2. **Fitted $I_a$, $d$의 물리적 의미**: rotor inertia + compensation + link modeling 부정확성을 흡수.
3. **In-air 데이터만으로 contact task 가능**: Joint-space dynamics 식별만으로 zero-shot locomotion 충분.
4. **Energy shaping → straighter-leg gait**: 에너지 reward가 CoT 32% 감소 유도.
5. **"와트가 어디로 가는가"**: 에너지 예산의 절반 미만만 locomotion에 사용. 나머지는 electronics + inverter.

---

## 11. 우리 연구와의 비교 분석 메모

### 11.1 DWL과 PACE의 sim-to-real 철학 대비

| 항목 | DWL | PACE |
|---|---|---|
| Sim-real gap 해결 | Latent state estimation + DR | Bottom-up parameter identification (DR 없음) |
| Reward term 수 | 10+ terms | **4 terms** |
| Contact force 처리 | velocity foot tracking으로 우회 | **FTD velocity penalty**로 우회 |
| Energy reward | $\|\tau\|\|\dot{\theta}\|$ proxy | **PMSM 기반 $P_{\text{el}} + P_{\text{mech}} + P_{\text{pot}}$** |
| Domain randomization | 광범위 | **None** (dynamics에 대해서만) |

### 11.2 Contact force에 대한 PACE의 접근

- **PACE도 contact force를 reward에 직접 사용하지 않음**.
- 대신 **FTD penalty** = max foot speed at touchdown.
- **DWL과 마찬가지로 "velocity를 통한 indirect contact force 제어"** 패러다임.
- 차이점: DWL은 quintic polynomial로 swing trajectory를 사전 설계, PACE는 touchdown 순간만 penalize.

### 11.3 우리 연구에 대한 시사점

1. **Physics-grounded reward의 위력**: PACE는 PMSM 물리식 기반 reward로 CoT 32% 감소 달성.
2. **"식별 → DR 제거" 방향성**: actuator network으로 dynamics를 식별하면 DR 범위 축소 가능.
3. **Reward 단순화 명분**: "물리 모델이 정확하다면 reward는 단순할 수 있다".
4. **Bottom-up 검증 프로토콜**: single drive → in-air → on-ground의 단계별 검증 template.

### 11.4 인용 시 활용 포인트

- **"Reward simplification의 정당성"**: 4-term 결과 (Section 2.3.3, 4.2).
- **"PMSM physics-grounded energy reward"**: Eq. (11)-(16).
- **"CoT decomposition"** 방법론: Eq. (24)-(29).
- **"Sim-to-real gap의 정성 분류"**: Section 1.1.

---

## 12. 주요 참고문헌

- (20) Hwangbo et al. — Actuator network (Science Robotics 2019). PACE의 주요 baseline.
- (32) Lee et al. — Quadrupedal locomotion teacher-student (Science Robotics 2020).
- (39) Schulman et al. — PPO 원논문.
- (44) Pinto et al. — Asymmetric Actor-Critic.
- (45) Rudin et al. — Massively parallel RL (ETH RSL 표준 RL 인프라).
- (57) Hansen — CMA-ES 원논문.

---

*최종 정리일: 2026-05-11*
