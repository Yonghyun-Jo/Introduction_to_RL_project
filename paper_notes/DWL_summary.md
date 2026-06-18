# Denoising World Model Learning (DWL) — 논문 정리

> **원제**: Advancing Humanoid Locomotion: Mastering Challenging Terrains with Denoising World Model Learning
> **저자**: Xinyang Gu, Yen-Jen Wang, Xiang Zhu, Chengming Shi et al. (RobotEra / Tsinghua University / Shanghai Qi Zhi Institute)
> **arXiv**: 2408.14472v1 (26 Aug 2024)
> **하드웨어**: XBot-S (1.2 m / 38 kg / 26 DoF) 및 XBot-L (1.65 m / 57 kg / 54 DoF) — RobotEra
> **시뮬레이터**: Isaac Gym (NVIDIA)

---

## 1. 핵심 기여 (Contributions)

1. **End-to-end RL + zero-shot sim-to-real**로 **눈길(snowy), 경사면(inclined), 계단(up/down), 극심한 비정형 지형(extremely uneven terrain)** 등 challenging terrain을 마스터한 **세계 최초의 humanoid robot**.
2. **DWL** — Encoder-Decoder 기반 representation learning을 PPO에 결합하여 **sim-to-real gap을 줄이는 RL framework**.
3. **Active 2-DoF ankle control** — Closed Kinematic Chain Ankle Mechanism (폐쇄 운동 사슬 발목 메커니즘)을 학습 가능한 발목 제어와 결합한 최초의 humanoid 사례.

---

## 2. 문제 정의 (Problem Setting)

### 2.1 강화학습 정식화 (RL Formulation)

- **Tuple**: $\mathcal{M} = \langle S, A, T, O, R, \gamma \rangle$
- **POMDP** (Partially Observable Markov Decision Process; 부분 관측 마르코프 결정 과정)로 정의 — 실제 로봇은 sensor 한계로 state 전체를 관측할 수 없음.
- Policy $\pi(a | o_{\leq t})$가 historical observation을 받아 action 분포로 mapping.
- 목표: $J = \mathbb{E}[R_t] = \mathbb{E}\left[\sum_t \gamma^t r_t\right]$ 최대화.

### 2.2 하드웨어 (Hardware)

| 항목 | XBot-S | XBot-L |
|---|---|---|
| Height | 1.2 m | 1.65 m |
| Weight | 38 kg | 57 kg |
| Actuated motors | 26 | 54 |
| Yaw/Roll motor peak torque | 100 N·m | 100 N·m |
| Pitch/Knee motor peak torque | 250 N·m | 250 N·m |
| Ankle motor peak torque | 36 N·m | 50 N·m |

- Ankle motor가 무릎 근처에 배치되어 leg inertia를 감소시키는 **Closed Kinematic Chain** 구조.
- Isaac Gym은 closed kinematic chain을 지원하지 않아, **시뮬레이터 내에 virtual motor 2개를 추가**하고 deployment 시 joint target을 실제 motor에 remapping.

---

## 3. DWL 방법론

### 3.1 Sim-to-Real Gap 분석 — 4가지 노이즈

DWL은 sim-to-real gap을 **true state에 추가되는 noise**로 모델링한다.

1. **Environmental noise** — 복잡한 지형, 외부 외란 등 환경적 변화.
2. **Dynamics noise** — 마찰 계수, 변형성(deformability) 등 동역학 단순화 오차.
3. **Sensory noise** — IMU drift, joint position 측정 오차 등.
4. **Masking noise** — 센서가 없어 측정 불가한 정보. **Linear velocity, contact force**가 대표적 사례 (→ 본 논문이 estimation 대상으로 삼는 핵심 정보).

> **주목할 점**: 논문은 **contact force를 명시적으로 "masking noise"의 예시**로 들고 있다. 즉, contact force는 직접 관측할 수 없어 encoder가 latent space에서 추정해야 하는 privileged information이다.

### 3.2 Encoder-Decoder Architecture

GRU 기반 recurrent encoder가 noisy observation history $o_{\leq t}$에서 latent state $z_t$를 추출하고, decoder가 이로부터 **full state $\tilde{s}_t$를 복원**한다.

$$P(\tilde{s}_t) = \mathbb{E}_{o_{\leq t}} \left[ \int_z P_{\text{Decoder}}(\tilde{s}_t | z_t) \cdot P_{\text{Encoder}}(z_t | o_{\leq t}) \right]$$

#### Privileged Information (state $s_t$에 포함되는 항목)

1. Observation (proprioceptive)
2. **Base Linear Velocity** ← masking noise의 추정 대상
3. **Friction**
4. **Contact Mask** ← masking noise의 추정 대상
5. Added Mass
6. PD Gains
7. Feet movement (position & velocity)
8. Height Map (96-dim)

#### Denoising Loss

$$\mathcal{L}_{\text{denoise}} = \|\tilde{s}_t - s_t\|^2 + \lambda_r \|z_t\|_1$$

- L1 regularization으로 latent representation에 **sparsity** 부여 (Information bottleneck 활용).
- VAE(variational)가 아닌 **deterministic loss** 채택 — latent space에서 새 데이터를 생성할 필요가 없고 순수 denoising이므로.

### 3.3 Asymmetric Actor-Critic with PPO

- **Actor**: $\pi(a_t | P_{\text{Encoder}}(z_t | o_{\leq t}))$ — observation history만 사용 (실제 로봇 배포 시 가능).
- **Critic**: $V(s_t)$ — privileged state 직접 사용 (학습 시에만).
- Privilege learning 기법 (Asymmetric Actor-Critic)으로 학습 효율 향상.

$$\mathcal{L}_\pi = \min\left(\frac{\pi(a_t|o_{\leq t})}{\pi_b(a_t|o_{\leq t})} A^{\pi_b}, \text{clip}\left(\frac{\pi}{\pi_b}, c_1, c_2\right) A^{\pi_b}\right)$$

$$\mathcal{L}_v = \|R_t - V(s_t)\|^2$$

### 3.4 전체 손실 함수 (Composite Loss)

$$\mathcal{L}_{\text{DWL}} = \mathcal{L}_{\text{denoise}} + \lambda_\pi \mathcal{L}_\pi + \lambda_v \mathcal{L}_v$$

- $\lambda_\pi = 5$, $\lambda_v = 5$, $\lambda_r = 0.002$ (Table VIII).

---

## 4. Reward Formulation — 핵심 분석 포인트

> **분석 관점 메모**:
> - DWL은 **contact force feedback의 sparsity** 때문에 **직접 contact force를 reward로 쓰지 않고, foot velocity tracking으로 우회**한다.
> - 즉, "발이 stance phase에 들어갈 때의 velocity가 작도록 quintic trajectory로 설계 → 자연스럽게 impact force 감소".
> - **이 논문의 한계점**: contact force 자체를 직접 줄이도록 학습시키지는 않음. Velocity tracking이 proxy 역할만 수행.

### 4.1 Reward 구성 (4가지 카테고리)

1. **Velocity tracking** — base linear/angular velocity 추종
2. **Periodic reward** — 보행 주기 학습
3. **Feet trajectory tracking** — quintic polynomial 추종
4. **Regularization terms** — energy, smoothness 등

### 4.2 Periodic Stance Mask $I(t)$

- $I(t) = 1$: stance phase (지면 접촉 의도)
- $I(t) = 0$: swing phase (공중 부양 의도)
- 좌우 발이 alternating.

### 4.3 Periodic Reward — Force vs Velocity의 역할 분리

$$r_{\text{Force}}^{\text{periodic}}(t) = I_L(t) \cdot F_L + I_R(t) \cdot F_R$$

$$r_{\text{velocity}}^{\text{periodic}}(t) = (1 - I_L(t)) \cdot \dot{P}^f_L + (1 - I_R(t)) \cdot \dot{P}^f_R$$

- **Stance phase**: foot **force**를 보상 (reasonable force).
- **Swing phase**: foot **velocity**를 보상 (높은 속도로 발 들기).
- Force는 [0, 1]로 clipping 전 400으로 scaling.

### 4.4 Reward 전체 표 (Table V)

| Reward 항목 | 수식 ($r_i$) | Scale ($\mu_i$) |
|---|---|---|
| Lin. velocity tracking | $\phi(\dot{P}^b_{xyz} - \text{CMD}_{xyz}, 5)$ | 1.0 |
| Ang. velocity tracking | $\phi(\dot{P}^b_{\alpha\beta\gamma} - \text{CMD}_{\alpha\beta\gamma}, 7)$ | 1.0 |
| Orientation tracking | $\phi(P^b_{\alpha\beta}, 5)$ | 1.0 |
| Base height tracking | $\phi(P^b_z - 0.7, 10)$ | 0.5 |
| Periodic Force | $r^{\text{periodic}}_{\text{Force}}(t)$ | 1.0 |
| Periodic Velocity | $r^{\text{periodic}}_{\text{velocity}}(t)$ | 1.0 |
| **Foot height tracking** | $\phi(P^f_z - f_t, 5)$ | **1.0** |
| **Foot vel tracking** | $\phi(\dot{P}^f_z - \dot{f}_t, 3)$ | **0.5** |
| Default Joint | $\phi(\theta_t - \theta_0, 2)$ | 0.2 |
| Energy Cost | $\|\tau\| \cdot \|\dot{\theta}\|$ | -0.0001 |
| Action Smoothness | $\|a_t - 2a_{t-1} + a_{t-2}\|^2$ | -0.01 |
| Feet movements | $\|\dot{P}^f_z\|^2 + \|\ddot{P}^f_z\|^2$ | -0.01 |
| **Large contact** | $\text{CLIP}(F_{L,R} - 400, 0, 100)$ | **-0.01** |

- $\phi(e, w) := \exp(-w \cdot \|e\|^2)$ — tracking error metric.
- **Large contact** 항목: 발의 contact force가 400 N을 넘으면 penalty. 즉 contact force에 직접적인 제어는 이 항목 하나뿐.

---

## 5. Quintic Polynomial Foot Trajectory

$$f(t) = \sum_{k \leq 5} a_k t^k$$

### 5.1 Kinematic Constraints

| 조건 | 값 |
|---|---|
| $f(0) = h_0$ | 0.0 |
| $f'(0) = v_0$ | 0.1 |
| $f''(0) = \text{acc}_0$ | — |
| $f(T/2) = h_{\max}$ | 0.1 |
| $f(T) = h_{\text{swing}}$ | 0.0 |
| $f'(T) = v_{\text{swing}}$ | 0.0 |
| Swing time $T$ | 0.5 s |

### 5.2 Trajectory Coefficients (Table IV)

| $a_5$ | $a_4$ | $a_3$ | $a_2$ | $a_1$ | $a_0$ |
|---|---|---|---|---|---|
| 9.6 | 12.0 | -18.8 | 5.0 | 0.1 | 0.0 |

### 5.3 의의

- Higher-order derivative(가속도)까지 조작 가능 → **footfall 시 impact force 감쇠**.
- Position/velocity/acceleration 모두 smooth → soft landing.
- **이것이 contact force를 간접적으로 줄이는 본 논문의 핵심 메커니즘**.

---

## 6. Network Architecture

### 6.1 DWL (Table VI)

| Component | Layer | Configuration |
|---|---|---|
| **Encoder** | RNN_memory | GRU(47 → 256) |
| | emb_model(1) | Linear(256 → 256) |
| | emb_model(2) | ELU |
| | emb_model(3) | Linear(256 → **24**) ← latent dim |
| **Decoder** | denoise_net(0) | Linear(24 → 64) |
| | denoise_net(1) | ELU |
| | denoise_net(2) | Linear(64 → 184) |
| **Actor** | policy_net(0) | Linear(24 → 48) |
| | policy_net(1) | ELU |
| | policy_net(2) | Linear(48 → **12**) ← joint targets |
| **Critic** | Critic_Net(0) | Linear(184 → 512) |
| | …(중략, 3-layer MLP)… | → Linear(256 → 1) |

- **DWL Actor 파라미터**: 약 320,192개.
- **PPO baseline Actor 파라미터**: 약 333,312개 (DWL과 거의 동등한 capacity로 fair comparison).

### 6.2 Control Frequency

- Policy network: **100 Hz** (일반 RL의 50 Hz 대비 2배)
- 내부 PD controller: **500 Hz**
- Action $a_t \in \mathbb{R}^{12}$ — joint target position (PD controller가 torque로 변환).

### 6.3 DWL Hyperparameters (Table VIII)

| Parameter | Value |
|---|---|
| Number of Environments | 12288 |
| Batch size | 12288 × 24 |
| Episode Length | 2400 steps |
| Discount Factor $\gamma$ | 0.995 |
| GAE discount $\lambda$ | 0.95 |
| Entropy regularization | 0.005 |
| PPO clip $c_1, c_2$ | 0.8, 1.2 |
| Learning rate | 1e-5 |
| $\lambda_r, \lambda_\pi, \lambda_v$ | 0.002, 5, 5 |

---

## 7. Domain Randomization (Table II)

| Parameter | Unit | Range | Operator |
|---|---|---|---|
| Joint Position | rad | [-0.3, 0.3] | additive |
| Joint Velocity | rad/s | [-1, 1] | additive |
| Angular Velocity | rad/s | [-0.1, 0.1] | additive |
| Orientation | rad | [-0.1, 0.1] | additive |
| System Delay | ms | [0, 10] | — |
| Friction | — | [0.2, 2.0] | — |
| Motor Offset | rad | [-0.05, 0.05] | additive |
| Motor Strength | % | [90, 110] | scaling |
| Payload | kg | [-5, 20] | additive |
| PD Factors | % | [80, 120] | scaling |

---

## 8. Observation Space (Table I)

| Component | Dims | Observation | State (Privileged) |
|---|---|---|---|
| Clock Input ($\sin t, \cos t$) | 2 | O | O |
| Commands | 3 | O | O |
| Joint Position | 12 | O | O |
| Joint Velocity | 12 | O | O |
| Angular Velocity | 3 | O | O |
| Orientation (Euler) | 3 | O | O |
| Last Actions | 12 | O | O |
| **Base Linear Velocity** | 3 | | O |
| Frictions | 1 | | O |
| Push Force & Torques | 6 | | O |
| Cycle Time | 1 | | O |
| Periodic Stance Mask | 2 | | O |
| Feet movement | 12 | | O |
| **Feet Contact** | 2 | | O |
| Body Mass | 1 | | O |
| Current Reward | 1 | | O |
| Torques | 12 | | O |
| Height Scan | 96 | | O |

- Observation 총 47 dim → GRU encoder 입력 차원과 일치.
- State 총 184 dim → Critic 입력 및 Decoder 복원 대상.

---

## 9. 실험 결과

### 9.1 Benchmark Comparison (Table III)

| Algorithm | Slope | Stair-up | Stair-down | Irregular |
|---|---|---|---|---|
| PPO (with ankle ctrl) | 80% | 20% | 60% | 20% |
| DWL_p (passive ankle) | 80% | 20% | 100% | 40% |
| **DWL (proposed)** | **100%** | **100%** | **100%** | **100%** |

- Ankle PD gain: DWL은 $K_p=20, K_d=5$ (active); DWL_p는 $K_p=0, K_d=10$ (passive).

### 9.2 Robustness Tests

- **Mass displacement**: 15 kg 추가 (로봇 무게의 1/3 이상)에도 안정 보행.
- **Heavy load**: 20 kg 등에 짊어지고 보행, 60 kg 짐 카트 푸시 가능.
- **Push recovery**: 다방향 외란, 경사면 위에서도 자세 유지.

### 9.3 State Estimation 정확도

- Forward velocity MSE: **0.046** (sim-to-sim MuJoCo, 60초간).
- Euler yaw MSE: **0.074**.
- **IMU drift 약 87% 감소** (real-world).

---

## 10. Result Analysis (논문 Section VI)

### 10.1 Terrain Height Scan Prediction

- Proprioceptive 입력만으로 (LiDAR/depth camera 없이) **terrain rough profile 추정 가능**.
- 정확한 형태 예측은 어려우나, **slope vs stairs 같은 일반 trend 식별** 가능 → gait 적응의 핵심.

### 10.2 Foot Contact Detection

- Single-leg support phase에서 contact 정확 검출 → swing trajectory planning, obstacle avoidance에 기여.

### 10.3 Velocity Estimation

- Linear velocity는 proprioceptive sensor로 직접 얻기 어려움 → DWL이 unified framework로 추정.
- IMU angular yaw drift 보정 효과.

### 10.4 Ankle Control의 중요성

- 2-DoF active ankle control이 **adaptive contact force**를 만들어 비정형/변형 지형에서 균형 유지.
- Passive ankle 대비 single-leg support 시 안정성이 압도적으로 우수.

---

## 11. 우리 연구와의 비교 분석 메모

### 11.1 DWL의 한계 — Velocity Foot Tracking의 indirect한 contact 제어

- DWL은 contact force를 **direct reward로 쓰지 않고** foot velocity tracking (quintic polynomial)으로 우회한다. 논문 IV-B-1 인용:
  > *"Rather than relying exclusively on contact force, our system focuses on foot velocity tracking... Such a strategy promotes gentle ground contacts, leading to reduced impact forces..."*
- 즉, contact force는 **proxy reward의 결과로만 감소**할 뿐, contact force 자체를 학습 신호로 활용하지 않음.
- Reward 항목 중 직접적으로 contact force를 제어하는 것은 `Large contact` (scale -0.01) 하나뿐이며, 400 N을 넘는 경우에만 penalty 부여.

### 11.2 비교 실험 시나리오

1. **실험 설계**:
   - 동일한 외력 (예: 측면 push) 약 20회 반복 인가.
   - DWL baseline (velocity foot tracking)과 사용자 방법(contact force estimation 포함)의 **평균 contact force** 측정 및 비교.
2. **기대 결과**:
   - Contact force estimation을 직접 학습 신호로 활용 시, footfall 및 외란 응답 시 **평균 contact force가 감소**할 것으로 예상.
3. **이론적 근거**:
   - $\boldsymbol{\tau} = \mathbf{J}^T(q) \mathbf{F}$ 관계에 의해 **contact force $\mathbf{F}$ 감소 → joint torque $\boldsymbol{\tau}$ 감소**.

---

## 12. 주요 인용 참고문헌

- [26] Radosavovic et al., *"Learning humanoid locomotion with transformers"*, arXiv:2303.03381 (2023)
- [31] Siekmann et al., *"Sim-to-real learning of all common bipedal gaits via periodic reward composition"* (ICRA 2021)
- [32] Siekmann et al., *"Blind bipedal stair traversal via sim-to-real RL"*, arXiv:2105.08328 (2021)
- [25] Pinto et al., *"Asymmetric actor critic for image-based robot learning"*, arXiv:1710.06542 (2017)
- [8] Gu, Wang, Chen, *"Humanoid-Gym"*, arXiv:2404.05695 (2024)

---

*최종 정리일: 2026-05-11*
