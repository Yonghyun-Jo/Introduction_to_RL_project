# Toward Understanding Key Estimation in Learning Robust Humanoid Locomotion — 논문 정리

> **원제**: Toward Understanding Key Estimation in Learning Robust Humanoid Locomotion
> **저자**: Zhicheng Wang, Wandi Wei, Ruiqi Yu, Jun Wu, Qiuguo Zhu (Zhejiang University)
> **학회**: IROS 2024 (Abu Dhabi, UAE)
> **DOI**: 10.1109/IROS58592.2024.10801648
> **하드웨어**: Wukong-IV (1.4 m / 45 kg / 21 DoF — 6 DoF/leg, 4 DoF/arm, 1 waist)
> **시뮬레이터**: IsaacGym

---

## 1. 핵심 기여 (Contributions)

1. **Saliency analysis를 통한 estimation 변수의 정량적 중요도 분석** — Integrated gradients로 각 estimation 항목이 policy action에 미치는 영향을 측정
2. **최적 estimation 조합 제안** — Base velocity + heightmap (Key2)이 최고 성능
3. **Real-world 검증** — Wukong-IV에서 계단, 경사면, 비정형 지형, 잔디 등 zero-shot transfer 성공

### 핵심 발견
- **Velocity estimation이 가장 중요** (relative importance 0.845)
- **Heightmap이 두 번째** (약 0.1)
- **Base height, implicit encoding은 상대적으로 미미**
- Full estimation (모든 항목 추정)보다 **Key2 (velocity + heightmap)가 더 robust**

---

## 2. 문제 정의

### 2.1 핵심 질문

기존 RL 기반 보행 연구에서 state estimation은 널리 사용되지만, **어떤 estimation이 실제로 중요한지**에 대한 정량적 분석이 부재하다. 이 논문은 세 가지 질문에 답한다:

1. Estimation은 explicit vs implicit 중 어떤 것이 좋은가?
2. 어떤 변수를 추정해야 하는가?
3. Estimation이 locomotion task를 어떻게 도와주는가?

### 2.2 Privileged States (직접 관측 불가한 정보)

| 항목 | 차원 | 설명 |
|---|---|---|
| Base linear velocity | 3D | 가장 중요 — 센서로 직접 관측 불가 |
| Base height | 1D | 지면까지의 수직 거리 |
| Heightmap (small) | — | 발 주변 지형 |
| Heightmap (large) | — | 기저부 주변 넓은 범위 지형 |
| 기타 | — | 관절 토크, contact force 등 |

**총 privileged information**: $P_t \in \mathbb{R}^{103}$

---

## 3. 방법론

### 3.1 Asymmetric Actor-Critic Architecture

Teacher-student 2단계 학습 대신 **1단계 asymmetric actor-critic** 채택.

#### Actor 구조: Auto-encoder ($\mu$, $\eta$) + Backbone Policy ($\psi$)

```
Proprioception history (o_{t-h:t})
    ↓
Encoder μ → implicit encoding z_t + explicit estimation ê_t
    ↓
[z_t, ê_t, o_t] → Backbone Policy ψ → action a_t → PD → torque τ
    ↓
Decoder η → reconstructed observation ô_{t+1}
```

- **Encoder $\mu$**: observation history → latent $z_t$ (implicit) + estimation $\hat{e}_t$ (explicit)
- **Explicit estimation $\hat{e}_t$**: privileged state의 ground truth $e_t$에 fitted (estimation loss)
- **Decoder $\eta$**: $z_t$와 $\hat{e}_t$로부터 다음 시간 스텝의 proprioception을 복원 (reconstruction loss)
- **Backbone policy $\psi$**: $[o_t, z_t, \hat{e}_t]$를 입력으로 action 출력

#### Critic
- 입력: explicit estimation $e_t$ + privileged information $P_t$ + other useful data
- 출력: value function $\hat{V}_t$

#### 전체 Loss
$$\mathcal{L} = w_{\text{policy}} \mathcal{L}_{\text{PPO}} + w_{\text{recon}} \mathcal{L}_{\text{reconstruction}} + w_{\text{est}} \mathcal{L}_{\text{estimation}}$$

### 3.2 Observation & Action

| 구분 | 차원 | 구성 |
|---|---|---|
| **Observation** $O_t$ | $\mathbb{R}^{42}$ | gravity vector, body angular velocity, joint position, joint velocity, previous action |
| **Command** | $\mathbb{R}^{7}$ | gait signal, desired linear velocity, desired yaw angular velocity |
| **Privileged** $P_t$ | $\mathbb{R}^{103}$ | ground truth body linear velocity, body height, heightmap (small+large) 등 |
| **Action** $a_t$ | joint position targets | PD controller가 100 Hz로 실행, PD는 1 kHz |

### 3.3 Reward Design — 3가지 카테고리

#### (1) Base Command Tracking

$$r_v = G_{0.1, 0.02}(\|v^*_t - v_t\|)$$
$$r_\omega = G_{0.1, 0.02}(\|\omega^*_t - \omega_t\|)$$
$$r_r = G_{0.1, 0.0025}(1 - R^2_{2,2})$$
$$r_h = G_{0.2, 0.02}(|h^* - h|)$$

여기서 $G_{\alpha,\sigma}(x) = \alpha \exp(-(x/\sigma)^2)$ — Gaussian kernel.

#### (2) Gait

$$r_{eVel} = C_{0.1, 1, 8}(Q_{v,l} V_l + Q_{v,r} V_r)$$
$$r_{eFrc} = C_{0.1, 1, 8}(Q_{f,l} F_l + Q_{f,r} F_r)$$

- $I_{v/f, l/r}$: gait force/velocity penalization coefficient
- $V_{l/r}$: foot velocity, $F_{l/r}$: contact force
- $C_{\alpha,\beta,\sigma}(x) = \alpha((x/\sigma)^{2\beta} + 1)^{-1}$ — Generalized Cauchy kernel

#### (3) Smoothness & Energy Saving

$$r_i = C_{0.1, 3, 0.2}\left(\frac{\|F_t - F_{t-1}\|}{mg}\right) \quad \text{(impact force smoothing)}$$
$$r_\tau = C_{0.1, 2, 160}(\|\tau_t - \tau_{t-1}\|) \quad \text{(joint torque smoothness)}$$
$$r_{\dot{q}} = C_{0.1, 1, 8}\left(\frac{\|\dot{q}_t - \dot{q}_{t-1}\|}{\|v_t\|}\right) \quad \text{(joint velocity smoothness)}$$
$$r_{CoT} = C_{0.1, 3, 1.6}\left(\frac{\tau_t \cdot \dot{q}_t}{mg\|v_t\|}\right) \quad \text{(Cost of Transport)}$$

**주목**: **$r_i$ (impact force smoothing)** — contact force의 변화율 $\|F_t - F_{t-1}\|$를 $mg$로 정규화하여 penalize. **이것이 contact force를 직접 reward에 사용하는 사례**.

---

## 4. Saliency Analysis — 핵심 방법론

### 4.1 Integrated Gradients

Explainable AI의 **integrated gradients** 기법을 사용하여 estimation 변수의 중요도를 정량화.

#### 수식

$$G_{x_{i,t}} = \sum_{j=1}^{m} \left| \frac{x_{i,t} - \hat{x}_{i,t}}{p} \sum_{k=1}^{p} \frac{\partial F_j(\frac{p-k}{p}\hat{x}_t + \frac{k}{p}x_t)}{\partial x_{it}} \right|$$

여기서:
- $x_{i,t}$: 입력 feature의 $i$번째 요소, 시간 $t$
- $\hat{x}_{i,t}$: baseline (nominal) input, 보통 0으로 설정
- $F_j$: policy network의 $j$번째 출력 (action dimension)
- $p = 25$: integration horizon (적분 경로상 샘플 수)
- $m$: action dimension

#### Saliency 계산 절차

1. **Integrated gradient** $G_{x_{i,t}}$: 입력 feature $i$가 output에 미치는 영향 측정

2. **Absolute saliency** (threshold 적용):
$$S_d(x_{i,t}) = \max(G_{x_{i,t}} - \epsilon, 0)$$
$$\epsilon = \frac{1}{nN} \sum_{i=1}^{n} \sum_{t=1}^{N} G_{x_{i,t}}$$

3. **Relative saliency** (정규화):
$$S(x_{i,t}) = \frac{S_d(x_{i,t})}{\max(S_d(x_{i,t}))}$$

4. **Element-wise importance** (시간 합산):
$$^E I_i = \sum_{t=1}^{N} S(x_{i,t})$$

5. **Category importance** (그룹 평균):
$$^T I_o = \frac{1}{h} \sum_{q=1}^{h} {^E I_q}$$

6. **Relative importance** (정규화):
$$\iota_o = \frac{I_o}{\sum_{k=1}^{\chi} {^T I_k}}$$

여기서 $\chi$는 입력 카테고리 수, $h$는 해당 카테고리의 차원.

### 4.2 Saliency 결과

| Estimation 항목 | Relative Importance $\iota$ | 순위 |
|---|---|---|
| **Base velocity** | **0.845** | **1위** |
| Heightmap | ~0.10 | 2위 |
| Base height | ~0.03 | 3위 |
| Implicit encodings | ~0.02 | 4위 |

- **Velocity가 압도적** — 학습이 velocity tracking을 최우선으로 하기 때문
- **Heightmap이 2위** — 지형 적응에 직접 연결
- **Base height와 implicit encoding은 미미** — action에 대한 직접적 영향이 작음

---

## 5. 실험 그룹 설계 — 6가지 비교 정책

| 정책 이름 | Explicit Estimation | Implicit Encoding | 설명 |
|---|---|---|---|
| **EstNet** | velocity only | 없음 | Encoder가 velocity만 추정, decoder 없음 |
| **Key1** | velocity | 16D implicit | Saliency 1위, implicit 16D 추가 |
| **Key2** | velocity + heightmap | 16D implicit | **Saliency 상위 2개**, 제안 방법 |
| **FullEst** | velocity + heightmap + height | 16D implicit | 모든 explicit estimation |
| **IrrEst** | height (가장 덜 중요) | 16D implicit | 중요하지 않은 것만 추정 |
| **Implicit** | 없음 | 16D implicit | Explicit estimation 전혀 없음 |

---

## 6. 평가 지표 (Performance Metrics)

| 지표 | 설명 | 측정 환경 |
|---|---|---|
| $\bar{r}_{final}$ | 수렴 시 평균 episodic reward (마지막 10 에피소드 평균) | Simulation |
| $RMS(\Delta v_{sim})$ | Velocity tracking RMS error (1024 env, 10s random cmd) | Simulation |
| $RMS(\Delta g_{sim})$ | Orientation fluctuation RMS (gravity vector 편차) | Simulation |
| $RMS(\Delta v_{real})$ | Velocity tracking RMS error (60s template trajectory) | **Real-world** |
| $RMS(\Delta g_{real})$ | Orientation fluctuation RMS | **Real-world** |
| $TSR_{stair}$ | 계단 (3-step 10cm) traversal success rate (20 trials) | **Real-world** |
| $TSR_{slope}$ | 경사면 (25°) traversal success rate | **Real-world** |
| $TSR_{metal}$ | Random 4cm metal profile traversal success rate | **Real-world** |
| $TSR_{grass}$ | 자연 잔디밭 traversal success rate | **Real-world** |

---

## 7. 실험 결과 (Table I)

| 지표 | EstNet | Key1 | **Key2** | FullEst | IrrEst | Implicit |
|---|---|---|---|---|---|---|
| $\bar{r}_{final}$ | 1318 | **1347** | 1308 | 1324 | 1332 | 1313 |
| $RMS(\Delta v_{sim})$ | 0.2247 | **0.2131** | 0.2256 | 0.3892 | 0.3892 | 0.4343 |
| $RMS(\Delta g_{sim})$ | 0.0228 | 0.0184 | 0.0219 | 0.0187 | 0.0275 | **0.0162** |
| $RMS(\Delta v_{real})$ | 0.2396 | 0.2671 | **0.2553** | **0.2270** | 0.3945 | 0.3919 |
| $RMS(\Delta g_{real})$ | 0.0283 | 0.0180 | **0.0143** | 0.0281 | 0.0339 | 0.0258 |
| $TSR_{stair}$ | 0.75 | 0.75 | **0.80** | 0.70 | 0.10 | 0.25 |
| $TSR_{slope}$ | 0.85 | 0.90 | **0.95** | 0.90 | 0.80 | 0.75 |
| $TSR_{metal}$ | 0.70 | **1.00** | **1.00** | **1.00** | 0.50 | 0.50 |
| $TSR_{grass}$ | 0.95 | **1.00** | **1.00** | 0.95 | 0.80 | 0.90 |

### 핵심 결과 분석

1. **Key2가 종합 최고 성능**: 속도 추종과 지형 적응 모두에서 균형 잡힌 결과
2. **FullEst가 Key2보다 낮음**: 불필요한 estimation이 오히려 성능을 저하시킬 수 있음
3. **Velocity estimation 없으면 (IrrEst, Implicit) 성능 급락**: 특히 $TSR_{stair}$ 0.10/0.25
4. **Implicit-only도 어느 정도 작동**: orientation 안정성은 좋으나 속도 추종과 robustness 부족
5. **Sim-to-real gap**: EstNet은 sim에서 좋지만 real에서 성능 저하 → implicit encoding이 transfer에 기여

### 발견된 인사이트

- **"More estimation ≠ Better"** — FullEst < Key2, 불필요한 추정이 noise를 추가
- **Velocity estimation이 없으면 forward velocity tracking이 특히 나쁨** (sagittal 방향 비대칭 분포)
- **Implicit encoding은 small importance이지만 sim-to-real에서 중요** — explicit로 커버 못하는 정보를 보완
- **Key2가 FullEst보다 robust한 이유**: estimation capacity를 핵심 변수에 집중 → 더 정확한 추정

---

## 8. Training Configuration

| Parameter | Value |
|---|---|
| Number of environments | 4096 |
| Learning epochs | 4 |
| Initial learning rate | 5e-4 |
| Gamma | 0.996 |
| Lambda | 0.95 |
| Number of batches | 4 |
| Backbone hidden layers | [2048, 512, 128] |
| Encoder hidden layers | [1024, 256, 64] |
| Activation function | ELU |
| Velocity loss coefficient | 1 |
| Heightmap loss coefficient | 0.5 |
| Body height loss coefficient | 2 |
| VAE $\beta$ | 50 |
| Prediction loss coefficient | 2 |
| Random seeds | 6 (CPU timestamp 기반) |

### Domain Randomization (Table II)

| Parameter | Range |
|---|---|
| Base CoM position | [-0.15, 0.15] m |
| Base load mass | [-2.0, 12.5] kg |
| Friction rate | [0.25, 1.25] |
| Motor strength | [0.8, 1.2] |
| Kp factor | [0.9, 1.1] |
| Kd factor | [0.9, 1.1] |
| Latency | [0, 2] network steps |

---

## 9. 우리 연구에 대한 시사점 — 분석 방식 활용

### 9.1 Saliency Analysis를 우리 논문에 적용하는 방법

우리 PPOFuture 구조에서 latent $z \in \mathbb{R}^{64}$의 구성:
- $z_{0:3}$: velocity estimation (supervised)
- $z_{3:9}$: **foot force estimation** (supervised)
- $z_{9:39}$: future prediction (supervised)
- $z_{39:64}$: free latent (unsupervised)

**적용 가능한 실험**:

1. **Integrated gradients로 latent 각 영역의 action에 대한 saliency 측정**
   - Velocity ($z_{0:3}$) vs **Contact force ($z_{3:9}$)** vs Future ($z_{9:39}$) vs Free ($z_{39:64}$)
   - Contact force estimation의 중요도를 **정량적으로 증명** 가능

2. **Ablation 실험과 saliency 결합**
   - Contact force estimation 제거 시 성능 저하 + saliency에서의 중요도 = 이중 검증
   - "Contact force estimation은 saliency 분석에서 X%의 relative importance를 보이며, 이를 제거하면 peak contact force가 Y% 증가"

3. **이 논문의 Key2 방식 모방**
   - Saliency top-N을 선별하여 최적 estimation 조합 탐색
   - 우리 경우: velocity + contact force가 "Key estimation"일 가능성

### 9.2 논문에 추가할 수 있는 분석

| 분석 항목 | 방법 | 기대 결과 |
|---|---|---|
| Latent 영역별 saliency | Integrated gradients on $z_{0:64}$ | Contact force region의 중요도 정량화 |
| Estimation 조합 비교 | vel-only / vel+foot / vel+foot+future / full | 최적 조합 탐색 |
| 외란 시 saliency 변화 | Push 인가 전후 saliency 비교 | **외란 시 contact force estimation의 saliency가 증가**하는지 확인 |
| Sim vs Real saliency | Sim/Real 각각에서 saliency 측정 | Transfer 시 어떤 estimation이 critical한지 |

### 9.3 Cauchy Kernel 함수 — Reward에 활용 가능

이 논문은 Gaussian kernel 외에 **Generalized Cauchy kernel**을 reward에 사용:

$$C_{\alpha,\beta,\sigma}(x) = \alpha\left(\left(\frac{x}{\sigma}\right)^{2\beta} + 1\right)^{-1}$$

- Heavy-tailed → 큰 오차에서도 gradient 유지 (Gaussian은 gradient vanishing)
- $\beta$로 shape 조절 가능 (크면 rectangular에 가까움)
- **Contact force reward에 적용 시**: 큰 force에서도 학습 신호를 유지하는 장점

### 9.4 Impact Force Smoothing ($r_i$) — 직접 참고

$$r_i = C_{0.1, 3, 0.2}\left(\frac{\|F_t - F_{t-1}\|}{mg}\right)$$

- **Contact force의 시간 변화율**을 로봇 무게로 정규화하여 penalize
- 우리 contact momentum reward ($r = -w_c |v_z \cdot F_z|$)와 유사한 목적이지만 다른 접근
- **이 논문을 인용하여** "contact force를 직접 reward에 사용하는 선행 연구"로 포지셔닝 가능

---

## 10. 주요 인용 참고문헌

- [9] Hwangbo et al. — Actuator net (Science Robotics 2019)
- [10] Lee et al. — Quadrupedal locomotion (Science Robotics 2020)
- [18] Radosavovic et al. — Humanoid locomotion with transformers (2023)
- [26] Kumar et al. — RMA: Rapid Motor Adaptation (RSS 2021)
- [27] Gu et al. — Concurrent training of control policy and state estimator (RAL 2022)
- [31] Schulman et al. — PPO (2017)
- [32] Wei et al. — Gait-conditioned bipedal locomotion with motor adaptation (Humanoids 2023)
- [36] Sundararajan et al. — Axiomatic attribution (Integrated Gradients 원논문, ICML 2017)
- [37] Wu et al. — Identifying important sensory feedback for locomotion (Nature MI 2023)

---

*최종 정리일: 2026-05-12*
