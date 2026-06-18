# Learning Force Control for Legged Manipulation — 논문 정리

> **원제**: Learning Force Control for Legged Manipulation
> **저자**: Tifanny Portela, Gabriel B. Margolis, Yandong Ji, Pulkit Agrawal (Improbable AI Lab at MIT / EPFL / UC San Diego)
> **arXiv**: 2405.01402v2 (20 May 2024)
> **하드웨어**: Unitree B1 quadruped (55 kg / 0.64 m) + Unitree Z1 arm (6-DoF, 5.3 kg, reach 0.74 m)
> **시뮬레이터**: Isaac Gym (NVIDIA)

---

## 1. 핵심 기여 (Contributions)

1. **Force-torque sensor 없이** proprioceptive sensing만으로 end effector의 contact force를 직접 제어하는 RL policy 학습 방법 제안.
2. **Whole-body force control**: 사족 로봇 + 팔 매니퓰레이터 플랫폼에서 gravity compensation, impedance control, compliant manipulation을 단일 정책으로 실현.
3. **Kinesthetic teaching** 가능: force를 0으로 명령하면 compliant mode가 되어 사람이 직접 로봇 팔을 잡고 task 시연 가능.
4. **Whole-body coordination**으로 workspace를 arm-only 대비 **59% 확장** (0.81 m³ → 1.29 m³).

---

## 2. 문제 정의 (Problem Setting)

### 2.1 핵심 동기

- 기존 RL 기반 legged manipulation은 position command만 추종하며, end effector의 **force를 명시적으로 제어하지 못함**.
- Force 제어 없이는 impedance control, compliant interaction, kinesthetic demonstration이 불가능.
- 본 논문은 **force command $F^{\text{cmd}} \in \mathbb{R}^3$를 직접 policy input으로 받아** end effector가 원하는 힘을 환경에 가하도록 학습.

### 2.2 두 가지 제어 모드

| 모드 | 입력 | 목적 |
|---|---|---|
| **Position control** ($C^f = 0$) | $p_{\text{ee}}^{\text{cmd}}$ (end effector 위치) | Walking, reaching, grasping |
| **Force control** ($C^f = 1$) | $F^{\text{cmd}}$ (end effector 힘) | Force application, compliance, impedance |

- Binary input $C^f$로 모드 전환. 학습 중 episode 내에서 2회 랜덤으로 교체.

---

## 3. System Architecture

### 3.1 Action Space

- $a_t \in \mathbb{R}^{17}$ — PD controller의 joint position target.
  - 12 leg joints (thigh, calf, hip × 4 legs)
  - 5 arm joints
- Position target: $\sigma_a a_t + q_{\text{def}}$, $\sigma_a = 0.25$
- Gripper roll, orientation, opening angle은 joystick으로 직접 제어 (policy 외부).

### 3.2 Observation Space

$$o^t = [g^t_{\text{base}}, \theta^t_{\text{feet}}, q^t, \dot{q}^t, a^{t-1}] \in \mathbb{R}^{58}$$

| Component | Dims |
|---|---|
| Gravity vector (body frame) | 3 |
| Feet clock timings $\theta^t_{\text{feet}}$ | 4 |
| Joint positions $q^t$ | 17 |
| Joint velocities $\dot{q}^t$ | 17 |
| Previous actions $a^{t-1}$ | 17 |

- Observation history: $H = 30$ timesteps를 concatenate하여 policy 입력.
- Task-associated commands $c^{[t-H...t-1,t]}_{\text{cmd}}$도 history와 함께 입력.

### 3.3 Command Space

| Command | Range |
|---|---|
| $F^{\text{cmd}} \in \mathbb{R}^3$ (world frame) | [-70, 70] N per axis |
| $p_{\text{ee}}^{\text{cmd}}$ (spherical coords, body frame) | $r \in [0.3, 0.9]$ m, $\theta \in [-0.4\pi, 0.4\pi]$, $\phi \in [-0.6\pi, 0.6\pi]$ |
| Base linear velocity $(v_x, v_y)$ | [-1, 1] m/s |
| Yaw angular velocity $\omega_z$ | [-1, 1] rad/s |

- Teleoperation: Oculus Meta Quest 2 또는 Apple Vision Pro 사용.
- Base velocity 명령 크기가 0.1 미만이면 contact schedule을 stance로 고정 → 로봇이 제자리에 서서 힘 작업에 집중.

### 3.4 Privileged State (State Estimation 대상)

- Body velocity
- Gripper position (body frame)
- External force on gripper

---

## 4. Method

### 4.1 End Effector Force Task (핵심 기여)

#### 문제: Free-space에서 force 학습이 불가능

- 학습 환경이 free-space (빈 공간)이면 gripper가 self-collision 외에 외력을 경험할 수 없음.
- 일정한 힘 명령을 가하면 로봇이 가속 → workspace 한계에 빠르게 도달.

#### 해결: Soft Contact Model로 가상 외력 시뮬레이션

Gripper에 **spring-damper 기반 soft contact field**를 적용:

$$F^t_e = K^{\text{ext}}_p (\mathbf{x}_s - \mathbf{x}^t_g) + K^{\text{ext}}_d (\dot{\mathbf{x}}_s - \dot{\mathbf{x}}^t_g)$$

- $\mathbf{x}_s \in \mathbb{R}^3$: setpoint (body frame 기준, 로봇과 함께 이동)
- $\mathbf{x}^t_g$: gripper position
- $K^{\text{ext}}_p = 700$, $K^{\text{ext}}_d = 6$

- Setpoint $\mathbf{x}_s$를 **gripper 초기 위치로 설정** → position/force mode 전환 시 도달 불가능한 setpoint 방지.
- 로봇이 다양한 end effector 위치에서 force tracking을 연습 → workspace 전체에서 force 제어 능력 습득.

#### Force Command Sampling

- Force target $F^{\text{cmd}}$와 적용 시간 $t_F$ (2~4초)를 반복 샘플링.
- Force command는 $t_F$초에 걸쳐 0에서 목표값으로 선형 보간 → 1.5초 유지 → $t_F$초에 걸쳐 0으로 복귀.
- **20% 확률로 zero force target** 샘플링 → compliant behavior 충분히 학습.

### 4.2 End Effector Positioning Task

- Force 제어의 전제: 물체에 접근하고 파지하는 position 제어 능력.
- End effector 위치를 body-centered frame에서 명령 → body height, roll, pitch 변화에 불변.
- 새 position 명령 시 이전 위치에서 4초간 선형 보간.

### 4.3 Impedance Control (추가 학습 없이 구현)

Force control policy 위에 **feedback loop** 추가로 impedance controller 구현:

$$\mathbf{F}_{\text{cmd}} = -K^{\text{imp}}_p (\mathbf{x} - \mathbf{x}_{\text{des}}) - K^{\text{imp}}_d \dot{\mathbf{x}}$$

- $\mathbf{x}$: 현재 gripper 위치 (state estimator $\hat{e}_t$ 출력에서 획득)
- $\mathbf{x}_{\text{des}}$: 목표 위치
- Spring-mass-damper처럼 동작 → 외력에 순응하면서 목표 위치 추종.
- **별도 재학습 불필요** — force control policy를 그대로 활용.

---

## 5. Reward Function

### 5.1 전체 보상 구조

$$r = (r^b_v + r^q_a + r^q_f) \cdot e^{r_l}$$

- $r^b_v$: locomotion reward
- $r^q_a$: gripper position control reward
- $r^q_f$: gripper force control reward
- $r_l$: safety and smoothness (exponential form → 항상 양수, early termination disincentivize)

### 5.2 Reward Table (Table I)

| Term | Equation | Weight |
|---|---|---|
| **End Effector Position Control** ($C^f = 0$) | | |
| $r^q_a$: gripper position | $\exp(-\|p_{\text{ee}} - p^{\text{cmd}}_{\text{ee}}\| / 0.5)$ | $5.0 \times (1 - C^f)$ |
| **End Effector Force Control** ($C^f = 1$) | | |
| $r^q_f$: gripper force | $\exp(-\|F - F^{\text{cmd}}\| / 20)$ | $5.0 \times C^f$ |
| **Safety and Smoothness ($r_l$)** | | |
| collision penalty | $\mathbb{1}_{\text{collision}}$ | -5.0 |
| arm joint limit | $\mathbb{1}_{q_a > 0.9 q^{\max}_a \| q_a < 0.9 q^{\min}_a}$ | -3.0 |
| leg joint limit | $\mathbb{1}_{q_l > 0.9 q^{\max}_l \| q_l < 0.9 q^{\min}_l}$ | -1.0 |
| joint velocities | $\|q\|^2$ | $-8 \times 10^{-4}$ |
| joint acceleration | $\|\ddot{q}\|^2$ | $-3 \times 10^{-7}$ |
| action smoothing | $\|a_{t-1} - a_t\|$ | -0.05 |
| | $\|a_{t-2} - 2a_{t-1} + a_t\|^2$ | -0.02 |
| arm torque limit | $\mathbb{1}_{\tau_a > 0.8 \|\tau^{\max}_a\|}$ | -0.0015 |
| **Locomotion ($r^b_v$)** | | |
| body velocity | $\exp(-\|v_b - v^{\text{cmd}}_b\| / 0.25)$ | 1.0 |
| swing phase | $\sum_{\text{foot}} [1 - C^{\text{cmd}}_t(i)] \exp(-\|f^{\text{foot}}\|^2 / 4)$ | 0.9 |
| stance phase | $\sum_{\text{foot}} [C^{\text{cmd}}_t(i)] \exp(-\|v^{\text{foot}}_t\|^2 / 4)$ | 4.0 |

### 5.3 Force Reward 분석

- Force tracking reward: $\exp(-\|F - F^{\text{cmd}}\| / 20)$
  - Scale factor 20으로 나누어 힘 오차에 대해 비교적 관대한 shaping.
  - $C^f$에 의해 force mode일 때만 활성화, position mode에서는 0.
- Position tracking reward와 상호 배타적 (binary $C^f$로 전환).

---

## 6. Policy Architecture

### 6.1 3-Module 구조

| Module | Architecture | Hidden Dims | 역할 |
|---|---|---|---|
| **State Estimator** | MLP | [256, 128] | Observation history → privileged state 추정 $\hat{e}_t$ |
| **Actor** | MLP | [512, 256, 128] | Observation history + $\hat{e}_t$ → action $a_t$ |
| **Critic** | MLP | [512, 256, 128] | Observation history + true privileged state $e_t$ → value |

- 모든 네트워크: ELU activation.
- State estimator는 **supervised loss**로 동시 학습 (concurrent training).
- Actor/Critic은 **PPO (Proximal Policy Optimization)**로 최적화.

### 6.2 Training Setup

| Parameter | Value |
|---|---|
| Parallel environments | 4096 |
| Max episode length | 20 s (= 1000 timesteps) |
| Control frequency | 50 Hz |
| Termination conditions | Gripper collision, body height < 0.3 m |

---

## 7. 실험 결과

### 7.1 Force Control 성능 (Simulation)

- **Z-axis force tracking**: 평균 오차 약 **5 N** (저힘 목표), 전체 학습 범위에서 **10 N 이하**.
- **Force estimation**: tracking error와 유사하거나 약간 큰 수준.
  - Estimation error ≥ tracking error → 일부 오차는 observability 부족에 기인.
  - 그러나 policy가 force estimate를 어느 정도 무시하고도 tracking 가능 → 학습된 implicit compensation.

### 7.2 Force Control 성능 (Real-world)

- **Dynamometer 실험**: 0-70 N 범위, 5가지 gripper 위치에서 측정.
  - Tracking error: **5-10 N** (시뮬레이션과 유사).
  - Estimated force는 overshoot 경향 → moderate sim-to-real gap.
  - Force estimation의 부정확성에도 tracking 성능은 유지.
- **최대 pulling force**: 팔 정격(36 N)을 초과하는 **90 N** → whole-body coordination으로 다리가 보조.

### 7.3 Workspace 확장

| Controller | Workspace Volume |
|---|---|
| Arm only | 0.81 m³ |
| **Whole body** | **1.29 m³** (+59%) |

- Position tracking 오차: x축 4.6 cm, y축 4.8 cm, z축 5.5 cm (시뮬/실제 유사).

### 7.4 Compliance 및 응용 시나리오

1. **Gravity compensation**: zero force command → gripper가 compliant mode로 전환, 중력 보상 수행.
2. **Kinesthetic teaching**: 사람이 팔을 잡고 직접 시연 (drill을 충전기에 삽입하는 task 시연).
3. **Heavy object manipulation**: 4 kg까지 payload 보상 + compliance 유지 (6 kg에서 compliance 저하).
4. **Impedance control**: 의자를 잡고 끌면서 걸어가는 task (추가 학습 없이 feedback loop로 구현).
5. **Door opening, water pouring**: position mode로 접근 → force mode로 상호작용.

---

## 8. 우리 연구와의 비교 분석 메모

### 8.1 핵심 차이점

| 항목 | 본 논문 (ForceControl) | 우리 연구 |
|---|---|---|
| 플랫폼 | Quadruped + arm (manipulation) | Bipedal/Quadruped (locomotion) |
| Force 제어 대상 | End effector (gripper) | Foot contact force (GRF) |
| Force sensor | 없음 (proprioceptive estimation) | 없음 (proprioceptive estimation) |
| Force 학습 방법 | Soft contact model로 가상 외력 생성 | 직접 GRF를 reward/estimation에 활용 |
| 응용 | Manipulation, compliance, impedance | Locomotion quality, impact 감소 |

### 8.2 참고할 기법

1. **Soft contact model**: Spring-damper 기반 가상 외력 생성으로 force tracking 학습 환경 구성 — 우리 연구에서 contact force estimation 학습에 유사한 접근 가능.
2. **State estimator concurrent training**: Privileged state를 supervised loss로 동시 학습 → force estimation 정확도 향상.
3. **Force tracking reward 설계**: $\exp(-\|F - F^{\text{cmd}}\| / \sigma)$ 형태의 exponential shaping — contact force 최소화 reward에 적용 가능.
4. **Impedance control without retraining**: Force control policy 위에 feedback loop만 추가하여 impedance 구현 — 모듈식 설계의 좋은 사례.

### 8.3 한계점

- Force tracking 정확도가 **5-10 N** 수준 → 정밀 force 제어에는 부족할 수 있음.
- 논문 자체도 "low-frequency neural network policy + no force-torque sensor"의 한계를 인정.
- Force estimation과 tracking error 간의 gap → state estimation 개선 여지 존재.
- Locomotion 중 foot contact force 제어와는 직접적 연관이 적음 (manipulation 특화).

---

## 9. 주요 인용 참고문헌

- [8] Z. Fu, X. Cheng, D. Pathak, *"Deep whole-body control: learning a unified policy for manipulation and locomotion"*, CoRL 2023.
- [17] M. T. Mason, *"Compliance and force control for computer controlled manipulators"*, IEEE Trans. SMC, 1981.
- [20] N. Hogan, *"Impedance control: An approach to manipulation"*, ACC, 1984.
- [34] ALMA — C. D. Bellicoso et al., *"Alma-articulated locomotion and manipulation for a torque-controllable robot"*, ICRA 2019.
- [40] G. Ji et al., *"Concurrent training of a control policy and a state estimator for dynamic and robust legged locomotion"*, RA-L, 2022.
- [42] J. Schulman et al., *"Proximal policy optimization algorithms"*, arXiv:1707.06347, 2017.

---

*최종 정리일: 2026-05-26*
