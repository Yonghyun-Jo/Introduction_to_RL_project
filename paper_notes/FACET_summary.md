# FACET: Force-Adaptive Control via Impedance Reference Tracking for Legged Robots

## 기본 정보
- 저자: Botian Xu*¹, Haoyang Weng*¹, Qingzhou Lu*¹, Yang Gao¹²³, Huazhe Xu¹²³
- 소속: ¹Tsinghua University, ²Shanghai Qizhi Institute, ³Shanghai AI Lab
- arXiv: 2505.06883v2 (2025.05.19)
- 로봇: Unitree Go2 (quadruped), Unitree G1 (humanoid), B1+Z1 Arm (loco-manipulator)
- 시뮬레이터: IsaacLab (PPO, 4096 envs)

---

## 핵심 기여
1. **Impedance control을 legged robot RL에 적용**: 가상 mass-spring-damper 시스템의 dynamics를 reference model로 정의하고, RL policy가 이를 tracking하도록 학습
2. **Force command interface**: 기존 velocity/position tracking 대신 impedance parameter (x_des, K_p, K_d)를 command로 사용 → compliance와 force 제어를 동시에 달성
3. **Temporal smoothing**: open-loop/closed-loop tracking target의 장단점을 혼합한 smoothed target으로 안정적 학습
4. **Teacher-student transfer**: privileged info (외력, 접촉, velocity)를 사용하는 teacher → state estimator + student actor로 sim-to-real transfer
5. **다양한 플랫폼 검증**: quadruped, humanoid, loco-manipulator에서 모두 적용 가능

---

## 방법론 요약

### 4.1 Impedance Reference Model Tracking
- CoM에 가상 mass-spring-damper 시스템 정의:
  ```
  m·ẍ_ref = f_spring + f_ext = K_p(x_des - x_ref) + K_d(ẋ_des - ẋ_ref) + f_ext
  ```
- Policy 입력: impedance parameter u = (x_des, K_p, K_d, m)
- K_p = 0 → fully compliant (kinesthetic guidance 가능)
- K_p 큰 값 → large force pulling (payload 견인 가능)
- 로봇과 reference model이 동일한 f_ext를 경험 → reference trajectory를 tracking하면 impedance dynamics를 모사

### 4.2 Temporal Smoothing of Tracking Targets
- Reference dynamics를 적분하여 position/velocity trajectory 생성 (가속도 직접 tracking 대신)
- **Open-loop target** (t₀=0부터 적분): 물리적으로 정확하지만 로봇의 물리적 한계 무시
- **Closed-loop target** (t₀=t-Δt): 적응적이지만 noisy
- **Smoothed target**: 여러 시점에서 적분한 target의 혼합
  ```
  r_t = (1/M) Σ_{t'} [exp(-‖x_sim(t) - x_ref^{t'}(t)‖²) + exp(-‖ẋ_sim(t) - ẋ_ref^{t'}(t)‖²)]
  ```
  - t' ∈ {t-8Δt, t-16Δt, t-32Δt} 사용

### 4.3 RL Training (Teacher-Student)
- **Teacher observation**: o_t + privileged info (ẋ, ẍ, τ, f_ext, c)
- **Student observation**: o_t = (u, q, q̇, g, a_{t-3:t-1})
- **Stage 1**: Teacher actor + Privileged encoder + State estimator (MSE loss) 동시 학습
- **Stage 2**: Student actor (teacher weights로 초기화) + State estimator 학습
  - Student는 teacher를 모방하는 대신, imperfect estimation으로 최적 policy를 독자적으로 탐색
- PPO in IsaacLab, 4096 envs
- Stage 1: 200M steps, Stage 2: 50M steps → 총 ~1시간 (i9-13980HX + RTX 4080)

### Architecture
- Critic V, Encoder E^priv: MLP (512, 256, 256)
- Estimator E^est: GRU (hidden 256)
- Policy π: MLP (256, 256, 256) → diagonal Gaussian
- Empirical normalization 적용

### Command & Force Sampling
- Critical damping: K_d = 2√K_p
- Virtual mass: {1, 2, 4} kg에서 sampling
- Setpoint sampling 3가지 모드:
  1. **Fixed Target Position**: 고정 위치로 이동
  2. **Fixed Target Velocity**: 속도 추종 (x_des = K_d/K_p · ẋ_target + x_sim)
  3. **Fully Compliant**: x_ref := x_sim (외력에 완전 순응)
- 외력 3가지: Constant (1~4s), Impulse (0.4~0.6s, 80~200N), Spring

### Extension: Loco-Manipulator
- Base와 end-effector 각각에 reference model 정의
- Coupling coefficient a ∈ [0,1]: end-effector에 가해진 힘이 base로 전달되는 정도
  - a = 1: fully compliant (kinesthetic teaching)
  - a ≈ 0: end-effector 독립 제어 (large force pulling)

---

## Reward 구조

### Impedance Tracking Rewards
| Reward | Weight | Function |
|--------|--------|----------|
| impedance_yaw_pos | 0.75 | exp(-‖x^yaw_ref - x^yaw_sim‖²/0.25) |
| impedance_yaw_vel | 1.0 | exp(-‖ẋ^yaw_ref - ẋ^yaw_sim‖²/0.25) - 0.5‖ẋ^yaw_ref - ẋ^yaw_sim‖² |
| impedance_pos | 0.75 | exp(-‖x^xy_ref - x^xy_sim‖/0.25) |
| impedance_vel | 1.5 | exp(-‖v^xy_ref - v^xy_sim‖²/0.25) - 0.5‖v^xy_ref - v^xy_sim‖² |

### Regularization Rewards
| Reward | Weight |
|--------|--------|
| angvel_xy_l2 | 0.02 |
| linvel_z_l2 | 2.0 |
| base_height_l1 | 2.0 |
| energy_l1 | 0.0002 |
| joint_acc_l2 | 2.5e-7 |
| joint_torques_l2 | 2.0e-4 |
| survival | 1.0 |
| action_rate_l2 | 0.01 |
| feet_air_time | 0.4 |
| undesired_contact | 2.0 |

---

## 실험 결과

### 5.1 Robustness to Large Perturbations (Simulation)
- 1.5 m/s 보행 중 다양한 크기의 lateral impulse 인가
- Baselines: (1) vanilla (velocity tracking), (2) robust (velocity tracking + random impulse DR)
- **FACET**: impulse 200 Ns까지 생존 (vanilla/robust는 훨씬 낮은 impulse에서 실패)
- 400N peak force에서 vanilla/robust는 저항하다 넘어짐 → FACET은 impulse 방향으로 따라가며 균형 유지

### 5.2 Soft Collision
- 벽에 1.5 m/s로 충돌 시 collision impulse 측정
- FACET (K_p=8): impulse ~20 Ns vs robust: ~80 Ns → **80% 감소**
- K_p 조절로 collision impulse 제어 가능

### 5.3 Loco-Manipulator Extension
- Unitree B1 + Z1 Arm
- K_p^base, K_p^eef 독립 조절 → base pulling force와 end-effector force 개별 제어
- Virtual spring force와 실제 pulling force가 잘 일치 → fine-grained force control 달성

### 6. Ablation Study
| Method | pos err | vel err | acc err | Success |
|--------|---------|---------|---------|---------|
| Smoothed Teacher | 1.00 | 1.00 | 1.00 | 0.98 |
| Open-loop Teacher | 0.72 | 0.92 | 0.97 | 0.97 |
| Closed-loop Teacher | 17.71 | 2.04 | 1.14 | 0.96 |
| Acceleration Teacher | 70.51 | 6.64 | 1.65 | 0.97 |
| **Smoothed Student** | **5.18** | **1.85** | **1.05** | **0.97** |
| Open-loop Student | 10.31 | 2.07 | 1.04 | 0.98 |
| Concurrent | 26.23 | 3.53 | 1.19 | 0.92 |

- **Position/velocity trajectory 적분 필수**: 가속도 직접 tracking은 실패
- **Smoothed target이 student transfer에 가장 적합**: open-loop teacher는 성능 좋지만 student로 전이 시 gap 큼
- Concurrent (외력+reference를 직접 추정하는 방식) → 추정 어려워서 성능 저조

### 7. Real-World Results (Unitree Go2)
- **Compliant following** (K_p=0, K_d=4): 손가락 터치로 정지/출발, 줄로 가이딩 가능
- **Large force pulling** (K_p 큰 값): 
  - Built-in controller: ~2.5 kg까지
  - Robust baseline: ~5 kg에서 불안정
  - **FACET: 10 kg까지 안정적** (Go2 체중의 약 2/3)

---

## 한계점
1. **Reference model과 실제 dynamics 간 gap**: multi-body 설정 (loco-manipulator)에서 특히 두드러짐 — end-effector target이 물리적으로 도달 불가능할 수 있음
2. **Sim-to-real gap**: 외력 센싱 및 가속도 측정의 어려움 → 실제 로봇에서 reference model 직접 구동 불가
3. **고정 주파수 oscillator 사용**: gait timing이 사전 정의됨 → target acceleration/velocity 기반 foothold 적응 제한

---

## 우리 연구와의 관계

### 공통점
| 항목 | FACET | Ours (KROS) |
|------|-------|-------------|
| **RL 기반 locomotion** | O (PPO, IsaacLab) | O (PPO, IsaacLab) |
| **Teacher-student** | O (privileged encoder + state estimator) | O (유사 구조) |
| **외력 대응** | compliant following + robustness | push recovery + force peak 억제 |
| **PD controller 출력** | joint position target → PD | joint position target → PD |
| **State estimator** | GRU (hidden 256) | MLP history encoder (latent) |
| **외력을 teacher privileged info로** | f_ext (teacher only) | contact force (teacher only) |

### 차이점
| 항목 | FACET | Ours (KROS) |
|------|-------|-------------|
| **제어 패러다임** | **Impedance reference tracking** (가상 spring dynamics 모사) | **Velocity tracking + contact force reward** |
| **Command interface** | impedance parameter (x_des, K_p, K_d, m) | velocity command (v_x, v_y, ω_z) |
| **Force 제어 방식** | K_p/K_d로 compliance/stiffness 직접 조절 (implicit force control) | virtual spring reward로 contact force peak 간접 억제 |
| **목표** | controllable compliance (compliant ↔ stiff 연속 조절) | robust locomotion + hardware 보호 (force peak 감소) |
| **외란 대응 전략** | 외란을 "따라감" (follow rather than resist) | 외란에 "저항하되 부드럽게" (push recovery with soft contact) |
| **Reward 설계** | impedance tracking reward (ref trajectory 추종) | contact momentum penalty (|v_z · F_z|) |
| **Force sensing** | 없음 (reference model에서 implicit 처리) | latent에서 GRF 추정 (supervised) |
| **로봇** | Quadruped (Go2), Humanoid (G1), Loco-manipulator (B1+Z1) | Humanoid (P73 Walker) |
| **Actuator modeling** | 없음 (DR 의존) | LSTM actuator network + motor parameter ID |

### 핵심 차별점 분석

#### (1) 제어 패러다임의 근본적 차이
- **FACET**: velocity command 대신 impedance parameter를 command로 사용 → 로봇이 "가상 스프링에 연결된 것처럼" 행동
  - 장점: compliance level을 runtime에 연속 조절 가능, force-centric task (pulling, kinesthetic teaching)에 자연스러움
  - 단점: velocity tracking이 아니므로 정확한 속도 제어 어려움, reference model gap 존재
- **Ours**: 기존 velocity tracking framework 유지 + contact force reward 추가
  - 장점: 기존 velocity tracking 성능 유지, 외란 시에만 force 관련 reward 활성화
  - 단점: compliance level을 직접 조절하는 interface 없음

#### (2) 외란 대응 철학의 차이
- **FACET**: "follow" 전략 — 큰 외력이 오면 저항하지 않고 따라감 → 충돌 impulse 80% 감소, 200 Ns impulse 생존
- **Ours**: "resist softly" 전략 — push recovery하되 contact force peak을 억제 → hardware 보호

#### (3) 활용 시나리오의 차이
- **FACET**: force interaction이 핵심인 task (물건 끌기, 사람 안내, loco-manipulation)
- **Ours**: 일반 locomotion에서의 robustness + hardware 수명 (소음/충격 감소)

---

## 논문에서 인용/활용 방법 제안

### Related Work에서
```
FACET [Xu et al., 2025]은 impedance control의 원리를 legged robot RL에 적용하여,
가상 mass-spring-damper reference model을 tracking하는 방식으로
controllable compliance와 force-adaptive behavior를 달성하였다.
이 방법은 K_p, K_d 파라미터로 compliance level을 연속적으로 조절할 수 있으나,
기존의 velocity tracking command interface를 완전히 대체하며,
정확한 속도 추종보다는 force interaction에 초점을 맞춘다.
본 연구는 기존 velocity tracking framework를 유지하면서
contact force 추정 및 reward를 통해 외란 시 접촉력 피크를 억제하는 데 집중한다.
```

### Table 1 (FACET 논문의 비교표) 활용
- FACET Table 1에서 제시한 "training objective별 control capability 비교"는 우리 논문의 positioning에도 유용
- Position tracking: 위치만, Velocity tracking: 속도만, FACET: 모두 가능
- 우리 연구는 "Velocity tracking + Force awareness" 영역

---

## 주요 참고문헌 (FACET에서 인용한 관련 논문)

- [1] Lee et al., 2020 — Learning quadrupedal locomotion over challenging terrain (Science Robotics)
- [8] Portela et al., 2024 — Learning force control for legged manipulation
- [12] Hartmann et al., 2024 — Deep Compliant Control (DMC) for legged robots (ICRA 2024)
- [13] Hogan, 1985 — Impedance control (원논문)
- [33] Kumar et al., 2021 — RMA: Rapid Motor Adaptation
- [36] Ji et al., 2022 — Concurrent training of control policy and state estimator

---

*정리일: 2026-05-26*
